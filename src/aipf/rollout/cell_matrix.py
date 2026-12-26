"""The per-cell small-matrix products of the fused step: the flux ``M g`` and the noise ``amp L w`` with
``L L^T = M + 1e-12 I``, for every cell of a batch of grids at once.

``M`` is ``(B, n, n, *grid)`` (the mobility of each cell), ``g`` and ``w`` are ``(B, n, ndim, *grid)`` (a gradient
and a noise draw, one column per spatial direction) and ``out`` is ``(B, n, k, *grid)``; ``ndim`` is 2 or 3.

- :func:`cell_flux`: ``out[:, i, d] = sum_j M_ij g_jd``.
- :func:`cell_noise`: ``out[:, i, d] = amp * sum_j L_ij w_jd``, ``L`` the lower Cholesky factor of ``M + 1e-12 I``
  (read from ``M``'s lower triangle, as ``torch.linalg.cholesky_ex`` reads it), with ``amp`` one number or one per
  row ``(B,)``. An optional ``scale`` multiplies the draw first, one factor per row and cell ``(B, 1, 1, *grid)``
  (or one row for every row): ``w * scale`` in the products, without that product's tensor.
- :func:`cell_flux_noise`: both from one read of ``M``, the flux in ``out[:, :, :ndim]`` and the noise in
  ``out[:, :, ndim:]``, so that a caller can hand the two to one transform without concatenating them.

Two implementations, chosen by ``mode`` (:func:`matrix_ops_rule` picks one from ``n``, ``ndim``, the dtype and the
device, never from a timing):

- ``"kernel"``: CUDA C generated per species count, number of axes and dtype, compiled with NVRTC
  (:mod:`aipf.rollout._nvrtc`, IEEE arithmetic at the state's dtype, no fast-math). One thread owns one cell and
  keeps its matrix, its factor and its columns in registers; sums run over ``j`` in ascending order as chains of
  fused multiply-adds, so a product is rounded the same way whatever the strides and whichever of the three
  functions computes it (:func:`cell_flux_noise` gives exactly what :func:`cell_flux` and :func:`cell_noise` give).
  Inputs and outputs may have any strides (a direction slice of a stacked gradient, a slice of a wider buffer);
  offsets are 64-bit, nothing is copied; ``out`` must not overlap the inputs or itself (checked where the overlap
  can be seen from the strides alone: an output with overlapping elements, or dense tensors sharing memory). The
  kernels never wait on the host,
  so they can be captured in a CUDA graph.
- ``"torch"``: the batched ``torch.linalg.cholesky_ex`` and ``torch.einsum`` products SpeedUpSPDE has always run
  (in batches of :data:`aipf.rollout.speedup.CELL_CHUNK` matrices), on any device.

The two agree at round-off. A failed factorisation is reported per row in a :class:`CellFailures`: the first failing
cell in C order of the grid and ``cholesky_ex``'s code there (the order of the leading minor that is not positive),
``-1`` and ``0`` where every cell factorised. The kernel fails a cell by the rule of CUDA's batched ``cholesky_ex``:
where a pivot is ``<= 0``; the two compute the pivots in different orders, so a pivot within round-off of zero (a
singular, positive semi-definite mobility) may be judged differently. A NaN pivot is not ``<= 0``, so a NaN in the lower
triangle is not reported, nor is an infinite diagonal; the factor of such a cell is not finite. (On the CPU, LAPACK
reports a NaN pivot as a failure, and so does CUDA's ``cholesky_ex`` for a batch of one matrix, which ``"torch"`` meets
only on a grid of one cell.) The output at a failing cell is not meaningful.

:func:`reference_flux` and :func:`reference_noise` compute the same products in float64, for tests."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch

from aipf.spectral import MATRIX_LAST

__all__ = ["MATRIX_OPS_MODES", "MATRIX_KERNEL_MAX_N", "JITTER", "CellFailures", "matrix_ops_rule", "cell_flux",
           "cell_noise", "cell_flux_noise", "reference_flux", "reference_noise"]

#: The implementations of the per-cell products.
MATRIX_OPS_MODES = ("kernel", "torch")

#: The largest species count the generated kernels take, per dtype; above it the torch products run. Measured on an
#: H200 for 1-8 species, two and three axes, both dtypes: at most 168 registers per thread and at most 16 bytes of
#: local memory (no matrix leaves the registers); at 2^27 cells the flux and the fused call move 3.7-4.3 TB/s, the
#: factor alone 1.4-4.0 TB/s (8 species float32 on two axes the slowest); at 2^23 cells on three axes the kernels
#: run 22-163 times as fast as the torch products, except the one-species flux alone (1.2 times).
MATRIX_KERNEL_MAX_N: Dict[torch.dtype, int] = {torch.float32: 8, torch.float64: 8}

#: Added to the diagonal of each cell's mobility before its Cholesky factor is taken.
JITTER = 1e-12

#: Test hook: ``"kernel"`` or ``"torch"`` makes :func:`matrix_ops_rule` choose that mode whatever its inputs.
_FORCE_MATRIX_OPS: Optional[str] = None

#: Threads per block of the generated kernels.
_BLOCK = 128

#: Grids of at most this many cells split a thread's cell index into grid coordinates with 32-bit integer
#: division (faster), larger ones with 64-bit division; offsets into the tensors are 64-bit either way.
_IDX32_MAX = 2 ** 32 - 1

#: Rows per launch: a launch's rows are its second grid dimension, which CUDA caps at this.
_ROWS_PER_LAUNCH = 65535

#: The packed failure record of a row with no failing cell (the largest 64-bit integer).
_NO_FAILURE = 2 ** 63 - 1

_CTYPES = {torch.float32: "float", torch.float64: "double"}

Amp = Union[float, torch.Tensor]


@dataclass
class CellFailures:
    """Per row ``b`` of a batch, ``first[b]`` (int64) the first cell in C order of the grid whose factorisation
    failed and ``code[b]`` (int32) ``cholesky_ex``'s code there; ``-1`` and ``0`` where every cell factorised. Both
    ``(B,)``, contiguous, on the device of the matrices; :func:`cell_noise` overwrites them on the device."""

    first: torch.Tensor
    code: torch.Tensor

    @classmethod
    def empty(cls, B: int, device) -> "CellFailures":
        """A record for ``B`` rows, set to no failure."""
        return cls(torch.full((B,), -1, dtype=torch.int64, device=device),
                   torch.zeros(B, dtype=torch.int32, device=device))


# ---------------------------------------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------------------------------------

def _dtype_name(dtype) -> str:
    return {torch.float32: "float32", torch.float64: "float64"}.get(dtype, str(dtype))


def matrix_ops_rule(n: int, ndim: int, dtype: torch.dtype, device) -> Tuple[str, str]:
    """``(mode, why)``: ``"kernel"`` on a CUDA device where NVRTC is available, for float32 or float64, two or three
    axes and ``n <= MATRIX_KERNEL_MAX_N[dtype]``, once the kernels of that structure have compiled; ``"torch"``
    otherwise. ``why`` says which condition decided. The rule reads its arguments only (and whether the kernels
    build), so a run's choice depends on its inputs and the machine, never on a timing."""
    if _FORCE_MATRIX_OPS is not None:
        if _FORCE_MATRIX_OPS not in MATRIX_OPS_MODES:
            raise ValueError(f"_FORCE_MATRIX_OPS must be None or one of {list(MATRIX_OPS_MODES)}, "
                             f"got {_FORCE_MATRIX_OPS!r}")
        return _FORCE_MATRIX_OPS, f"forced to {_FORCE_MATRIX_OPS!r}"
    device = torch.device(device)
    if device.type != "cuda":
        return "torch", f"the matrix kernels run on CUDA only, and this run is on {device.type}"
    if dtype not in MATRIX_KERNEL_MAX_N:
        return "torch", f"the matrix kernels run float32 and float64 only, and this run is {_dtype_name(dtype)}"
    if ndim not in (2, 3):
        return "torch", f"the matrix kernels take two or three axes, not {ndim}"
    limit = MATRIX_KERNEL_MAX_N[dtype]
    if not 1 <= int(n) <= limit:
        return "torch", (f"{n} species, outside the matrix kernels' range 1-{limit} for {_dtype_name(dtype)} "
                         f"(MATRIX_KERNEL_MAX_N)")
    from aipf.rollout import _nvrtc
    reason = _nvrtc.unavailable_reason()
    if reason is not None:
        return "torch", f"NVRTC is not available: {reason}"
    try:
        _kernels(int(n), int(ndim), dtype, device)
    except (RuntimeError, OSError) as exc:
        return "torch", f"the matrix kernels did not build: {type(exc).__name__}: {exc}"
    return "kernel", (f"generated kernels: CUDA with NVRTC, {_dtype_name(dtype)}, {ndim} axes, {n} species "
                      f"(at most {limit})")


# ---------------------------------------------------------------------------------------------------------
# the generated kernels
# ---------------------------------------------------------------------------------------------------------

#: The kernels of one image: each product with 32-bit and with 64-bit cell indices, and the failure record.
_OPS = ("flux", "noise", "flux_noise")
_FAILURES = "cell_failures"


def _kernel_name(op: str, idx64: bool) -> str:
    return f"cell_{op}_{'i64' if idx64 else 'i32'}"


def _emit_product(lines: List[str], op: str, idx64: bool, n: int, ndim: int, T: str) -> None:
    f32 = T == "float"
    fma, sqrt = ("fmaf", "sqrtf") if f32 else ("fma", "sqrt")
    mul_rn = "__fmul_rn" if f32 else "__dmul_rn"
    one = "1.0f" if f32 else "1.0"
    jitter = "1e-12f" if f32 else "1e-12"
    zero = "0.0f" if f32 else "0.0"
    amp_from_bits = "__int_as_float((int)a_bits)" if f32 else "__longlong_as_double(a_bits)"
    flux, noise = op in ("flux", "flux_noise"), op in ("noise", "flux_noise")
    k_noise = ndim if op == "flux_noise" else 0
    U = "i64" if idx64 else "unsigned int"
    w = lines.append
    w(f'extern "C" __global__ void __launch_bounds__({_BLOCK}) {_kernel_name(op, idx64)}(')
    w(f"    const {T}* __restrict__ M, const {T}* __restrict__ G, const {T}* __restrict__ W, {T}* __restrict__ O,")
    w(f"    const {T}* __restrict__ A, i64 a_stride, i64 a_bits, i64* __restrict__ P, i64 b0, i64 ncell,")
    w("    i64 n1, i64 n2,")
    w("    i64 mb, i64 mi, i64 mj, i64 m0, i64 m1, i64 m2,")
    w("    i64 gb, i64 gi, i64 gd, i64 g0, i64 g1, i64 g2,")
    w("    i64 wb, i64 wi, i64 wd, i64 w0, i64 w1, i64 w2,")
    w("    i64 ob, i64 oi, i64 od, i64 o0, i64 o1, i64 o2,")
    w(f"    const {T}* __restrict__ S, i64 sb, i64 s0, i64 s1, i64 s2)")
    w("{")
    # one row per block row of the launch, one cell (C order of the grid) per thread, then its coordinates
    w(f"    const i64 c = (i64)blockIdx.x * {_BLOCK} + threadIdx.x;")
    w("    if (c >= ncell) return;")
    w("    const i64 b = b0 + blockIdx.y;")
    w(f"    const {U} cell = ({U})c;")
    w(f"    {U} r = cell;")
    if ndim == 3:
        w(f"    const {U} x2 = r % ({U})n2; r /= ({U})n2;")
        w(f"    const {U} x1 = r % ({U})n1; const {U} x0 = r / ({U})n1;")
        coords = ["x0", "x1", "x2"]
    else:
        w(f"    const {U} x1 = r % ({U})n1; const {U} x0 = r / ({U})n1;")
        coords = ["x0", "x1"]

    def base(p: str) -> str:
        return " + ".join([f"b * {p}b"] + [f"(i64){x} * {p}{a}" for a, x in enumerate(coords)])

    w(f"    const i64 om = {base('m')};")
    w(f"    const i64 oo = {base('o')};")
    if flux:
        w(f"    const i64 og = {base('g')};")
    if noise:
        w(f"    const i64 ow = {base('w')};")
    # the matrix: every entry for the flux, the lower triangle for the factor
    for i in range(n):
        for j in range(n):
            if flux or j <= i:
                w(f"    const {T} m{i}_{j} = M[om + {i} * mi + {j} * mj];")
    if flux:
        for j in range(n):
            for d in range(ndim):
                w(f"    const {T} g{j}_{d} = G[og + {j} * gi + {d} * gd];")
        for i in range(n):
            for d in range(ndim):
                w(f"    {{ {T} s = m{i}_0 * g0_{d};")
                for j in range(1, n):
                    w(f"      s = {fma}(m{i}_{j}, g{j}_{d}, s);")
                w(f"      O[oo + {i} * oi + {d} * od] = s; }}")
    if noise:
        # Cholesky of M + jitter I, column by column; a pivot <= 0 fails (a NaN pivot does not)
        w("    int code = 0;")
        for j in range(n):
            w(f"    {T} p{j} = m{j}_{j} + {jitter};")
            for k in range(j):
                w(f"    p{j} = {fma}(-l{j}_{k}, l{j}_{k}, p{j});")
            w(f"    if (code == 0 && p{j} <= {zero}) code = {j + 1};")
            w(f"    const {T} l{j}_{j} = {sqrt}(p{j});")
            for i in range(j + 1, n):
                w(f"    {T} q{i}_{j} = m{i}_{j};")
                for k in range(j):
                    w(f"    q{i}_{j} = {fma}(-l{i}_{k}, l{j}_{k}, q{i}_{j});")
                w(f"    const {T} l{i}_{j} = q{i}_{j} / l{j}_{j};")
        w("    if (code != 0 && P != 0) atomicMin(P + b, ((i64)cell << 8) | (i64)code);")
        w(f"    const {T} a = A != 0 ? A[b * a_stride] : {amp_from_bits};")
        # the draw times the cell's scale, rounded as the separate product w * scale rounds it
        w(f"    const {T} sc = S != 0 ? S[{base('s')}] : {one};")
        for j in range(n):
            for d in range(ndim):
                w(f"    {T} w{j}_{d} = W[ow + {j} * wi + {d} * wd];")
                w(f"    if (S != 0) w{j}_{d} = {mul_rn}(w{j}_{d}, sc);")
        for i in range(n):
            for d in range(ndim):
                w(f"    {{ {T} s = l{i}_0 * w0_{d};")
                for j in range(1, i + 1):
                    w(f"      s = {fma}(l{i}_{j}, w{j}_{d}, s);")
                w(f"      O[oo + {i} * oi + {k_noise + d} * od] = a * s; }}")
    w("}")
    w("")


def _source(n: int, ndim: int, dtype: torch.dtype) -> str:
    """The CUDA C of the products for ``n`` species, ``ndim`` axes and ``dtype``, plus the failure record."""
    if dtype not in _CTYPES:
        raise ValueError(f"the matrix kernels run float32 and float64 only, not {dtype}")
    if ndim not in (2, 3) or n < 1:
        raise ValueError(f"the matrix kernels take n >= 1 and two or three axes, got n={n}, ndim={ndim}")
    T = _CTYPES[dtype]
    lines = ["typedef long long i64;", ""]
    for op in _OPS:
        for idx64 in (False, True):
            _emit_product(lines, op, idx64, n, ndim, T)
    lines += [
        f'extern "C" __global__ void __launch_bounds__({_BLOCK}) {_FAILURES}(',
        "    const i64* __restrict__ P, i64* __restrict__ first, int* __restrict__ code, i64 rows)",
        "{",
        f"    const i64 b = (i64)blockIdx.x * {_BLOCK} + threadIdx.x;",
        "    if (b >= rows) return;",
        "    const i64 p = P[b];",
        f"    const bool none = p == {_NO_FAILURE}LL;",
        "    first[b] = none ? -1 : (p >> 8);",
        "    code[b] = none ? 0 : (int)(p & 255);",
        "}",
        "",
    ]
    return "\n".join(lines)


class _Kernels:
    """The loaded kernels of one structure on one device."""

    def __init__(self, n: int, ndim: int, dtype: torch.dtype, device: torch.device):
        from aipf.rollout import _nvrtc
        self.source = _source(n, ndim, dtype)
        image = _nvrtc.compile_image(self.source, device)
        module = _nvrtc.shared_module(image, device)
        self.functions = {name: module.function(name)
                          for name in [_kernel_name(op, i) for op in _OPS for i in (False, True)] + [_FAILURES]}


_kernel_cache: Dict[Tuple[int, int, torch.dtype, int], _Kernels] = {}
_kernel_lock = threading.Lock()


def _kernels(n: int, ndim: int, dtype: torch.dtype, device) -> _Kernels:
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (n, ndim, dtype, int(index))
    with _kernel_lock:
        found = _kernel_cache.get(key)
        if found is None:
            found = _kernel_cache[key] = _Kernels(n, ndim, dtype, torch.device("cuda", index))
    return found


def _kernel_resources(n: int, ndim: int, dtype: torch.dtype, device) -> Dict[str, Dict[str, int]]:
    """Per kernel of the structure, its registers per thread and local (spilled) bytes per thread."""
    ks = _kernels(int(n), int(ndim), dtype, device)
    return {name: {"registers": f.attribute("registers"), "local_bytes": f.attribute("local_bytes")}
            for name, f in ks.functions.items()}


# ---------------------------------------------------------------------------------------------------------
# argument checks
# ---------------------------------------------------------------------------------------------------------

def _check(M: torch.Tensor, out: torch.Tensor, k_mult: int, **columns: Optional[torch.Tensor]):
    """``(B, n, ndim, grid)`` of ``M`` ``(B, n, n, *grid)``, after checking the column inputs
    ``(B, n, ndim, *grid)`` and ``out`` ``(B, n, k_mult * ndim, *grid)``: shapes, one dtype and one device."""
    for name, t in [("M", M), ("out", out)] + list(columns.items()):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(t).__name__}")
    if M.dim() not in (5, 6) or M.shape[1] != M.shape[2]:
        raise ValueError(f"M must be (B, n, n, *grid) with two or three grid axes, got {tuple(M.shape)}")
    if M.dtype not in _CTYPES:
        raise ValueError(f"M must be float32 or float64, got {M.dtype}")
    B, n = int(M.shape[0]), int(M.shape[1])
    ndim = M.dim() - 3
    grid = tuple(int(s) for s in M.shape[3:])
    want = {name: (B, n, ndim) + grid for name in columns}
    want["out"] = (B, n, k_mult * ndim) + grid
    for name, t in [("out", out)] + list(columns.items()):
        if tuple(t.shape) != want[name]:
            raise ValueError(f"{name} must have shape {want[name]} for M of shape {tuple(M.shape)}, "
                             f"got {tuple(t.shape)}")
        if t.dtype != M.dtype or t.device != M.device:
            raise ValueError(f"{name} must be {M.dtype} on {M.device} as M is, got {t.dtype} on {t.device}")
    _check_no_overlap(out, [("M", M)] + [(k, t) for k, t in columns.items() if t is not None])
    return B, n, ndim, grid


def _span(t: torch.Tensor) -> Tuple[int, int]:
    """The bytes ``[first, last)`` ``t``'s elements lie in."""
    lo = t.data_ptr()
    return lo, lo + (1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))) * t.element_size()


def _dense(t: torch.Tensor) -> bool:
    """Whether ``t``'s elements fill its span with no gap and no overlap (contiguous in some order of its axes)."""
    step = 1
    for stride, size in sorted((st, s) for s, st in zip(t.shape, t.stride()) if s > 1):
        if stride != step:
            return False
        step *= size
    return True


def _check_no_overlap(out: torch.Tensor, inputs) -> None:
    """:class:`ValueError` where ``out`` visibly overlaps itself or an input, from shapes and strides alone (no
    device read): an output with two elements at one address (a broadcast or expanded view), the same address as
    an input's, or memory shared with an input when both are dense. Other strided layouts are not checked."""
    if out.numel() == 0:
        return
    if torch._debug_has_internal_overlap(out) == 1:
        raise ValueError("out has elements that share memory (an expanded or broadcast view); the kernels write "
                         "every element")
    lo, hi = _span(out)
    for name, t in inputs:
        if t.numel() == 0 or t.untyped_storage().data_ptr() != out.untyped_storage().data_ptr():
            continue
        t_lo, t_hi = _span(t)
        dense = _dense(out) and _dense(t)
        if t_lo == lo or (dense and t_lo < hi and lo < t_hi):
            raise ValueError(f"out overlaps {name}; the products read their inputs while writing out")


def _check_amp(amp: Amp, B: int, M: torch.Tensor) -> None:
    if isinstance(amp, torch.Tensor):
        if amp.numel() not in (1, B) or amp.dtype != M.dtype or amp.device != M.device:
            raise ValueError(f"amp must be a number, or a tensor of one or {B} values ({M.dtype} on {M.device}), "
                             f"got {tuple(amp.shape)} {amp.dtype} on {amp.device}")
    elif isinstance(amp, bool) or not isinstance(amp, (int, float)):
        raise TypeError(f"amp must be a number or a tensor, got {type(amp).__name__}")


def _check_scale(scale: Optional[torch.Tensor], B: int, M: torch.Tensor) -> None:
    """``scale``: ``None``, or a tensor of ``M``'s dtype and device that broadcasts to ``(B, 1, 1, *grid)``."""
    if scale is None:
        return
    if not isinstance(scale, torch.Tensor):
        raise TypeError(f"scale must be None or a tensor, got {type(scale).__name__}")
    grid = tuple(int(s) for s in M.shape[3:])
    want = (B, 1, 1) + grid
    if scale.dtype != M.dtype or scale.device != M.device:
        raise ValueError(f"scale must be {M.dtype} on {M.device} as M is, got {scale.dtype} on {scale.device}")
    ok = scale.dim() == len(want) and all(s in (1, w) for s, w in zip(scale.shape, want))
    if not ok or any(int(s) != 1 for s in scale.shape[1:3]):
        raise ValueError(f"scale must broadcast to {want} (one factor per row and cell), got {tuple(scale.shape)}")


def _scale_strides(scale: Optional[torch.Tensor], B: int, grid: List[int]) -> List[int]:
    """The row and grid strides of ``scale`` read as ``(B, 1, 1, *grid)``, padded to three grid axes; zeros
    without one."""
    if scale is None:
        return [0] * 4
    e = scale.expand(B, 1, 1, *grid)
    s = [int(e.stride(0))] + [int(e.stride(3 + a)) for a in range(len(grid))]
    return s + [0] * (4 - len(s))


def _check_failures(fail: Optional[CellFailures], B: int, device) -> None:
    if fail is None:
        return
    if not isinstance(fail, CellFailures):
        raise TypeError(f"fail must be a CellFailures, got {type(fail).__name__}")
    for name, t, dtype in (("first", fail.first, torch.int64), ("code", fail.code, torch.int32)):
        if (not isinstance(t, torch.Tensor) or tuple(t.shape) != (B,) or t.dtype != dtype or t.device != device
                or not t.is_contiguous()):
            raise ValueError(f"fail.{name} must be a contiguous {dtype} ({B},) tensor on {device}")


def _check_mode(mode: str, M: torch.Tensor) -> None:
    if mode not in MATRIX_OPS_MODES:
        raise ValueError(f"mode must be one of {list(MATRIX_OPS_MODES)}, got {mode!r}")
    if mode == "kernel" and M.device.type != "cuda":
        raise ValueError(f"mode='kernel' runs on CUDA only, and M is on {M.device.type}")


# ---------------------------------------------------------------------------------------------------------
# the products
# ---------------------------------------------------------------------------------------------------------

def cell_flux(M: torch.Tensor, g: torch.Tensor, out: torch.Tensor, mode: str) -> torch.Tensor:
    """``out[:, i, d] = sum_j M_ij g_jd`` per cell; returns ``out``."""
    _check_mode(mode, M)
    _, _, ndim, _ = _check(M, out, 1, g=g)
    if mode == "torch":
        _torch_flux(M, g, out, ndim)
    else:
        _launch("flux", M, g, None, None, out, None)
    return out


def cell_noise(M: torch.Tensor, w: torch.Tensor, amp: Amp, out: torch.Tensor, fail: Optional[CellFailures],
               mode: str, *, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``out = amp L w`` per cell, ``L L^T = M + 1e-12 I``; the failures of the factorisation into ``fail``
    (``None``: not reported). ``scale``: ``w * scale`` in place of ``w``, ``scale`` broadcast to
    ``(B, 1, 1, *grid)``. Returns ``out``."""
    _check_mode(mode, M)
    B, _, ndim, _ = _check(M, out, 1, w=w)
    _check_amp(amp, B, M)
    _check_failures(fail, B, M.device)
    _check_scale(scale, B, M)
    if mode == "torch":
        _torch_noise(M, w if scale is None else w * scale, amp, out, fail, ndim)
    else:
        _launch("noise", M, None, w, amp, out, fail, scale)
    return out


def cell_flux_noise(M: torch.Tensor, g: torch.Tensor, w: torch.Tensor, amp: Amp, out: torch.Tensor,
                    fail: Optional[CellFailures], mode: str, *, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
    """:func:`cell_flux` into ``out[:, :, :ndim]`` and :func:`cell_noise` (with ``scale``) into
    ``out[:, :, ndim:]``, ``out`` ``(B, n, 2 ndim, *grid)``, from one read of ``M``; exactly what the two calls give.
    Returns ``out``."""
    _check_mode(mode, M)
    B, _, ndim, _ = _check(M, out, 2, g=g, w=w)
    _check_amp(amp, B, M)
    _check_failures(fail, B, M.device)
    _check_scale(scale, B, M)
    if mode == "torch":
        _torch_flux(M, g, out[:, :, :ndim], ndim)
        _torch_noise(M, w if scale is None else w * scale, amp, out[:, :, ndim:], fail, ndim)
    else:
        _launch("flux_noise", M, g, w, amp, out, fail, scale)
    return out


def _amp_bits(amp: float, dtype: torch.dtype) -> int:
    """The bits of ``amp`` rounded to ``dtype`` (the rounding a Python number gets in a product with a tensor of
    that dtype), as a signed integer of the dtype's width."""
    view = torch.int32 if dtype == torch.float32 else torch.int64
    return int(torch.tensor([float(amp)], dtype=dtype).view(view)[0])


def _strides(t: Optional[torch.Tensor], ndim: int) -> List[int]:
    """``(b, i, j or d, *grid)`` strides padded to three grid axes; zeros for an absent tensor."""
    if t is None:
        return [0] * 6
    s = [int(v) for v in t.stride()]
    return s + [0] * (6 - len(s))


def _launch(op: str, M: torch.Tensor, g: Optional[torch.Tensor], w: Optional[torch.Tensor], amp: Optional[Amp],
            out: torch.Tensor, fail: Optional[CellFailures], scale: Optional[torch.Tensor] = None) -> None:
    B, n = int(M.shape[0]), int(M.shape[1])
    ndim = M.dim() - 3
    grid = [int(s) for s in M.shape[3:]]
    ncell = math.prod(grid)
    ks = _kernels(n, ndim, M.dtype, M.device)
    packed = None
    if fail is not None and B > 0:
        packed = torch.full((B,), _NO_FAILURE, dtype=torch.int64, device=M.device)
    if B * ncell > 0:
        a_ptr, a_stride, a_bits = 0, 0, 0
        if isinstance(amp, torch.Tensor):
            a_ptr = amp.reshape(-1)
            a_stride = 0 if a_ptr.numel() == 1 else int(a_ptr.stride(0))
        elif amp is not None:
            a_bits = _amp_bits(amp, M.dtype)
        sizes = grid + [1] * (3 - ndim)
        head = [M, 0 if g is None else g, 0 if w is None else w, out, a_ptr, a_stride, a_bits,
                0 if packed is None else packed]
        tail = [ncell, *sizes[1:], *_strides(M, ndim), *_strides(g, ndim), *_strides(w, ndim), *_strides(out, ndim),
                0 if scale is None else scale, *_scale_strides(scale, B, grid)]
        fn = ks.functions[_kernel_name(op, ncell > _IDX32_MAX)]
        for b0 in range(0, B, _ROWS_PER_LAUNCH):
            rows = min(_ROWS_PER_LAUNCH, B - b0)
            fn.launch(((ncell + _BLOCK - 1) // _BLOCK, rows, 1), _BLOCK, head + [b0] + tail)
    if packed is not None:
        ks.functions[_FAILURES].launch(((B + _BLOCK - 1) // _BLOCK, 1, 1), _BLOCK,
                                       [packed, fail.first, fail.code, B])


# ---------------------------------------------------------------------------------------------------------
# the torch products (the engine's batched factorisation and einsum products)
# ---------------------------------------------------------------------------------------------------------

def _torch_flux(M: torch.Tensor, g: torch.Tensor, out: torch.Tensor, ndim: int) -> None:
    from aipf.rollout.speedup import apply_mobility
    for d in range(ndim):
        out[:, :, d].copy_(apply_mobility(M, g[:, :, d], ndim))


#: ``L_ij w_jd`` per cell, for one row (the factor without its row axis) and for several.
_ZETA_EINSUM_ONE = {3: "xyzij,bjdxyz->bidxyz", 2: "xyij,bjdxy->bidxy"}
_ZETA_EINSUM_ROWS = {3: "bxyzij,bjdxyz->bidxyz", 2: "bxyij,bjdxy->bidxy"}


def _amp_view(amp: Amp, ndim: int) -> Amp:
    """A per-row ``amp`` as ``(B, 1, ..., 1)`` against ``(B, n, ndim, *grid)``; a number as it is."""
    if isinstance(amp, torch.Tensor):
        return amp.reshape(-1, *(1,) * (ndim + 2))
    return amp


def _torch_noise(M: torch.Tensor, w: torch.Tensor, amp: Amp, out: torch.Tensor, fail: Optional[CellFailures],
                 ndim: int) -> None:
    from aipf.rollout.speedup import _chunked
    B, n = int(M.shape[0]), int(M.shape[1])
    grid = tuple(int(s) for s in M.shape[3:])
    M_cells = M.permute(*MATRIX_LAST[ndim]).reshape(-1, n, n)
    eye = torch.eye(n, device=M.device, dtype=M.dtype)
    L_cells, info = _chunked(torch.linalg.cholesky_ex, M_cells + JITTER * eye)
    if fail is not None:
        bad = (info != 0).view(B, -1)
        first = torch.argmax(bad.to(torch.int32), -1)
        code = torch.gather(info.view(B, -1), 1, first.unsqueeze(1)).squeeze(1)
        hit = bad.any(-1)
        fail.first.copy_(torch.where(hit, first, -1))
        fail.code.copy_(torch.where(hit, code, 0))
    if B == 1:
        z = torch.einsum(_ZETA_EINSUM_ONE[ndim], L_cells.view(*grid, n, n), w)
    else:
        z = torch.einsum(_ZETA_EINSUM_ROWS[ndim], L_cells.view(B, *grid, n, n), w)
    del L_cells
    out.copy_(z.mul_(_amp_view(amp, ndim)))          # amp * z, scaled in place (no third buffer)


# ---------------------------------------------------------------------------------------------------------
# float64 references
# ---------------------------------------------------------------------------------------------------------

def _cells_last(t: torch.Tensor) -> torch.Tensor:
    """``(B, a, b, *grid)`` in float64 as ``(B, *grid, a, b)``."""
    return t.to(torch.float64).movedim((1, 2), (-2, -1))


def reference_flux(M: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``sum_j M_ij g_jd`` per cell in float64, ``(B, n, ndim, *grid)``."""
    return (_cells_last(M) @ _cells_last(g)).movedim((-2, -1), (1, 2))


def reference_noise(M: torch.Tensor, w: torch.Tensor, amp: Amp) -> torch.Tensor:
    """``amp L w`` per cell in float64, ``L L^T = M + 1e-12 I`` (``torch.linalg.cholesky``, which raises where a
    cell is not positive definite), ``(B, n, ndim, *grid)``."""
    ndim = M.dim() - 3
    A = _cells_last(M)
    L = torch.linalg.cholesky(A + JITTER * torch.eye(A.shape[-1], dtype=torch.float64, device=A.device))
    z = (L @ _cells_last(w)).movedim((-2, -1), (1, 2))
    if isinstance(amp, torch.Tensor):
        return amp.to(torch.float64).reshape(-1, *(1,) * (ndim + 2)) * z
    return float(amp) * z
