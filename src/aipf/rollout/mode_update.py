"""Per-mode kernels of the fused step's spectral part: one CUDA thread per Fourier mode, every small matrix
product of that mode in registers.

Two stages of :class:`aipf.rollout.speedup.SpeedUpSPDE`'s fused step work mode by mode on ``(B, n, *half)``
spectra, with an ``n x n`` matrix per mode. :func:`grad_mu_hat` is the gradient stage of
:meth:`~aipf.rollout.speedup.FusedDrift.flux`, from ``rfft(mu_loc)`` and the state to the transform of
``grad(mu_loc + W * rho)``::

    out[:, i, d] = i km_d ((mu_hat_i / N + sum_j W_ij h'_j) N),   h' = h - centre at k = 0, else h.

:func:`imex_update` is the semi-implicit update after the forward transform of the flux (and noise) fields::

    F_i = i sum_d km_d fh[:, i, d]
    n_i = filt i sum_d km_noise_d fh[:, i, ndim + d]   (0 at k = 0)
    out = A_inv (h + dt F + MH h + dt n)

``noise=False`` drops ``n`` (the deterministic step, and the midpoint predictor with its own operators and
``frac * dt``). Each function runs in one of two modes, chosen by the caller (:func:`mode_ops_rule` gives the
default): ``"torch"`` runs the engine's own torch expressions, bit for bit; ``"kernel"`` runs one generated
CUDA C kernel (NVRTC, :mod:`aipf.rollout._nvrtc`) that reads each input once and writes the output once, and
agrees with the torch mode at round-off level.

The kernels are generated per species count ``n``, dimension, dtype and variant, so they serve any model:
they read no model, only spectra, wavenumbers and matrices. Arithmetic is IEEE at the spectra's dtype
(:data:`aipf.rollout._nvrtc.PRECISION_OPTIONS`, whatever matrix-product precision a run opts into elsewhere).
Where the torch mode rounds an elementwise result between two kernels, the kernel rounds it too (products
and sums are not contracted into one multiply-add there); the matrix products of a mode (``W h``, ``MH h``,
``A_inv r``) accumulate with fused multiply-adds, input by input, as cuBLAS's order is not known.

Complex values are read as interleaved pairs. Every input may have any strides, including the zero strides of
a broadcast (the wavenumbers, filter and ``k = 0`` mask are read as ``(B, 1, *half)``); offsets are 64-bit; no
input is copied. ``W``, ``MH`` and ``A_inv`` may be complex or real: kernel mode stores the operators real
(:func:`real_operator`, half the memory), torch mode keeps them complex. A call reads shapes, dtypes and
devices only, so it never waits on the host and can be captured in a CUDA graph (the first call of each
variant compiles it, so warm up before a capture)."""
from __future__ import annotations

import functools
import math
import numbers
import struct
import threading
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from aipf.spectral import CHANNEL_LAST, CHANNEL_SECOND

#: The modes of :func:`grad_mu_hat` and :func:`imex_update`.
MODES: Tuple[str, ...] = ("kernel", "torch")

#: The largest species count ``n`` that has generated kernels, per real dtype; larger ``n`` runs in torch mode.
#: Up to this ``n`` no variant spills registers to local memory (:func:`kernel_registers`) and every kernel
#: is several times faster than the torch mode it replaces.
MODE_KERNEL_MAX_N: Dict[torch.dtype, int] = {torch.float32: 8, torch.float64: 8}

#: Test hook: ``"kernel"`` or ``"torch"`` makes :func:`mode_ops_rule` give that mode whatever the inputs.
_FORCE_MODE_OPS: Optional[str] = None

#: Threads per block of every kernel.
BLOCK = 256

#: The largest index over ``(B, *half)`` the kernels decompose with 32-bit divisions; above it, 64-bit ones (a
#: constant of the generated source, so that a test can lower it).
_IDX32_MAX = 0xFFFFFFFF

_REAL = {torch.complex64: torch.float32, torch.complex128: torch.float64}


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    return _REAL.get(dtype, dtype)


def mode_ops_rule(n: int, ndim: int, dtype: torch.dtype, device) -> Tuple[str, str]:
    """``(mode, why)``: ``"kernel"`` on a CUDA device with run-time compilation, ``ndim`` 2 or 3, a float32 or
    float64 state (or its complex dtype) and ``1 <= n <= MODE_KERNEL_MAX_N[dtype]``, once every variant a run
    may call has compiled and loaded; ``"torch"`` otherwise. ``why`` says which condition decided."""
    if _FORCE_MODE_OPS is not None:
        if _FORCE_MODE_OPS not in MODES:
            raise ValueError(f"_FORCE_MODE_OPS must be one of {list(MODES)} or None, got {_FORCE_MODE_OPS!r}")
        return _FORCE_MODE_OPS, f"forced to {_FORCE_MODE_OPS!r} by the test hook"
    dev = torch.device(device)
    real = _real_dtype(dtype)
    if dev.type != "cuda":
        return "torch", f"the device is {dev.type}, not CUDA"
    if real not in MODE_KERNEL_MAX_N:
        return "torch", f"no kernels for dtype {dtype}"
    if ndim not in (2, 3):
        return "torch", f"no kernels for ndim = {ndim}"
    top = MODE_KERNEL_MAX_N[real]
    if not 1 <= int(n) <= top:
        return "torch", f"n = {n} is above MODE_KERNEL_MAX_N[{real}] = {top}"
    from aipf.rollout import _nvrtc
    reason = _nvrtc.unavailable_reason()
    if reason is not None:
        return "torch", f"no run-time compilation: {reason}"
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    try:
        for kind, flag, noise in _VARIANTS:
            _function(kind, n, ndim, real, flag, noise, torch.device("cuda", index))
    except (RuntimeError, OSError) as exc:
        return "torch", f"the per-mode kernels did not build: {type(exc).__name__}: {exc}"
    return "kernel", f"CUDA with run-time compilation, n = {n} <= {top}"


#: The variants of the kernels, ``(kind, complex operators, noise)``: the gradient with a complex or real ``W``,
#: the update with complex or real operators, with and without noise.
_VARIANTS: Tuple[Tuple[str, bool, bool], ...] = (
    ("grad", True, False), ("grad", False, False),
    ("update", True, True), ("update", True, False), ("update", False, True), ("update", False, False))


def real_operator(A: torch.Tensor) -> torch.Tensor:
    """The real part of the per-mode operator ``A`` as a tensor of its own (half the memory of the complex one),
    laid out in the same order of strides (a column-major matrix stays column-major); a real ``A`` is returned
    as it is. :class:`ValueError` when any imaginary part is not zero (NaN included). The check reads the
    imaginary part on the host: call it when the operators are built, not inside a captured step."""
    if not A.is_complex():
        return A
    if bool((A.imag != 0).any()):
        raise ValueError("the operator has a nonzero imaginary part; only a real operator can be stored real")
    return _same_order_copy(A.real)


def _same_order_copy(x: torch.Tensor) -> torch.Tensor:
    """A dense copy of ``x`` whose strides decrease in the order ``x``'s do."""
    order = sorted(range(x.dim()), key=lambda d: -x.stride(d))
    inv = [order.index(d) for d in range(x.dim())]
    return x.permute(*order).contiguous().permute(*inv)


def _check_mode(mode) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}, got {mode!r}")
    return mode


# ---------------------------------------------------------------------------------------------------------
# the torch mode: the engine's own expressions
# ---------------------------------------------------------------------------------------------------------

def _as_complex(A: torch.Tensor, cplx: torch.dtype) -> torch.Tensor:
    """``A`` in ``cplx``: a real operator (kept real by the caller) becomes the complex one it was made from."""
    return A if A.dtype == cplx else A.to(cplx)


def _grad_torch(mu_hat, h, W, km, centre, dc_mask, N, out):
    ndim = len(km)
    W = _as_complex(W, h.dtype)
    mu_hat = mu_hat / N
    if centre is not None:
        c = centre.to(h.real.dtype).view(1, -1, *(1,) * ndim)
        h_k = torch.where(_check_mask(dc_mask, h.device), h - c, h)
    else:
        h_k = h
    kernel_term = torch.einsum("b...ij,b...j->b...i", W, h_k.permute(*CHANNEL_LAST[ndim]))
    del h_k
    mu_hat = mu_hat + kernel_term.permute(*CHANNEL_SECOND[ndim])
    del kernel_term
    muN = mu_hat * N
    del mu_hat
    ik = [1j * k for k in km]
    if out is None:
        return torch.stack([i_k * muN for i_k in ik], dim=2)
    for d, i_k in enumerate(ik):
        out[:, :, d].copy_(i_k * muN)
    return out


def _row_dt(dt, B: int, nd: int):
    """``dt`` as the engine keeps it: a Python float, or a ``(B, 1, ..., 1)`` tensor of ``nd`` trailing ones."""
    if isinstance(dt, torch.Tensor):
        return dt.reshape(B, *(1,) * nd)
    return float(dt)


def _update_torch(h, fh, km, km_noise, filt, dc_mask, MH, A_inv, dt, out, noise):
    ndim = len(km)
    B = h.shape[0]
    MH, A_inv = _as_complex(MH, h.dtype), _as_complex(A_inv, h.dtype)
    dt = _row_dt(dt, B, ndim + 2)
    to_last, to_second = CHANNEL_LAST[ndim], CHANNEL_SECOND[ndim]
    rh = h.permute(*to_last).unsqueeze(-1)
    acc = km[0] * fh[:, :, 0]
    for d in range(1, ndim):
        acc = acc + km[d] * fh[:, :, d]
    F_hat = 1j * acc
    del acc
    Fh = F_hat.permute(*to_last).unsqueeze(-1)
    if noise:
        acc = km_noise[0] * fh[:, :, ndim]
        for d in range(1, ndim):
            acc = acc + km_noise[d] * fh[:, :, ndim + d]
        n_hat = 1j * acc
        del acc
        if filt is not None:
            n_hat = n_hat * filt
        n_hat = torch.where(dc_mask, torch.zeros((), dtype=n_hat.dtype, device=n_hat.device), n_hat)
        nh = n_hat.permute(*to_last).unsqueeze(-1)
        rhs = rh + dt * Fh + MH @ rh + dt * nh
    else:
        rhs = rh + dt * Fh + MH @ rh
    new = (A_inv @ rhs).squeeze(-1).permute(*to_second)
    if out is None:
        return new
    out.copy_(new)
    return out


# ---------------------------------------------------------------------------------------------------------
# float64 references, for tests
# ---------------------------------------------------------------------------------------------------------

def reference_grad_mu_hat(mu_hat, h, W, km, centre, dc_mask, N) -> torch.Tensor:
    """:func:`grad_mu_hat` in float64 (complex128) on the same inputs, ``(B, n, ndim, *half)``."""
    c128, f64 = torch.complex128, torch.float64
    ndim = len(km)
    hk = h.to(c128)
    if centre is not None:
        hk = torch.where(dc_mask, hk - centre.to(f64).view(1, -1, *(1,) * ndim), hk)
    kt = torch.einsum("b...ij,b...j->b...i", W.to(c128), hk.permute(*CHANNEL_LAST[ndim]))
    m = (mu_hat.to(c128) / N + kt.permute(*CHANNEL_SECOND[ndim])) * N
    return torch.stack([1j * k.to(f64) * m for k in km], dim=2)


def reference_imex_update(h, fh, km, km_noise, filt, dc_mask, MH, A_inv, dt, *, noise: bool = True) -> torch.Tensor:
    """:func:`imex_update` in float64 (complex128) on the same inputs, ``(B, n, *half)``; ``dt`` a number, one
    per row (a sequence) or a ``(B,)`` tensor."""
    c128, f64 = torch.complex128, torch.float64
    ndim = len(km)
    B = h.shape[0]
    if isinstance(dt, torch.Tensor):
        dts = dt.to(f64).reshape(B)
    elif isinstance(dt, numbers.Number):
        dts = torch.full((B,), float(dt), dtype=f64)
    else:
        dts = torch.tensor([float(v) for v in dt], dtype=f64)
    dts = dts.to(h.device).view(B, *(1,) * (ndim + 1))
    fh = fh.to(c128)
    hh = h.to(c128)
    F = 1j * sum(km[d].to(f64) * fh[:, :, d] for d in range(ndim))
    hl = hh.permute(*CHANNEL_LAST[ndim]).unsqueeze(-1)
    mh = (MH.to(c128) @ hl).squeeze(-1).permute(*CHANNEL_SECOND[ndim])
    r = hh + dts * F + mh
    if noise:
        nz = 1j * sum(km_noise[d].to(f64) * fh[:, :, ndim + d] for d in range(ndim))
        if filt is not None:
            nz = nz * filt.to(f64)
        nz = torch.where(dc_mask, torch.zeros((), dtype=c128, device=nz.device), nz)
        r = r + dts * nz
    rl = r.permute(*CHANNEL_LAST[ndim]).unsqueeze(-1)
    return (A_inv.to(c128) @ rl).squeeze(-1).permute(*CHANNEL_SECOND[ndim])


# ---------------------------------------------------------------------------------------------------------
# the generated kernels
# ---------------------------------------------------------------------------------------------------------

_PRELUDE = {
    torch.float32: r"""
typedef float R;
typedef float2 R2;
#define MUL __fmul_rn
#define ADD __fadd_rn
#define SUB __fsub_rn
#define FMA fmaf
#define MK2 make_float2
__device__ __forceinline__ R from_bits(long long b) { return __int_as_float((int)(unsigned)(unsigned long long)b); }
""",
    torch.float64: r"""
typedef double R;
typedef double2 R2;
#define MUL __dmul_rn
#define ADD __dadd_rn
#define SUB __dsub_rn
#define FMA fma
#define MK2 make_double2
__device__ __forceinline__ R from_bits(long long b) { return __longlong_as_double(b); }
""",
}


def _axes(ndim: int) -> List[str]:
    return [str(a) for a in range(ndim)]


def _params(name: str, ctype: str, strides: Sequence[str]) -> List[str]:
    return [f"{ctype} {name}"] + [f"long long {name}_{s}" for s in strides]


def _offset(name: str, ndim: int, extra: Sequence[Tuple[str, str]] = ()) -> str:
    """The offset of ``name`` at this thread's row and mode (plus ``extra`` (index, stride-suffix) terms)."""
    terms = [f"b * {name}_b"] + [f"k{a} * {name}_{a}" for a in _axes(ndim)]
    terms += [f"(long long)({i}) * {name}_{s}" for i, s in extra]
    return " + ".join(terms)


def _decompose(ndim: int) -> str:
    """This thread's row ``b`` and mode ``k0, k1(, k2)`` from its linear index over ``(B, *half)`` in C order;
    32-bit divisions when the index fits."""
    ax = list(range(ndim))
    lines = ["  const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;",
             "  if (t >= (unsigned long long)total) return;",
             "  long long b, " + ", ".join(f"k{a}" for a in ax) + ";"]
    for kind, ty in (("small", "unsigned"), ("large", "unsigned long long")):
        body = [f"    {ty} u = ({ty})t;"]
        for a in reversed(ax):
            if a == 0:
                body.append(f"    k0 = (long long)(u % ({ty})S0); b = (long long)(u / ({ty})S0);")
            else:
                body.append(f"    k{a} = (long long)(u % ({ty})S{a}); u /= ({ty})S{a};")
        cond = f"if ((unsigned long long)total <= {int(_IDX32_MAX)}ULL) {{" if kind == "small" else "} else {"
        lines.append("  " + cond)
        lines += body
    lines.append("  }")
    return "\n".join(lines)


def _cmul_acc(acc_r: str, acc_i: str, a: str, x: str, a_complex: bool) -> List[str]:
    """``acc += a x`` for one entry ``a`` of a matrix (complex or real) and a complex ``x``, by multiply-adds."""
    if a_complex:
        return [f"{acc_r} = FMA({a}.x, {x}.x, {acc_r}); {acc_r} = FMA(-{a}.y, {x}.y, {acc_r});",
                f"{acc_i} = FMA({a}.x, {x}.y, {acc_i}); {acc_i} = FMA({a}.y, {x}.x, {acc_i});"]
    return [f"{acc_r} = FMA({a}, {x}.x, {acc_r}); {acc_i} = FMA({a}, {x}.y, {acc_i});"]


def _matvec(name: str, mat: str, vec: str, ndim: int, complex_: bool, use: Sequence[str]) -> List[str]:
    """``(sr, si) = sum_j mat[i, j] vec[j]`` for each ``i`` of this mode (``mat`` of shape ``(B, *half, n, n)``),
    followed in the loop over ``i`` by the lines ``use``."""
    T = "R2" if complex_ else "R"
    return [
        f"  const long long o{name} = {_offset(mat, ndim)};",
        "  #pragma unroll",
        "  for (int i = 0; i < NS; ++i) {",
        "    R sr = (R)0, si = (R)0;",
        "    #pragma unroll",
        "    for (int j = 0; j < NS; ++j) {",
        f"      const {T} a = {mat}[o{name} + (long long)i * {mat}_i + (long long)j * {mat}_j];",
        *("      " + s for s in _cmul_acc("sr", "si", "a", f"{vec}[j]", complex_)),
        "    }",
        *("    " + u for u in use),
        "  }",
    ]


def _sum_dirs(name: str, km: str, first_channel: str, ndim: int) -> List[str]:
    """``(ar, ai) = sum_d km_d fh[:, i, first + d]``, each product and each sum rounded on its own, as the torch
    mode's separate kernels do."""
    lines = [f"    const R2 {name}0 = fh[of + (long long)i * fh_i + (long long)({first_channel}) * fh_c];",
             f"    R ar = MUL({km}[0], {name}0.x), ai = MUL({km}[0], {name}0.y);"]
    for d in range(1, ndim):
        lines += [f"    const R2 {name}{d} = fh[of + (long long)i * fh_i + (long long)({first_channel} + {d}) * fh_c];",
                  f"    ar = ADD(ar, MUL({km}[{d}], {name}{d}.x)); ai = ADD(ai, MUL({km}[{d}], {name}{d}.y));"]
    return lines


def _load_k(dst: str, names: Sequence[str], ndim: int) -> List[str]:
    return [f"  R {dst}[{len(names)}];"] + [f"  {dst}[{d}] = {nm}[{_offset(nm, ndim)}];"
                                           for d, nm in enumerate(names)]


def _grad_source(n: int, ndim: int, dtype: torch.dtype, w_complex: bool) -> str:
    ax = _axes(ndim)
    sp = ["b"] + ax
    WT = "R2" if w_complex else "R"
    params = (_params("mu", "const R2* __restrict__", ["b", "i"] + ax)
              + _params("h", "const R2* __restrict__", ["b", "i"] + ax)
              + _params("W", f"const {WT}* __restrict__", sp + ["i", "j"]))
    kms = [f"km{d}" for d in range(ndim)]
    for nm in kms:
        params += _params(nm, "const R* __restrict__", sp)
    params += ["const R* __restrict__ cen", "long long cen_s"]
    params += _params("dc", "const unsigned char* __restrict__", sp)
    params += ["long long inv_bits", "long long n_bits"]
    params += _params("out", "R2* __restrict__", ["b", "i", "d"] + ax)
    params += [f"long long S{a}" for a in ax] + ["long long total"]
    body = [
        _decompose(ndim),
        "  const R invN = from_bits(inv_bits), Nf = from_bits(n_bits);",
        f"  const long long oh = {_offset('h', ndim)};",
        "  R2 hv[NS];",
        "  #pragma unroll",
        "  for (int j = 0; j < NS; ++j) hv[j] = h[oh + (long long)j * h_i];",
        f"  if (cen != 0 && dc[{_offset('dc', ndim)}] != 0) {{",
        "    #pragma unroll",
        "    for (int j = 0; j < NS; ++j) hv[j].x = SUB(hv[j].x, cen[(long long)j * cen_s]);",
        "  }",
        *_load_k("kv", kms, ndim),
        f"  const long long omu = {_offset('mu', ndim)};",
        f"  const long long oo = {_offset('out', ndim)};",
        *_matvec("W", "W", "hv", ndim, w_complex, [
            "// (mu / N + W h') N, then i km_d times it",
            "const R2 m = mu[omu + (long long)i * mu_i];",
            "const R mr = MUL(ADD(MUL(m.x, invN), sr), Nf), mi = MUL(ADD(MUL(m.y, invN), si), Nf);",
            "#pragma unroll",
            "for (int d = 0; d < ND; ++d)",
            "  out[oo + (long long)i * out_i + (long long)d * out_d] = MK2(-MUL(kv[d], mi), MUL(kv[d], mr));"]),
    ]
    return _assemble(dtype, n, ndim, "mode_grad", params, body)


def _update_source(n: int, ndim: int, dtype: torch.dtype, op_complex: bool, noise: bool) -> str:
    ax = _axes(ndim)
    sp = ["b"] + ax
    OT = "R2" if op_complex else "R"
    params = (_params("h", "const R2*", ["b", "i"] + ax)
              + _params("fh", "const R2* __restrict__", ["b", "i", "c"] + ax))
    kms = [f"km{d}" for d in range(ndim)]
    kns = [f"kn{d}" for d in range(ndim)]
    for nm in kms:
        params += _params(nm, "const R* __restrict__", sp)
    if noise:
        for nm in kns:
            params += _params(nm, "const R* __restrict__", sp)
        params += _params("filt", "const R* __restrict__", sp)
        params += _params("dc", "const unsigned char* __restrict__", sp)
    params += _params("MH", f"const {OT}* __restrict__", sp + ["i", "j"])
    params += _params("A", f"const {OT}* __restrict__", sp + ["i", "j"])
    params += ["const R* __restrict__ dtp", "long long dt_s", "long long dt_bits"]
    params += _params("out", "R2*", ["b", "i"] + ax)
    params += [f"long long S{a}" for a in ax] + ["long long total"]
    body = [
        _decompose(ndim),
        "  const R dt = dtp != 0 ? dtp[b * dt_s] : from_bits(dt_bits);",
        f"  const long long oh = {_offset('h', ndim)};",
        f"  const long long of = {_offset('fh', ndim)};",
        "  R2 hv[NS], r[NS];",
        "  #pragma unroll",
        "  for (int j = 0; j < NS; ++j) hv[j] = h[oh + (long long)j * h_i];",
        *_load_k("kv", kms, ndim),
        "  // rh + dt F, F = i sum_d km_d fh_d",
        "  #pragma unroll",
        "  for (int i = 0; i < NS; ++i) {",
        *_sum_dirs("f", "kv", "0", ndim),
        "    r[i] = MK2(ADD(hv[i].x, MUL(dt, -ai)), ADD(hv[i].y, MUL(dt, ar)));",
        "  }",
        "  // + MH h",
        *_matvec("MH", "MH", "hv", ndim, op_complex, ["r[i] = MK2(ADD(r[i].x, sr), ADD(r[i].y, si));"]),
    ]
    if noise:
        body += [
            "  // + dt n, n = filt i sum_d km_noise_d fh_{ndim + d}, zero at k = 0",
            *_load_k("nv", kns, ndim),
            f"  const R g = filt != 0 ? filt[{_offset('filt', ndim)}] : (R)1;",
            f"  const bool zero = dc[{_offset('dc', ndim)}] != 0;",
            "  #pragma unroll",
            "  for (int i = 0; i < NS; ++i) {",
            *_sum_dirs("z", "nv", "ND", ndim),
            "    R nr = -ai, ni = ar;",
            "    if (filt != 0) { nr = MUL(nr, g); ni = MUL(ni, g); }",
            "    if (zero) { nr = (R)0; ni = (R)0; }",
            "    r[i] = MK2(ADD(r[i].x, MUL(dt, nr)), ADD(r[i].y, MUL(dt, ni)));",
            "  }",
        ]
    body += [
        "  // out = A_inv r",
        f"  const long long oo = {_offset('out', ndim)};",
        *_matvec("A", "A", "r", ndim, op_complex, ["out[oo + (long long)i * out_i] = MK2(sr, si);"]),
    ]
    return _assemble(dtype, n, ndim, "mode_update", params, body)


def _assemble(dtype, n: int, ndim: int, name: str, params: List[str], body: List[str]) -> str:
    head = _PRELUDE[dtype] + f"#define NS {int(n)}\n#define ND {int(ndim)}\n"
    sig = f'extern "C" __global__ void __launch_bounds__({BLOCK}) {name}(\n    ' + ",\n    ".join(params) + ")"
    return head + sig + "\n{\n" + "\n".join(body) + "\n}\n"


_functions: Dict[tuple, object] = {}
_functions_lock = threading.Lock()


def _function(kind: str, n: int, ndim: int, dtype: torch.dtype, flag: bool, noise: bool, device: torch.device):
    """The compiled kernel of one variant on ``device`` (compiled and loaded once per process)."""
    from aipf.rollout import _nvrtc
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (kind, int(n), int(ndim), dtype, bool(flag), bool(noise), int(index))
    with _functions_lock:
        fn = _functions.get(key)
    if fn is not None:
        return fn
    dev = torch.device("cuda", index)
    if kind == "grad":
        src, name = _grad_source(n, ndim, dtype, flag), "mode_grad"
    else:
        src, name = _update_source(n, ndim, dtype, flag, noise), "mode_update"
    image = _nvrtc.compile_image(src, dev)
    fn = _nvrtc.shared_module(image, dev).function(name)
    with _functions_lock:
        _functions[key] = fn
    return fn


def kernel_registers(n: int, ndim: int, dtype: torch.dtype, device=None) -> Dict[str, Dict[str, int]]:
    """Per variant of the kernels for ``(n, ndim, dtype)``, the registers per thread and the local (spill)
    bytes: ``{"grad, W complex": {...}, "update, operators real, noise": {...}, ...}``."""
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    real = _real_dtype(dtype)
    out = {}
    for kind, flag, noise in _VARIANTS:
        fn = _function(kind, n, ndim, real, flag, noise, dev)
        name = (f"grad, W {'complex' if flag else 'real'}" if kind == "grad" else
                f"update, operators {'complex' if flag else 'real'}{', noise' if noise else ''}")
        out[name] = _regs(fn)
    return out


def _regs(fn) -> Dict[str, int]:
    return {"registers": fn.attribute("registers"), "local_bytes": fn.attribute("local_bytes")}


# ---------------------------------------------------------------------------------------------------------
# kernel-mode calls: checks (shapes, dtypes, devices only) and launches
# ---------------------------------------------------------------------------------------------------------

def _bits(v: float, real: torch.dtype) -> int:
    """The bit pattern of ``v`` rounded to ``real``, as a kernel argument (``fl(v)``, a Python scalar's rounding)."""
    if real == torch.float32:
        return struct.unpack("<I", struct.pack("<f", float(v)))[0]
    return struct.unpack("<q", struct.pack("<d", float(v)))[0]


@functools.lru_cache(maxsize=64)
def _reciprocal(N: int, real: torch.dtype) -> float:
    """``fl(1 / fl(N))`` in ``real``: what torch multiplies by when it divides a CUDA tensor by the number ``N``."""
    one = torch.ones((), dtype=real)
    return float(one / torch.tensor(float(N), dtype=real))


def _spatial_strides(t: torch.Tensor, B: int, half: Tuple[int, ...], name: str) -> List[int]:
    """``t`` read as ``(B, 1, *half)`` (broadcast allowed): its row and mode strides."""
    try:
        e = t.expand(B, 1, *half) if t.dim() == len(half) + 2 else t.expand(B, *half).unsqueeze(1)
    except RuntimeError as err:
        raise ValueError(f"{name} of shape {tuple(t.shape)} does not broadcast to {(B, 1, *half)}") from err
    return [int(e.stride(0))] + [int(e.stride(2 + a)) for a in range(len(half))]


def _matrix_strides(A: torch.Tensor, B: int, half: Tuple[int, ...], n: int, name: str) -> List[int]:
    shape = (B, *half, n, n)
    try:
        e = A.expand(*shape)
    except RuntimeError as err:
        raise ValueError(f"{name} of shape {tuple(A.shape)} does not broadcast to {shape}") from err
    return [int(s) for s in e.stride()]


def _check_bits(name: str, t: torch.Tensor) -> None:
    """A lazily conjugated or negated view reads its source's memory: the kernels would see the source's values."""
    if t.is_conj() or t.is_neg():
        raise ValueError(f"{name} is a lazily conjugated or negated view (is_conj() or is_neg()); the kernels read "
                         f"memory as it is: pass {name}.resolve_conj().resolve_neg()")


def _check_spectrum(name: str, t: torch.Tensor, device, cplx) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if t.dtype != cplx:
        raise ValueError(f"{name} must be {cplx}, got {t.dtype}")
    if t.device != device:
        raise ValueError(f"{name} is on {t.device}, the state on {device}")
    _check_bits(name, t)


def _check_real(name: str, t: torch.Tensor, device, real) -> torch.Tensor:
    if t.device != device:
        raise ValueError(f"{name} is on {t.device}, the state on {device}")
    if t.is_complex():
        raise ValueError(f"{name} must be real, got {t.dtype}")
    _check_bits(name, t)
    return t if t.dtype == real else t.to(real)


def _check_operator(name: str, A: torch.Tensor, device, real, cplx) -> None:
    if A.device != device:
        raise ValueError(f"{name} is on {A.device}, the state on {device}")
    if A.dtype not in (real, cplx):
        raise ValueError(f"{name} must be {real} or {cplx}, got {A.dtype}")
    _check_bits(name, A)


def _kernel_state(h: torch.Tensor, km: Sequence[torch.Tensor]):
    if not isinstance(h, torch.Tensor) or h.device.type != "cuda":
        raise ValueError("kernel mode runs on CUDA tensors; use mode='torch' elsewhere")
    if h.dtype not in _REAL:
        raise ValueError(f"the state must be complex64 or complex128, got {h.dtype}")
    _check_bits("h", h)
    ndim = h.dim() - 2
    if ndim not in (2, 3) or len(km) != ndim:
        raise ValueError(f"the state (B, n, *half) needs 2 or 3 mode axes and one wavenumber per axis, got shape "
                         f"{tuple(h.shape)} and {len(km)} wavenumbers")
    return h.device, h.dtype, _REAL[h.dtype], int(h.shape[0]), int(h.shape[1]), tuple(int(s) for s in h.shape[2:])


def _launch(fn, total: int, args: list) -> None:
    fn.launch(((total + BLOCK - 1) // BLOCK, 1, 1), BLOCK, args)


def _grad_kernel(mu_hat, h, W, km, centre, dc_mask, N, out):
    device, cplx, real, B, n, half = _kernel_state(h, km)
    ndim = len(half)
    _check_spectrum("mu_hat", mu_hat, device, cplx)
    if tuple(mu_hat.shape) != tuple(h.shape):
        raise ValueError(f"mu_hat {tuple(mu_hat.shape)} and the state {tuple(h.shape)} differ in shape")
    _check_operator("W", W, device, real, cplx)
    km = [_check_real(f"km[{d}]", k, device, real) for d, k in enumerate(km)]
    shape = (B, n, ndim) + half
    if out is None:
        out = torch.empty(shape, dtype=cplx, device=device)
    else:
        _check_spectrum("out", out, device, cplx)
        if tuple(out.shape) != shape:
            raise ValueError(f"out must have shape {shape}, got {tuple(out.shape)}")
    total = B * math.prod(half)
    if total == 0 or n == 0:
        return out
    args = [mu_hat, *[int(s) for s in mu_hat.stride()], h, *[int(s) for s in h.stride()],
            W, *_matrix_strides(W, B, half, n, "W")]
    for d, k in enumerate(km):
        args += [k, *_spatial_strides(k, B, half, f"km[{d}]")]
    if centre is None:
        args += [0, 0]
    else:
        c = _check_real("centre", centre, device, real)
        if c.numel() != n:
            raise ValueError(f"centre must have {n} entries, got {c.numel()}")
        c = c.reshape(n)
        args += [c, int(c.stride(0))]
    if centre is None:
        args += [0] * (2 + ndim)                       # read only with a centre
    else:
        args += [dc_mask, *_spatial_strides(_check_mask(dc_mask, device), B, half, "dc_mask")]
    args += [_bits(_reciprocal(N, real), real), _bits(float(N), real)]
    args += [out, *[int(s) for s in out.stride()], *half, total]
    _launch(_function("grad", n, ndim, real, W.is_complex(), False, device), total, args)
    return out


def _check_mask(dc_mask, device) -> torch.Tensor:
    if not isinstance(dc_mask, torch.Tensor):
        raise TypeError(f"dc_mask must be a bool tensor, True at k = 0; got {type(dc_mask).__name__}")
    if dc_mask.dtype != torch.bool:
        raise ValueError(f"dc_mask must be bool, got {dc_mask.dtype}")
    if dc_mask.device != device:
        raise ValueError(f"dc_mask is on {dc_mask.device}, the state on {device}")
    return dc_mask


def _update_kernel(h, fh, km, km_noise, filt, dc_mask, MH, A_inv, dt, out, noise):
    device, cplx, real, B, n, half = _kernel_state(h, km)
    ndim = len(half)
    _check_spectrum("fh", fh, device, cplx)
    need = 2 * ndim if noise else ndim
    if fh.dim() != ndim + 3 or tuple(fh.shape[:2]) != (B, n) or tuple(fh.shape[3:]) != half or fh.shape[2] < need:
        raise ValueError(f"fh must have shape (B, n, >= {need}, *half) = ({B}, {n}, >= {need}, {half}), got "
                         f"{tuple(fh.shape)}")
    _check_operator("MH", MH, device, real, cplx)
    _check_operator("A_inv", A_inv, device, real, cplx)
    if MH.is_complex() != A_inv.is_complex():
        raise ValueError("MH and A_inv must both be real or both be complex")
    km = [_check_real(f"km[{d}]", k, device, real) for d, k in enumerate(km)]
    if out is None:
        out = torch.empty_like(h)
    else:
        _check_spectrum("out", out, device, cplx)
        if tuple(out.shape) != tuple(h.shape):
            raise ValueError(f"out must have the state's shape {tuple(h.shape)}, got {tuple(out.shape)}")
    total = B * math.prod(half)
    if total == 0 or n == 0:
        return out
    args = [h, *[int(s) for s in h.stride()], fh, *[int(s) for s in fh.stride()]]
    for d, k in enumerate(km):
        args += [k, *_spatial_strides(k, B, half, f"km[{d}]")]
    if noise:
        if km_noise is None or len(km_noise) != ndim:
            raise ValueError(f"noise=True needs {ndim} noise wavenumbers")
        for d, k in enumerate(km_noise):
            k = _check_real(f"km_noise[{d}]", k, device, real)
            args += [k, *_spatial_strides(k, B, half, f"km_noise[{d}]")]
        if filt is None:
            args += [0] * (2 + ndim)
        else:
            f = _check_real("filt", filt, device, real)
            args += [f, *_spatial_strides(f, B, half, "filt")]
        args += [dc_mask, *_spatial_strides(_check_mask(dc_mask, device), B, half, "dc_mask")]
    args += [MH, *_matrix_strides(MH, B, half, n, "MH"), A_inv, *_matrix_strides(A_inv, B, half, n, "A_inv")]
    if isinstance(dt, torch.Tensor):
        d = _check_real("dt", dt, device, real)
        if d.numel() != B:
            raise ValueError(f"dt must be a number or have one entry per row ({B}), got shape {tuple(dt.shape)}")
        d = d.reshape(B)
        args += [d, int(d.stride(0)), 0]
    else:
        args += [0, 0, _bits(float(dt), real)]
    args += [out, *[int(s) for s in out.stride()], *half, total]
    _launch(_function("update", n, ndim, real, MH.is_complex(), noise, device), total, args)
    return out


# ---------------------------------------------------------------------------------------------------------
# the public functions
# ---------------------------------------------------------------------------------------------------------

def grad_mu_hat(mu_hat: torch.Tensor, h: torch.Tensor, W: torch.Tensor, km: Sequence[torch.Tensor],
                centre: Optional[torch.Tensor], dc_mask: Optional[torch.Tensor], N: int,
                out: Optional[torch.Tensor], mode: str) -> torch.Tensor:
    """The transform of ``grad(mu_loc + W * rho)``, ``(B, n, ndim, *half)``: the spectral part of
    :meth:`~aipf.rollout.speedup.FusedDrift.flux` between ``rfft(mu_loc)`` and the inverse transform.

    ``mu_hat`` ``(B, n, *half)``: ``rfft(mu_loc)``, unnormalised (divided by ``N`` here, as the drift does);
    ``h`` ``(B, n, *half)`` the state; ``W`` ``(B, *half, n, n)`` the kernel at each mode (complex, or real
    in kernel mode); ``km`` one real ``(B, 1, *half)`` tensor per axis (the wavenumber times its odd-order
    Nyquist mask; broadcast shapes allowed); ``centre`` ``(n,)`` taken off the state at ``k = 0`` before the
    kernel term, or ``None``; ``dc_mask`` bool, ``True`` at ``k = 0`` (broadcast to ``(B, 1, *half)``; read only
    with a ``centre``; without one it may be ``None``); ``N`` the grid's cell count. ``out``: where to write (any strides, overlapping no input), or ``None`` for a
    new tensor (in torch mode the very tensor the drift builds). ``mode``: ``"kernel"`` or ``"torch"``
    (:func:`mode_ops_rule`)."""
    _check_mode(mode)
    if mode == "torch":
        return _grad_torch(mu_hat, h, W, km, centre, dc_mask, N, out)
    return _grad_kernel(mu_hat, h, W, km, centre, dc_mask, N, out)


def imex_update(h: torch.Tensor, fh: torch.Tensor, km: Sequence[torch.Tensor],
                km_noise: Optional[Sequence[torch.Tensor]], filt: Optional[torch.Tensor], dc_mask: torch.Tensor,
                MH: torch.Tensor, A_inv: torch.Tensor, dt: Union[float, torch.Tensor],
                out: Optional[torch.Tensor], mode: str, *, noise: bool = True) -> torch.Tensor:
    """The semi-implicit update ``A_inv (h + dt F + MH h + dt n)``, ``(B, n, *half)``, of the fused step.

    ``h`` ``(B, n, *half)`` the state; ``fh`` ``(B, n, k, *half)`` the forward transforms divided by ``N``:
    channels ``0 .. ndim - 1`` the flux, ``ndim .. 2 ndim - 1`` the noise field (read only with ``noise``;
    further channels are not read); ``km`` and ``km_noise`` one real ``(B, 1, *half)`` tensor per axis (the
    drift's and the noise's wavenumbers with their Nyquist masks); ``filt`` the real noise filter
    ``(B, 1, *half)`` or ``None``; ``dc_mask`` ``True`` at ``k = 0``, where the noise divergence is zero;
    ``MH``, ``A_inv`` ``(B, *half, n, n)`` (complex as the engine keeps them; real in kernel mode,
    :func:`real_operator`); ``dt`` a number or one per row, ``(B,)``. ``noise=False``: no noise term (the
    deterministic step; the midpoint predictor with its own operators and ``frac * dt``). ``out``: where to
    write (any strides; it may be ``h`` itself, as each mode reads its state before writing it, but overlaps
    no other input), or ``None`` (in torch mode the very tensor the step builds). ``mode``: ``"kernel"`` or
    ``"torch"``."""
    _check_mode(mode)
    if mode == "torch":
        return _update_torch(h, fh, km, km_noise, filt, dc_mask, MH, A_inv, dt, out, noise)
    return _update_kernel(h, fh, km, km_noise, filt, dc_mask, MH, A_inv, dt, out, noise)
