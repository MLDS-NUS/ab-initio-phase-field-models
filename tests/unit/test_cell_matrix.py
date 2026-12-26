"""The per-cell small-matrix products of :mod:`aipf.rollout.cell_matrix`.

On the CPU: the torch products against the engine's own (bit for bit, failures included), the float64 references, the
rule and the argument checks (an output that visibly overlaps refused), and the generated source for every structure. On
CUDA (skipped without it, or without NVRTC): what CUDA's batched ``cholesky_ex`` reports for NaN and other bad cells,
which the kernel mirrors; the kernels against the float64 references with every ``n`` up to the species limit, float32
and float64, two and three axes and condition numbers up to 10 and 1e3 (norm-wise per cell with ``u`` the dtype's unit
round-off and ``c = 32``: factor ``|L - L_ref| <= c kappa u |L|``, residual ``|L L^T - (M + 1e-12 I)| <= c u |M|``,
products ``|y - y_ref| <= c u |M| |g|``); failure codes and first failing cells equal ``cholesky_ex``'s; the fused call
is the two calls bit for bit; strided and 64-bit-offset inputs and outputs, and rows spread over several launches, give
the contiguous result bit for bit; the torch products on CUDA are the engine's; a CUDA graph captures the kernels
without a host sync; and the kernels up to the species limit keep their cells in registers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from aipf.rollout import _nvrtc
from aipf.rollout import cell_matrix as cm
from aipf.rollout.speedup import SpeedUpSPDE, _chunked, _host_syncs_raise
from aipf.spectral import FLUX_EINSUM, MATRIX_LAST, MATRIX_SECOND

gpu = pytest.mark.skipif(not _nvrtc.available(), reason="needs CUDA and NVRTC")

#: Unit round-off per dtype and the constant of the norm-wise bounds.
U = {torch.float32: 6e-8, torch.float64: 1.1e-16}
C = 32.0
GRIDS = {2: (5, 6), 3: (3, 4, 5)}
NS = (1, 2, 3, 6)
#: The kernels are checked at every species count they take.
KERNEL_NS = tuple(range(1, max(cm.MATRIX_KERNEL_MAX_N.values()) + 1))
DTYPES = (torch.float32, torch.float64)


# ---------------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------------

def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _spd(B, n, grid, kappa, dtype, seed, device="cpu"):
    """Symmetric positive definite cells ``(B, n, n, *grid)``, each ``Q diag(lam) Q^T`` with eigenvalues from
    ``s`` to ``kappa s`` (both ends present) for a random scale ``s`` in [0.03, 30] and a random rotation ``Q``;
    built in float64 and made exactly symmetric before the cast."""
    gen = _gen(seed)
    P = B * int(torch.tensor(grid).prod())
    Q, _ = torch.linalg.qr(torch.randn(P, n, n, generator=gen, dtype=torch.float64))
    t = torch.rand(P, n, generator=gen, dtype=torch.float64)
    t[:, 0], t[:, -1] = 0.0, 1.0
    lam = float(kappa) ** t if n > 1 else torch.ones(P, 1, dtype=torch.float64)
    scale = 30.0 ** (2.0 * torch.rand(P, 1, generator=gen, dtype=torch.float64) - 1.0)
    A = Q @ torch.diag_embed(lam * scale) @ Q.transpose(-1, -2)
    A = 0.5 * (A + A.transpose(-1, -2))
    return A.view(B, *grid, n, n).permute(*MATRIX_SECOND[len(grid)]).contiguous().to(dtype=dtype, device=device)


def _general(B, n, grid, dtype, seed, device="cpu"):
    """Cells with independent random entries (not symmetric), ``(B, n, n, *grid)``."""
    return torch.randn(B, n, n, *grid, generator=_gen(seed), dtype=torch.float64).to(dtype=dtype, device=device)


def _cols(B, n, grid, dtype, seed, device="cpu"):
    """Columns ``(B, n, ndim, *grid)``."""
    return torch.randn(B, n, len(grid), *grid, generator=_gen(seed), dtype=torch.float64).to(dtype=dtype,
                                                                                            device=device)


def _cells(t: torch.Tensor) -> torch.Tensor:
    """``(B, a, b, *grid)`` as float64 ``(cells, a, b)``."""
    return cm._cells_last(t).reshape(-1, t.shape[1], t.shape[2])


# ---------------------------------------------------------------------------------------------------------
# the engine's products, as SpeedUpSPDE computed them before this module
# ---------------------------------------------------------------------------------------------------------

def _engine_flux(M, g, ndim):
    """``FusedDrift.flux``'s last line: ``apply_mobility`` per direction, stacked."""
    def apply_mobility(M, g, ndim):
        if g.stride(1) > 2 ** 31 - 1:
            g = g.contiguous()
        return torch.einsum(FLUX_EINSUM[ndim], M, g)
    return torch.stack([apply_mobility(M, g[:, :, d], ndim) for d in range(ndim)], dim=2)


def _engine_zeta(M, w, amp, ndim):
    """``SpeedUpSPDE._zeta``: the noise field and what it hands its failure flag (any, first, code)."""
    B, n = M.shape[:2]
    grid = M.shape[3:]
    eye_n = torch.eye(n, device=M.device, dtype=M.dtype)
    M_cells = M.permute(*MATRIX_LAST[ndim]).reshape(-1, n, n)
    L_cells, info = _chunked(torch.linalg.cholesky_ex, M_cells + 1e-12 * eye_n)
    bad = (info != 0).view(B, -1)
    first = torch.argmax(bad.to(torch.int32), -1)
    code = torch.gather(info.view(B, -1), 1, first.unsqueeze(1)).squeeze(1)
    if B == 1:
        z = torch.einsum({3: "xyzij,bjdxyz->bidxyz", 2: "xyij,bjdxy->bidxy"}[ndim], L_cells.view(*grid, n, n), w)
    else:
        z = torch.einsum({3: "bxyzij,bjdxyz->bidxyz", 2: "bxyij,bjdxy->bidxy"}[ndim],
                         L_cells.view(B, *grid, n, n), w)
    return amp * z, bad.any(-1), first, code


def _row_amp(values, ndim, dtype, device):
    """A per-row amplitude as the engine holds it, ``(B, 1, ..., 1)``."""
    return torch.tensor(values, dtype=dtype, device=device).view(len(values), *(1,) * (ndim + 2))


def _break_cells(M, row, cells):
    """Set entries of cells (C order of the grid) of one row: ``cells`` maps a cell to ``[(i, j, value)]``."""
    ndim = M.dim() - 3
    grid = M.shape[3:]
    for cell, entries in cells.items():
        idx = []
        rem = cell
        for s in reversed(grid):
            idx.append(rem % s)
            rem //= s
        idx = tuple(reversed(idx))
        for i, j, v in entries:
            M[(row, i, j) + idx] = v
    assert ndim in (2, 3)
    return M


def _failing_row_cells(n):
    """Failing and NaN cells for row 1 of a batch: the first cell CUDA's batched factorisation flags is 11 (code 2
    for n >= 2, code 1 for n = 1); cell 7 holds a NaN diagonal, which it does not flag; a later cell has a
    smaller code."""
    nan, inf = float("nan"), float("inf")
    return {
        7: [(0, 0, nan)],
        11: [(min(1, n - 1), 0, inf)] if n > 1 else [(0, 0, -inf)],
        13: [(0, 0, -1.0)],
        20: [(n - 1, n - 1, -2.0)],
    }


# ---------------------------------------------------------------------------------------------------------
# CPU: the torch products are the engine's
# ---------------------------------------------------------------------------------------------------------

def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_torch_flux_is_the_engine_product_bit_for_bit(ndim, n, dtype, device):
    grid = GRIDS[ndim]
    M = _general(2, n, grid, dtype, 1, device)
    g = _cols(2, n, grid, dtype, 2, device)
    out = torch.empty_like(g)
    assert cm.cell_flux(M, g, out, "torch") is out
    assert torch.equal(out, _engine_flux(M, g, ndim))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("amp_kind", ["number", "rows"])
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_torch_noise_is_the_engine_noise_bit_for_bit(ndim, n, dtype, amp_kind, device):
    grid = GRIDS[ndim]
    M = _break_cells(_spd(2, n, grid, 10.0, dtype, 3, device), 1, _failing_row_cells(n))
    w = _cols(2, n, grid, dtype, 4, device)
    amp = 0.37 if amp_kind == "number" else _row_amp([0.37, 1.9], ndim, dtype, device)
    out = torch.empty_like(w)
    fail = cm.CellFailures.empty(2, device)
    assert cm.cell_noise(M, w, amp, out, fail, "torch") is out
    z, hit, first, code = _engine_zeta(M, w, amp, ndim)
    assert torch.equal(out.nan_to_num(7.0), z.nan_to_num(7.0))
    assert hit.tolist() == [False, True]
    assert fail.first.tolist() == [-1, int(first[1])]
    assert fail.code.tolist() == [0, int(code[1])]
    assert fail.first.dtype == torch.int64 and fail.code.dtype == torch.int32


@pytest.mark.parametrize("amp_kind", ["number", "rows"])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("B", [1, 2])
def test_speedup_zeta_in_torch_mode_is_the_engine_noise_in_its_memory_layout(B, ndim, amp_kind):
    """The engine's method itself (which hands the products to this module) in torch mode: the engine's former
    products bit for bit, laid out in memory as they were (the transforms that read the noise field see the same
    strides), and its failure flag handed what they found."""
    n, grid = 2, GRIDS[ndim]
    M = _spd(B, n, grid, 10.0, torch.float32, 5)
    if B == 2:
        M = _break_cells(M, 1, {13: [(0, 0, -1.0)]})
    w = _cols(B, n, grid, torch.float32, 6)
    amp = 0.37 if amp_kind == "number" else _row_amp([0.37, 1.9][:B], ndim, torch.float32, "cpu")
    flags = []
    stub = SimpleNamespace(B=B, amp=amp, matrix_ops="torch", _noise_fail=cm.CellFailures.empty(B, "cpu"),
                           _fields=SimpleNamespace(w_scale=None),
                           _flag=lambda kind, bad, first, code: flags.append((kind, bad, first, code)))
    stub._flag_noise_factor = lambda kind: SpeedUpSPDE._flag_noise_factor(stub, kind)
    z = SpeedUpSPDE._zeta(stub, M, w, "chol")
    ref, hit, first, code = _engine_zeta(M, w, amp, ndim)
    assert torch.equal(z.nan_to_num(7.0), ref.nan_to_num(7.0)) and z.stride() == ref.stride()
    kind, bad, f, c = flags[0]
    assert kind == "chol" and bad.tolist() == hit.tolist()
    assert [int(f[b]) for b in range(B) if hit[b]] == [int(first[b]) for b in range(B) if hit[b]]
    assert [int(c[b]) for b in range(B) if hit[b]] == [int(code[b]) for b in range(B) if hit[b]]


@pytest.mark.parametrize("ndim", [2, 3])
def test_torch_flux_noise_is_the_two_calls_bit_for_bit(ndim):
    grid, n, dtype = GRIDS[ndim], 3, torch.float32
    M = _break_cells(_spd(2, n, grid, 1e3, dtype, 7), 1, _failing_row_cells(n))
    g, w = _cols(2, n, grid, dtype, 8), _cols(2, n, grid, dtype, 9)
    amp = _row_amp([0.5, 2.0], ndim, dtype, "cpu")
    both = torch.empty(2, n, 2 * ndim, *grid, dtype=dtype)
    fail2 = cm.CellFailures.empty(2, "cpu")
    cm.cell_flux_noise(M, g, w, amp, both, fail2, "torch")
    flux, noise = torch.empty_like(g), torch.empty_like(w)
    fail1 = cm.CellFailures.empty(2, "cpu")
    cm.cell_flux(M, g, flux, "torch")
    cm.cell_noise(M, w, amp, noise, fail1, "torch")
    assert torch.equal(both[:, :, :ndim].nan_to_num(7.0), flux.nan_to_num(7.0))
    assert torch.equal(both[:, :, ndim:].nan_to_num(7.0), noise.nan_to_num(7.0))
    assert fail2.first.tolist() == fail1.first.tolist() and fail2.code.tolist() == fail1.code.tolist()
    assert fail1.first[0] == -1 and fail1.first[1] >= 0


# ---------------------------------------------------------------------------------------------------------
# CPU: references, rule, checks, source
# ---------------------------------------------------------------------------------------------------------

def test_references_are_the_products_cell_by_cell():
    n, grid = 3, GRIDS[2]
    M = _spd(2, n, grid, 10.0, torch.float32, 10)
    g = _cols(2, n, grid, torch.float32, 11)
    y = cm.reference_flux(M, g)
    z = cm.reference_noise(M, g, torch.tensor([0.5, 2.0]))
    assert y.dtype == torch.float64 and z.dtype == torch.float64
    for b in range(2):
        for x in range(grid[0]):
            for yy in range(grid[1]):
                Mc = M[b, :, :, x, yy].double()
                gc = g[b, :, :, x, yy].double()
                torch.testing.assert_close(y[b, :, :, x, yy], Mc @ gc, rtol=1e-12, atol=1e-12)
                L = torch.linalg.cholesky(Mc + 1e-12 * torch.eye(n, dtype=torch.float64))
                torch.testing.assert_close(z[b, :, :, x, yy], [0.5, 2.0][b] * (L @ gc), rtol=1e-12, atol=1e-12)


def test_rule_reads_device_dtype_axes_and_species(monkeypatch):
    assert cm.matrix_ops_rule(2, 3, torch.float32, "cpu")[0] == "torch"
    assert "CUDA only" in cm.matrix_ops_rule(2, 3, torch.float32, "cpu")[1]
    assert cm.matrix_ops_rule(2, 3, torch.float16, "cuda")[0] == "torch"
    assert cm.matrix_ops_rule(2, 1, torch.float32, "cuda")[0] == "torch"
    for dtype in DTYPES:
        mode, why = cm.matrix_ops_rule(cm.MATRIX_KERNEL_MAX_N[dtype] + 1, 3, dtype, "cuda")
        assert mode == "torch" and "MATRIX_KERNEL_MAX_N" in why
    monkeypatch.setattr(_nvrtc, "unavailable_reason", lambda: "libnvrtc not found")
    mode, why = cm.matrix_ops_rule(2, 3, torch.float32, "cuda")
    assert mode == "torch" and "libnvrtc not found" in why
    monkeypatch.setattr(_nvrtc, "unavailable_reason", lambda: None)

    def no_build(*a):
        raise RuntimeError("NVRTC compilation failed")
    monkeypatch.setattr(cm, "_kernels", no_build)
    mode, why = cm.matrix_ops_rule(2, 3, torch.float32, "cuda")
    assert mode == "torch" and "did not build" in why and "NVRTC compilation failed" in why
    built = []
    monkeypatch.setattr(cm, "_kernels", lambda *a: built.append(a))
    assert cm.matrix_ops_rule(6, 2, torch.float64, "cuda")[0] == "kernel"
    assert built == [(6, 2, torch.float64, torch.device("cuda"))]


def test_rule_test_hook(monkeypatch):
    monkeypatch.setattr(cm, "_FORCE_MATRIX_OPS", "kernel")
    assert cm.matrix_ops_rule(2, 3, torch.float32, "cpu") == ("kernel", "forced to 'kernel'")
    monkeypatch.setattr(cm, "_FORCE_MATRIX_OPS", "torch")
    assert cm.matrix_ops_rule(2, 3, torch.float32, "cuda")[0] == "torch"
    monkeypatch.setattr(cm, "_FORCE_MATRIX_OPS", "fast")
    with pytest.raises(ValueError, match="_FORCE_MATRIX_OPS"):
        cm.matrix_ops_rule(2, 3, torch.float32, "cuda")


def test_bad_arguments_are_refused():
    n, grid, f32 = 2, GRIDS[3], torch.float32
    M, g, w = _spd(2, n, grid, 10.0, f32, 12), _cols(2, n, grid, f32, 13), _cols(2, n, grid, f32, 14)
    out = torch.empty_like(g)
    fail = cm.CellFailures.empty(2, "cpu")
    with pytest.raises(ValueError, match="mode must be one of"):
        cm.cell_flux(M, g, out, "fast")
    with pytest.raises(ValueError, match="CUDA only"):
        cm.cell_flux(M, g, out, "kernel")
    with pytest.raises(ValueError, match="g must have shape"):
        cm.cell_flux(M, g[:, :1], out, "torch")
    with pytest.raises(ValueError, match="out must have shape"):
        cm.cell_flux_noise(M, g, w, 1.0, out, fail, "torch")
    with pytest.raises(ValueError, match="w must be torch.float32"):
        cm.cell_noise(M, w.double(), 1.0, out, fail, "torch")
    with pytest.raises(ValueError, match="M must be"):
        cm.cell_flux(M[:, :, :1], g, out, "torch")
    with pytest.raises(ValueError, match="amp must be"):
        cm.cell_noise(M, w, torch.ones(3), out, fail, "torch")
    with pytest.raises(ValueError, match="amp must be"):
        cm.cell_noise(M, w, torch.ones(2, dtype=torch.float64), out, fail, "torch")
    with pytest.raises(TypeError, match="amp must be"):
        cm.cell_noise(M, w, "1.0", out, fail, "torch")
    with pytest.raises(ValueError, match="fail.code"):
        cm.cell_noise(M, w, 1.0, out, cm.CellFailures(fail.first, fail.first.clone()), "torch")
    with pytest.raises(ValueError, match="fail.first"):
        cm.cell_noise(M, w, 1.0, out, cm.CellFailures.empty(3, "cpu"), "torch")
    with pytest.raises(TypeError, match="CellFailures"):
        cm.cell_noise(M, w, 1.0, out, (fail.first, fail.code), "torch")
    cm.cell_noise(M, w, 1.0, out, None, "torch")          # no failure record asked for
    cm.cell_noise(M, w, torch.tensor([0.5]), out, fail, "torch")   # one amplitude for every row


def test_an_output_that_visibly_overlaps_is_refused():
    """``out`` the gradient itself, ``out`` an expanded view, or dense ``out`` and input sharing memory: refused in
    both modes before anything runs. Disjoint slices of one buffer are taken."""
    n, grid, f32 = 2, GRIDS[3], torch.float32
    M, g, w = _spd(2, n, grid, 10.0, f32, 12), _cols(2, n, grid, f32, 13), _cols(2, n, grid, f32, 14)
    with pytest.raises(ValueError, match="out overlaps g"):
        cm.cell_flux(M, g, g, "torch")
    with pytest.raises(ValueError, match="out overlaps w"):
        cm.cell_noise(M, w, 1.0, w, None, "torch")
    with pytest.raises(ValueError, match="share memory"):
        cm.cell_flux(M, g, torch.empty(1, n, 3, *grid).expand(2, -1, -1, *grid), "torch")
    buf = torch.empty(2 * g.numel())
    with pytest.raises(ValueError, match="out overlaps g"):
        cm.cell_flux(M, buf[: g.numel()].view(g.shape).copy_(g), buf[3: 3 + g.numel()].view(g.shape), "torch")
    wide = torch.empty(2, n, 9, *grid)
    wide[:, :, :3] = g
    cm.cell_flux(M, wide[:, :, :3], wide[:, :, 3:6], "torch")
    assert torch.equal(wide[:, :, 3:6], cm.cell_flux(M, g, torch.empty_like(g), "torch"))


def _scale(B, grid, dtype, seed, device="cpu"):
    """A per-cell factor of the draw ``(B, 1, 1, *grid)`` in [0.5, 1.5]."""
    return (0.5 + torch.rand(B, 1, 1, *grid, generator=_gen(seed), dtype=torch.float64)).to(dtype=dtype,
                                                                                           device=device)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("ndim", [2, 3])
def test_torch_noise_with_a_scale_is_the_scaled_draw_bit_for_bit(ndim, device):
    n, grid, dtype = 2, GRIDS[ndim], torch.float32
    M, g, w = _spd(2, n, grid, 10.0, dtype, 70, device), _cols(2, n, grid, dtype, 71, device), \
        _cols(2, n, grid, dtype, 72, device)
    amp = torch.tensor([0.37, 1.9], dtype=dtype, device=device)
    for s in (_scale(2, grid, dtype, 73, device), _scale(1, grid, dtype, 74, device)):
        f1, f2 = cm.CellFailures.empty(2, device), cm.CellFailures.empty(2, device)
        got = cm.cell_noise(M, w, amp, torch.empty_like(w), f1, "torch", scale=s)
        assert torch.equal(got, cm.cell_noise(M, w * s, amp, torch.empty_like(w), f2, "torch"))
        both = torch.empty(2, n, 2 * ndim, *grid, dtype=dtype, device=device)
        ref = torch.empty_like(both)
        cm.cell_flux_noise(M, g, w, amp, both, None, "torch", scale=s)
        cm.cell_flux_noise(M, g, w * s, amp, ref, None, "torch")
        assert torch.equal(both, ref)


def test_a_bad_scale_is_refused():
    n, grid, f32 = 2, GRIDS[3], torch.float32
    M, w = _spd(2, n, grid, 10.0, f32, 12), _cols(2, n, grid, f32, 14)
    out = torch.empty_like(w)
    for bad in (torch.ones(2, 1, 1, *grid, dtype=torch.float64), torch.ones(2, 2, 1, *grid),
                torch.ones(3, 1, 1, *grid), torch.ones(*grid), torch.ones(2, 1, 1, *grid[:-1], 2)):
        with pytest.raises(ValueError, match="scale must"):
            cm.cell_noise(M, w, 1.0, out, None, "torch", scale=bad)
    with pytest.raises(TypeError, match="scale must"):
        cm.cell_noise(M, w, 1.0, out, None, "torch", scale=2.0)
    cm.cell_noise(M, w, 1.0, out, None, "torch", scale=torch.ones(1, 1, 1, 1, 1, grid[-1]))   # broadcast


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_source_is_generated_for_every_structure(ndim, dtype):
    for n in range(1, 9):
        src = cm._source(n, ndim, dtype)
        for op in ("flux", "noise", "flux_noise"):
            for idx in ("i32", "i64"):
                assert f"void __launch_bounds__(128) cell_{op}_{idx}(" in src
        assert "cell_failures(" in src
        if dtype == torch.float32:
            assert "double" not in src and "1e-12f" in src and "sqrtf(" in src and ("fmaf(" in src) == (n > 1)
        else:
            assert "float" not in src and "1e-12;" in src and (" fma(" in src) == (n > 1)
        assert f"l{n - 1}_{n - 1}" in src
    with pytest.raises(ValueError):
        cm._source(2, 1, torch.float32)
    with pytest.raises(ValueError):
        cm._source(2, 3, torch.float16)


# ---------------------------------------------------------------------------------------------------------
# CUDA: what cholesky_ex reports, which the kernel mirrors
# ---------------------------------------------------------------------------------------------------------

def _bad_cases(n):
    """``(name, [(i, j, value)])`` of the cells the failure tests factorise."""
    nan, inf = float("nan"), float("inf")
    one = min(1, n - 1)
    return [("nan_d0", [(0, 0, nan)]), ("nan_dlast", [(n - 1, n - 1, nan)]), ("nan_L10", [(one, 0, nan)]),
            ("nan_U01", [(0, one, nan)]), ("inf_d0", [(0, 0, inf)]), ("inf_dlast", [(n - 1, n - 1, inf)]),
            ("minf_d0", [(0, 0, -inf)]), ("inf_L10", [(one, 0, inf)]), ("neg_dlast", [(n - 1, n - 1, -1.0)]),
            ("zero_d0", [(0, 0, 0.0)]), ("negzero_d0", [(0, 0, -0.0)]), ("zero_dlast", [(n - 1, n - 1, 0.0)]),
            ("neg_mid", [(n // 2, n // 2, -3.0)]), ("ok", [])]


def _base_matrix(n, dtype):
    A = 2.0 * torch.eye(n, dtype=torch.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                A[i, j] = 0.3 / (1 + abs(i - j))
    return A.to(dtype)


@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_cuda_batched_cholesky_ex_does_not_flag_nan_pivots(dtype):
    """Pinned: CUDA's batched factorisation fails a pivot <= 0 only, so a NaN in the lower triangle and an infinite
    diagonal are not reported, while a negative or zero pivot is; a batch of one matrix reports a NaN pivot."""
    n = 3
    nan, inf = float("nan"), float("inf")
    mats = []
    for entries in ([(0, 0, nan)], [(2, 2, nan)], [(1, 0, nan)], [(0, 0, inf)], [(0, 0, -inf)], [(2, 2, -1.0)],
                    [(1, 0, inf)], []):
        A = _base_matrix(n, dtype)
        for i, j, v in entries:
            A[i, j] = v
        mats.append(A)
    X = torch.stack(mats).cuda() + 1e-12 * torch.eye(n, dtype=dtype, device="cuda")
    _, info = torch.linalg.cholesky_ex(X)
    assert info.tolist() == [0, 0, 0, 0, 1, 3, 2, 0]
    _, info1 = torch.linalg.cholesky_ex(X[:1])
    assert info1.tolist() == [1]


@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("n", KERNEL_NS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_failure_codes_are_cholesky_ex_codes(ndim, n, dtype):
    """One cell per row, each case of :func:`_bad_cases`, then a batch of two with failures in row 1 only."""
    cases = _bad_cases(n)
    mats = []
    for _, entries in cases:
        A = _base_matrix(n, dtype)
        for i, j, v in entries:
            A[i, j] = v
        mats.append(A)
    one = (1,) * ndim
    M = torch.stack(mats).view(len(cases), n, n, *one).cuda()
    w = _cols(len(cases), n, one, dtype, 15, "cuda")
    got, ref = cm.CellFailures.empty(len(cases), "cuda"), cm.CellFailures.empty(len(cases), "cuda")
    cm.cell_noise(M, w, 1.0, torch.empty_like(w), got, "kernel")
    cm.cell_noise(M, w, 1.0, torch.empty_like(w), ref, "torch")
    names = [c[0] for c in cases]
    assert dict(zip(names, got.code.tolist())) == dict(zip(names, ref.code.tolist()))
    assert got.first.tolist() == ref.first.tolist()
    assert dict(zip(names, got.code.tolist()))["nan_d0"] == 0
    grid = GRIDS[ndim]
    M2 = _break_cells(_spd(2, n, grid, 10.0, dtype, 16, "cuda"), 1, _failing_row_cells(n))
    w2 = _cols(2, n, grid, dtype, 17, "cuda")
    got2, ref2 = cm.CellFailures.empty(2, "cuda"), cm.CellFailures.empty(2, "cuda")
    cm.cell_noise(M2, w2, 1.0, torch.empty_like(w2), got2, "kernel")
    cm.cell_noise(M2, w2, 1.0, torch.empty_like(w2), ref2, "torch")
    assert got2.first.tolist() == ref2.first.tolist() == [-1, 11]
    assert got2.code.tolist() == ref2.code.tolist() == [0, 2 if n > 1 else 1]


# ---------------------------------------------------------------------------------------------------------
# CUDA: the kernels against the float64 references
# ---------------------------------------------------------------------------------------------------------

@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("n", KERNEL_NS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_flux_matches_the_float64_product(ndim, n, dtype):
    grid = GRIDS[ndim]
    M = _general(2, n, grid, dtype, 18, "cuda")
    g = _cols(2, n, grid, dtype, 19, "cuda")
    y = cm.cell_flux(M, g, torch.empty_like(g), "kernel")
    err = (_cells(y) - _cells(cm.reference_flux(M, g))).norm(dim=1)
    bound = C * U[dtype] * _cells(M).flatten(1).norm(dim=1, keepdim=True) * _cells(g).norm(dim=1)
    assert bool((err <= bound).all()), float((err / bound).max())


def _kernel_factor(M, mode="kernel"):
    """The kernel's factor, column ``j`` read off as ``L e_j`` (amp 1, one direction), float64 ``(cells, n, n)``."""
    B, n = M.shape[:2]
    grid = M.shape[3:]
    cols = []
    for j in range(n):
        w = torch.zeros(B, n, len(grid), *grid, dtype=M.dtype, device=M.device)
        w[:, j, 0] = 1.0
        cols.append(_cells(cm.cell_noise(M, w, 1.0, torch.empty_like(w), None, mode))[:, :, 0])
    return torch.stack(cols, dim=-1)


@gpu
@pytest.mark.parametrize("kappa", [10.0, 1e3])
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("n", KERNEL_NS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_factor_residual_and_noise_match_float64(ndim, n, dtype, kappa):
    grid = GRIDS[ndim]
    M = _spd(2, n, grid, kappa, dtype, 20, "cuda")
    A = _cells(M) + 1e-12 * torch.eye(n, dtype=torch.float64, device="cuda")
    L_ref = torch.linalg.cholesky(A)
    cond = torch.linalg.cond(A).unsqueeze(-1)
    u = U[dtype]
    L = _kernel_factor(M)
    assert bool((L.triu(1) == 0).all())
    fro = lambda t: t.flatten(1).norm(dim=1, keepdim=True)  # noqa: E731
    err_L, bound_L = fro(L - L_ref), C * cond * u * fro(L_ref)
    assert bool((err_L <= bound_L).all()), float((err_L / bound_L).max())
    err_R, bound_R = fro(L @ L.transpose(-1, -2) - A), C * u * fro(A)
    assert bool((err_R <= bound_R).all()), float((err_R / bound_R).max())
    w = _cols(2, n, grid, dtype, 21, "cuda")
    amp = torch.tensor([0.37, 1.9], dtype=dtype, device="cuda")
    fail = cm.CellFailures.empty(2, "cuda")
    z = cm.cell_noise(M, w, amp, torch.empty_like(w), fail, "kernel")
    assert fail.first.tolist() == [-1, -1] and fail.code.tolist() == [0, 0]
    z_ref = cm.reference_noise(M, w, amp)
    amp_cells = amp.double().repeat_interleave(_cells(w).shape[0] // 2).view(-1, 1)
    err_z = (_cells(z) - _cells(z_ref)).norm(dim=1)
    bound_z = C * cond * u * amp_cells * fro(L_ref) * _cells(w).norm(dim=1)
    assert bool((err_z <= bound_z).all()), float((err_z / bound_z).max())
    if n > 1 and kappa >= 10:
        # a transposed factor is caught by the same bound
        z_T = (L_ref.transpose(-1, -2) @ _cells(w)) * amp_cells.unsqueeze(-1)
        assert bool(((z_T - _cells(z_ref)).norm(dim=1) > bound_z).any())


# ---------------------------------------------------------------------------------------------------------
# CUDA: bit-for-bit properties of the kernels
# ---------------------------------------------------------------------------------------------------------

def _inputs(ndim, n, dtype, seed=30, B=2):
    grid = GRIDS[ndim]
    return (_spd(B, n, grid, 1e3, dtype, seed, "cuda"), _cols(B, n, grid, dtype, seed + 1, "cuda"),
            _cols(B, n, grid, dtype, seed + 2, "cuda"))


@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("n", KERNEL_NS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_flux_noise_is_the_two_calls_bit_for_bit(ndim, n, dtype):
    M, g, w = _inputs(ndim, n, dtype)
    M = _break_cells(M, 1, _failing_row_cells(n))
    amp = torch.tensor([0.37, 1.9], dtype=dtype, device="cuda")
    both = torch.empty(2, n, 2 * ndim, *M.shape[3:], dtype=dtype, device="cuda")
    f2 = cm.CellFailures.empty(2, "cuda")
    cm.cell_flux_noise(M, g, w, amp, both, f2, "kernel")
    f1 = cm.CellFailures.empty(2, "cuda")
    flux = cm.cell_flux(M, g, torch.empty_like(g), "kernel")
    noise = cm.cell_noise(M, w, amp, torch.empty_like(w), f1, "kernel")
    assert torch.equal(both[:, :, :ndim].nan_to_num(7.0), flux.nan_to_num(7.0))
    assert torch.equal(both[:, :, ndim:].nan_to_num(7.0), noise.nan_to_num(7.0))
    assert f2.first.tolist() == f1.first.tolist() == [-1, 11]
    assert f2.code.tolist() == f1.code.tolist()


@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("n", KERNEL_NS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_noise_with_a_scale_is_the_scaled_draw_bit_for_bit(ndim, n, dtype):
    """The scale read in the kernel rounds ``w * scale`` as the separate product does: the factor, the noise
    and the failures are those of the kernel on the scaled draw, for a scale per row, one for every row and a
    strided one (a slice of a wider buffer)."""
    M, g, w = _inputs(ndim, n, dtype)
    M = _break_cells(M, 1, _failing_row_cells(n))
    grid = tuple(M.shape[3:])
    amp = torch.tensor([0.37, 1.9], dtype=dtype, device="cuda")
    wide = _scale(2, (*grid[:-1], 2 * grid[-1]), dtype, 81, "cuda")[..., ::2]
    for s in (_scale(2, grid, dtype, 80, "cuda"), _scale(1, grid, dtype, 82, "cuda"), wide):
        f1, f2 = cm.CellFailures.empty(2, "cuda"), cm.CellFailures.empty(2, "cuda")
        got = cm.cell_noise(M, w, amp, torch.empty_like(w), f1, "kernel", scale=s)
        ref = cm.cell_noise(M, w * s, amp, torch.empty_like(w), f2, "kernel")
        assert torch.equal(got.nan_to_num(7.0), ref.nan_to_num(7.0))
        assert f1.first.tolist() == f2.first.tolist() == [-1, 11] and f1.code.tolist() == f2.code.tolist()
        both = torch.empty(2, n, 2 * ndim, *grid, dtype=dtype, device="cuda")
        cm.cell_flux_noise(M, g, w, amp, both, None, "kernel", scale=s)
        ref2 = torch.empty_like(both)
        cm.cell_flux_noise(M, g, w * s, amp, ref2, None, "kernel")
        assert torch.equal(both.nan_to_num(7.0), ref2.nan_to_num(7.0))
    # no scale: the draw as it is
    plain = cm.cell_noise(M, w, amp, torch.empty_like(w), None, "kernel")
    ones = cm.cell_noise(M, w, amp, torch.empty_like(w), None, "kernel", scale=torch.ones_like(_scale(2, grid, dtype,
                                                                                                         0, "cuda")))
    assert torch.equal(plain.nan_to_num(7.0), ones.nan_to_num(7.0))


@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_strided_inputs_and_outputs_bit_for_bit(ndim, dtype):
    """``g`` the slice of a direction-major stack (B, ndim, n, *grid) of a wider buffer, ``w`` a slice of a wider
    buffer, ``M`` laid out cell-major (as a factorisation leaves it), ``out`` the noise half of a
    ``(B, n, 2 ndim, *grid)`` transform buffer."""
    n = 3
    M, g, w = _inputs(ndim, n, dtype)
    amp = 0.37
    flux_c = cm.cell_flux(M, g, torch.empty_like(g), "kernel")
    noise_c = cm.cell_noise(M, w, amp, torch.empty_like(w), None, "kernel")
    stack = torch.zeros(2, ndim + 1, n, *M.shape[3:], dtype=dtype, device="cuda")
    g_s = stack[:, 1:].transpose(1, 2)
    g_s.copy_(g)
    wide = torch.zeros(2, n, 2 * ndim + 1, *M.shape[3:], dtype=dtype, device="cuda")
    w_s = wide[:, :, 1:2 * ndim + 1:2]
    w_s.copy_(w)
    M_s = M.permute(*MATRIX_LAST[ndim]).contiguous().permute(*MATRIX_SECOND[ndim])
    assert not (g_s.is_contiguous() or w_s.is_contiguous() or M_s.is_contiguous())
    buf = torch.zeros(2, n, 2 * ndim, *M.shape[3:], dtype=dtype, device="cuda")
    cm.cell_flux(M_s, g_s, buf[:, :, :ndim], "kernel")
    cm.cell_noise(M_s, w_s, amp, buf[:, :, ndim:], None, "kernel")
    assert torch.equal(buf[:, :, :ndim], flux_c)
    assert torch.equal(buf[:, :, ndim:], noise_c)


@gpu
def test_kernel_offsets_beyond_32_bits_bit_for_bit():
    """Species strides above 2^31 - 1 elements (8.6 GB of float32 storage), read and written in place."""
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 2 ** 30:
        pytest.skip("needs 12 GB of free GPU memory")
    n, ndim, grid, f32 = 2, 2, (2, 3), torch.float32
    M, g, w = _spd(1, n, grid, 10.0, f32, 40, "cuda"), _cols(1, n, grid, f32, 41, "cuda"), \
        _cols(1, n, grid, f32, 42, "cuda")
    flux_c = cm.cell_flux(M, g, torch.empty_like(g), "kernel")
    noise_c = cm.cell_noise(M, w, 0.37, torch.empty_like(w), None, "kernel")
    big = 2 ** 31 + 7
    store = torch.empty(2 ** 31 + 256, dtype=f32, device="cuda")
    try:
        def view(shape, offset):
            return store.as_strided(shape, (0, big, 6, 3, 1), offset)
        M_b, g_b, w_b = view(M.shape, 128), view(g.shape, 0), view(w.shape, 192)
        out_b = view((1, n, 2 * ndim, *grid), 64)
        M_b.copy_(M)
        g_b.copy_(g)
        w_b.copy_(w)
        cm.cell_flux(M_b, g_b, out_b[:, :, :ndim], "kernel")
        cm.cell_noise(M_b, w_b, 0.37, out_b[:, :, ndim:], None, "kernel")
        assert torch.equal(out_b[:, :, :ndim], flux_c)
        assert torch.equal(out_b[:, :, ndim:], noise_c)
    finally:
        del store
        torch.cuda.empty_cache()


@gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_64bit_cell_index_bit_for_bit(ndim, monkeypatch):
    n, dtype = 3, torch.float32
    M, g, w = _inputs(ndim, n, dtype)
    M = _break_cells(M, 1, _failing_row_cells(n))
    out32 = torch.empty(2, n, 2 * ndim, *M.shape[3:], dtype=dtype, device="cuda")
    f32 = cm.CellFailures.empty(2, "cuda")
    cm.cell_flux_noise(M, g, w, 0.37, out32, f32, "kernel")
    monkeypatch.setattr(cm, "_IDX32_MAX", 0)
    out64 = torch.empty_like(out32)
    f64 = cm.CellFailures.empty(2, "cuda")
    cm.cell_flux_noise(M, g, w, 0.37, out64, f64, "kernel")
    assert torch.equal(out32.nan_to_num(7.0), out64.nan_to_num(7.0))
    assert f32.first.tolist() == f64.first.tolist() == [-1, 11]
    assert f32.code.tolist() == f64.code.tolist()


@gpu
def test_kernel_rows_over_several_launches_bit_for_bit(monkeypatch):
    """Rows beyond a launch's row limit go to further launches; one row per launch gives the same bits."""
    ndim, n, dtype = 3, 3, torch.float32
    M, g, w = _inputs(ndim, n, dtype, B=3)
    M = _break_cells(M, 2, _failing_row_cells(n))
    amp = torch.tensor([0.37, 1.9, 0.8], dtype=dtype, device="cuda")
    one = torch.empty(3, n, 2 * ndim, *M.shape[3:], dtype=dtype, device="cuda")
    f_one = cm.CellFailures.empty(3, "cuda")
    cm.cell_flux_noise(M, g, w, amp, one, f_one, "kernel")
    monkeypatch.setattr(cm, "_ROWS_PER_LAUNCH", 1)
    many = torch.empty_like(one)
    f_many = cm.CellFailures.empty(3, "cuda")
    cm.cell_flux_noise(M, g, w, amp, many, f_many, "kernel")
    assert torch.equal(one.nan_to_num(7.0), many.nan_to_num(7.0))
    assert f_one.first.tolist() == f_many.first.tolist() == [-1, -1, 11]
    assert f_one.code.tolist() == f_many.code.tolist()


@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_kernel_per_row_amplitude_is_each_row_with_its_number(dtype):
    ndim, n = 3, 2
    M, g, w = _inputs(ndim, n, dtype)
    amp = torch.tensor([0.37, 1.9], dtype=dtype, device="cuda")
    both = cm.cell_noise(M, w, amp, torch.empty_like(w), None, "kernel")
    for b in range(2):
        one = cm.cell_noise(M[b:b + 1], w[b:b + 1], float(amp[b]), torch.empty_like(w[b:b + 1]), None, "kernel")
        assert torch.equal(both[b:b + 1], one)
    same = cm.cell_noise(M, w, amp[:1], torch.empty_like(w), None, "kernel")
    assert torch.equal(same, cm.cell_noise(M, w, float(amp[0]), torch.empty_like(w), None, "kernel"))


@gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_graph_capture_without_host_sync(ndim):
    """Captured under the engine's sync check, replayed on new inputs: the eager result bit for bit, failures
    reported on the replay that has them and cleared on the next."""
    n, dtype = 2, torch.float32
    M, g, w = _inputs(ndim, n, dtype, seed=50)
    M2, g2, w2 = _inputs(ndim, n, dtype, seed=60)
    M_bad = _break_cells(M2.clone(), 1, _failing_row_cells(n))
    amp = torch.tensor([0.37, 1.9], dtype=dtype, device="cuda")
    out = torch.empty(2, n, 2 * ndim, *M.shape[3:], dtype=dtype, device="cuda")
    fail = cm.CellFailures.empty(2, "cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), _host_syncs_raise():
        cm.cell_flux_noise(M, g, w, amp, out, fail, "kernel")
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with _host_syncs_raise(), torch.cuda.graph(graph):
        cm.cell_flux_noise(M, g, w, amp, out, fail, "kernel")
    for Mi, label in ((M_bad, "bad"), (M2, "good")):
        M.copy_(Mi)
        g.copy_(g2)
        w.copy_(w2)
        graph.replay()
        eager = torch.empty_like(out)
        f_eager = cm.CellFailures.empty(2, "cuda")
        cm.cell_flux_noise(Mi, g2, w2, amp, eager, f_eager, "kernel")
        assert torch.equal(out.nan_to_num(7.0), eager.nan_to_num(7.0)), label
        assert fail.first.tolist() == f_eager.first.tolist() == ([-1, 11] if label == "bad" else [-1, -1])
        assert fail.code.tolist() == f_eager.code.tolist()


@gpu
def test_rule_takes_the_kernels_on_cuda():
    for dtype in DTYPES:
        for n in (1, cm.MATRIX_KERNEL_MAX_N[dtype]):
            mode, why = cm.matrix_ops_rule(n, 3, dtype, "cuda")
            assert mode == "kernel", why
        assert cm.matrix_ops_rule(cm.MATRIX_KERNEL_MAX_N[dtype] + 1, 3, dtype, "cuda")[0] == "torch"


@gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_kernels_keep_their_cells_in_registers_up_to_the_species_limit(ndim, dtype):
    """At most 16 bytes of local memory per thread, the most measured on an H200 (NVRTC 12), with no effect on the
    kernels' bandwidth: not a matrix moved out of registers, which would take tens of bytes or more. Another
    compiler may place a few more bytes there."""
    for n in range(1, cm.MATRIX_KERNEL_MAX_N[dtype] + 1):
        res = cm._kernel_resources(n, ndim, dtype, "cuda")
        spilled = {k: v for k, v in res.items() if v["local_bytes"] > 16}
        assert not spilled, (n, spilled)
