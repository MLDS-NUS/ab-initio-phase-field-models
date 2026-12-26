"""The per-mode kernels of the fused step (:mod:`aipf.rollout.mode_update`): the torch mode bit for bit with the
engine's own expressions, both modes against float64 references within a norm-wise round-off bound, the
``k = 0`` mode, the predictor's deterministic update, any strides (offsets above 2^31 and the 64-bit mode index
included), the operators' real storage, lazily conjugated views refused, the rule's build of every variant and a
CUDA graph capture without a host sync. The kernel tests skip without CUDA and run-time compilation."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from aipf.rollout import mode_update as mu
from aipf.rollout.speedup import FusedDrift, SpeedUpSPDE
from aipf.spectral import CHANNEL_LAST, CHANNEL_SECOND

#: The constant of the round-off bound, and the unit round-off of each dtype.
C_BOUND = 32.0
UNIT = {torch.float32: 6e-8, torch.float64: 1.1e-16}
CPLX = {torch.float32: torch.complex64, torch.float64: torch.complex128}
HALF = {2: (6, 4), 3: (5, 4, 3)}


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from aipf.rollout import _nvrtc
    reason = _nvrtc.unavailable_reason()
    if reason is not None:
        pytest.skip(f"needs run-time compilation: {reason}")
    return torch.device("cuda", torch.cuda.current_device())


def _operator(B, half, n, kappa, gen, dtype):
    """``(B, *half, n, n)`` real, not symmetric, singular values spread over ``[1 / kappa, 1]``."""
    m = math.prod(half)
    U, _ = torch.linalg.qr(torch.randn(B * m, n, n, generator=gen, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(B * m, n, n, generator=gen, dtype=torch.float64))
    s = torch.logspace(0.0, -math.log10(kappa), n, dtype=torch.float64) if n > 1 else torch.ones(1, dtype=torch.float64)
    A = (U * s) @ V.transpose(-1, -2)
    return A.view(B, *half, n, n).to(dtype)


def _case(n, ndim, dtype, device, *, kappa=10.0, seed=0, centre=True, w_real=False, filt=True, B=2):
    """Random inputs of both functions, on ``device``: rows with different ``dt``, the wavenumbers nonzero at
    ``k = 0`` too (so that the ``k = 0`` rules are seen in the output), the operators complex with a zero
    imaginary part (as the engine keeps them), ``A_inv`` column-major as ``torch.linalg.inv`` returns it."""
    gen = torch.Generator().manual_seed(seed)
    half = HALF[ndim]
    cplx = CPLX[dtype]

    def c(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, dtype=torch.float64)
                + 1j * torch.randn(*shape, generator=gen, dtype=torch.float64)).mul(scale).to(cplx)

    def r(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, dtype=torch.float64).mul(scale).to(dtype)

    N = 2 * math.prod(half) + 7
    W = r(B, *half, n, n, scale=0.7) if w_real else c(B, *half, n, n, scale=0.7)
    MH = _operator(B, half, n, kappa, gen, dtype).to(cplx)
    A = _operator(B, half, n, kappa, gen, dtype)
    A_inv = A.transpose(-1, -2).contiguous().transpose(-1, -2).to(cplx)
    assert A_inv.stride(-2) == 1                                     # column-major matrices
    dc = torch.zeros((1, 1) + half, dtype=torch.bool)
    dc[(0, 0) + (0,) * ndim] = True
    t = dict(
        mu_hat=c(B, n, *half, scale=float(N)), h=c(B, n, *half), W=W,
        km=[r(B, 1, *half, scale=2.0) for _ in range(ndim)],
        km_noise=[r(B, 1, *half, scale=2.0) for _ in range(ndim)],
        centre=r(n, scale=0.3) if centre else None, dc_mask=dc, N=N,
        fh=c(B, n, 2 * ndim, *half), filt=r(B, 1, *half).abs() if filt else None,
        MH=MH, A_inv=A_inv, dt=[0.37, 0.11][:B] if B <= 2 else [0.1 + 0.05 * b for b in range(B)])
    out = {}
    for k, v in t.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            out[k] = [x.to(device) for x in v]
        else:
            out[k] = v
    out["dt_rows"] = torch.tensor(out["dt"], dtype=dtype, device=device)
    return out


def _grad(t, mode, out=None, **kw):
    a = dict(t, **kw)
    return mu.grad_mu_hat(a["mu_hat"], a["h"], a["W"], a["km"], a["centre"], a["dc_mask"], a["N"], out, mode)


def _update(t, mode, out=None, noise=True, dt=None, **kw):
    a = dict(t, **kw)
    dt = a["dt_rows"] if dt is None else dt
    return mu.imex_update(a["h"], a["fh"], a["km"], a["km_noise"], a["filt"], a["dc_mask"], a["MH"],
                          a["A_inv"], dt, out, mode, noise=noise)


# ------------------------------------------------------------------------------------------- the bound ----

def _mag_grad(t):
    """Per entry, ``|km_d| N (|mu| / N + sum_j |W_ij| |h_j|)`` with ``|h_j| + |c_j|`` at ``k = 0``: what the
    rounding errors of the gradient stage scale with."""
    ndim = len(t["km"])
    h = t["h"].abs().double()
    if t["centre"] is not None:
        c = t["centre"].abs().double().view(1, -1, *(1,) * ndim)
        h = torch.where(t["dc_mask"], h + c, h)
    kt = torch.einsum("b...ij,b...j->b...i", t["W"].abs().double(), h.permute(*CHANNEL_LAST[ndim]))
    m = (t["mu_hat"].abs().double() / t["N"] + kt.permute(*CHANNEL_SECOND[ndim])) * t["N"]
    return torch.stack([t["km"][d].abs().double() * m for d in range(ndim)], dim=2)


def _mag_update(t, noise, dt=None):
    """Per entry, the update with every input and operation replaced by its magnitude."""
    ndim = len(t["km"])
    B = t["h"].shape[0]
    dts = torch.tensor(t["dt"] if dt is None else dt, dtype=torch.float64,
                       device=t["h"].device).abs().view(B, *(1,) * (ndim + 1))
    fh = t["fh"].abs().double()
    F = sum(t["km"][d].abs().double() * fh[:, :, d] for d in range(ndim))
    h = t["h"].abs().double()
    hl = h.permute(*CHANNEL_LAST[ndim]).unsqueeze(-1)
    mh = (t["MH"].abs().double() @ hl).squeeze(-1).permute(*CHANNEL_SECOND[ndim])
    r = h + dts * F + mh
    if noise:
        nz = sum(t["km_noise"][d].abs().double() * fh[:, :, ndim + d] for d in range(ndim))
        if t["filt"] is not None:
            nz = nz * t["filt"].abs().double()
        nz = torch.where(t["dc_mask"], torch.zeros((), dtype=nz.dtype, device=nz.device), nz)
        r = r + dts * nz
    rl = r.permute(*CHANNEL_LAST[ndim]).unsqueeze(-1)
    return (t["A_inv"].abs().double() @ rl).squeeze(-1).permute(*CHANNEL_SECOND[ndim])


def _modewise(err, mag, ndim):
    """Per mode, the largest entry of ``err`` and of ``mag`` over every non-spatial axis."""
    return err.flatten(0, err.dim() - ndim - 1).amax(0), mag.flatten(0, mag.dim() - ndim - 1).amax(0)


def _assert_bound(y, ref, mag, ndim, dtype, factor=1.0):
    err = (y.to(torch.complex128) - ref).abs()
    e, m = _modewise(err, mag, ndim)
    lim = C_BOUND * UNIT[dtype] * m * factor
    worst = float((e / m.clamp(min=1e-300)).max())
    assert bool((e <= lim).all()), f"error {worst:.3g} x magnitude, bound {C_BOUND * UNIT[dtype] * factor:.3g}"


def _exceeds_bound(y, ref, mag, ndim, dtype):
    err = (y.to(torch.complex128) - ref).abs()
    e, m = _modewise(err, mag, ndim)
    return bool((e > C_BOUND * UNIT[dtype] * m).any())


def _ref_grad(t):
    return mu.reference_grad_mu_hat(t["mu_hat"], t["h"], t["W"], t["km"], t["centre"], t["dc_mask"], t["N"])


def _ref_update(t, noise=True, dt=None, **kw):
    a = dict(t, **kw)
    return mu.reference_imex_update(a["h"], a["fh"], a["km"], a["km_noise"], a["filt"], a["dc_mask"], a["MH"],
                                    a["A_inv"], a["dt"] if dt is None else dt, noise=noise)


# ------------------------------------------------------------------------------- the engine's own code ----

class _Capture:
    """Spectral operations for :class:`FusedDrift` that hand back a given ``rfft(mu)`` and keep what the
    inverse transform receives, so that the drift's own spectral expressions can be read off."""

    def __init__(self, grid, mu_hat):
        self.grid, self.mu_hat, self.seen = grid, mu_hat, None

    def rfft(self, f):
        return self.mu_hat

    def irfft(self, gh):
        self.seen = gh
        return torch.zeros(gh.shape, dtype=gh.real.dtype, device=gh.device)


def _engine_grad(t):
    """The gradient stage of :meth:`FusedDrift.flux` as the drift wrote it before the per-mode kernels, its own
    torch expressions kept here: the tensor its ``irfft`` received."""
    h, km, N = t["h"], t["km"], t["N"]
    ndim = len(km)
    mu_hat = t["mu_hat"] / N
    if t["centre"] is not None:
        c = t["centre"].to(h.real.dtype).view(1, -1, *(1,) * ndim)
        h_k = torch.where(t["dc_mask"], h - c, h)
    else:
        h_k = h
    kernel_term = torch.einsum("b...ij,b...j->b...i", t["W"], h_k.permute(*CHANNEL_LAST[ndim]))
    mu_hat = mu_hat + kernel_term.permute(*CHANNEL_SECOND[ndim])
    muN = mu_hat * N
    ik = [1j * k for k in km]
    return torch.stack([k * muN for k in ik], dim=2)


def _drift_grad(t, mode="torch"):
    """The gradient stage of :meth:`FusedDrift.flux` on ``t`` with ``mode_ops=mode`` (what its ``irfft``
    receives)."""
    B, n = t["h"].shape[:2]
    ndim = len(t["km"])
    N = t["N"]
    ops = _Capture((N,) + (1,) * (ndim - 1), t["mu_hat"])
    drift = FusedDrift(ops, t["W"], t["km"], t["centre"], t["dc_mask"], mode_ops=mode)
    M = torch.zeros((B, n, n) + t["h"].shape[2:], dtype=t["h"].real.dtype, device=t["h"].device)
    drift.flux(t["h"], None, M)
    return ops.seen


def _engine_update(t, noise=True, dt=None, MH=None, A_inv=None):
    """The update of ``SpeedUpSPDE._step`` on the fused path, its own expressions: ``div`` of the drift, the
    engine's noise divergence and the step's ``rhs`` and ``A_inv @ rhs`` (``dt`` as the engine keeps it, a
    float or a ``(B, 1, ..., 1)`` tensor)."""
    h, fh, ndim = t["h"], t["fh"], len(t["km"])
    MH = t["MH"] if MH is None else MH
    A_inv = t["A_inv"] if A_inv is None else A_inv
    dt = t["dt_rows"].view(h.shape[0], *(1,) * (ndim + 2)) if dt is None else dt
    drift = FusedDrift(SimpleNamespace(grid=(1,) * ndim), t["W"], t["km"], None, t["dc_mask"])
    to_last, to_second = CHANNEL_LAST[ndim], CHANNEL_SECOND[ndim]
    rh = h.permute(*to_last).unsqueeze(-1)
    F_hat = drift.div(fh[:, :, :ndim])
    Fh = F_hat.permute(*to_last).unsqueeze(-1)
    if noise:
        eng = SimpleNamespace(km_noise=t["km_noise"], ndim=ndim, filt=t["filt"], dc_mask=t["dc_mask"])
        n_hat = SpeedUpSPDE._noise_div_from_hat(eng, [fh[:, :, ndim + d] for d in range(ndim)])
        nh = n_hat.permute(*to_last).unsqueeze(-1)
        rhs = rh + dt * Fh + MH @ rh + dt * nh
    else:
        rhs = rh + dt * Fh + MH @ rh
    return (A_inv @ rhs).squeeze(-1).permute(*to_second)


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


# ------------------------------------------------------------------------------------------ the rule ----

def test_the_rule_gives_torch_off_cuda_and_above_the_largest_n(monkeypatch):
    monkeypatch.setattr(mu, "_FORCE_MODE_OPS", None)
    mode, why = mu.mode_ops_rule(2, 3, torch.float32, torch.device("cpu"))
    assert mode == "torch" and "cuda" in why.lower()
    if torch.cuda.is_available():
        from aipf.rollout import _nvrtc
        if _nvrtc.available():
            for dtype in (torch.float32, torch.float64, torch.complex64):
                assert mu.mode_ops_rule(2, 3, dtype, "cuda")[0] == "kernel"
            real = torch.float32
            top = mu.MODE_KERNEL_MAX_N[real]
            assert mu.mode_ops_rule(top, 2, real, "cuda")[0] == "kernel"
            mode, why = mu.mode_ops_rule(top + 1, 2, real, "cuda")
            assert mode == "torch" and str(top) in why
    assert mu.mode_ops_rule(2, 3, torch.float16, torch.device("cpu"))[0] == "torch"


def test_the_rule_builds_every_variant_and_gives_torch_when_one_does_not_build(monkeypatch):
    """Where run-time compilation loads, the rule builds the kernels a run may call (the gradient with a real
    or complex ``W``, the update with real or complex operators, with and without noise) and gives ``"torch"``,
    saying why, when one of them fails to compile or load."""
    from aipf.rollout import _nvrtc
    monkeypatch.setattr(mu, "_FORCE_MODE_OPS", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_nvrtc, "unavailable_reason", lambda: None)
    built = []
    monkeypatch.setattr(mu, "_function", lambda *a: built.append(a[:6]))
    assert mu.mode_ops_rule(3, 2, torch.complex128, "cuda")[0] == "kernel"
    assert sorted(built) == sorted([("grad", 3, 2, torch.float64, flag, False) for flag in (True, False)]
                                   + [("update", 3, 2, torch.float64, flag, noise)
                                      for flag in (True, False) for noise in (True, False)])

    def no_build(kind, *a):
        if kind == "update":
            raise RuntimeError("NVRTC 13.0 supports no architecture <= sm_70")
    monkeypatch.setattr(mu, "_function", no_build)
    mode, why = mu.mode_ops_rule(2, 3, torch.float32, "cuda")
    assert mode == "torch" and "did not build" in why and "no architecture" in why
    monkeypatch.setattr(mu, "_function", lambda *a: (_ for _ in ()).throw(OSError("cuModuleLoadData")))
    assert mu.mode_ops_rule(2, 3, torch.float32, "cuda")[0] == "torch"


def test_the_test_hook_forces_a_mode(monkeypatch):
    monkeypatch.setattr(mu, "_FORCE_MODE_OPS", "torch")
    mode, why = mu.mode_ops_rule(2, 3, torch.float32, "cuda" if torch.cuda.is_available() else "cpu")
    assert mode == "torch" and "forced" in why


def test_the_largest_n_starts_at_six_or_above():
    assert set(mu.MODE_KERNEL_MAX_N) == {torch.float32, torch.float64}
    assert all(6 <= v <= 8 for v in mu.MODE_KERNEL_MAX_N.values())


def test_a_mode_must_be_named():
    t = _case(2, 2, torch.float64, "cpu")
    with pytest.raises(ValueError, match="mode"):
        _grad(t, "fast")
    with pytest.raises(ValueError, match="mode"):
        _update(t, None)


def test_kernel_mode_refuses_lazily_conjugated_or_negated_views():
    """A ``conj()`` view shares its source's memory and dtype: the kernels would read the source, so they refuse
    it (checked on the host before the device: these checks read flags only)."""
    t = _case(2, 3, torch.float32, "cpu")
    h = t["h"]
    for view in (h.conj(), torch._neg_view(h)):
        with pytest.raises(ValueError, match="lazily conjugated or negated"):
            mu._check_spectrum("h", view, h.device, h.dtype)
    with pytest.raises(ValueError, match="lazily conjugated or negated"):
        mu._check_operator("MH", t["MH"].conj(), h.device, torch.float32, h.dtype)
    mu._check_spectrum("h", h.conj().resolve_conj(), h.device, h.dtype)


def test_the_gradient_without_a_centre_reads_no_mask():
    t = _case(2, 3, torch.float64, "cpu", centre=False)
    assert torch.equal(_grad(t, "torch", dc_mask=None), _grad(t, "torch"))
    with pytest.raises(TypeError, match="dc_mask must be a bool tensor"):
        _grad(dict(t, centre=torch.zeros(2, dtype=torch.float64)), "torch", dc_mask=None)


def test_kernel_mode_refuses_cpu_tensors():
    t = _case(2, 2, torch.float32, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        _grad(t, "kernel")
    with pytest.raises(ValueError, match="CUDA"):
        _update(t, "kernel")


# ---------------------------------------------------------------------------------- the real operators ----

def test_real_operator_keeps_the_real_part_and_its_layout():
    gen = torch.Generator().manual_seed(1)
    A = torch.randn(2, 5, 4, 3, 3, generator=gen, dtype=torch.float64)
    A = A.transpose(-1, -2).contiguous().transpose(-1, -2)               # column-major matrices
    R = mu.real_operator(A.to(torch.complex128))
    assert R.dtype == torch.float64 and torch.equal(R, A)
    assert R.stride() == A.stride()
    assert R.untyped_storage().nbytes() == A.numel() * 8                 # its own storage, half the complex one


def test_real_operator_returns_a_real_tensor_as_it_is():
    A = torch.randn(3, 2, 2)
    assert mu.real_operator(A) is A


@pytest.mark.parametrize("bad", [1e-30, float("nan")])
def test_real_operator_refuses_a_nonzero_imaginary_part(bad):
    A = torch.randn(3, 2, 2).to(torch.complex64)
    A[1, 0, 1] += 1j * bad
    with pytest.raises(ValueError, match="imaginary"):
        mu.real_operator(A)


# ------------------------------------------------------------------- the torch mode is the engine's code ----

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_torch_mode_gradient_is_the_drift_bit_for_bit(device, ndim, dtype):
    for n, centre in ((1, True), (2, True), (3, False), (6, True), (8, True)):
        t = _case(n, ndim, dtype, device, centre=centre, seed=n)
        ref = _engine_grad(t)
        got = _grad(t, "torch")
        assert torch.equal(got, ref)
        assert got.stride() == ref.stride()
        out = torch.empty_like(ref)
        assert _grad(t, "torch", out=out) is out and torch.equal(out, ref)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_drift_runs_its_gradient_stage_by_mode(device, ndim):
    """:class:`FusedDrift`'s gradient stage: in torch mode its old expressions bit for bit; in kernel mode (CUDA)
    the kernel within the round-off bound, ``W`` stored real where its imaginary part is zero (as the engine's
    kernel is) and kept complex where it is not."""
    dtype = torch.float32
    for n, zero_imag in ((2, False), (3, True)):
        t = _case(n, ndim, dtype, device, seed=40 + n)
        if zero_imag:
            t = dict(t, W=t["W"].real.to(t["W"].dtype))
        ref = _engine_grad(t)
        got = _drift_grad(t)
        assert torch.equal(got, ref) and got.stride() == ref.stride()
        if device == "cuda" and mu.mode_ops_rule(n, ndim, dtype, device)[0] == "kernel":
            drift = FusedDrift(_Capture((t["N"],) + (1,) * (ndim - 1), t["mu_hat"]), t["W"], t["km"], t["centre"],
                               t["dc_mask"], mode_ops="kernel")
            assert drift.W.is_complex() is not zero_imag
            _assert_bound(_drift_grad(t, "kernel"), _ref_grad(t), _mag_grad(t), ndim, dtype)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_torch_mode_update_is_the_step_bit_for_bit(device, ndim, dtype):
    for n in (1, 2, 3, 6, 8):
        t = _case(n, ndim, dtype, device, seed=10 + n, filt=n != 3)
        for noise in (True, False):
            ref = _engine_update(t, noise)
            got = _update(t, "torch", noise=noise)
            assert torch.equal(got, ref)
            out = torch.empty_like(t["h"])
            assert _update(t, "torch", out=out, noise=noise) is out and torch.equal(out, ref)
        # rows sharing one dt: a Python float, as the engine keeps it
        same = dict(t, dt=[0.37] * 2, dt_rows=torch.full((2,), 0.37, dtype=dtype, device=device))
        assert torch.equal(_update(same, "torch", dt=0.37), _engine_update(same, True, dt=0.37))


@pytest.mark.parametrize("device", _devices())
def test_torch_mode_predictor_is_the_step_bit_for_bit(device):
    """The predictor of the midpoint step: no noise, its own operators and ``frac * dt``."""
    for ndim in (2, 3):
        t = _case(2, ndim, torch.float32, device, seed=3)
        frac = 0.5
        fdt = [frac * d for d in t["dt"]]
        fdt_rows = torch.tensor(fdt, dtype=torch.float32, device=device)
        flux_only = t["fh"][:, :, :ndim]
        got = mu.imex_update(t["h"], flux_only, t["km"], None, None, t["dc_mask"], t["MH"], t["A_inv"], fdt_rows,
                             None, "torch", noise=False)
        ref = _engine_update(dict(t, fh=flux_only), False, dt=fdt_rows.view(2, *(1,) * (ndim + 2)))
        assert torch.equal(got, ref)


@pytest.mark.parametrize("device", _devices())
def test_torch_mode_accepts_real_operators(device):
    """Operators stored real (as kernel mode keeps them) give the complex ones' result in torch mode."""
    t = _case(2, 3, torch.float32, device, seed=4)
    real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]), W=mu.real_operator(
        t["W"].real.to(t["W"].dtype)))
    cplx = dict(t, W=real["W"].to(t["W"].dtype))
    assert torch.equal(_update(real, "torch"), _update(t, "torch"))
    assert torch.equal(_grad(real, "torch"), _grad(cplx, "torch"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_torch_mode_is_within_the_round_off_bound(dtype):
    """The bound itself, checked on the CPU: the engine's own expressions meet it."""
    for ndim in (2, 3):
        for n in (1, 2, 3, 6, 8):
            t = _case(n, ndim, dtype, "cpu", seed=20 + n, kappa=1e3)
            _assert_bound(_grad(t, "torch"), _ref_grad(t), _mag_grad(t), ndim, dtype)
            for noise in (True, False):
                _assert_bound(_update(t, "torch", noise=noise), _ref_update(t, noise), _mag_update(t, noise),
                              ndim, dtype)


def test_the_bound_sees_a_transposed_operator():
    """Negative control: ``A_inv`` read transposed exceeds the bound."""
    t = _case(2, 3, torch.float64, "cpu", seed=5)
    wrong = _update(dict(t, A_inv=t["A_inv"].transpose(-1, -2)), "torch")
    assert _exceeds_bound(wrong, _ref_update(t), _mag_update(t, True), 3, torch.float64)


def test_the_bound_sees_a_swapped_dt():
    """Negative control: each row's ``dt`` matters; the rows' values swapped exceed the bound."""
    t = _case(2, 3, torch.float64, "cpu", seed=6)
    wrong = _update(t, "torch", dt=t["dt_rows"].flip(0))
    assert _exceeds_bound(wrong, _ref_update(t), _mag_update(t, True), 3, torch.float64)


# ------------------------------------------------------------------------------------------ the kernels ----

@pytest.mark.parametrize("kappa", [10.0, 1e3])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", list(range(1, 9)))
def test_kernels_are_within_the_round_off_bound(n, dtype, ndim, kappa):
    """Every species count the kernels take; real operators, complex ones with a zero imaginary part (as the
    engine keeps them) and complex ones with a nonzero imaginary part."""
    dev = _gpu()
    assert n <= mu.MODE_KERNEL_MAX_N[dtype]
    for variant, kw in enumerate([dict(), dict(centre=False, w_real=True, filt=False)]):
        t = _case(n, ndim, dtype, dev, kappa=kappa, seed=100 * n + variant, **kw)
        _assert_bound(_grad(t, "kernel"), _ref_grad(t), _mag_grad(t), ndim, dtype)
        real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
        imag = dict(t, MH=t["MH"] + 0.3j * t["MH"].real.flip(-1), A_inv=t["A_inv"] * (1.0 + 0.2j))
        for noise in (True, False):
            ref, mag = _ref_update(t, noise), _mag_update(t, noise)
            _assert_bound(_update(real, "kernel", noise=noise), ref, mag, ndim, dtype)
            _assert_bound(_update(t, "kernel", noise=noise), ref, mag, ndim, dtype)    # complex operators
            _assert_bound(_update(imag, "kernel", noise=noise), _ref_update(imag, noise), _mag_update(imag, noise),
                          ndim, dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kernels_against_the_torch_mode(dtype):
    """Kernel and torch mode on the same inputs: within the bound of each other's reference (round-off)."""
    dev = _gpu()
    for ndim in (2, 3):
        t = _case(2, ndim, dtype, dev, seed=7)
        real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
        g_k, g_t = _grad(t, "kernel"), _grad(t, "torch")
        _assert_bound(g_k, g_t.to(torch.complex128), _mag_grad(t), ndim, dtype, factor=2.0)
        u_k, u_t = _update(real, "kernel"), _update(t, "torch")
        _assert_bound(u_k, u_t.to(torch.complex128), _mag_update(t, True), ndim, dtype, factor=2.0)


def test_kernel_rows_read_their_own_dt():
    """B = 2 with different ``dt``: the kernel's rows meet the bound, and the rows' dt swapped do not."""
    dev = _gpu()
    t = _case(2, 3, torch.float64, dev, seed=8)
    real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
    ref, mag = _ref_update(t), _mag_update(t, True)
    _assert_bound(_update(real, "kernel"), ref, mag, 3, torch.float64)
    assert _exceeds_bound(_update(real, "kernel", dt=t["dt_rows"].flip(0)), ref, mag, 3, torch.float64)


def test_kernel_reads_a_float_dt_as_rows_of_that_value():
    dev = _gpu()
    for dtype in (torch.float32, torch.float64):
        t = _case(3, 3, dtype, dev, seed=9)
        rows = torch.full((2,), 0.37, dtype=dtype, device=dev)
        assert torch.equal(_update(t, "kernel", dt=0.37), _update(t, "kernel", dt=rows))
        assert torch.equal(_update(t, "kernel", dt=0.37, noise=False), _update(t, "kernel", dt=rows, noise=False))


def test_kernel_k0_mode():
    """At ``k = 0`` the centre is taken off the state before the kernel term, and the noise divergence is zero:
    the noise channels' values there do not reach the output, and a mask without ``k = 0`` (a slab rank that
    does not hold it) applies neither rule."""
    dev = _gpu()
    for ndim in (2, 3):
        for dtype in (torch.float32, torch.float64):
            t = _case(2, ndim, dtype, dev, seed=11)
            k0 = (slice(None), slice(None)) + (0,) * ndim
            _assert_bound(_grad(t, "kernel")[k0 + ()], _ref_grad(t)[k0], _mag_grad(t)[k0], 0, dtype)
            fh2 = t["fh"].clone()
            k1 = (slice(None), slice(None)) + (1,) + (0,) * (ndim - 1)
            noise_ch = (slice(None), slice(None), slice(ndim, None))
            fh2[noise_ch + (0,) * ndim] = 123.0 + 45.0j
            fh2[noise_ch + (1,) + (0,) * (ndim - 1)] = 123.0 + 45.0j
            a, b = _update(t, "kernel"), _update(t, "kernel", fh=fh2)
            assert torch.equal(a[k0], b[k0])
            assert not torch.equal(a[k1], b[k1])
            no_dc = torch.zeros_like(t["dc_mask"])
            for fn, ref, mag in ((_grad, _ref_grad(dict(t, dc_mask=no_dc)), _mag_grad(dict(t, dc_mask=no_dc))),
                                 (_update, _ref_update(t, dc_mask=no_dc), _mag_update(dict(t, dc_mask=no_dc), True))):
                _assert_bound(fn(t, "kernel", dc_mask=no_dc), ref, mag, ndim, dtype)
            assert not torch.equal(_grad(t, "kernel", dc_mask=no_dc)[k0], _grad(t, "kernel")[k0])


def test_kernel_predictor():
    """The predictor's call: flux channels only, no noise, its operators and ``frac * dt``."""
    dev = _gpu()
    for ndim in (2, 3):
        for dtype in (torch.float32, torch.float64):
            t = _case(2, ndim, dtype, dev, seed=12)
            fdt = [0.5 * d for d in t["dt"]]
            fdt_rows = torch.tensor(fdt, dtype=dtype, device=dev)
            flux_only = t["fh"][:, :, :ndim]
            MH_c, A_c = 0.5 * t["MH"], 0.8 * t["A_inv"]
            MH_pred, A_pred = mu.real_operator(MH_c), mu.real_operator(A_c)
            got = mu.imex_update(t["h"], flux_only, t["km"], None, None, t["dc_mask"], MH_pred, A_pred, fdt_rows,
                                 None, "kernel", noise=False)
            ta = dict(t, fh=flux_only, MH=MH_c, A_inv=A_c, dt=fdt)
            _assert_bound(got, _ref_update(ta, noise=False), _mag_update(ta, False), ndim, dtype)
            full = _update(dict(t, MH=MH_pred, A_inv=A_pred), "kernel", noise=False, dt=fdt_rows)
            assert torch.equal(got, full)                    # extra channels of fh are not read


def _strided_like(x, extra_dim=None):
    """``x``'s values in a tensor with other strides: a slice of a larger buffer, laid out channel-last."""
    perm = list(range(x.dim()))
    perm = [0] + perm[2:] + [1]
    big_shape = [x.shape[p] for p in perm]
    big_shape[-1] += 1
    big = torch.zeros(big_shape, dtype=x.dtype, device=x.device)
    inv = [perm.index(d) for d in range(x.dim())]
    view = big[..., :x.shape[1]].permute(*inv)
    view.copy_(x)
    assert not view.is_contiguous()
    return view


def test_kernels_take_any_strides_bit_for_bit():
    """Inputs and outputs with other strides (slices of larger buffers, channel-last layouts, operators
    row-major, wavenumbers broadcast with zero strides) give the contiguous inputs' result bit for bit."""
    dev = _gpu()
    for ndim in (2, 3):
        for dtype in (torch.float32, torch.float64):
            t = _case(3, ndim, dtype, dev, seed=13)
            B, n = t["h"].shape[:2]
            half = t["h"].shape[2:]
            real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
            g0, u0 = _grad(t, "kernel"), _update(real, "kernel")
            big_fh = torch.zeros((B, n, 2 * ndim + 2) + tuple(half), dtype=t["fh"].dtype, device=dev)
            big_fh[:, :, 1:2 * ndim + 1] = t["fh"]
            # one wavenumber axis broadcast (zero strides) with the same values
            km_b = [t["km"][0][:, :, :1].expand_as(t["km"][0])] + t["km"][1:]
            t_km = dict(t, km=[k.contiguous() for k in km_b])
            s = dict(t, mu_hat=_strided_like(t["mu_hat"]), h=_strided_like(t["h"]),
                     W=t["W"].transpose(-1, -2).contiguous().transpose(-1, -2), km=km_b,
                     fh=big_fh[:, :, 1:2 * ndim + 1],
                     MH=real["MH"].contiguous(), A_inv=real["A_inv"].contiguous())
            assert torch.equal(_grad(s, "kernel"), _grad(t_km, "kernel"))
            out_big = torch.zeros((B, n, ndim + 1) + tuple(half), dtype=t["h"].dtype, device=dev)
            out = out_big[:, :, 1:]
            assert _grad(t, "kernel", out=out) is out and torch.equal(out, g0)
            assert torch.equal(_update(s, "kernel", km=t["km"]), u0)
            out_u = _strided_like(torch.zeros_like(t["h"]))
            assert _update(real, "kernel", out=out_u) is out_u and torch.equal(out_u, u0)
            # out may be the state itself
            h2 = t["h"].clone()
            assert torch.equal(_update(real, "kernel", out=h2, h=h2), u0)


def test_kernel_refuses_a_conjugate_view_and_reads_no_mask_without_a_centre():
    dev = _gpu()
    t = _case(2, 3, torch.float32, dev, seed=16, centre=False)
    with pytest.raises(ValueError, match="lazily conjugated"):
        _update(t, "kernel", h=t["h"].conj())
    with pytest.raises(ValueError, match="lazily conjugated"):
        _grad(t, "kernel", mu_hat=t["mu_hat"].conj())
    assert torch.equal(_grad(t, "kernel", dc_mask=None), _grad(t, "kernel"))


@pytest.mark.parametrize("ndim", [2, 3])
def test_kernel_64bit_mode_index_bit_for_bit(ndim, monkeypatch):
    """The 64-bit decomposition of the mode index (taken above ``_IDX32_MAX`` modes) gives the 32-bit one's bits."""
    dev = _gpu()
    t = _case(3, ndim, torch.float32, dev, seed=17)
    real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
    g32, u32, p32 = _grad(t, "kernel"), _update(real, "kernel"), _update(t, "kernel", noise=False)
    monkeypatch.setattr(mu, "_IDX32_MAX", 0)
    monkeypatch.setattr(mu, "_functions", {})
    assert "<= 0ULL" in mu._grad_source(3, ndim, torch.float32, True)
    assert torch.equal(_grad(t, "kernel"), g32)
    assert torch.equal(_update(real, "kernel"), u32)
    assert torch.equal(_update(t, "kernel", noise=False), p32)


def test_kernel_offsets_beyond_32_bits_bit_for_bit():
    """Species strides above 2^31 - 1 elements (17 GB of complex64 storage in one buffer), read and written in
    place, give the contiguous inputs' bits."""
    dev = _gpu()
    free, _ = torch.cuda.mem_get_info()
    if free < 24 * 2 ** 30:
        pytest.skip("needs 24 GB of free GPU memory")
    t = _case(2, 2, torch.float32, dev, seed=18, B=1)
    real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
    g0, u0 = _grad(t, "kernel"), _update(real, "kernel")
    half = tuple(t["h"].shape[2:])
    m = math.prod(half)
    big = 2 ** 31 + 7
    store = torch.empty(big + 10 * m, dtype=torch.complex64, device=dev)
    try:
        def view(shape, offset):                       # (1, n[, k], *half): species stride above 2^31
            return store.as_strided(shape, (0, big) + ((m,) if len(shape) == 5 else ()) + (half[1], 1), offset)
        h_b, mu_b, fh_b = view(t["h"].shape, 0), view(t["mu_hat"].shape, 2 * m), view(t["fh"].shape, 4 * m)
        out_g = view((1, 2, 2) + half, 8 * m)
        h_b.copy_(t["h"])
        mu_b.copy_(t["mu_hat"])
        fh_b.copy_(t["fh"])
        assert torch.equal(_grad(dict(t, h=h_b, mu_hat=mu_b), "kernel"), g0)
        _grad(dict(t, h=h_b, mu_hat=mu_b), "kernel", out=out_g)
        assert torch.equal(out_g, g0)
        assert torch.equal(_update(dict(real, h=h_b, fh=fh_b), "kernel"), u0)
    finally:
        del store
        torch.cuda.empty_cache()


def test_kernel_operators_complex_or_real_agree_bit_for_bit():
    """A zero imaginary part changes nothing: the real operators' result equals the complex ones'."""
    dev = _gpu()
    for dtype in (torch.float32, torch.float64):
        t = _case(2, 3, dtype, dev, seed=14, w_real=True)
        real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
        assert torch.equal(_update(real, "kernel"), _update(t, "kernel"))
        assert torch.equal(_grad(t, "kernel"), _grad(dict(t, W=t["W"].to(t["h"].dtype)), "kernel"))


def test_kernels_capture_in_a_cuda_graph_without_a_host_sync():
    """Both kernels are captured with torch's sync debug mode set to raise and replay what they compute
    eagerly, reading their inputs at each replay."""
    from aipf.rollout.speedup import _host_syncs_raise
    dev = _gpu()
    t = _case(2, 3, torch.float32, dev, seed=15)
    real = dict(t, MH=mu.real_operator(t["MH"]), A_inv=mu.real_operator(t["A_inv"]))
    gout = torch.empty((2, 2, 3) + t["h"].shape[2:], dtype=t["h"].dtype, device=dev)
    uout = torch.empty_like(t["h"])
    side = torch.cuda.Stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        _grad(t, "kernel", out=gout)
        _update(real, "kernel", out=uout)
        _update(real, "kernel", out=uout, noise=False, dt=0.2)
    torch.cuda.current_stream(dev).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with _host_syncs_raise():
            _grad(t, "kernel", out=gout)
            _update(real, "kernel", out=uout)
    t["h"].mul_(1.5)
    t["fh"].mul_(0.5)
    t["dt_rows"].mul_(2.0)
    graph.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(gout, _grad(t, "kernel"))
    assert torch.equal(uout, _update(real, "kernel"))


def test_kernels_do_not_spill_up_to_the_largest_n():
    dev = _gpu()
    for dtype in (torch.float32, torch.float64):
        for n in range(1, mu.MODE_KERNEL_MAX_N[dtype] + 1):
            for ndim in (2, 3):
                regs = mu.kernel_registers(n, ndim, dtype, dev)
                for name, r in regs.items():
                    assert r["local_bytes"] == 0, (n, ndim, dtype, name, r)
