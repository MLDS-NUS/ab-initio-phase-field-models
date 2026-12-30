"""The opt-in changes to the frozen operator and to what is kept after a step, in ``rollout_imex`` and in
``rollout_imex_diff``.

``stabiliser_hessian``: the ``H`` of ``A = I + dt k^2 M_s H`` without its negative eigenvalues, so that no eigenvalue of
``A`` can approach zero. Off, every option is today's code path; on a state it has no work on, it changes no bit."""
from __future__ import annotations

import math

import pytest
import torch

from aipf.rollout import rollout_imex, rollout_imex_diff
from aipf.rollout import imex
from aipf.rollout.imex import psd_correction
from test_rollout_imex_diff import (BOXES, CUDA, GRIDS, KB, SCHEME, _box, _close, _model, _problem, _share_hessian,
                                    _start, _worst_error)
from toy_ndim_model import NdimToyModel

PSD = ("psd_local", "psd_total")


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class LinearToy(NdimToyModel):
    """``f = a rho^2 / 2`` and ``W = kappa k^2`` in two dimensions, with a constant coupled mobility: the drift is
    ``-k^2 M (a + kappa k^2) rho``, and ``H = (a + kappa k^2) I``."""

    def __init__(self, a, kappa=0.5):
        super().__init__(GRIDS[2], 2, nyquist_mask=False, kappa=kappa, kB=KB, linear_a=a)
        self.f_local.mu_pointwise_diff = self.f_local.mu_pointwise          # a closed form: it keeps rho's graph


def _linear(a, kappa=0.5):
    model = LinearToy(a, kappa).double().eval()
    with torch.no_grad():                                                   # exact, not through float32
        model.f_local.a.fill_(a)
        model.kernel.kappa_raw.fill_(math.log(math.expm1(kappa)))
        model.mobility_raw.fill_(0.3)                                       # the species' fluxes are coupled
    return model


def _wave(model, mode, vector, amplitude=1e-3):
    """A uniform state plus one cosine, ``vector`` over the species, at the mode ``(i, j)``."""
    h = torch.zeros(1, 2, 12, 6, dtype=torch.complex128)
    h[0, :, 0, 0] = 0.5
    h[(0, slice(None), *mode)] = amplitude * vector.to(torch.complex128)
    return h


def _k2(mode):
    return sum((2.0 * math.pi * m / L) ** 2 for m, L in zip(mode, BOXES[2]))


def _both(model, h, box, dt, steps, **kw):
    """The two rollouts of one field, the same bit for bit; returns the states and the log."""
    logs = [], []
    a = rollout_imex(model, h, box, 1.0, dt, steps, stabiliser_log=logs[0], **SCHEME, **kw)
    with torch.no_grad():
        b = rollout_imex_diff(model, h, box[None], 1.0, dt, steps, kB=KB, stabiliser_log=logs[1], **kw)
    if bool(torch.isfinite(a.abs()).all()):
        assert torch.equal(a, b.states[:, 0].cpu())
    assert [{"row": 0, **e} for e in logs[0]] == logs[1]
    return a, logs[0]


# ---------------------------------------------------------------------------
# stabiliser_hessian
# ---------------------------------------------------------------------------

def test_the_correction_sets_the_negative_eigenvalues_to_zero():
    g = torch.Generator().manual_seed(1)
    H = torch.randn(50, 7, 4, 4, dtype=torch.float64, generator=g)
    H = H + H.transpose(-1, -2)
    H[:, 0] = H[:, 0] @ H[:, 0]                                          # positive definite: nothing to do
    H[3, 1] = float("nan")
    for dtype, tol in ((torch.float64, 1e-13), (torch.float32, 1e-6)):
        X = H.to(dtype)
        C, clipped, lowest = psd_correction(X)
        assert C.dtype == dtype and lowest.dtype == torch.float64
        assert not clipped[:, 0].any() and not C[:, 0].any() and torch.equal((X + C)[:, 0], X[:, 0])
        assert torch.isnan(lowest[3, 1]) and not clipped[3, 1] and not C[3, 1].any()
        ok = torch.isfinite(H).flatten(-2).all(-1)
        lam, V = torch.linalg.eigh(X[ok].double())
        assert torch.equal(clipped[ok], lam[:, 0] < 0)
        _close(lowest[ok], lam[:, 0], 1e-12)
        _close((X + C)[ok].double(), (V * lam.clamp(min=0)[:, None]) @ V.transpose(-1, -2), tol)


def test_a_semi_definite_matrix_is_left_as_it_is():
    v = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64) / 7.0
    H = torch.stack([torch.outer(v, v), torch.zeros(3, 3, dtype=torch.float64)])
    C, clipped, _ = psd_correction(H)                                     # eigenvalues zero to round-off
    assert not clipped.any() and torch.equal(H + C, H)


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("ndim, n", [(2, 2), (2, 6), (3, 3)])
def test_on_a_convex_state_the_options_change_no_bit(ndim, n, fp64, device, monkeypatch):
    if device == "cuda":
        _share_hessian(monkeypatch)
    model = _model(ndim, n, fp64, device)
    with torch.no_grad():                                     # a kernel small beside the ideal gas's curvature
        for p in model.kernel.parameters():
            p.mul_(0.2)
    h, box = _start(model, fp64=fp64, device=device), _box(ndim, fp64)
    want, log = _both(model, h, box, 0.02, 5, m_stab="bound", refresh_every=2)
    assert set(log[0]) == {"step", "source", "r_raw", "r_used", "margin", "cell", "ratio_min", "ratio_mean",
                           "ratio_max", "cond", "floored", "ratio_after"}
    monkeypatch.setattr(imex, "_check_kernel_psd", lambda W: None)        # this kernel has negative eigenvalues
    monkeypatch.setattr("aipf.rollout.imex_diff._check_kernel_psd", lambda W: None)
    for option in PSD:
        got, log = _both(model, h, box, 0.02, 5, m_stab="bound", refresh_every=2, stabiliser_hessian=option)
        assert torch.equal(got, want), option
        assert [e["n_clipped"] for e in log] == [0, 0, 0] and min(e["min_eig"] for e in log) > 0.0


@pytest.mark.parametrize("option", PSD)
def test_a_resonance_is_removed(option, monkeypatch):
    """One mode with ``dt k^2 lambda(M_s H) = -1 + 1e-4``: its increment is amplified by ``1e4``."""
    mode = (1, 1)
    model = _linear(-2.0)
    M = model.mobility_matrix().detach()
    lam, V = torch.linalg.eigh(M)
    curvature = -2.0 + 0.5 * _k2(mode)
    dt = (-1.0 + 1e-4) / (_k2(mode) * float(lam[1]) * curvature)
    h = _wave(model, mode, V[:, 1])
    drift = -_k2(mode) * float(lam[1]) * curvature * h[(0, slice(None), *mode)]
    at = (1, slice(None), *mode)
    states, _ = _both(model, h, _box(2), dt, 1, m_stab="mean")
    gain = (states[at] - states[(0, *at[1:])]) / (dt * drift)
    assert gain.real.tolist() == pytest.approx([1e4, 1e4], rel=1e-6)

    seen = []
    real = imex._operators
    monkeypatch.setattr(imex, "_operators", lambda *a: seen.append(real(*a)) or seen[-1])
    states, log = _both(model, h, _box(2), dt, 1, m_stab="mean", stabiliser_hessian=option)
    gain = (states[at] - states[(0, *at[1:])]) / (dt * drift)
    A = torch.eye(2, dtype=torch.float64) + seen[0][1].real
    assert float(torch.linalg.eigvals(A).real.min()) >= 1.0 - 1e-12
    # psd_local keeps kappa k^2 where psd_total has nothing left
    left = 0.0 if option == "psd_total" else 0.5 * _k2(mode)
    assert gain.real.tolist() == pytest.approx([1.0 / (1.0 + dt * _k2(mode) * float(lam[1]) * left)] * 2, rel=1e-9)
    k2 = model.ops.k2(_box(2)[None]).double()[0, 0]
    assert log[0]["min_eig"] == pytest.approx(-2.0) and log[0]["n_clipped"] == (
        1 if option == "psd_local" else int((-2.0 + 0.5 * k2 < 0).sum()))


@pytest.mark.parametrize("option", (None,) + PSD)
def test_a_state_without_drift_stays(option):
    mode = (1, 1)
    model = _linear(-0.5 * _k2(mode))                                    # a + kappa k^2 = 0 at this mode
    h = _wave(model, mode, torch.tensor([1.0, -0.4]), amplitude=0.1)
    states, _ = _both(model, h, _box(2), 0.5, 20, m_stab="bound", stabiliser_hessian=option)
    _close(states[-1:], h, 1e-13)


def test_a_kernel_with_a_negative_eigenvalue_needs_psd_total():
    model = _linear(1.0)
    real = model.kernel.w_hat
    model.kernel.w_hat = lambda k, **kw: real(k, **kw) - 0.1 * torch.exp(-k * k)[..., None, None] * torch.ones(2, 2)
    h = _wave(model, (1, 1), torch.tensor([1.0, 0.0]))
    kw = dict(m_stab="mean")
    with pytest.raises(ValueError, match="'psd_total'"):
        rollout_imex(model, h, _box(2), 1.0, 0.1, 1, stabiliser_hessian="psd_local", **kw, **SCHEME)
    with pytest.raises(ValueError, match="'psd_total'"):
        rollout_imex_diff(model, h, _box(2)[None], 1.0, 0.1, 1, kB=KB, stabiliser_hessian="psd_local", **kw)
    _both(model, h, _box(2), 0.1, 1, stabiliser_hessian="psd_total", **kw)
    # a kernel negative only beyond the first box's wavenumbers
    k_max = float(model.ops.k2(_box(2)[None]).max().sqrt())
    model.kernel.w_hat = lambda k, **kw: real(k, **kw) * torch.where(k > 1.02 * k_max, -1.0, 1.0)[..., None, None]
    path = _box(2)[None, None] * torch.tensor([1.0, 0.95, 1.0], dtype=torch.float64)[None, :, None]
    rollout_imex_diff(model, h, _box(2)[None], 1.0, 0.1, 3, kB=KB, stabiliser_hessian="psd_local", **kw)
    with pytest.raises(ValueError, match="'psd_total'"):
        rollout_imex_diff(model, h, path, 1.0, 0.1, 3, kB=KB, stabiliser_hessian="psd_local", **kw)


@pytest.mark.parametrize("value", ["psd", True, "none"])
def test_an_unknown_stabiliser_hessian_is_refused(value):
    model = _linear(1.0)
    h = _wave(model, (1, 1), torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError, match="stabiliser_hessian"):
        rollout_imex(model, h, _box(2), 1.0, 0.1, 1, m_stab="mean", stabiliser_hessian=value, **SCHEME)
    with pytest.raises(ValueError, match="stabiliser_hessian"):
        rollout_imex_diff(model, h, _box(2)[None], 1.0, 0.1, 1, kB=KB, m_stab="mean", stabiliser_hessian=value)


def _unstable(problem):
    """The gradient problem of ``test_rollout_imex_diff`` on a model whose ``Hess f_loc`` has a negative eigenvalue."""
    model, h, loss = problem
    fn, diff = model.f_local.f_pointwise, model.f_local.mu_pointwise_diff
    model.f_local.f_pointwise = lambda rho, kBT: fn(rho, kBT) - 2.0 * (rho ** 2).sum(-1)
    model.f_local.mu_pointwise = lambda rho, kBT: diff(rho, kBT) - 4.0 * rho
    model.f_local.mu_pointwise_diff = model.f_local.mu_pointwise
    return model, h, loss


@pytest.mark.parametrize("option", PSD)
def test_the_gradient_with_a_clipped_hessian(option, monkeypatch):
    monkeypatch.setattr("aipf.rollout.imex_diff._check_kernel_psd", lambda W: None)
    model, h, loss = _unstable(_problem(2, 3))
    log = []
    out = loss(h, stabiliser_hessian=option, stabiliser_log=log, record_stabiliser=True)[1]
    assert len(log) == 8 and all(e["n_clipped"] > 0 and e["min_eig"] < -0.1 for e in log)
    assert out.stabiliser.correction.shape == ((4, 2, 3, 3) if option == "psd_local" else (4, 2, 12, 6, 3, 3))
    errors = _worst_error(model, h, loss, stabiliser_hessian=option)
    assert max(errors.values()) < 1e-6, errors
    again = loss(h, stabiliser_hessian=option, frozen_stabiliser=out.stabiliser)[1]
    assert torch.equal(again.states, out.states)
    grads = []
    for checkpoint in (False, True):
        start = h.clone().requires_grad_(True)
        value, run = loss(start, stabiliser_hessian=option, checkpoint=checkpoint)
        value.backward()
        assert torch.equal(run.states, out.states)
        grads.append(start.grad)
    _close(grads[1], grads[0], 1e-13)


def test_a_record_must_fit_the_option():
    model, h, loss = _problem(2, 2)
    plain = loss(h, record_stabiliser=True)[1].stabiliser
    total = loss(h, record_stabiliser=True, stabiliser_hessian="psd_total")[1].stabiliser
    for record, option in ((plain, "psd_total"), (total, None)):
        with pytest.raises(ValueError, match="correction"):
            loss(h, frozen_stabiliser=record, stabiliser_hessian=option)


def test_the_rows_of_a_batch_are_clipped_one_by_one(monkeypatch):
    """Rows of different temperature, one of them convex; a changing box, and a row that ends early."""
    monkeypatch.setattr("aipf.rollout.imex_diff._check_kernel_psd", lambda W: None)
    model, h, _ = _unstable(_problem(2, 3))
    h = torch.cat([h, h[:1]])
    T, steps = [0.8, 6.0, 1.2], [5, 5, 2]
    path = _box(2) * torch.linspace(1.0, 1.1, 5, dtype=torch.float64)[None, :, None].expand(3, 5, 2)
    for option in PSD:
        def run(rows):
            log = []
            with torch.no_grad():
                out = rollout_imex_diff(model, h[rows], path[rows], [T[b] for b in rows], 0.03, 5, kB=KB,
                                        m_stab="bound", refresh_every=2, row_steps=[steps[b] for b in rows],
                                        stabiliser_hessian=option, stabiliser_log=log)
            return out.states, log
        states, log = run([0, 1, 2])
        assert {e["row"]: e["n_clipped"] > 0 for e in log} == {0: True, 1: False, 2: True}
        for b in range(3):
            alone, one = run([b])
            _close(states[:, b], alone[:, 0], 1e-12)
            mine = [e for e in log if e["row"] == b]
            assert [(e["step"], e["n_clipped"]) for e in mine] == [(e["step"], e["n_clipped"]) for e in one]
            assert [e["min_eig"] for e in mine] == pytest.approx([e["min_eig"] for e in one], rel=1e-10)
