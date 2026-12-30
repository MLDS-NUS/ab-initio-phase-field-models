"""The opt-in changes to the frozen operator and to what is kept after a step, in ``rollout_imex`` and in
``rollout_imex_diff``.

``stabiliser_hessian``: the ``H`` of ``A = I + dt k^2 M_s H`` without its negative eigenvalues, so that no eigenvalue of
``A`` can approach zero. ``bound_present``: a ratio of its own for the species that are present, so that an absent one
does not slow them down, and ``bound_block_factor``, the number that makes it a bound again. ``keep_modes`` and
``state_floor``: the modes and the lowest density kept after every step. On a state where an option has nothing to do
it changes no bit."""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg
import torch

from aipf.rollout import rollout_imex, rollout_imex_diff
from aipf.rollout import imex, imex_diff
from aipf.rollout.imex import _bound_stabiliser, psd_correction
from aipf.solve import project_state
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
    for checkpoint in (False, True):
        with pytest.raises(ValueError, match="'psd_total'"):
            rollout_imex_diff(model, h.clone().requires_grad_(True), path, 1.0, 0.1, 3, kB=KB,
                              stabiliser_hessian="psd_local", checkpoint=checkpoint, **kw)
    # negative only below them, which a growing box reaches; not after the row's end
    k_min = float(model.ops.k2(_box(2)[None]).flatten().sort().values[1].sqrt())
    model.kernel.w_hat = lambda k, **kw: real(k, **kw) * torch.where(k < 0.98 * k_min, -1.0, 1.0)[..., None, None]
    path = _box(2)[None, None] * torch.tensor([1.0, 1.0, 1.1], dtype=torch.float64)[None, :, None]
    with pytest.raises(ValueError, match="'psd_total'"):
        rollout_imex_diff(model, h, path, 1.0, 0.1, 3, kB=KB, stabiliser_hessian="psd_local", **kw)
    rollout_imex_diff(model, h, path, 1.0, 0.1, 3, kB=KB, stabiliser_hessian="psd_local", row_steps=[2], **kw)
    two = torch.cat([path[:, :1].expand(1, 3, 2), path])                  # in the second row alone
    with pytest.raises(ValueError, match="'psd_total'"):
        rollout_imex_diff(model, torch.cat([h, h]), two, 1.0, 0.1, 3, kB=KB, stabiliser_hessian="psd_local", **kw)


@pytest.mark.parametrize("option", PSD)
def test_the_correction_follows_the_density_scale(option, monkeypatch):
    """``Hess f_loc`` is read at ``s rho_bar``: a run is one-step calls, each with its own scale."""
    monkeypatch.setattr("aipf.rollout.imex_diff._check_kernel_psd", lambda W: None)
    model, h, _ = _unstable(_problem(2, 3))
    s = torch.tensor([[1.0, 1.0, 1.3, 0.8], [1.0, 1.2, 1.2, 1.2]], dtype=torch.float64)
    kw = dict(kB=KB, m_stab="bound", refresh_every=1, stabiliser_hessian=option)
    with torch.no_grad():
        got = rollout_imex_diff(model, h, _box(2).expand(2, 2), 1.0, 0.03, 4, density_scale=s, record_stabiliser=True,
                                **kw)
        for i in range(4):
            one = rollout_imex_diff(model, got.states[i], _box(2).expand(2, 2), 1.0, 0.03, 1, record_stabiliser=True,
                                    density_scale=s[:, i:i + 1], **kw)
            _close(got.states[i + 1], one.states[1], 1e-12)
            _close(got.stabiliser.correction[i], one.stabiliser.correction[0], 1e-12)
    assert float((got.stabiliser.correction[2] - got.stabiliser.correction[1]).abs().max()) > 1e-3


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


def test_the_growth_limit_is_each_rows_own():
    """Densities of 1e-9, 1 and 1e9, and a scale of 1e9, in one float32 batch: none of these rows has diverged."""
    model = _linear(1.0).float()
    h = _start(model, 4, fp64=False) * torch.tensor([1e-9, 1.0, 1e9, 1.0]).view(4, 1, 1, 1)
    scale = torch.ones(4, 3)
    scale[3] = 1e9
    out = rollout_imex_diff(model, h, _box(2, False).expand(4, 2), 1.0, 0.01, 3, kB=KB, m_stab="mean",
                            density_scale=scale, row_steps=torch.tensor([1, 3, 3, 3]))
    assert out.steps_ok.tolist() == [1, 3, 3, 3] and not out.fail_kind.any()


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


# ---------------------------------------------------------------------------
# bound_present and bound_block_factor
# ---------------------------------------------------------------------------

class Given:
    """A model that answers with the mobilities it is given: ``M_bar`` for one cell, else ``cells``."""

    def __init__(self, M_bar, cells):
        self.M_bar, self.cells = M_bar, cells

    def mobility(self, rho, T):
        M = self.M_bar[None] if rho.shape[-1] == 1 else self.cells
        return M.permute(1, 2, 0)[None, ..., None]


def _bound(M_bar, cells, margin=1.0, present=None, factor=False):
    n = len(M_bar)
    M_s, _, info = _bound_stabiliser(Given(M_bar, cells), torch.zeros(1, n, len(cells), 2), torch.zeros(n), None, n, 2,
                                     margin, None if present is None else torch.tensor(present), factor, True)
    return M_s, info


def _largest(cells, B):
    return max(float(scipy.linalg.eigh(np.asarray(c), np.asarray(B), eigvals_only=True)[-1]) for c in cells)


def test_two_species_by_hand():
    """Species 0 present, coupling 0.8: its own ratio is 1, both species' is 3.80, and one cell is 3.02 ``B``."""
    M_bar = torch.tensor([[1.0, 0.08], [0.08, 0.01]], dtype=torch.float64)
    cell = torch.tensor([[[1.0, 0.0], [0.0, 0.005]]], dtype=torch.float64)
    r_all = (3.0 + math.sqrt(9.0 - 8.0 * 0.36)) / (4.0 * 0.36)            # of 0.36 x^2 - 1.5 x + 0.5 = 0
    s = math.sqrt(r_all)
    B = torch.tensor([[1.0, 0.08 * s], [0.08 * s, 0.01 * r_all]], dtype=torch.float64)
    M_s, info = _bound(M_bar, cell, present=[True, False])
    assert info["r_used"] == pytest.approx(r_all, rel=1e-12) and round(r_all, 2) == 3.80
    assert info["r_present"] == 1.0 and round(info["r_block"], 2) == 3.02 and info["block_factor"] is False
    assert info["r_block"] == pytest.approx(_largest(cell, B), rel=1e-12)
    _close(M_s, B, 1e-13)
    M_f, with_factor = _bound(M_bar, cell, 1.5, present=[True, False], factor=True)
    assert with_factor["r_block"] == info["r_block"] and with_factor["block_factor"] is True
    _close(M_f, 1.5 * info["r_block"] * B, 1e-13)


def _random_mobilities(seed, n=6, absent=2, cells=60, coupled=True):
    """``D^1/2 K D^1/2`` with the last ``absent`` species a thousandth of the others and unequal over the cells.

    ``coupled=False``: the coupling of the two groups has the opposite sign in every second cell, so that it is zero in
    the mean and in no cell.
    """
    g = torch.Generator().manual_seed(seed)
    size = torch.where(torch.arange(n) < n - absent, 1.0, 1e-3).to(torch.float64)
    A = torch.randn(cells + 1, n, n, dtype=torch.float64, generator=g)
    K = A[:1] @ A[:1].transpose(-1, -2) + 0.05 * A[1:] @ A[1:].transpose(-1, -2)
    ripple = 2.0 * torch.rand(cells, n, dtype=torch.float64, generator=g)
    ripple[:, n - absent:] = ripple[:, n - absent:] ** 6
    if not coupled:
        sign = torch.ones(cells, n, dtype=torch.float64)
        sign[1::2, n - absent:] = -1.0
        K = K[0::2].repeat_interleave(2, 0) * sign[:, :, None] * sign[:, None, :]
        ripple = ripple[0::2].repeat_interleave(2, 0)
    d = (size * ripple).sqrt()
    M = d[:, :, None] * K * d[:, None, :]
    return M.mean(0), M, [True] * (n - absent) + [False] * absent


@pytest.mark.parametrize("coupled", [True, False])
def test_the_ratios_are_generalised_eigenvalues_and_the_factor_makes_a_bound(coupled):
    above, slower = 0, 0
    for seed in range(12):
        M_bar, cells, present = _random_mobilities(seed, coupled=coupled)
        p = torch.tensor(present)
        q = int(p.sum())
        plain = _bound(M_bar, cells)[1]
        M_s, info = _bound(M_bar, cells, 1.25, present)
        r_p = max(1.0, _largest(cells[:, :q, :q], M_bar[:q, :q]))
        assert info["r_present"] == pytest.approx(r_p, rel=1e-10) and r_p <= info["r_used"] == plain["r_used"]
        root = torch.tensor([r_p if there else info["r_used"] for there in present], dtype=torch.float64).sqrt()
        B = root[:, None] * M_bar * root[None]
        _close(M_s, 1.25 * B, 1e-10)
        assert info["r_block"] == pytest.approx(max(1.0, _largest(cells, B)), rel=1e-9)
        L = torch.linalg.cholesky(M_bar)
        white = (torch.linalg.solve_triangular(L[:q, :q], M_bar[:q, q:], upper=False), M_bar[q:, q:])
        c = math.sqrt(float(scipy.linalg.eigh(white[0].T @ white[0], white[1], eigvals_only=True)[-1]))
        assert info["r_block"] <= 2.0 / (1.0 - c) * (1.0 + 1e-12)
        M_f, with_factor = _bound(M_bar, cells, 1.25, present, factor=True)
        assert with_factor["r_block"] == info["r_block"]
        assert _largest(cells, M_f) <= (1.0 + 1e-9) / 1.25
        assert float(imex.generalised_ratios(M_s, cells).max()) == pytest.approx(_largest(cells, B) / 1.25, rel=1e-9)
        if not coupled:
            assert info["r_block"] <= 2.0 + 1e-12
            _close(M_f[:q, :q], 1.25 * info["r_block"] * r_p * M_bar[:q, :q], 1e-10)
        above += info["r_block"] > 1.01
        slower += info["r_used"] > 1.5 * info["r_present"]
    assert above >= 6 and slower >= 6                                        # the cases are not trivial


def test_an_absent_species_of_exactly_zero_mean_mobility():
    """``M_bar`` is singular: the floored matrix takes its place, in ``B`` as in ``M_s`` without a mask."""
    M_bar, cells, present = _random_mobilities(3, n=3, absent=1)
    M_bar[2], M_bar[:, 2] = 0.0, 0.0
    cells[:, 2, :2], cells[:, :2, 2] = 0.0, 0.0
    M_s, info = _bound(M_bar, cells, 1.0, present, factor=True)
    assert info["floored"] and math.isfinite(info["r_block"]) and bool(torch.isfinite(M_s).all())
    assert info["r_present"] == pytest.approx(max(1.0, _largest(cells[:, :2, :2], M_bar[:2, :2])), rel=1e-10)
    assert _largest(cells, M_s) <= 1.0 + 1e-6


def test_rows_with_masks_of_their_own_are_the_single_rows():
    parts = [_random_mobilities(s, n=4, absent=a) for s, a in ((1, 1), (2, 2), (4, 1), (5, 3))]
    M_bar, cells = torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts])
    masks = [p[2] for p in parts]
    masks[2] = [True] * 4
    M_bar[3, 0, 0] = float("inf")
    for factor in (False, True):
        M_s, ok, info = imex_diff._bound_rows(M_bar, cells, 1.5, torch.tensor(masks), factor, True)
        assert ok.tolist() == [True, True, True, False]
        for b in range(3):
            want, one = _bound(M_bar[b], cells[b], 1.5, masks[b], factor)
            _close(M_s[b], want, 1e-11)
            assert float(info["r_present"][b]) == pytest.approx(one["r_present"], rel=1e-11)
            assert float(info["r_block"][b]) == pytest.approx(one["r_block"], rel=1e-11)
        assert float(info["r_block"][2]) == 1.0 and info["r_present"][2] == info["r_used"][2]


def _with_absent(h, species, mean=3e-5, cell=(3, 4)):
    """The state ``h`` (two dimensions) with one species of tiny mean, most of it in one cell."""
    rho = torch.fft.irfftn(h * 120, s=GRIDS[2], dim=(-2, -1))
    rho[:, species] = 0.1 * mean
    rho[(slice(None), species, *cell)] += 0.9 * mean * 120
    return (torch.fft.rfftn(rho, dim=(-2, -1)) / 120).to(h.dtype)


@pytest.mark.parametrize("fp64", [False, True])
def test_a_mask_of_all_species_changes_no_bit(fp64):
    model = _model(2, 3, fp64)
    h, box = _with_absent(_start(model, fp64=fp64), 2), _box(2, fp64)
    kw = dict(m_stab="bound", refresh_every=2, bound_margin=1.2)
    want, log = _both(model, h, box, 0.02, 5, **kw)
    for factor in (False, True):
        got, more = _both(model, h, box, 0.02, 5, bound_present=torch.ones(3, dtype=torch.bool),
                          bound_block_factor=factor, **kw)
        assert torch.equal(got, want)
        assert more == [{**e, "r_present": e["r_used"], "r_block": 1.0, "block_factor": factor} for e in log]


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("fp64", [False, True])
def test_an_absent_species_no_longer_slows_the_present_ones(fp64, device, monkeypatch):
    if device == "cuda":
        _share_hessian(monkeypatch)
    model = _model(2, 3, fp64, device)
    h = _with_absent(_start(model, fp64=fp64, device=device), 2)
    kw = dict(m_stab="bound", refresh_every=1)
    present = torch.tensor([True, True, False])

    def moved(states):
        return float((states[1] - states[0])[:2].abs().square().sum().sqrt())

    dt = 5.0                                                             # stiff: the step is set by M_s
    one = _both(model, h, _box(2, fp64), dt, 1, **kw)[0]
    apart, log = _both(model, h, _box(2, fp64), dt, 1, bound_present=present, **kw)
    bound, log_f = _both(model, h, _box(2, fp64), dt, 1, bound_present=present, bound_block_factor=True, **kw)
    assert log[0]["r_used"] > 20.0 and log[0]["r_present"] < 3.0
    assert moved(apart) > 5.0 * moved(one) and moved(one) < moved(bound) <= moved(apart)
    assert log[0]["r_block"] == log_f[0]["r_block"] >= 1.0
    tol = 1e-9 if fp64 else 1e-4
    assert log[0]["ratio_after"] == pytest.approx(log[0]["r_block"], rel=tol) or log[0]["r_block"] == 1.0
    assert log_f[0]["ratio_after"] <= 1.0 + tol


def test_the_factor_is_computed_only_where_it_is_read(monkeypatch):
    asked = []
    real = imex._block_ratios
    spy = lambda *a: asked.append(a[-1]) or real(*a)                        # noqa: E731
    monkeypatch.setattr(imex, "_block_ratios", spy)
    monkeypatch.setattr(imex_diff, "_block_ratios", spy)
    model = _model(2, 3)
    h = _start(model, 2)
    kw = dict(m_stab="bound", bound_present=torch.tensor([True, False, True]))
    for factor, log in ((False, None), (False, []), (True, None)):
        rollout_imex(model, h[:1], _box(2), 1.0, 0.02, 1, bound_block_factor=factor, stabiliser_log=log, **kw,
                     **SCHEME)
        rollout_imex_diff(model, h, _box(2).expand(2, 2), 1.0, 0.02, 1, kB=KB, bound_block_factor=factor,
                          stabiliser_log=log, **kw)
    assert asked == [False] * 2 + [True] * 4


def test_the_gradient_and_the_rows_with_an_absent_species():
    model, h, loss = _problem(2, 3)
    h = h.clone()
    for b, species in ((0, 0), (1, 2)):                  # a small mean with a smooth ripple: the density stays positive
        h[b, species] = 0.0
        h[b, species, 0, 0], h[b, species, 1, 1] = 0.03, 0.012
    kw = dict(bound_present=torch.tensor([[False, True, True], [True, True, False]]), bound_block_factor=True,
              stabiliser_hessian="psd_total")
    errors = _worst_error(model, h, loss, **kw)
    assert max(errors.values()) < 1e-5, errors
    log = []
    loss(h, stabiliser_log=log, **kw)
    assert all(e["r_used"] > 1.2 * e["r_present"] and e["n_clipped"] >= 0 for e in log)
    log = []
    with torch.no_grad():
        both = rollout_imex_diff(model, h, _box(2).expand(2, 2), 1.0, 0.02, 4, kB=KB, m_stab="bound", refresh_every=1,
                                 row_steps=[2, 4], stabiliser_log=log, **kw)
    for b, steps in ((0, 2), (1, 4)):
        want = rollout_imex(model, h[b:b + 1], _box(2), 1.0, 0.02, steps, m_stab="bound", refresh_every=1,
                            **{**kw, "bound_present": kw["bound_present"][b]}, **SCHEME)
        _close(both.states[:steps + 1, b], want, 1e-11)
    assert {tuple(sorted(e)) for e in log} == {tuple(sorted(
        ["step", "row", "source", "r_raw", "r_used", "margin", "cell", "ratio_min", "ratio_mean", "ratio_max", "cond",
         "floored", "ratio_after", "r_present", "r_block", "block_factor", "n_clipped", "min_eig"]))}


@pytest.mark.parametrize("kw, error, message", [
    (dict(m_stab="mean", bound_present=torch.tensor([True, False])), ValueError, "m_stab='bound' only"),
    (dict(bound_block_factor=True), ValueError, "bound_present is None"),
    (dict(bound_block_factor=1, bound_present=torch.tensor([True, False])), TypeError, "bound_block_factor"),
    (dict(bound_present=torch.tensor([1, 0])), TypeError, "bool tensor"),
    (dict(bound_present=[True, False]), TypeError, "bool tensor"),
    (dict(bound_present=torch.ones(3, dtype=torch.bool)), ValueError, "must be"),
    (dict(bound_present=torch.zeros(2, dtype=torch.bool)), ValueError, "no present species"),
])
def test_a_wrong_mask_is_refused(kw, error, message):
    model = _model(2, 2)
    kw = {"m_stab": "bound", **kw}
    with pytest.raises(error, match=message):
        rollout_imex(model, _start(model), _box(2), 1.0, 0.02, 1, **kw, **SCHEME)
    with pytest.raises(error, match=message):
        rollout_imex_diff(model, _start(model, 2), _box(2).expand(2, 2), 1.0, 0.02, 1, kB=KB, **kw)


# ---------------------------------------------------------------------------
# keep_modes and state_floor
# ---------------------------------------------------------------------------

FLOOR = 0.3                                     # the start states of _start reach 0.25 to 0.26
HEADROOM = {**SCHEME, "state_clamp": FLOOR, "mass_restore": "headroom"}


def _disc(model, ndim, k_max=None, device="cpu"):
    """The modes with ``|k| <= k_max`` in the reference box, as the documentation builds them."""
    keep = model.ops.band_mask(_box(ndim, False)[None].to(device), k_max or {2: 1.7, 3: 2.0}[ndim])[0, 0]
    keep[(0,) * ndim] = True
    assert 5 < int(keep.sum()) < 0.6 * keep.numel()
    return keep


@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("ndim, n", [(2, 2), (2, 6), (3, 3)])
def test_one_step_keeps_the_modes_of_the_mask_and_no_other(ndim, n, fp64):
    model = _model(ndim, n, fp64)
    h, box, keep = _start(model, fp64=fp64), _box(ndim, fp64), _disc(model, ndim)
    for run in (lambda **kw: rollout_imex(model, h, box, 1.1, 0.02, 1, m_stab="bound", **SCHEME, **kw)[:, None],
                lambda **kw: rollout_imex_diff(model, h, box[None], 1.1, 0.02, 1, kB=KB, m_stab="bound", **kw).states):
        with torch.no_grad():
            free, kept = run(), run(keep_modes=keep)
        assert torch.equal(kept[0], h) and torch.equal(free[0], h)                     # the start state is as given
        assert torch.equal(kept[1][..., keep], free[1][..., keep])
        assert not kept[1][..., ~keep].any() and free[1][..., ~keep].abs().max() > 1e-4


@pytest.mark.parametrize("fp64", [False, True])
def test_a_mask_of_every_mode_changes_no_bit(fp64):
    model = _model(2, 3, fp64)
    h, box = _start(model, fp64=fp64), _box(2, fp64)
    every = torch.ones(h.shape[2:], dtype=torch.bool)
    kw = dict(m_stab="bound", refresh_every=2)
    with torch.no_grad():
        assert torch.equal(rollout_imex(model, h, box, 1.1, 0.02, 5, keep_modes=every, **kw, **SCHEME),
                           rollout_imex(model, h, box, 1.1, 0.02, 5, **kw, **SCHEME))
        assert torch.equal(
            rollout_imex_diff(model, h, box[None], 1.1, 0.02, 5, kB=KB, keep_modes=every, **kw).states,
            rollout_imex_diff(model, h, box[None], 1.1, 0.02, 5, kB=KB, **kw).states)


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("ndim, n", [(2, 2), (2, 6), (3, 3)])
def test_one_row_with_mask_and_floor_is_rollout_imex_bit_for_bit(ndim, n, fp64, device, monkeypatch):
    if device == "cuda":
        _share_hessian(monkeypatch)
    model = _model(ndim, n, fp64, device)
    h, box = _start(model, fp64=fp64, device=device), _box(ndim, fp64)
    keep, seen, high = _disc(model, ndim, device=device), [], 0.39      # the kept modes alone reach below this one
    for mask, floor in [(keep, 0.0), (None, high), (keep, high)]:
        want = rollout_imex(model, h, box, 1.1, 0.003, 5, m_stab="bound", refresh_every=2, keep_modes=mask,
                            **{**HEADROOM, "state_clamp": floor})
        for grad, checkpoint in [(False, False), (True, False), (True, True)]:
            with torch.set_grad_enabled(grad):
                got = rollout_imex_diff(model, h, box[None], 1.1, 0.003, 5, kB=KB, m_stab="bound", refresh_every=2,
                                        keep_modes=mask, state_floor=floor, checkpoint=checkpoint)
            assert torch.equal(got.states[:, 0].detach().cpu(), want), (mask is not None, floor, grad, checkpoint)
        seen.append(want)
    with torch.no_grad():
        plain = rollout_imex(model, h, box, 1.1, 0.003, 5, m_stab="bound", refresh_every=2, **SCHEME)
    for a, b in [(seen[0], plain), (seen[1], plain), (seen[2], seen[0]), (seen[2], seen[1])]:
        assert float((a[1:] - b[1:]).abs().max()) > 1e-4                # both act, alone and together


def test_the_floor_touches_only_the_rows_below_it():
    model = _model(2, 3)
    h = torch.cat([_start(model, seed=i, amplitude=a) for i, a in enumerate((0.05, 0.15, 0.05))])
    kw = dict(kB=KB, m_stab="bound", refresh_every=1)
    with torch.no_grad():
        free = rollout_imex_diff(model, h, _box(2).expand(3, 2), 1.1, 0.003, 4, **kw).states
        held = rollout_imex_diff(model, h, _box(2).expand(3, 2), 1.1, 0.003, 4, state_floor=FLOOR, **kw).states
    assert torch.equal(held[:, [0, 2]], free[:, [0, 2]])
    lowest = torch.stack([torch.fft.irfft2(s[1:, 1] * 120, s=GRIDS[2]).amin((-1, -2)).amin(-1) for s in (free, held)])
    assert lowest[0, 0] < FLOOR - 0.01 and lowest[1].min() > FLOOR - 1e-3
    assert torch.equal(held[..., 0, 0], free[..., 0, 0])                               # every mean, in every row


def test_the_floor_holds_for_the_density_the_next_step_reads():
    """With a density scale ``s``, the state after step ``i`` is projected as ``s_{i+1}`` times itself."""
    model, steps = _model(2, 2), 4
    h, keep = _start(model, 2), _disc(_model(2, 2), 2)
    s = torch.tensor([[1.0, 1.1, 0.9, 1.05, 0.8], [0.9, 0.9, 1.0, 1.2, 0.7]], dtype=torch.float64)
    kw = dict(kB=KB, m_stab="bound", refresh_every=1)
    boxes = _box(2).expand(2, 2)
    with torch.no_grad():
        got = rollout_imex_diff(model, h, boxes, 1.1, 0.003, steps, density_scale=s, state_floor=FLOOR,
                                keep_modes=keep, **kw)
        state = h
        for i in range(steps):
            out = rollout_imex_diff(model, state, boxes, 1.1, 0.003, 1, density_scale=s[:, i:i + 1], **kw).states[-1]
            out = torch.where(keep, out, torch.zeros_like(out))
            ahead = s[:, i + 1].view(2, 1, 1, 1)
            out = torch.cat([project_state(ahead[b] * out[b:b + 1], model.ops, FLOOR, state_proj="floor") / ahead[b]
                             for b in range(2)])
            _close(got.states[i + 1], out, 1e-12)
            assert torch.equal(got.states[i + 1][..., 0, 0], h[..., 0, 0])
            state = got.states[i + 1]


@pytest.mark.parametrize("how", ["mask", "floor", "both"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_gradient_with_a_mask_and_a_floor(ndim, how):
    model, h, loss = _problem(ndim, 2)
    s = 1.0 + 0.1 * torch.rand(2, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    more = {}
    if how != "floor":
        more["keep_modes"] = _disc(model, ndim)
    if how != "mask":
        more.update(state_floor=0.38, density_scale=s)
        with torch.no_grad():                                                          # it acts in the last step too
            free, held = (loss(h, **{**more, "state_floor": f})[1].states for f in (0.0001, 0.38))
        assert ((held[1:] - free[1:]).abs().amax((-1, -2, *range(2, ndim + 1))) > 1e-5).all()
    errors = _worst_error(model, h, loss, **more)
    assert max(errors.values()) < 1e-6, errors
    grads = []
    for checkpoint in (False, True):
        start = h.clone().requires_grad_(True)
        model.zero_grad()
        loss(start, checkpoint=checkpoint, **more)[0].backward()
        grads.append([start.grad.abs(), *(p.grad.clone() for p in model.parameters() if p.grad is not None)])
    _close(*(torch.cat([g.flatten() for g in one]) for one in reversed(grads)), 1e-11)


@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("m_stab, floor, masked", [("mean", 0.0, False), ("mean", 1e-6, True), ("bound", 1e-6, True)])
def test_a_species_of_exactly_zero_density_gives_a_finite_gradient(m_stab, floor, masked, fp64):
    """With ``"mean"`` it stays exactly zero, and the mobility's ``sqrt(rho)`` is differentiated there in every step.
    Its parameters' gradient is that of a species of nearly zero density."""
    model = _model(2, 3, fp64)
    kw = dict(kB=KB, m_stab=m_stab, refresh_every=1, state_floor=floor, keep_modes=_disc(model, 2) if masked else None)
    if m_stab == "bound":
        kw["bound_present"] = torch.tensor([[True, False, True], [True, True, True]])
    grads = []
    for mean in (0.0, 1e-12):
        h = _start(model, 2, fp64=fp64)
        h[0, 1] = 0.0
        h[0, 1, 0, 0] = mean
        start = h.requires_grad_(True)
        model.zero_grad()
        out = rollout_imex_diff(model, start, _box(2, fp64).expand(2, 2), 1.1, 0.003, 4, **kw)
        assert not out.fail_kind.any() and torch.isfinite(out.states.detach()).all()
        out.states.abs().square().sum().backward()
        assert torch.isfinite(start.grad).all() and float(start.grad.abs().max()) > 0.0
        grads.append(torch.cat([p.grad.flatten().clone() for p in model.parameters() if p.grad is not None]))
    assert torch.isfinite(grads[0]).all()
    if m_stab == "mean":
        _close(grads[0], grads[1], 1e-3)


def test_a_failed_row_never_reaches_the_projection(monkeypatch):
    model = _model(2, 2)
    h = _start(model, 2)
    real_step, real_projection, seen = imex_diff._Scheme.advance, imex_diff.project_state, []

    def advance(self, u, *args):
        out = real_step(self, u, *args)
        return out if len(u) == 1 else torch.cat([out[:1], out[1:] * float("inf")])    # row 1 fails in the first step

    def projection(rho_hat, *args, **kw):
        seen.append(bool(torch.isfinite(rho_hat).all()))
        return real_projection(rho_hat, *args, **kw)

    monkeypatch.setattr(imex_diff._Scheme, "advance", advance)
    monkeypatch.setattr(imex_diff, "project_state", projection)
    out = rollout_imex_diff(model, h, _box(2).expand(2, 2), 1.1, 0.003, 3, kB=KB, m_stab="mean", state_floor=0.39,
                            keep_modes=_disc(model, 2))
    assert out.steps_ok.tolist() == [3, 0] and out.fail_kind.tolist() == [0, imex_diff.NON_FINITE_STATE]
    assert seen and all(seen)


def test_under_noise_the_mask_holds_too():
    model = _model(2, 2)
    keep = _disc(model, 2)
    noise = dict(kBT_noise=1e-4, noise_scale=1.0, noise_mode="gaussian", sigma_noise=0.5, noise_eval="ito",
                 predictor_floor=0.0)
    runs = [rollout_imex(model, _start(model), _box(2), 1.1, 0.003, 3, m_stab="mean", noise=noise, depth=1.0,
                         generator=torch.Generator().manual_seed(4), keep_modes=m, **SCHEME) for m in (None, keep)]
    assert not runs[1][1:][..., ~keep].any() and runs[0][1:][..., ~keep].abs().max() > 1e-6
    assert torch.equal(runs[1][1][..., keep], runs[0][1][..., keep])                   # one step, one noise


def _mask(change=(), shape=(12, 6)):
    m = torch.ones(shape, dtype=torch.bool)
    for at in change:
        m[at] = False
    return m


@pytest.mark.parametrize("mask, error, message", [
    (_mask().double(), TypeError, "bool tensor"),
    (_mask().numpy(), TypeError, "bool tensor"),
    (_mask(shape=(12, 10)), ValueError, "half spectrum"),
    (_mask()[None], ValueError, "half spectrum"),
    (_mask([(0, 0)]), ValueError, "k = 0"),
    (_mask([(2, 0)]), ValueError, "index 0 of the last axis"),
    (_mask([(2, 5)]), ValueError, "index 5 of the last axis"),
])
def test_a_wrong_set_of_modes_is_refused(mask, error, message):
    model = _model(2, 2)
    with pytest.raises(error, match=message):
        rollout_imex(model, _start(model), _box(2), 1.0, 0.003, 1, m_stab="mean", keep_modes=mask, **SCHEME)
    with pytest.raises(error, match=message):
        rollout_imex_diff(model, _start(model, 2), _box(2).expand(2, 2), 1.0, 0.003, 1, kB=KB, m_stab="mean",
                          keep_modes=mask)


def test_a_mask_with_both_of_two_conjugate_modes_or_an_inner_mode_is_taken():
    """Without (2, 0) goes its conjugate (10, 0); (6, 0) is its own; an inner column holds no conjugates."""
    for ndim, change in [(2, [(2, 0), (10, 0), (6, 0), (3, 5), (9, 5), (4, 2)]),
                         (3, [(1, 2, 0), (5, 6, 0), (3, 4, 3), (2, 7, 3), (4, 1, 3), (1, 1, 1)])]:
        model = _model(ndim, 2)
        h = _start(model)
        got = rollout_imex(model, h, _box(ndim), 1.0, 0.003, 2, m_stab="mean", keep_modes=_mask(change, h.shape[2:]),
                           **SCHEME)
        assert int((got[-1, 0] == 0).sum()) == len(change)


def test_on_an_odd_grid_the_last_column_is_no_nyquist_line():
    model = NdimToyModel((8, 9), 2, nyquist_mask=True, kappa=0.3, kB=KB).double()
    h = _start(model)
    assert h.shape[-2:] == (8, 5)
    for change, taken in [([(2, 4)], True), ([(2, 0), (6, 0)], True), ([(2, 0)], False)]:
        run = lambda: rollout_imex(model, h, _box(2), 1.0, 0.003, 1, m_stab="mean", **SCHEME,
                                   keep_modes=_mask(change, (8, 5)))
        if taken:
            assert int((run()[-1, 0] == 0).sum()) == len(change)
        else:
            with pytest.raises(ValueError, match="index 0 of the last axis"):
                run()


@pytest.mark.parametrize("kw, error, message", [
    (dict(state_floor=-1e-6), ValueError, "finite and >= 0"),
    (dict(state_floor=float("nan")), ValueError, "finite and >= 0"),
    (dict(state_floor=float("inf")), ValueError, "finite and >= 0"),
    (dict(state_floor=True), TypeError, "must be a number"),
    (dict(state_floor=None), TypeError, "must be a number"),
    (dict(state_floor=0.1, density_scale=torch.ones(2, 3)), ValueError, r"\(2, 4\)"),
    (dict(density_scale=torch.ones(2, 4)), ValueError, r"\(2, 3\)"),
])
def test_a_wrong_floor_or_scale_is_refused(kw, error, message):
    model = _model(2, 2)
    with pytest.raises(error, match=message):
        rollout_imex_diff(model, _start(model, 2), _box(2).expand(2, 2), 1.0, 0.003, 3, kB=KB, m_stab="mean", **kw)
