"""``rollout_imex_diff``: the semi-implicit scheme with gradients, rows of their own and a box per step.

Pinned here: one row in a constant box is ``rollout_imex`` bit for bit; a changing box is one-step calls chained by
the caller; the gradient is the central difference of the same rollout with its recorded ``M_s``, for the local
free energy, the kernel, the mobility and the start state; a row that ends or fails leaves the others alone."""
from __future__ import annotations

import math
import weakref

import pytest
import torch

from aipf.functional.local_forms import FLocal
from aipf.functional.nonlocal_kernel import NonlocalKernel
from aipf.rollout import StabiliserRecord, rollout_imex, rollout_imex_diff
from aipf.rollout import imex, imex_diff
from aipf.rollout.imex import _bound_stabiliser
from aipf.rollout.noise import max_norm_mobility
from aipf.solve import hermitianize
from aipf.spectral import exact_mode_indices, k_squared
from toy_ndim_model import NdimToyModel

KB = 1.0
SCHEME = dict(kB=KB, state_proj="floor", state_clamp=0.0, clamp_rho=None, mass_restore="shift")
GRIDS = {2: (12, 10), 3: (6, 8, 6)}
BOXES = {2: (9.0, 7.5), 3: (5.0, 6.5, 5.5)}
CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _model(ndim=2, n=2, fp64=True, device="cpu", seed=3):
    """The package's pair-kernel functional with every net random, small enough for a finite difference."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = NonlocalKernel(
            GRIDS[ndim], n, KB, rho_ref=(0.5,) * n, h_g=4, h_u=6, R_cut=2.5, kernel_n_quad=33,
            kernel_n_k_table=65, kernel_k_table_max=12.0, mobility_prefactor="partial_density",
            mobility_shape="mlp_rho", ideal_form="gas", kBT_ref=1.0, nyquist_mask=True, u_form="mlp",
            g_exc_form="icnn", kernel_hidden=4, mobility_hidden=4, rho_eps=1e-5)
    return (m.double() if fp64 else m).to(device).eval()


def _start(model, B=1, seed=0, amplitude=0.15, fp64=True, device="cpu"):
    grid = model.ops.grid
    g = torch.Generator().manual_seed(seed)
    n = model.n_species
    mean = 0.4 + 0.05 * torch.arange(n, dtype=torch.float64).view(1, n, *(1,) * len(grid))
    rho = mean + amplitude * (2.0 * torch.rand(B, n, *grid, dtype=torch.float64, generator=g) - 1.0)
    h = torch.fft.rfftn(rho, dim=tuple(range(-len(grid), 0))) / math.prod(grid)
    return h.to(torch.complex128 if fp64 else torch.complex64).to(device)


def _box(ndim, fp64=True):
    return torch.tensor(BOXES[ndim], dtype=torch.float64 if fp64 else torch.float32)


def _grads(model):
    """The parameters' gradients; a net's additive constant has none."""
    return [p.grad.clone() for p in model.parameters() if p.grad is not None]


def _close(a, b, rtol):
    scale = float(b.abs().max())
    assert float((a - b).abs().max()) <= rtol * scale, (float((a - b).abs().max()), scale)


# ---------------------------------------------------------------------------
# the same scheme
# ---------------------------------------------------------------------------

def _share_hessian(monkeypatch):
    """One evaluation of ``Hess f_loc`` for both rollouts: on CUDA it can change in its last bit from one call to the
    next in the same process, so not even ``rollout_imex`` repeats itself. The CPU cases compare the two."""
    real, cache = imex_diff._hessian_rows, {}

    def shared(model, rho_bar, kBT):
        key = (rho_bar.dtype, *rho_bar.flatten().tolist())
        if key not in cache:
            cache[key] = real(model, rho_bar, kBT)
        return cache[key]

    monkeypatch.setattr(imex_diff, "_hessian_rows", shared)
    monkeypatch.setattr(imex, "local_hessian", lambda model, rho_bar, kBT: shared(
        model, rho_bar[None], torch.tensor([kBT], dtype=rho_bar.dtype, device=rho_bar.device))[0].detach())


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("ndim, n", [(2, 2), (2, 6), (3, 2), (3, 6)])
def test_one_row_in_a_constant_box_is_rollout_imex_bit_for_bit(ndim, n, fp64, grad, device, monkeypatch):
    if device == "cuda":
        _share_hessian(monkeypatch)
    model = _model(ndim, n, fp64, device)
    h, box = _start(model, fp64=fp64, device=device), _box(ndim, fp64)
    for m_stab, refresh in [("mean", None), ("mean", 1), ("max", 3), ("bound", None), ("bound", 1), ("bound", 3)]:
        want = rollout_imex(model, h, box, 1.1, 0.02, 7, m_stab=m_stab, refresh_every=refresh, save_every=3,
                            **SCHEME)
        with torch.set_grad_enabled(grad):
            got = rollout_imex_diff(model, h, box[None], 1.1, 0.02, 7, kB=KB, m_stab=m_stab, refresh_every=refresh,
                                    save_every=3)
        assert got.states.requires_grad == grad and got.states.device.type == device
        assert torch.equal(got.states[:, 0].detach().cpu(), want), (m_stab, refresh)
        assert got.steps_ok.tolist() == [7] and got.fail_kind.tolist() == [0] and got.stabiliser is None


@pytest.mark.parametrize("m_stab", ["mean", "max", "bound"])
@pytest.mark.parametrize("n", [2, 3])
def test_every_row_is_the_row_run_alone_with_its_own_arguments(n, m_stab):
    model = _model(2, n)
    h = _start(model, 4)
    boxes = _box(2) * torch.tensor([1.0, 1.1, 0.9, 1.3], dtype=torch.float64)[:, None]
    T, dt, steps = [1.0, 1.2, 0.8, 1.5], [0.02, 0.01, 0.03, 0.02], [6, 2, 4, 6]
    with torch.no_grad():
        got = rollout_imex_diff(model, h, boxes, torch.tensor(T), torch.tensor(dt, dtype=torch.float64), 6, kB=KB,
                                m_stab=m_stab, refresh_every=1, row_steps=torch.tensor(steps))
    assert got.steps_ok.tolist() == steps and got.fail_kind.tolist() == [0] * 4
    for b in range(4):
        # T went through float32 above; the row alone gets the same number
        want = rollout_imex(model, h[b:b + 1], boxes[b], float(torch.tensor(T)[b]), dt[b], steps[b], m_stab=m_stab,
                            refresh_every=1, **SCHEME)
        _close(got.states[:steps[b] + 1, b], want, 1e-12)
        assert not got.states[steps[b] + 1:, b].any()


def _reference(model, h, boxes, s, T, dt, steps, kB, m_stab, refresh):
    """One row, every operator rebuilt in every step and ``M_s`` alone kept between refreshes, from the functions of
    ``rollout_imex``. ``boxes`` ``(steps, 2)``, ``s`` ``(steps,)``."""
    n, states, M_s, T_t = h.shape[1], [h], None, torch.tensor([T], dtype=torch.float64)
    with torch.no_grad(), exact_mode_indices(model):
        ops = imex._scheme_ops(model, h, n, 2, torch.float64, h.device)
        for i in range(steps):
            u = s[i] * states[-1]
            rho, rho_bar = ops.irfft(u * math.prod(ops.grid)), u[0, :, 0, 0].real.clone()
            if i == 0 or (refresh is not None and i % refresh == 0):
                M_s = {"mean": lambda: imex._mean_mobility(model, rho_bar, T_t, n, 2),
                       "max": lambda: max_norm_mobility(model, rho, T_t, 2),
                       "bound": lambda: _bound_stabiliser(model, rho, rho_bar, T_t, n, 2, 1.0)[0]}[m_stab]()
            k = torch.sqrt(k_squared(ops.k_axes(boxes[i:i + 1])))[:, 0]
            dtL = dt * (k * k)[..., None, None] * (M_s @ (model.kernel.w_hat(k)
                                                          + imex.local_hessian(model, rho_bar, kB * T)))
            F, v = (x.permute(0, 2, 3, 1)[..., None] for x in (model(u, boxes[i:i + 1], T_t), u))
            A = torch.eye(n, dtype=torch.float64) + dtL
            out = torch.linalg.solve(A.to(u.dtype), v + dt * F + dtL.to(u.dtype) @ v)
            out = hermitianize(out.squeeze(-1).permute(0, 3, 1, 2), ops) / s[i]
            out[..., 0, 0] = states[-1][..., 0, 0]
            states.append(out)
    return torch.cat(states)


@pytest.mark.parametrize("m_stab", ["mean", "max", "bound"])
@pytest.mark.parametrize("refresh", [None, 2])
@pytest.mark.parametrize("moving", ["box", "scale", "both"])
def test_what_changes_in_one_row_is_rebuilt_and_nothing_else(moving, refresh, m_stab):
    """Four rows whose box and scale change at some steps, never in the first row; two end early. ``kB`` is not 1, the
    mobility depends on ``T``, and the grid has mode indices that float32 rounds."""
    kB, steps = 0.4, 5
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = NonlocalKernel(
            (14, 22), 3, kB, rho_ref=(0.5,) * 3, h_g=4, h_u=6, R_cut=2.5, kernel_n_quad=33, kernel_n_k_table=65,
            kernel_k_table_max=14.0, mobility_prefactor="partial_density", mobility_shape="mlp_rho_t", ideal_form="gas",
            kBT_ref=kB, nyquist_mask=True, u_form="mlp", g_exc_form="icnn", kernel_hidden=4, mobility_hidden=4,
            rho_eps=1e-5).double().eval()
    h = _start(model, 4)
    box = torch.tensor([9.0, 12.0], dtype=torch.float64).expand(4, steps, 2).clone()
    s = torch.ones(4, steps, dtype=torch.float64)
    if moving != "scale":
        box[1, 1:] *= 1.2
        box[3, 3:] *= 0.9
    if moving != "box":
        s[2, 2:], s[3, 1:] = 1.3, 0.8
    T, dt, last = [1.0, 1.4, 0.7, 1.2], [0.03, 0.05, 0.02, 0.04], [5, 2, 5, 4]
    kw = dict(kB=kB, m_stab=m_stab, refresh_every=refresh, row_steps=torch.tensor(last))
    log = []
    with torch.no_grad():
        out = rollout_imex_diff(model, h, box, T, dt, steps, density_scale=s, record_stabiliser=True,
                                stabiliser_log=log, **kw)
        again = rollout_imex_diff(model, h, box, T, dt, steps, density_scale=s, record_stabiliser=True,
                                  frozen_stabiliser=out.stabiliser, **kw)
    assert torch.equal(again.states, out.states)
    for b in range(4):
        want = _reference(model, h[b:b + 1], box[b], s[b], T[b], dt[b], last[b], kB, m_stab, refresh)
        _close(out.states[:last[b] + 1, b], want, 1e-12)
        kept = out.stabiliser.M_s[:, b]
        assert torch.isfinite(kept[:last[b]]).all() and torch.isnan(kept[last[b]:]).all()
        alone = []
        with torch.no_grad():
            rollout_imex_diff(model, h[b:b + 1], box[b:b + 1, :last[b]], T[b], dt[b], last[b], kB=kB, m_stab=m_stab,
                              density_scale=s[b:b + 1, :last[b]], refresh_every=refresh, stabiliser_log=alone)
        mine = [e for e in log if e["row"] == b]
        assert [e["step"] for e in mine] == [e["step"] for e in alone] == [
            i for i in range(last[b]) if i == 0 or (refresh and i % refresh == 0)]
        if m_stab == "bound":
            for e, one in zip(mine, alone):
                assert e["ratio_after"] == pytest.approx(one["ratio_after"], rel=1e-9)
    more = {**kw, "row_steps": None}
    with torch.no_grad():                                           # row 1 goes on where its record has ended
        out = rollout_imex_diff(model, h, box, T, dt, steps, density_scale=s, frozen_stabiliser=out.stabiliser, **more)
    assert out.steps_ok.tolist() == last and out.fail_kind.tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_a_changing_box_is_one_step_calls_chained_by_the_caller(ndim, scaled):
    model, steps = _model(ndim, 2), 5
    h = _start(model, 2)
    stretch = 1.0 + 0.02 * torch.rand(2, steps, ndim, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    path = _box(ndim) * stretch
    s = stretch.prod(-1).reciprocal() if scaled else torch.ones(2, steps, dtype=torch.float64)
    with torch.no_grad():
        got = rollout_imex_diff(model, h, path, 1.1, 0.02, steps, kB=KB, m_stab="bound", refresh_every=1,
                                density_scale=s if scaled else None)
    dc = (Ellipsis,) + (0,) * ndim
    for b in range(2):
        state = h[b:b + 1]
        for i in range(steps):
            out = rollout_imex(model, s[b, i] * state, path[b, i], 1.1, 0.02, 1, m_stab="bound", **SCHEME)[-1:]
            out = out / s[b, i]
            out[dc] = state[dc]
            state = out
            _close(got.states[i + 1, b], state[0], 1e-12)


def test_a_density_scale_of_ones_changes_nothing():
    for fp64 in (False, True):
        model = _model(2, 3, fp64)
        h = _start(model, 2, fp64=fp64)
        kw = dict(kB=KB, m_stab="bound", refresh_every=2)
        want = rollout_imex_diff(model, h, _box(2).expand(2, 2), 1.1, 0.02, 5, **kw)
        got = rollout_imex_diff(model, h, _box(2).expand(2, 5, 2), 1.1, 0.02, 5, density_scale=torch.ones(2, 5), **kw)
        assert torch.equal(got.states, want.states)


@pytest.mark.parametrize("fp64", [False, True])
def test_the_mean_density_of_every_saved_state_is_the_starts(fp64):
    model = _model(2, 3, fp64)
    h = _start(model, 3, fp64=fp64)
    s = 1.0 + 0.1 * torch.rand(3, 6, generator=torch.Generator().manual_seed(2))
    out = rollout_imex_diff(model, h, _box(2).expand(3, 6, 2) * s[..., None], 1.1, 0.02, 6, kB=KB, m_stab="mean",
                            density_scale=s)
    for state in out.states:
        assert torch.equal(state[..., 0, 0], h[..., 0, 0])


# ---------------------------------------------------------------------------
# the gradient
# ---------------------------------------------------------------------------

def _problem(ndim, n, steps=4):
    model = _model(ndim, n)
    h = _start(model, 2)
    g = torch.Generator().manual_seed(5)
    path = _box(ndim) * (1.0 + 0.05 * torch.rand(2, steps, ndim, dtype=torch.float64, generator=g))
    s = 1.0 + 0.1 * torch.rand(2, steps, dtype=torch.float64, generator=g)
    weight = torch.view_as_complex(torch.randn(2, *h.shape[1:], 2, dtype=torch.float64, generator=g))
    kw = dict(kB=KB, m_stab="bound", refresh_every=1, density_scale=s)

    def loss(state, **more):
        out = rollout_imex_diff(model, state, path, [1.0, 1.3], [0.05, 0.03], steps, **{**kw, **more})
        assert not out.fail_kind.any()
        return (weight.conj() * out.states[1:]).real.sum() * 10.0 + out.states[1:].abs().square().sum(), out

    return model, h, loss


def _directions(model, h):
    """One random direction in each part of the model, and one in the start state (a real field's spectrum)."""
    g = torch.Generator().manual_seed(9)
    parts = {"f_local": model.f_local, "kernel": model.kernel, "mobility": model._mobility}
    out = {}
    for name, part in parts.items():
        params = [p for p in part.parameters() if p.requires_grad]
        out[name] = (params, [torch.randn(p.shape, dtype=p.dtype, generator=g) for p in params])
    field = torch.randn(2, h.shape[1], *model.ops.grid, dtype=torch.float64, generator=g)
    return out, model.ops.rfft(field) / math.prod(model.ops.grid)


def _worst_error(model, h, loss, **more):
    """The largest relative error of the gradient against central differences over :func:`_directions`."""
    start = h.clone().requires_grad_(True)
    model.zero_grad()
    value, out = loss(start, record_stabiliser=True, **more)
    value.backward()
    parts, d_state = _directions(model, h)
    frozen, errors, eps = out.stabiliser, {}, 1e-5

    def central(shift):
        with torch.no_grad():
            up = shift(eps)[0]
            down = shift(-eps)[0]
        return float(up - down) / (2.0 * eps)

    for name, (params, ds) in parts.items():
        def shifted(e):
            for p, d in zip(params, ds):
                p.add_(e * d)
            try:
                return loss(h, frozen_stabiliser=frozen, **more)
            finally:
                for p, d in zip(params, ds):
                    p.sub_(e * d)
        ad = float(sum((p.grad * d).sum() for p, d in zip(params, ds) if p.grad is not None))
        fd = central(shifted)
        errors[name] = abs(ad - fd) / abs(fd)
    ad = float((start.grad.conj() * d_state).real.sum())
    fd = central(lambda e: loss(h + e * d_state, frozen_stabiliser=frozen, **more))
    errors["start"] = abs(ad - fd) / abs(fd)
    return errors


@pytest.mark.parametrize("ndim, n", [(2, 2), (2, 3), (3, 2)])
def test_the_gradient_is_the_central_difference(ndim, n):
    errors = _worst_error(*_problem(ndim, n))
    assert max(errors.values()) < 1e-6, errors


def test_a_detached_chemical_potential_fails_that_check():
    model, h, loss = _problem(2, 2)
    model.train()                                      # its nets then keep the graph of their parameters
    model.f_local.mu_pointwise_diff = model.f_local.mu_pointwise
    errors = _worst_error(model, h, loss)
    assert max(errors.values()) > 1e-2, errors


@pytest.mark.parametrize("path", [False, True])
def test_checkpoint_changes_neither_states_nor_gradients(path):
    model, h, _ = _problem(2, 3)
    boxes = _box(2).expand(2, 2)
    if path:
        boxes = boxes[:, None] * torch.linspace(1.0, 1.1, 5, dtype=torch.float64)[None, :, None]
    got = []
    for checkpoint in (False, True):
        start = h.clone().requires_grad_(True)
        model.zero_grad()
        out = rollout_imex_diff(model, start, boxes, 1.0, 0.05, 5, kB=KB, m_stab="bound", refresh_every=2,
                                row_steps=torch.tensor([5, 3]), checkpoint=checkpoint)
        out.states.abs().square().sum().backward()
        got.append((out.states.detach(), start.grad, _grads(model)))
    (a, da, pa), (b, db, pb) = got
    assert torch.equal(a, b)
    _close(db, da, 1e-12)
    assert len(pa) == len(pb)
    _close(*(torch.cat([g.flatten() for g in grads]) for grads in (pb, pa)), 1e-12)


def test_checkpoint_keeps_the_states_alone_and_takes_each_step_again():
    model, h, loss = _problem(2, 3)
    calls = []
    model.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled()))
    held = {}
    for checkpoint in (False, True):
        saved = []

        def pack(t):
            saved.append(weakref.ref(t))                             # the graph alone keeps it
            return t

        calls.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            value, _ = loss(h.clone().requires_grad_(True), checkpoint=checkpoint)
        own = {p.data_ptr() for p in model.parameters()}
        alive = {t.untyped_storage().data_ptr(): t for t in (ref() for ref in saved) if t is not None}
        held[checkpoint] = sum(t.untyped_storage().nbytes() for at, t in alive.items() if at not in own)
        del alive
        assert calls == [not checkpoint] * 4
        value.backward()
        assert calls == [not checkpoint] * 4 + [True] * 4 * checkpoint
    assert held[True] < 0.1 * held[False], held


def test_a_parameter_changed_before_the_recomputation_is_an_error():
    model, h, loss = _problem(2, 2)
    value, _ = loss(h.clone().requires_grad_(True), checkpoint=True)
    with torch.no_grad():
        next(model._mobility.parameters()).mul_(1.3)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        value.backward()


def test_checkpoint_refuses_a_frozen_parameter_that_was_changed_or_replaced():
    model, h, loss = _problem(2, 2)
    frozen = list(model._mobility.parameters())
    for p in frozen:
        p.requires_grad_(False)
    value, _ = loss(h, checkpoint=True)
    value.backward()
    value, _ = loss(h, checkpoint=True)
    frozen[0].mul_(1.3)
    with pytest.raises(RuntimeError, match="not those of the call"):
        value.backward()
    other = {name: 1.3 * p for name, p in model.named_parameters() if not p.requires_grad}
    with torch.nn.utils.stateless._reparametrize_module(model, other):
        value, _ = loss(h, checkpoint=True)
    with pytest.raises(RuntimeError, match="not those of the call"):
        value.backward()


def test_checkpoint_refuses_what_it_would_lose():
    """A trainable tensor that is not a parameter of the model, another set of parameters, and a second derivative."""
    model, h, loss = _problem(2, 2)
    start = h.clone().requires_grad_(True)
    grad = torch.autograd.grad(loss(start, checkpoint=True)[0], start, create_graph=True)[0]
    with pytest.raises(RuntimeError, match="once_differentiable|does not require grad"):
        grad.abs().sum().backward()

    params = {name: (1.0 * p).detach().requires_grad_(True) for name, p in model.named_parameters()}
    with torch.nn.utils.stateless._reparametrize_module(model, params):
        value, _ = loss(h, checkpoint=True)
    with pytest.raises(RuntimeError, match="not those of the call"):
        value.backward()

    gain, mobility = torch.tensor(1.1, dtype=torch.float64, requires_grad=True), model.mobility
    model.mobility = lambda rho, T: gain * mobility(rho, T)
    value, _ = loss(h, checkpoint=True)
    with pytest.raises(RuntimeError, match="not among model.parameters"):
        value.backward()
    loss(h, checkpoint=False)[0].backward()
    assert float(gain.grad.abs()) > 0.0


def test_a_run_on_its_own_record_is_the_same_run():
    model, h, loss = _problem(2, 3)
    got = []
    frozen = None
    for _ in range(2):
        start = h.clone().requires_grad_(True)
        model.zero_grad()
        log = []
        value, out = loss(start, record_stabiliser=True, frozen_stabiliser=frozen, stabiliser_log=log)
        value.backward()
        got.append([out.states.detach(), start.grad, out.stabiliser.M_s] + _grads(model))
        assert len(log) == (8 if frozen is None else 0)
        frozen = out.stabiliser
    assert all(torch.equal(x, y) for x, y in zip(*got))
    assert frozen.M_s.shape == (4, 2, 3, 3) and not frozen.M_s.requires_grad


# ---------------------------------------------------------------------------
# rows that fail
# ---------------------------------------------------------------------------

class FailingToy(NdimToyModel):
    """The toy whose drift (``how="drift"``) or mobility (``"mobility"``) is not finite in every row with a cell above
    ``limit``."""

    def __init__(self, how, limit=0.9):
        super().__init__((8, 8), 2, nyquist_mask=True, kappa=0.3, kB=KB)
        self.how, self.limit = how, limit
        self.gain = torch.nn.Parameter(torch.tensor(1.0))
        self.f_local.mu_pointwise_diff = self.f_local.mu_pointwise       # a closed form: it keeps rho's graph

    def _over(self, rho):
        return (rho.flatten(1).amax(1) > self.limit).view(-1, *(1,) * (rho.dim() - 1))

    def mobility(self, rho, T):
        M = super().mobility(rho, T)
        if self.how != "mobility" or rho.shape[-1] == 1:
            return M
        return torch.where(self._over(rho)[:, None], torch.full_like(M, float("inf")), M)

    def forward(self, rho_hat, boxes, T):
        F = super().forward(rho_hat, boxes, T)
        if self.how == "mobility":
            return F
        rho = self.ops.irfft(rho_hat.detach() * 64)
        blow = torch.where(self._over(rho), float("inf"), 1.0)
        return F * (self.gain * blow)


def _growing_row(model, B=3):
    """Rows whose middle one crosses the toy's limit after a step or more: a density that relaxes in a box whose
    scale grows."""
    h = _start(model, B, amplitude=0.05)
    scale = torch.ones(B, 5, dtype=torch.float64)
    scale[1, 2:] = 2.5
    return h, scale


@pytest.mark.parametrize("m_stab", ["mean", "bound"])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("how, kind", [("drift", imex_diff.NON_FINITE_STATE), ("mobility", None)])
def test_a_failing_row_ends_alone_and_leaves_no_nan_in_the_gradient(how, kind, checkpoint, m_stab):
    if how == "mobility":
        kind = imex_diff.REFUSED_STABILISER if m_stab == "bound" else imex_diff.NON_FINITE_STATE
    model = FailingToy(how).double()
    h, scale = _growing_row(model)
    kw = dict(kB=KB, m_stab=m_stab, refresh_every=1, checkpoint=checkpoint)

    def run(rows):
        start = h[rows].clone().requires_grad_(True)
        model.zero_grad()
        log = []
        out = rollout_imex_diff(model, start, _box(2).expand(len(rows), 2), 1.0, 0.02, 5, density_scale=scale[rows],
                                stabiliser_log=log, record_stabiliser=True, **kw)
        out.states[:, [rows.index(0), rows.index(2)]].abs().square().sum().backward()
        return out, start.grad, _grads(model), log

    out, d_start, d_params, log = run([0, 1, 2])
    assert out.steps_ok.tolist() == [5, 2, 5] and out.fail_kind.tolist() == [0, kind, 0]
    assert out.states[:3, 1].abs().amax((-3, -2, -1)).gt(0).all() and not out.states[3:, 1].any()
    assert torch.isfinite(out.states.detach().abs()).all()
    refused = torch.isnan(out.stabiliser.M_s).flatten(2).any(-1)
    end = 2 if kind == imex_diff.REFUSED_STABILISER else 3                # after the row's last M_s
    assert refused.nonzero().tolist() == [[i, 1] for i in range(end, 5)]
    assert [e["step"] for e in log if e["row"] == 1] == ([0, 1] if kind == imex_diff.REFUSED_STABILISER else [0, 1, 2])
    alone, d_alone, p_alone, _ = run([0, 2])
    _close(out.states[:, [0, 2]].detach(), alone.states.detach(), 1e-12)
    assert not d_start[1].any()
    _close(d_start[[0, 2]], d_alone, 1e-11)
    assert len(d_params) == len(p_alone) > 3
    for x, y in zip(d_params, p_alone):
        assert torch.isfinite(x).all()
        _close(x, y, 1e-11)
    with torch.no_grad():
        again = rollout_imex_diff(model, h, _box(2).expand(3, 2), 1.0, 0.02, 5, density_scale=scale,
                                  frozen_stabiliser=out.stabiliser, **kw)
    assert torch.equal(again.states, out.states) and torch.equal(again.fail_kind, out.fail_kind)


def _near_a_resonance():
    """An ordinary start state in two rows; at the second one's ``dt`` a mode of ``A`` is nearly singular, and the state
    grows tenfold in every step. The local net is the package's own, whose second derivative holds squares."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = NdimToyModel((8, 8), 2, nyquist_mask=True, kappa=0.05, kB=0.05)
        model.f_local = FLocal(2, (0.5, 0.5), kBT_ref=0.05, h_u=4, h_g=4, ideal_form="gas", u_form="mlp",
                               g_exc_form="icnn")
        with torch.no_grad():
            for p in model.f_local.u_net.parameters():
                p.mul_(5.0)
        h = torch.fft.rfftn(0.5 + 0.1 * (2.0 * torch.rand(1, 2, 8, 8) - 1.0), dim=(-2, -1)) / 64
    return model, torch.cat([h, h]), torch.tensor([0.005, 0.865], dtype=torch.float64)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("steps", [22, 30, 40])
def test_a_row_ends_before_its_derivative_overflows(steps, checkpoint):
    """At 1e19 the second row's state is finite in float32 and the derivative of its step is not: the gradient of the
    first row's loss would be NaN."""
    model, h, dt = _near_a_resonance()
    grads = []
    for rows in ([0, 1], [0]):
        model.zero_grad()
        out = rollout_imex_diff(model, h[rows], torch.full((len(rows), 2), 6.0), 1.0, dt[rows], steps, kB=0.05,
                                m_stab="mean", checkpoint=checkpoint)
        out.states[-1][0].abs().square().sum().backward()
        grads.append(_grads(model))
        if len(rows) == 2:
            end = int(out.steps_ok[1])
            assert out.fail_kind.tolist() == [0, imex_diff.NON_FINITE_STATE] and 5 < end < 20
            size = out.states[:, 1].detach().abs().flatten(1).sum(-1)
            assert 1e5 < float(size[end] / size[0]) <= torch.finfo(torch.float32).max ** 0.2
    both, alone = (torch.cat([g.flatten() for g in one]) for one in grads)
    assert torch.isfinite(both).all()
    _close(both, alone, 1e-4)


def test_rows_that_fail_at_different_steps_are_told_apart():
    model = FailingToy("drift").double()
    h = _start(model, 4, amplitude=0.05)
    scale = torch.ones(4, 6, dtype=torch.float64)
    scale[0, 4:], scale[2, 1:] = 2.5, 2.5
    out = rollout_imex_diff(model, h, _box(2).expand(4, 2), 1.0, 0.02, 6, kB=KB, m_stab="mean", density_scale=scale,
                            row_steps=torch.tensor([6, 3, 6, 6]))
    assert out.steps_ok.tolist() == [4, 3, 1, 6] and out.fail_kind.tolist() == [2, 0, 2, 0]


@pytest.mark.parametrize("m_stab", ["max", "bound", "mean"])
def test_a_row_alone_whose_mobility_is_refused(m_stab):
    model = FailingToy("mobility", limit=0.1).double()                 # above the limit from the start
    out = rollout_imex_diff(model, _start(model), _box(2)[None], 1.0, 0.02, 2, kB=KB, m_stab=m_stab)
    kind = imex_diff.NON_FINITE_STATE if m_stab == "mean" else imex_diff.REFUSED_STABILISER
    assert out.steps_ok.tolist() == [0] and out.fail_kind.tolist() == [kind] and not out.states[1:].any()


@pytest.mark.parametrize("n", [2, 3])
def test_a_singular_operator_ends_its_row(n, monkeypatch):
    model = _model(2, n)
    h = _start(model, 2)
    real = imex_diff._Scheme.operators
    singular = torch.eye(n, dtype=torch.float64)

    def operators(self, M_s, W_k, Hb, C, k2, dt):
        if len(Hb) == 2:                               # row 1: dt k^2 M_s H = -I at every k
            M_s = torch.stack([M_s[0], singular])
            W_k, Hb = W_k.clone(), Hb.clone()
            W_k[1], Hb[1] = -singular / (dt[1] * k2[1]), 0.0
        return real(self, M_s, W_k, Hb, C, k2, dt)

    monkeypatch.setattr(imex_diff._Scheme, "operators", operators)
    out = rollout_imex_diff(model, h, _box(2).expand(2, 2), 1.0, 0.02, 3, kB=KB, m_stab="mean")
    assert out.steps_ok.tolist() == [3, 0] and out.fail_kind.tolist() == [0, imex_diff.NON_FINITE_STATE]


def test_every_row_can_fail():
    model = FailingToy("drift", limit=0.1).double()
    out = rollout_imex_diff(model, _start(model, 2), _box(2).expand(2, 2), 1.0, 0.02, 3, kB=KB, m_stab="mean",
                            save_every=2)
    assert out.states.shape[0] == 3 and not out.states[1:].any() and out.steps_ok.tolist() == [0, 0]


# ---------------------------------------------------------------------------
# M_s of several rows
# ---------------------------------------------------------------------------

def test_the_bound_of_several_rows_is_the_single_rows():
    g = torch.Generator().manual_seed(4)
    R = torch.randn(6, 40, 3, 3, dtype=torch.float64, generator=g)
    cells = R @ R.transpose(-1, -2)
    M_bar = cells.mean(1)
    v = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
    M_bar[1] = torch.outer(v, v)                                  # singular: the eigenvalue floor acts
    M_bar[2] = -torch.eye(3, dtype=torch.float64)                 # no positive eigenvalue
    M_bar[3, 0, 0] = -5.0                                         # indefinite
    M_bar[5] *= 100.0                                             # above every cell: the ratio is below 1
    cells[4, 7, 0, 0] = float("nan")
    M_s, ok, info = imex_diff._bound_rows(M_bar, cells, 1.25)
    assert info["r_raw"][5] < 1.0 == info["r_used"][5]
    assert ok.tolist() == [True, True, False, False, False, True] and torch.isnan(M_s[~ok]).all()

    class Given:
        """A model that answers with the matrices above."""

        def mobility(self, rho, T):
            M = M_bar[b:b + 1, None] if rho.shape[-1] == 1 else cells[b:b + 1]
            return M.permute(0, 2, 3, 1)[..., None]

    for b in ok.nonzero().flatten().tolist():
        want, _, one = _bound_stabiliser(Given(), torch.zeros(1, 3, 40, 2), torch.zeros(3), None, 3, 2, 1.25)
        _close(M_s[b], want, 1e-12)
        assert int(info["index"][b]) == one["index"] and bool(info["floored"][b]) == one["floored"]
        assert float(info["r_raw"][b]) == pytest.approx(one["r_raw"], rel=1e-9)


def test_the_log_has_one_entry_per_row_and_stabiliser():
    model = _model(2, 3)
    h, logs = _start(model, 3), []
    for rows in ([0, 1, 2], [0], [1], [2]):
        logs.append([])
        with torch.no_grad():
            rollout_imex_diff(model, h[rows], _box(2).expand(len(rows), 2), 1.0, 0.02, 5, kB=KB, m_stab="bound",
                              bound_margin=1.5, refresh_every=2, stabiliser_log=logs[-1])
    assert [(e["step"], e["row"]) for e in logs[0]] == [(s, b) for s in (0, 2, 4) for b in range(3)]
    for b in range(3):
        for e, one in zip([e for e in logs[0] if e["row"] == b], logs[b + 1]):
            assert set(e) == set(one) and e["cell"] == one["cell"] and e["source"] == "bound"
            for key in ("r_raw", "r_used", "ratio_min", "ratio_mean", "ratio_max", "cond", "ratio_after"):
                assert e[key] == pytest.approx(one[key], rel=1e-9), key
    log = []
    with torch.no_grad():
        rollout_imex(model, h[:1], _box(2), 1.0, 0.02, 5, m_stab="bound", bound_margin=1.5, refresh_every=2,
                     stabiliser_log=log, **SCHEME)
    assert [{**e, "row": 0} for e in log] == logs[1]


# ---------------------------------------------------------------------------
# what is refused, and what is left behind
# ---------------------------------------------------------------------------

def test_the_model_is_left_as_it_was():
    model = _model(2, 2).train()
    model.kernel.eval()
    modes = [m.training for m in model.modules()]
    index = model.ops.NX.clone()
    start = _start(model, 1).requires_grad_(True)
    out = rollout_imex_diff(model, start, _box(2)[None], 1.0, 0.02, 2, kB=KB, m_stab="mean", checkpoint=True)
    for _ in range(2):                                             # after the call, and after the recomputed steps
        assert [m.training for m in model.modules()] == modes
        assert "mu_pointwise" not in model.f_local.__dict__ and torch.equal(model.ops.NX, index)
        if start.grad is None:
            out.states.abs().square().sum().backward()
    with pytest.raises(ValueError, match="n_steps"):
        rollout_imex_diff(model, start, _box(2)[None], 1.0, 0.02, 0, kB=KB, m_stab="mean")


def test_a_model_that_would_give_a_wrong_gradient_is_refused():
    call = dict(kB=KB, m_stab="mean")

    def run(model):
        return rollout_imex_diff(model, _start(model), _box(2)[None], 1.0, 0.02, 2, **call)

    hooked = _model(2, 2)
    hooked.stabilizer_mobility = lambda rho, T: torch.eye(2)
    with pytest.raises(ValueError, match="stabilizer_mobility"):
        run(hooked)
    toy = NdimToyModel(GRIDS[2], 2, nyquist_mask=True, kappa=0.3, kB=KB).double()
    with pytest.raises(TypeError, match="mu_pointwise_diff"):
        run(toy)
    replaced = _model(2, 2)
    replaced.f_local.mu_pointwise = lambda rho, kBT: rho
    with pytest.raises(ValueError, match="replaced on the instance"):
        run(replaced)

    class Bypassing(NonlocalKernel):
        def _mu_hat(self, rho, boxes, T, rho_hat=None):
            return self.ops.rfft(rho.log()) / math.prod(self.ops.grid)

    model = _model(2, 2)
    model.__class__ = Bypassing
    with pytest.raises(TypeError, match="does not read f_local.mu_pointwise"):
        run(model)


@pytest.mark.parametrize("change, message", [
    (dict(boxes=torch.ones(2)), "boxes must be"), (dict(boxes=torch.ones(2, 3, 2)), "boxes must be"),
    (dict(boxes=-torch.ones(2, 2)), "finite and positive"), (dict(T=[1.0, 2.0, 3.0]), "T must be"),
    (dict(dt=0.0), "dt must be"), (dict(m_stab="median"), "m_stab"), (dict(bound_margin=1.5), "bound_margin"),
    (dict(refresh_every=0), "refresh_every"), (dict(save_every=0), "save_every"),
    (dict(row_steps=[4, 5]), "row_steps"), (dict(row_steps=[4.0, 4.0]), "row_steps"),
    (dict(row_steps=[4, 3], save_every=2), "are not saved"), (dict(density_scale=torch.ones(2, 5)), "density_scale"),
    (dict(density_scale=torch.zeros(2, 4)), "density_scale"),
    (dict(frozen_stabiliser=StabiliserRecord(torch.zeros(3, 2, 2, 2))), "frozen_stabiliser"),
])
def test_a_wrong_argument_is_refused(change, message):
    model = _model(2, 2)
    kw = dict(boxes=_box(2).expand(2, 2), T=1.0, dt=0.02, n_steps=4, kB=KB, m_stab="mean")
    with pytest.raises(ValueError, match=message):
        rollout_imex_diff(model, _start(model, 2), **{**kw, **change})


@pytest.mark.parametrize("override", ["mu_pointwise", "du_drho", "mu_pointwise_diff"])
def test_a_subclass_that_overrides_one_potential_only_is_refused(override):
    model = _model(2, 2)
    inherited = getattr(FLocal, override)

    class Shifted(FLocal):
        pass

    setattr(Shifted, override, lambda self, rho, *a: inherited(self, rho, *a) + 1e-3 * rho * rho)
    model.f_local.__class__ = Shifted
    with pytest.raises(ValueError, match="override both"):
        rollout_imex_diff(model, _start(model), _box(2)[None], 1.0, 0.02, 1, kB=KB, m_stab="mean")


def test_the_two_potentials_are_compared_where_the_first_step_reads_them():
    """They differ above 1.05 only, which the start state reaches in one cell of eight or with its scale; a row that is
    not finite does not hide it."""
    model = _model(2, 2)

    class Shifted(FLocal):
        def mu_pointwise(self, rho, kBT):
            return FLocal.mu_pointwise(self, rho, kBT) + (rho - 1.05).clamp(min=0.0)

    model.f_local.__class__ = Shifted
    h = _start(model, 2)
    kw = dict(kB=KB, m_stab="mean")
    boxes = _box(2).expand(2, 2)
    rollout_imex_diff(model, h, boxes, 1.0, 0.003, 1, **kw)
    scale = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    bad = h.clone()
    bad[0] = float("nan")
    out = rollout_imex_diff(_model(2, 2), bad, boxes, 1.0, 0.003, 1, density_scale=scale, **kw)       # the right model
    assert out.steps_ok.tolist() == [0, 1]
    for state in (h, bad):
        with pytest.raises(ValueError, match="override both"):
            rollout_imex_diff(model, state, boxes, 1.0, 0.003, 1, density_scale=scale, **kw)


def test_wrong_types_and_mixed_precision_are_refused():
    model = _model(2, 2)
    args = (_box(2)[None], 1.0, 0.02, 2)
    with pytest.raises(TypeError, match="stabiliser_log"):
        rollout_imex_diff(model, _start(model), *args, kB=KB, m_stab="mean", stabiliser_log={})
    with pytest.raises(TypeError, match="frozen_stabiliser"):
        rollout_imex_diff(model, _start(model), *args, kB=KB, m_stab="mean", frozen_stabiliser=torch.zeros(2, 1, 2, 2))
    with pytest.raises(ValueError, match="spatial axes"):
        rollout_imex_diff(model, _start(model)[0], *args, kB=KB, m_stab="mean")
    with pytest.raises(ValueError, match="float64"):
        rollout_imex_diff(model, _start(model, fp64=False), *args, kB=KB, m_stab="mean")
