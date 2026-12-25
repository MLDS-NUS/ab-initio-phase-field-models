""":class:`aipf.rollout.speedup.SpeedUpSPDE` against :func:`aipf.rollout.imex.rollout_imex`, row by row.

A batch of one runs the same kernels as ``rollout_imex`` and is checked bit for bit where the projection is the
floor (the trust-domain projection's edge distances are a matrix-vector product over the out-of-domain cells
only in ``rollout_imex`` and over every cell here, which rounds differently on the CPU). A batch of several
rows is checked per row at round-off by :func:`_err`, which measures the ``k = 0`` mode and the other modes
each against their own scale (the mean densities are far larger than the fluctuations, and an error in a
row's ``T`` or ``dt`` shows in the fluctuations); a wrong ``T`` in one row and swapped noise streams are
shown to fail it. :func:`rollout_speedup` given a batch (one box for every row or one per row, ``T`` and ``dt``
a number or one per row, one generator per row) returns the engine's run of it bit for bit, each row its batch of
one at round-off, and refuses a noisy batch without a generator per row. The local Hessian is computed once per
input and shared by both arms (:func:`_shared_hessian`): on CUDA it can change in its last bit from one call to
the next in the same process. The models: ``tests/toy_gradient_mobility_model.py`` (two dimensions, six species,
square gradient, a gradient-dependent mobility, ``m_stab="bound"`` refreshed every step) and the
published H/He functional on a small grid (noise, its predictor variants, the fused right-hand side). Also: the
Jacobi largest-eigenvalue solve, the per-cell hook, the device-side failure flags, the refusals, and
``precision`` with TF32 off for the run."""
from __future__ import annotations

import math

import pytest
import torch

from aipf.rollout.imex import rollout_imex
from aipf.rollout.speedup import SpeedUpSPDE, jacobi_largest, largest_eigenvalue, rollout_speedup
from toy_gradient_mobility_model import GradientMobilityToy, initial_state

GRID2 = (12, 10)
TOY_KW = dict(kB=1.0, m_stab="bound", bound_margin=1.0, refresh_every=1, state_proj="floor",
              state_clamp=0.0, mass_restore="shift", clamp_rho=1e-6, noise=None, depth=1.0)
#: largest per-frame error (:func:`_err`) of a correct row: fp32 runs here give up to 4e-5, a 1% error in one
#: row's T gives 1e-3 and more
TOL = {torch.float32: 2e-4, torch.float64: 1e-11}


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def _shared_hessian(monkeypatch):
    """``local_hessian`` evaluated once per (model, rho_bar, kBT) and reused by both arms of a comparison."""
    import aipf.rollout.imex as imex
    real = imex.local_hessian
    cache = {}

    def shared(model, rho_bar, kBT):
        key = (id(model), str(rho_bar.device), rho_bar.dtype, tuple(rho_bar.flatten().tolist()), float(kBT))
        if key not in cache:
            cache[key] = real(model, rho_bar, kBT)
        return cache[key]

    monkeypatch.setattr(imex, "local_hessian", shared)


def _toy(dtype=torch.float32):
    model = GradientMobilityToy(grid=GRID2, n=6, box=tuple(float(g) for g in GRID2), hidden=16)
    return model.to(dtype)


def _toy_rows(B, dtype=torch.complex64):
    return [initial_state(GRID2, 6, seed=s, amp=0.3, dtype=dtype) for s in range(B)]


def _err(a, b):
    """Largest error over the saved frames ``(S, n, *half)`` of ``a`` against ``b``, the ``k = 0`` mode against
    the largest mean density and every other mode against the largest fluctuation amplitude of that frame."""
    ndim = a.dim() - 2
    dc = (slice(None), slice(None)) + (0,) * ndim
    d = (a - b).abs()
    e_dc = d[dc].amax(1) / b[dc].abs().amax(1).clamp(min=1e-300)
    d_k, b_k = d.clone(), b.abs().clone()
    d_k[dc] = 0.0
    b_k[dc] = 0.0
    e_k = d_k.flatten(1).amax(1) / b_k.flatten(1).amax(1).clamp(min=1e-300)
    return float(torch.maximum(e_dc, e_k).max())


def _tol(t):
    return TOL[torch.float64 if t.dtype == torch.complex128 else torch.float32]


def _gens(seeds, device="cpu"):
    return [torch.Generator(device).manual_seed(s) for s in seeds]


def _check_rows(model, out, rows, boxes, Ts, dts, n_steps, save_every, kw, seeds=None):
    """Every row of ``out`` against ``rollout_imex`` on that row alone, with that row's noise stream."""
    errs = []
    for b in range(len(rows)):
        g = None if seeds is None else _gens([seeds[b]], rows[b].device.type)[0]
        ref = rollout_imex(model, rows[b], boxes[b], Ts[b], dts[b], n_steps, save_every=save_every,
                           generator=g, **kw)
        errs.append(_err(out[:, b], ref))
    assert max(errs) < _tol(out), errs
    return errs


def _hhe(grid=(6, 6, 6)):
    from aipf.rollout.spinodal import load_model, trust_domain
    from aipf.system import load
    system = load("hhe")
    model = load_model(system, system.resolve_checkpoint())
    kB = float(system.constants["kB"])
    T = 7000.0
    noise = {"kBT_noise": kB * T, "noise_scale": 1.0, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "ito", "predictor_floor": 1e-4}
    kw = dict(kB=kB, m_stab="max", state_proj="floor", state_clamp=1e-3, domain=None,
              mass_restore="shift", clamp_rho=1e-3, noise=noise)
    rows = []
    for s in range(3):
        g = torch.Generator().manual_seed(5 + s)
        rho = torch.tensor((0.40, 0.38)).view(1, 2, 1, 1, 1) + 0.02 * torch.randn((1, 2, *grid), generator=g)
        rows.append(torch.fft.rfftn(rho, dim=(-3, -2, -1)) / math.prod(grid))
    box = torch.tensor([0.7071 * g for g in grid])
    return model, rows, box, T, kw, trust_domain(system)


# -- the batch-of-one path, bit for bit --------------------------------------------------------------------

@pytest.mark.parametrize("bound_eig", ["exact", "batched"])
def test_toy_bound_refresh_every_step_is_bitwise(bound_eig):
    model = _toy()
    h0 = _toy_rows(1)[0]
    box = torch.tensor([float(g) for g in GRID2])
    ref = rollout_imex(model, h0, box, 0.5, 0.05, 6, save_every=2, **TOY_KW)
    out = rollout_speedup(model, h0, box, 0.5, 0.05, 6, save_every=2, bound_eig=bound_eig, **TOY_KW)
    assert torch.equal(out, ref)


def test_toy_floor_projection_and_float64_bitwise():
    model = _toy(torch.float64)
    h0 = _toy_rows(1, torch.complex128)[0]
    box = torch.tensor([float(g) for g in GRID2], dtype=torch.float64)
    kw = dict(TOY_KW, state_clamp=0.06)
    ref = rollout_imex(model, h0, box, 0.5, 0.05, 4, save_every=2, **kw)
    out = rollout_speedup(model, h0, box, 0.5, 0.05, 4, save_every=2, **kw)
    assert out.dtype == torch.complex128
    assert torch.equal(out, ref)


@pytest.mark.parametrize("noise_eval", ["ito", "midpoint", "kinetic"])
def test_hhe_noisy_batch_of_one_is_bitwise(noise_eval):
    model, rows, box, T, kw, _ = _hhe()
    kw = dict(kw, noise=dict(kw["noise"], noise_eval=noise_eval))
    ref = rollout_imex(model, rows[0], box, T, 5e-3, 4, save_every=2,
                       generator=torch.Generator().manual_seed(11), **kw)
    out = rollout_speedup(model, rows[0], box, T, 5e-3, 4, save_every=2,
                          generator=torch.Generator().manual_seed(11), rhs="model", **kw)
    assert torch.equal(out, ref)


# -- several rows, each against its own rollout_imex ------------------------------------------------------

def test_toy_batch_rows_match_separate_calls():
    model = _toy()
    rows = _toy_rows(3)
    box = torch.tensor([float(g) for g in GRID2])
    Ts, dts = [0.5, 0.6, 0.7], [0.05, 0.05, 0.04]
    eng = SpeedUpSPDE(model, **TOY_KW)
    out = eng.run(torch.cat(rows), box.view(1, 2).expand(3, 2), Ts, dts, 6, save_every=3)
    for b in range(3):
        ref = rollout_imex(model, rows[b], box, Ts[b], dts[b], 6, save_every=3, **TOY_KW)
        assert _err(out[:, b], ref) < TOL[torch.float32]


@pytest.mark.parametrize("rhs", ["model", "fused"])
def test_hhe_noisy_batch_rows_match_separate_calls(rhs):
    model, rows, box, T, kw, dom = _hhe()
    kw = dict(kw, state_proj="domain", domain=dom)
    Ts = [T, 6500.0, 7500.0]
    eng = SpeedUpSPDE(model, rhs=rhs, **kw)
    out = eng.run(torch.cat(rows), box.view(1, 3).expand(3, 3), Ts, 5e-3, 4, save_every=2,
                  generators=[torch.Generator().manual_seed(20 + b) for b in range(3)])
    assert eng.info["rhs"] == rhs
    for b in range(3):
        ref = rollout_imex(model, rows[b], box, Ts[b], 5e-3, 4, save_every=2,
                           generator=torch.Generator().manual_seed(20 + b), **kw)
        assert _err(out[:, b], ref) < TOL[torch.float32]


def test_bound_refresh_batch_with_predictor_noise():
    model, rows, box, T, kw, _ = _hhe()
    kw = dict(kw, m_stab="bound", bound_margin=1.5, refresh_every=2,
              noise=dict(kw["noise"], noise_eval="midpoint"))
    eng = SpeedUpSPDE(model, bound_eig="batched", **kw)
    out = eng.run(torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), T, 5e-3, 5, save_every=5,
                  generators=[torch.Generator().manual_seed(30 + b) for b in range(2)])
    assert eng.info["bound_eig"] == "batched"
    for b in range(2):
        ref = rollout_imex(model, rows[b], box, T, 5e-3, 5, save_every=5,
                           generator=torch.Generator().manual_seed(30 + b), **kw)
        assert _err(out[:, b], ref) < TOL[torch.float32]


def test_the_row_check_catches_a_wrong_T_and_swapped_noise_streams():
    model, rows, box, T, kw, _ = _hhe()
    Ts = [T, 6500.0, 7500.0]
    boxes = [box] * 3
    refs = [rollout_imex(model, rows[b], box, Ts[b], 5e-3, 4, save_every=2,
                         generator=torch.Generator().manual_seed(20 + b), **kw) for b in range(3)]
    batch, boxes_b = torch.cat(rows), box.view(1, 3).expand(3, 3)
    wrong_T = SpeedUpSPDE(model, rhs="model", **kw).run(
        batch, boxes_b, [T, 6500.0 * 1.01, 7500.0], 5e-3, 4, save_every=2, generators=_gens([20, 21, 22]))
    errs = [_err(wrong_T[:, b], refs[b]) for b in range(3)]
    assert errs[0] < TOL[torch.float32] and errs[2] < TOL[torch.float32] and errs[1] > 3 * TOL[torch.float32]
    swapped = SpeedUpSPDE(model, rhs="model", **kw).run(
        batch, boxes_b, Ts, 5e-3, 4, save_every=2, generators=_gens([21, 22, 20]))
    assert min(_err(swapped[:, b], refs[b]) for b in range(3)) > 100 * TOL[torch.float32]
    del boxes


# -- rollout_speedup on a batch ------------------------------------------------------------------------------

@pytest.mark.parametrize("box_form", ["one_box", "box_per_row"])
def test_rollout_speedup_takes_a_batch_and_each_row_is_its_batch_of_one(box_form):
    # (B, n, ...) in, (n_saved, B, n, ...) out: the engine's run of that batch, bit for bit, and each row its own
    # batch of one at round-off
    model = _toy()
    rows = _toy_rows(3)
    box = torch.tensor([float(g) for g in GRID2])
    Ts, dts = [0.5, 0.6, 0.7], [0.05, 0.05, 0.04]
    if box_form == "one_box":
        given, row_boxes = box, [box] * 3
    else:
        given = torch.stack([box, 1.05 * box, 0.95 * box])
        row_boxes = list(given)
    info = {}
    out = rollout_speedup(model, torch.cat(rows), given, Ts, dts, 6, save_every=3, info=info, **TOY_KW)
    assert out.shape == (3, 3, *rows[0].shape[1:]) and out.dtype == rows[0].dtype
    assert info["engine"] == "SpeedUpSPDE" and info["B"] == 3 and info["bound_eig"] == "batched"
    eng = SpeedUpSPDE(model, **TOY_KW).run(torch.cat(rows), torch.stack(row_boxes), Ts, dts, 6, save_every=3)
    assert torch.equal(out, eng)
    for b in range(3):
        one = rollout_speedup(model, rows[b], row_boxes[b], Ts[b], dts[b], 6, save_every=3, **TOY_KW)
        assert one.shape == (3, *rows[0].shape[1:])
        assert _err(out[:, b], one) < TOL[torch.float32]
    if box_form == "box_per_row":           # each row's own box reaches it: the first row's box fails the check
        wrong = rollout_speedup(model, rows[1], box, Ts[1], dts[1], 6, save_every=3, **TOY_KW)
        assert _err(out[:, 1], wrong) > 3 * TOL[torch.float32]


@pytest.mark.parametrize("rhs", ["model", "fused"])
def test_rollout_speedup_noisy_batch_takes_one_generator_per_row(rhs):
    model, rows, box, T, kw, _ = _hhe()
    Ts = torch.tensor([T, 6500.0, 7500.0])                       # B values, here as a tensor
    info = {}
    out = rollout_speedup(model, torch.cat(rows), box, Ts, 5e-3, 4, save_every=2, generator=_gens([20, 21, 22]),
                          rhs=rhs, info=info, **kw)
    assert out.shape == (3, 3, *rows[0].shape[1:]) and info["rhs"] == rhs
    for b in range(3):
        one = rollout_speedup(model, rows[b], box, float(Ts[b]), 5e-3, 4, save_every=2,
                              generator=_gens([20 + b])[0], rhs=rhs, **kw)
        assert _err(out[:, b], one) < TOL[torch.float32]


def test_rollout_speedup_batch_of_one_takes_the_per_row_forms_too():
    model, rows, box, T, kw, _ = _hhe()
    plain = rollout_speedup(model, rows[0], box, T, 5e-3, 4, save_every=2, generator=_gens([11])[0], rhs="model",
                            **kw)
    per_row = rollout_speedup(model, rows[0], box.view(1, 3), [T], [5e-3], 4, save_every=2, generator=_gens([11]),
                              rhs="model", **kw)
    assert plain.shape == (3, *rows[0].shape[1:])
    assert torch.equal(per_row, plain)


def test_rollout_speedup_batch_refusals():
    from aipf.rollout.speedup import _per_row
    model, rows, box, T, kw, _ = _hhe()
    hb = torch.cat(rows)

    def run(box=box, T=T, dt=5e-3, **extra):
        return rollout_speedup(model, hb, box, T, dt, 1, **dict(kw, **extra))
    with pytest.raises(ValueError, match="one torch.Generator per row"):
        run()                                                    # noisy, and no generators
    g = torch.Generator().manual_seed(1)
    with pytest.raises(ValueError, match="a batch of 3 rows takes 3 torch.Generators"):
        run(generator=g)
    with pytest.raises(ValueError, match="different torch.Generator in every row"):
        run(generator=[g, g, torch.Generator().manual_seed(2)])
    with pytest.raises(ValueError, match="generator has 2 entries for a batch of 3 rows"):
        run(generator=_gens([1, 2]))
    gens = _gens([1, 2, 3])
    for bad in (torch.stack([box, box]), box[:2], box.view(1, 1, 3)):
        with pytest.raises(ValueError, match=r"box must be \(3,\), one box for every row, or \(3, 3\)"):
            run(box=bad, generator=gens)
    with pytest.raises(TypeError, match="box must be a tensor"):
        run(box=[1.0, 2.0, 3.0], generator=gens)
    with pytest.raises(ValueError, match="T has 2 entries for a batch of 3 rows"):
        run(T=[T, T], generator=gens)
    with pytest.raises(ValueError, match="dt has 2 entries for a batch of 3 rows"):
        run(dt=[5e-3, 5e-3], generator=gens)
    # a run without noise needs no generators; a number, also a 0-d tensor, is every row's
    assert run(T=torch.tensor(T), noise=None).shape == (2, 3, *rows[0].shape[1:])
    assert _per_row(torch.tensor(0.5), 3, "T") == [0.5] * 3


# -- more of the scheme, several rows each (short runs) ------------------------------------------------------

class _HookToy(GradientMobilityToy):
    """The toy with a ``stabilizer_mobility``: 1.2 times the cells' mean mobility."""

    def stabilizer_mobility(self, rho, T):
        M = self.mobility(rho, T)
        return 1.2 * M.mean(dim=tuple(range(3, M.dim())))[0]


def _toy_batch(B, dtype=torch.float32):
    rows = _toy_rows(B, torch.complex128 if dtype == torch.float64 else torch.complex64)
    box = torch.tensor([float(g) for g in GRID2], dtype=dtype)
    return rows, [box] * B, box.view(1, 2).expand(B, 2)


def test_stabilizer_mobility_hook_refreshed_rows():
    model = _HookToy(grid=GRID2, n=6, box=tuple(float(g) for g in GRID2), hidden=16)
    kw = {k: v for k, v in TOY_KW.items() if k not in ("m_stab", "bound_margin")}
    kw["refresh_every"] = 2
    rows, boxes, boxes_b = _toy_batch(2)
    eng = SpeedUpSPDE(model, **kw)
    out = eng.run(torch.cat(rows), boxes_b, [0.5, 0.6], 0.05, 5, save_every=5)
    assert eng.info["m_stab"] == "hook"
    _check_rows(model, out, rows, boxes, [0.5, 0.6], [0.05] * 2, 5, 5, kw)


@pytest.mark.parametrize("bound_eig", ["exact", "batched"])
def test_toy_headroom_rows(bound_eig):
    model = _toy()
    kw = dict(TOY_KW, state_clamp=0.06, mass_restore="headroom")
    rows, boxes, boxes_b = _toy_batch(2)
    eng = SpeedUpSPDE(model, bound_eig=bound_eig, **kw)
    out = eng.run(torch.cat(rows), boxes_b, [0.5, 0.6], [0.05, 0.04], 4, save_every=2)
    assert eng.info["bound_eig"] == bound_eig
    _check_rows(model, out, rows, boxes, [0.5, 0.6], [0.05, 0.04], 4, 2, kw)


def test_toy_two_dimensional_noise_with_depth_rows():
    model = _toy()
    noise = {"kBT_noise": 0.5, "noise_scale": 0.05, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "ito", "predictor_floor": 1e-4}
    kw = dict(TOY_KW, noise=noise, depth=2.0)
    rows, boxes, boxes_b = _toy_batch(2)
    out = SpeedUpSPDE(model, **kw).run(torch.cat(rows), boxes_b, 0.5, 0.05, 4, save_every=2,
                                       generators=_gens([40, 41]))
    _check_rows(model, out, rows, boxes, [0.5] * 2, [0.05] * 2, 4, 2, kw, seeds=[40, 41])


def test_hhe_domain_headroom_with_mean_refreshed_rows():
    model, rows, box, T, kw, dom = _hhe()
    kw = dict(kw, m_stab="mean", refresh_every=2, state_proj="domain", domain=dom, mass_restore="headroom")
    eng = SpeedUpSPDE(model, **kw)
    out = eng.run(torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), [T, 6500.0], 5e-3, 5, save_every=5,
                  generators=_gens([50, 51]))
    _check_rows(model, out, rows[:2], [box] * 2, [T, 6500.0], [5e-3] * 2, 5, 5, kw, seeds=[50, 51])


@pytest.mark.parametrize("case", ["kinetic", "max_refresh", "float64"])
def test_hhe_noisy_rows(case):
    model, rows, box, T, kw, _ = _hhe()
    if case == "kinetic":
        kw = dict(kw, noise=dict(kw["noise"], noise_eval="kinetic"))
    elif case == "max_refresh":
        kw = dict(kw, refresh_every=2)
    else:
        model = model.double()
        rows = [r.to(torch.complex128) for r in rows]
        box = box.double()
    eng = SpeedUpSPDE(model, **kw)
    out = eng.run(torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), [T, 6500.0], [5e-3, 4e-3], 5,
                  save_every=5, generators=_gens([60, 61]))
    _check_rows(model, out, rows[:2], [box] * 2, [T, 6500.0], [5e-3, 4e-3], 5, 5, kw, seeds=[60, 61])


# -- the pieces ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_jacobi_largest_matches_eigvalsh(n):
    g = torch.Generator().manual_seed(n)
    A = torch.randn(500, n, n, generator=g, dtype=torch.float64)
    C = A @ A.transpose(-1, -2) + 1e-3 * torch.eye(n, dtype=torch.float64)
    C[:3] *= 1e6
    lam, res = jacobi_largest(C)
    ref = torch.linalg.eigvalsh(C)[..., -1]
    assert float(((lam - ref).abs() / ref.abs()).max()) < 1e-13
    assert float(res.max()) < 1e-12
    lam_t, _ = largest_eigenvalue(C.view(5, 100, n, n), "torch")
    assert torch.equal(lam_t.reshape(-1), lam)


def test_cell_fn_hook_is_called_and_changes_nothing():
    model, rows, box, T, kw, _ = _hhe()
    kw = dict(kw, noise=None)
    calls = []

    def cell_fn(rho, kBT, T_):
        calls.append((tuple(rho.shape), tuple(kBT.shape), tuple(T_.shape)))
        B, n = rho.shape[:2]
        flat = rho.permute(0, 2, 3, 4, 1).reshape(-1, n)
        kflat = kBT.view(B, 1, 1, 1).expand(B, *rho.shape[2:]).reshape(-1)
        mu = model.f_local.mu_pointwise(flat, kflat).view(B, *rho.shape[2:], n).permute(0, 4, 1, 2, 3)
        return mu, None

    a = SpeedUpSPDE(model, rhs="fused", cell_fn=cell_fn, **kw).run(
        torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), T, 5e-3, 3)
    b = SpeedUpSPDE(model, rhs="fused", cell_fn="model", **kw).run(
        torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), T, 5e-3, 3)
    assert calls and calls[0] == ((2, 2, 6, 6, 6), (2,), (2,))
    assert torch.equal(a, b)


def test_nonfinite_mobility_is_raised_at_a_save_point():
    model = _toy()
    h0 = _toy_rows(1)[0]
    box = torch.tensor([float(g) for g in GRID2])
    mob = model.mobility
    count = [0]

    def bad_mobility(rho, T):
        count[0] += 1
        M = mob(rho, T)
        return M * float("inf") if count[0] > 5 else M

    model.mobility = bad_mobility
    try:
        with pytest.raises(ValueError, match="non-finite"):
            rollout_speedup(model, h0, box, 0.5, 0.05, 8, save_every=4, bound_eig="batched", **TOY_KW)
    finally:
        del model.mobility


def test_refusals():
    model = _toy()                       # the refusals that concern v_ext and kbt_field: test_rollout_speedup_fields
    with pytest.raises(NotImplementedError, match="stabiliser_log"):
        SpeedUpSPDE(model, stabiliser_log=[], **TOY_KW)
    with pytest.raises(ValueError, match="rhs"):
        SpeedUpSPDE(model, rhs="nope", **TOY_KW)
    with pytest.raises(ValueError, match="graph=True needs a CUDA device"):
        rollout_speedup(model, _toy_rows(1)[0], torch.tensor([12.0, 10.0]), 0.5, 0.05, 1, graph=True,
                        **TOY_KW)
    hmodel, rows, box, T, kw, _ = _hhe()
    with pytest.raises(ValueError, match="one torch.Generator per row"):
        SpeedUpSPDE(hmodel, **kw).run(torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), T, 5e-3, 1)
    g = torch.Generator().manual_seed(1)
    with pytest.raises(ValueError, match="different torch.Generator in every row"):
        SpeedUpSPDE(hmodel, **kw).run(torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), T, 5e-3, 1,
                                      generators=[g, g])


def test_precision_refusals_and_default():
    model, rows, box, T, kw, _ = _hhe()
    for mode in ("fp32", "tf32x3", "fp16"):
        assert SpeedUpSPDE(model, precision=mode, **kw).precision == mode
    # the dtype follows the inputs: a float64 run is a cast, which the message names
    for mode in ("fp64", "ieee", "bf16", "tf32", None):
        with pytest.raises(ValueError, match=r"precision must be one of \['fp32', 'tf32x3', 'fp16'\].*cast_pair"):
            SpeedUpSPDE(model, precision=mode, **kw)
    with pytest.raises(ValueError, match="needs cell_fn='auto' or 'kernel'"):
        SpeedUpSPDE(model, precision="tf32x3", cell_fn="model", **kw)
    with pytest.raises(ValueError, match="needs cell_fn='auto' or 'kernel'"):
        SpeedUpSPDE(model, precision="fp16", cell_fn=lambda rho, kBT, T: None, **kw)
    # fp16 is for noisy ensembles only: refused for a run without noise, also one whose noise amplitude is 0
    silent = dict(kw["noise"], kBT_noise=0.0)
    for noise in (None, silent):
        with pytest.raises(ValueError, match="precision='fp16' is for stochastic ensemble runs only"):
            SpeedUpSPDE(model, precision="fp16", **dict(kw, noise=noise))
    kw = dict(kw, noise=None)
    SpeedUpSPDE(model, precision="tf32x3", **kw)
    with pytest.raises(ValueError, match="needs the fused right-hand side"):
        SpeedUpSPDE(model, rhs="model", precision="tf32x3", **kw).run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    with pytest.raises(ValueError, match="float32 state on CUDA"):
        SpeedUpSPDE(model, rhs="fused", precision="tf32x3", **kw).run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    eng = SpeedUpSPDE(model, rhs="fused", **kw)
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    assert eng.info["precision"] == "fp32" and eng.info["dtype"] == "fp32" and "cell_matmul" not in eng.info
    toy = _toy(torch.float64)
    eng = SpeedUpSPDE(toy, **TOY_KW)
    eng.run(_toy_rows(1, torch.complex128)[0], torch.tensor([[12.0, 10.0]], dtype=torch.float64), [0.5],
            [0.05], 1)
    assert eng.info["precision"] == "fp32" and eng.info["dtype"] == "fp64"


def _tf32_flags():
    return (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32)


def _tf32_off_inside():
    """What a run sees: every one of torch's newer TF32 settings ``"ieee"`` where it has them (torch 2.9 and later;
    torch then refuses to read the older flags), else the older flags off."""
    from aipf.rollout.speedup import _fp32_precision_settings
    settings = _fp32_precision_settings()
    if settings:
        return all(obj.fp32_precision == "ieee" for obj in settings.values())
    return _tf32_flags() == ("highest", False, False)


@pytest.fixture
def _caller_flags():
    """Puts the process's TF32 flags back after a test that sets them as a caller would."""
    saved = _tf32_flags()
    yield
    torch.set_float32_matmul_precision(saved[0])
    torch.backends.cudnn.allow_tf32 = saved[2]


@pytest.mark.parametrize("caller", ["high", "medium", "highest"])
def test_tf32_is_off_during_the_run_and_the_callers_flags_come_back(caller, _caller_flags):
    from aipf.rollout.speedup import model_cell_fn
    model, rows, box, T, kw, _ = _hhe()
    torch.set_float32_matmul_precision(caller)
    torch.backends.cudnn.allow_tf32 = caller != "highest"
    before = _tf32_flags()
    seen = []
    inner = model_cell_fn(model, 3)

    def spy(rho, kBT, T):
        seen.append(_tf32_off_inside())
        return inner(rho, kBT, T)
    eng = SpeedUpSPDE(model, rhs="fused", cell_fn=spy, **kw)
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 2, generators=_gens([3]))
    assert seen and all(seen)
    assert _tf32_flags() == before
    on = caller != "highest"
    assert {k: eng.info["tf32_caller"][k] for k in ("matmul", "cudnn")} == {"matmul": on, "cudnn": on}
    # also where the run raises, and where a chunked box runs the slab loop in this process
    def failing(rho, kBT, T):
        raise RuntimeError("cell function failed")
    with pytest.raises(RuntimeError, match="cell function failed"):
        SpeedUpSPDE(model, rhs="fused", cell_fn=failing, **kw).run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    assert _tf32_flags() == before
    chunked = SpeedUpSPDE(model, cell_fn="model", cell_chunk=100, **kw)
    chunked.run(rows[0], box.view(1, 3), [T], [5e-3], 1, generators=_gens([3]))
    assert chunked.info["launch"] == "this process"
    assert {k: chunked.info["tf32_caller"][k] for k in ("matmul", "cudnn")} == {"matmul": on, "cudnn": on}
    assert chunked.info["precision"] == "fp32" and chunked.info["dtype"] == "fp32"
    assert _tf32_flags() == before


@pytest.fixture
def _caller_fp32_precision():
    """Puts torch's newer TF32 settings (``torch.backends.fp32_precision`` and its children) back after a test that
    sets them as a caller would."""
    from aipf.rollout.speedup import _fp32_precision_settings
    settings = _fp32_precision_settings()
    if "global" not in settings:
        pytest.skip("this torch has no torch.backends.fp32_precision")
    saved = {name: obj.fp32_precision for name, obj in settings.items()}
    yield settings
    for name, obj in settings.items():
        obj.fp32_precision = saved[name]


@pytest.mark.parametrize("setting", ["global", "cuda.matmul"])
def test_tf32_set_through_the_newer_settings_is_off_during_the_run_and_comes_back(setting, _caller_fp32_precision):
    """A caller that set TF32 through ``torch.backends.fp32_precision`` (or a child of it), with which torch refuses
    reads through the older flags, runs as ``rollout_imex`` does: TF32 off inside, every setting back after."""
    from aipf.rollout.speedup import model_cell_fn
    settings = _caller_fp32_precision
    model, rows, box, T, kw, _ = _hhe()
    settings[setting].fp32_precision = "tf32"
    before = {name: obj.fp32_precision for name, obj in settings.items()}
    seen = []
    inner = model_cell_fn(model, 3)

    def spy(rho, kBT, T):
        seen.append({name: obj.fp32_precision for name, obj in settings.items()})
        return inner(rho, kBT, T)
    rollout_imex(model, rows[0], box, T, 5e-3, 1, generator=_gens([3])[0], **kw)
    eng = SpeedUpSPDE(model, rhs="fused", cell_fn=spy, **kw)
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 2, generators=_gens([3]))
    assert seen and all(v == "ieee" for got in seen for v in got.values())
    assert {name: obj.fp32_precision for name, obj in settings.items()} == before
    assert eng.info["tf32_caller"]["fp32_precision"] == before
    assert eng.info["tf32_caller"]["matmul"] == (before["cuda.matmul"] == "tf32")
    with pytest.raises(RuntimeError, match="cell function failed"):
        def failing(rho, kBT, T):
            raise RuntimeError("cell function failed")
        SpeedUpSPDE(model, rhs="fused", cell_fn=failing, **kw).run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    assert {name: obj.fp32_precision for name, obj in settings.items()} == before


def test_a_floor_that_is_not_finite_is_refused_under_headroom_as_rollout_imex_refuses_it():
    model, rows, box, T, kw, _ = _hhe()
    for floor in (float("inf"), float("nan")):
        bad = dict(kw, state_clamp=floor, mass_restore="headroom")
        with pytest.raises(ValueError, match="floor must be finite"):
            rollout_imex(model, rows[0], box, T, 5e-3, 1, generator=_gens([3])[0], **bad)
        for rhs in ("model", "fused"):
            with pytest.raises(ValueError, match="floor must be finite"):
                SpeedUpSPDE(model, rhs=rhs, **bad).run(rows[0], box.view(1, 3), [T], [5e-3], 1,
                                                       generators=_gens([3]))


def test_auto_takes_the_model_path_when_forward_is_changed():
    model, rows, box, T, kw, _ = _hhe()
    eng = SpeedUpSPDE(model, **kw)
    assert eng._resolve_rhs() == "fused"
    handle = model.register_forward_hook(lambda mod, args, out: out)
    try:
        assert eng._resolve_rhs() == "model"
    finally:
        handle.remove()
    handle = model.kernel.register_forward_pre_hook(lambda mod, args: None) \
        if isinstance(model.kernel, torch.nn.Module) else None
    if handle is not None:
        try:
            assert eng._resolve_rhs() == "model"
        finally:
            handle.remove()
    model.forward = lambda *a, **k: type(model).forward(model, *a, **k)
    try:
        assert eng._resolve_rhs() == "model"
    finally:
        del model.forward
    assert eng._resolve_rhs() == "fused"


class _ScaledForwardToy(GradientMobilityToy):
    """The toy with its drift scaled by 1.5: not ``div(M grad mu)`` any more."""

    def forward(self, rho_hat, boxes, T):
        return 1.5 * super().forward(rho_hat, boxes, T)


def test_fused_accepted_for_the_toy_and_refused_where_the_forward_differs():
    model = _toy()
    h0 = _toy_rows(1)[0]
    box = torch.tensor([float(g) for g in GRID2])
    ref = rollout_imex(model, h0, box, 0.5, 0.05, 3, **TOY_KW)
    out = rollout_speedup(model, h0, box, 0.5, 0.05, 3, rhs="fused", **TOY_KW)
    assert _err(out, ref) < TOL[torch.float32]
    other = _ScaledForwardToy(grid=GRID2, n=6, box=tuple(float(g) for g in GRID2), hidden=16)
    with pytest.raises(ValueError, match="does not reproduce"):
        rollout_speedup(other, h0, box, 0.5, 0.05, 1, rhs="fused", **TOY_KW)


# -- CUDA: graph replay and the eigenvalue kernel -------------------------------------------------------------

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_cuda_graph_noisy_batch_of_one_matches_rollout_imex():
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    model = model.cuda()
    h0 = rows[0].cuda()
    rollout_imex(model, h0, box, T, 5e-3, 2, generator=torch.Generator("cuda").manual_seed(1), **kw)
    ref = rollout_imex(model, h0, box, T, 5e-3, 6, save_every=3,
                       generator=torch.Generator("cuda").manual_seed(11), **kw)
    eng = SpeedUpSPDE(model, rhs="model", graph=True, **kw)
    out = eng.run(h0, box.view(1, 3), [T], [5e-3], 6, save_every=3,
                  generators=[torch.Generator("cuda").manual_seed(11)])
    assert eng.info["graph"] is True
    assert torch.equal(out[:, 0], ref)


@cuda
def test_cuda_rollout_speedup_noisy_batch_with_a_graph_and_a_box_per_row():
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    model = model.cuda()
    h = [r.cuda() for r in rows]
    boxes = torch.stack([box, 1.05 * box, 0.95 * box])
    Ts = [T, 6500.0, 7500.0]
    info = {}
    out = rollout_speedup(model, torch.cat(h), boxes, Ts, 5e-3, 6, save_every=3,
                          generator=_gens([20, 21, 22], "cuda"), info=info, **kw)
    assert info["graph"] is True and info["B"] == 3 and info["rhs"] == "fused"
    assert out.shape == (3, 3, *rows[0].shape[1:]) and out.device.type == "cpu"
    again = SpeedUpSPDE(model, **kw).run(torch.cat(h), boxes, Ts, 5e-3, 6, save_every=3,
                                         generators=_gens([20, 21, 22], "cuda"))
    assert torch.equal(again, out)
    for b in range(3):
        one = rollout_speedup(model, h[b], boxes[b], Ts[b], 5e-3, 6, save_every=3,
                              generator=_gens([20 + b], "cuda")[0], **kw)
        assert _err(out[:, b], one) < TOL[torch.float32]


@cuda
@pytest.mark.parametrize("n", [1, 2, 6])
def test_cuda_jacobi_kernel_matches_eigvalsh(n):
    pytest.importorskip("triton")
    g = torch.Generator().manual_seed(n)
    A = torch.randn(3000, n, n, generator=g, dtype=torch.float64)
    C = (A @ A.transpose(-1, -2) + 1e-3 * torch.eye(n, dtype=torch.float64)).cuda()
    lam, res = largest_eigenvalue(C, "kernel")
    lam_t, _ = largest_eigenvalue(C, "torch")
    ref = torch.linalg.eigvalsh(C)[..., -1]
    assert float(((lam - ref).abs() / ref.abs()).max()) < 1e-13
    assert float(((lam_t - ref).abs() / ref.abs()).max()) < 1e-13
    assert float(res.max()) < 1e-12


def test_rows_keep_the_operators_memory_layout():
    from aipf.rollout.speedup import _cat_keep_layout
    a = torch.linalg.inv(torch.randn(1, 5, 4, 6, 6, dtype=torch.float64) + 6 * torch.eye(6, dtype=torch.float64))
    c = _cat_keep_layout([a, 2 * a, a])
    assert c.stride() == a.stride()                   # column-major matrices, as torch.linalg.inv returns them
    assert torch.equal(c[1:2], 2 * a)
    assert _cat_keep_layout([a]) is a


@cuda
@pytest.mark.parametrize("bound_eig", ["exact", "batched"])
def test_cuda_six_species_batch_of_one_is_bitwise_with_a_graph(bound_eig):
    model = _toy().cuda()
    h0 = _toy_rows(1)[0].cuda()
    box = torch.tensor([float(g) for g in GRID2])
    rollout_imex(model, h0, box, 0.5, 0.05, 2, **TOY_KW)
    ref = rollout_imex(model, h0, box, 0.5, 0.05, 6, save_every=2, **TOY_KW)
    eng = SpeedUpSPDE(model, graph=True, bound_eig=bound_eig, **TOY_KW)
    out = eng.run(h0, box.view(1, 2), [0.5], [0.05], 6, save_every=2)
    assert eng.info["graph"] is True
    if bound_eig == "exact":
        assert torch.equal(out[:, 0], ref)
    else:  # the Jacobi solve rounds r differently from eigvalsh wherever r > 1
        assert _err(out[:, 0], ref) < TOL[torch.float32]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_cuda_engine_works_on_its_state_device_not_the_current_one():
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    # a capture on cuda:0 first: a process's later captures on cuda:1 must not use a stream of cuda:0
    first = SpeedUpSPDE(model.to("cuda:0"), rhs="model", graph="auto", **kw)
    first.run(rows[0].to("cuda:0"), box.view(1, 3), [T], [5e-3], 2)
    assert first.info["graph"] is True
    dev = torch.device("cuda:1")
    model, h0 = model.to(dev), rows[0].to(dev)
    gen1 = torch.cuda.default_generators[1]
    with torch.cuda.device(0):
        rollout_imex(model, h0, box, T, 5e-3, 2, **kw)
        state0 = torch.cuda.get_rng_state(0)
        gen1.manual_seed(7)
        ref = rollout_imex(model, h0, box, T, 5e-3, 6, save_every=3, **kw)
        after_ref = torch.cuda.get_rng_state(1)
        gen1.manual_seed(7)
        eng = SpeedUpSPDE(model, rhs="model", graph="auto", **kw)
        out = eng.run(h0, box.view(1, 3), [T], [5e-3], 6, save_every=3)
        assert torch.cuda.current_device() == 0
    assert eng.info["graph"] is True and eng.info["graph_error"] is None
    assert torch.equal(torch.cuda.get_rng_state(0), state0)          # the current device's stream untouched
    assert torch.equal(torch.cuda.get_rng_state(1), after_ref)       # the state's device advanced as by imex
    assert torch.equal(out[:, 0], ref.cpu())


def test_auto_cell_fn_takes_the_model_off_cuda_and_kernel_refuses():
    model, rows, box, T, kw, _ = _hhe()
    kw = dict(kw, noise=None)
    eng = SpeedUpSPDE(model, rhs="fused", **kw)
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    assert eng.info["cell_fn"] == "model" and "cell_fn_auto" in eng.info
    pytest.importorskip("aipf.rollout.cell_kernels")
    with pytest.raises(ValueError, match="the cell kernels run float32 states on CUDA only, and this run is "
                                         "float32 on cpu"):
        SpeedUpSPDE(model, rhs="fused", cell_fn="kernel", **kw).run(rows[0], box.view(1, 3), [T], [5e-3], 1)


def test_a_refused_kernel_names_its_reason():
    from aipf.rollout.speedup import kernel_refusal
    pytest.importorskip("aipf.rollout.cell_kernels")
    model = _hhe()[0]
    assert "this run is float64 on cuda" in kernel_refusal(model, "cuda", torch.float64)
    assert "this run is float32 on cpu" in kernel_refusal(model, "cpu", torch.float32)
    assert kernel_refusal(model, "cuda", torch.float32) == "its local free energy is not float32 on CUDA"
    assert kernel_refusal(_toy(), "cuda", torch.float32) == "its local free energy has no generated form"


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_auto_takes_the_kernel_whenever_it_builds_and_repeats_its_bits(dtype):
    # the choice reads the model's structure, the dtype and the device type, never a timing
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    model = model.to(device="cuda", dtype=dtype)
    cplx = torch.complex128 if dtype == torch.float64 else torch.complex64
    h = [r.to(device="cuda", dtype=cplx) for r in rows[:2]]
    box = box.to(dtype)

    def run():
        eng = SpeedUpSPDE(model, rhs="fused", **kw)
        out = eng.run(torch.cat(h), box.view(1, 3).expand(2, 3), [T, 6500.0], 5e-3, 4, save_every=2,
                      generators=_gens([70, 71], "cuda"))
        return eng, out
    eng, out = run()
    assert "cell_fn_ms" not in eng.info
    if dtype == torch.float32:
        assert eng.info["cell_fn"] == "cell_kernels" and "cell_fn_auto" not in eng.info
    else:
        assert eng.info["cell_fn"] == "model" and "CUDA" in eng.info["cell_fn_auto"]
    assert torch.equal(run()[1], out)
    _check_rows(model, out, h, [box] * 2, [T, 6500.0], [5e-3] * 2, 4, 2, kw, seeds=[70, 71])


# -- why "auto" does not take the kernel -----------------------------------------------------------------

def test_auto_cell_kernel_names_why_it_takes_none(monkeypatch):
    import types

    from aipf.rollout.speedup import auto_cell_kernel
    cell_kernels = pytest.importorskip("aipf.rollout.cell_kernels")
    from aipf.rollout import _nvrtc
    model = _hhe()[0]
    assert auto_cell_kernel(types.SimpleNamespace(), 1e-3) == (None, "no cell kernel for this model")
    monkeypatch.setattr(_nvrtc, "unavailable_reason", lambda: "libnvrtc not found")
    assert auto_cell_kernel(model, 1e-3) == (None, "NVRTC unavailable: libnvrtc not found")
    monkeypatch.setattr(_nvrtc, "unavailable_reason", lambda: None)
    for exc in (OSError("cannot load the builtins library"), RuntimeError("nvrtcCompileProgram failed")):
        def failing(*a, exc=exc, **k):
            raise exc
        monkeypatch.setattr(cell_kernels, "build_cell_fn", failing)
        kern, why = auto_cell_kernel(model, 1e-3)
        assert kern is None and why == f"compile failed: {type(exc).__name__}: {exc}"


@cuda
@pytest.mark.parametrize("failure", ["nvrtc", "compile"])
def test_cuda_auto_falls_back_to_the_model_where_the_kernel_cannot_be_had_and_kernel_raises(monkeypatch,
                                                                                           failure):
    cell_kernels = pytest.importorskip("aipf.rollout.cell_kernels")
    from aipf.rollout import _nvrtc
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    model, h = model.cuda(), rows[0].cuda()
    kw = dict(kw, noise=None)
    if failure == "nvrtc":
        monkeypatch.setattr(_nvrtc, "unavailable_reason", lambda: "libnvrtc not found")
        monkeypatch.setattr(cell_kernels, "build_cell_fn",
                            lambda *a, **k: (_ for _ in ()).throw(OSError("libnvrtc not found")))
        want = "NVRTC unavailable: libnvrtc not found"
    else:
        monkeypatch.setattr(cell_kernels, "build_cell_fn",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("nvrtcCompileProgram failed")))
        want = "compile failed: RuntimeError: nvrtcCompileProgram failed"
    eng = SpeedUpSPDE(model, rhs="fused", **kw)
    eng.run(h, box.view(1, 3), [T], [5e-3], 2)
    assert eng.info["cell_fn"] == "model" and eng.info["cell_fn_auto"] == want
    with pytest.raises((OSError, RuntimeError)):
        SpeedUpSPDE(model, rhs="fused", cell_fn="kernel", **kw).run(h, box.view(1, 3), [T], [5e-3], 2)


# -- the rule of cell_fn="auto": per-cell work against a threshold -------------------------------------------

def _published(name):
    """A published model in float32 (the Lennard-Jones checkpoint loads through the diagnose loader, in float64)."""
    from aipf.system import load
    system = load(name)
    if name == "lj":
        from aipf.diagnose.run import load_model
        return load_model(system, system.resolve_checkpoint()).float()
    from aipf.rollout.spinodal import load_model
    return load_model(system, system.resolve_checkpoint())


def _six_species(widths):
    cell_kernels = pytest.importorskip("aipf.rollout.cell_kernels")
    from test_cell_kernels import SixSpeciesLocal
    return cell_kernels.cell_work(cell_kernels.describe_f_local(SixSpeciesLocal(6, 64, widths)), None)["macs"]


def test_auto_rule_reads_the_structure_and_separates_the_measured_models(monkeypatch):
    # the kernel measured faster for H/He, Lennard-Jones and the six-species model of width 64, slower for Fe/B
    # (one net of four hidden layers of 64) and the six-species model with two ICNN layers of 128
    pytest.importorskip("aipf.rollout.cell_kernels")
    import time

    from aipf.rollout import speedup

    def no_clock(*a, **k):
        raise AssertionError("the rule reads a clock")
    monkeypatch.setattr(time, "perf_counter", no_clock)
    monkeypatch.setattr(time, "time", no_clock)
    limit = speedup.CELL_KERNEL_MAX_WORK
    work = {name: speedup.cell_work(_published(name)) for name in ("hhe", "feb", "lj")}
    assert work == {name: speedup.cell_work(_published(name)) for name in ("hhe", "feb", "lj")}
    assert work["hhe"] <= limit and work["lj"] <= limit < work["feb"]
    assert _six_species((64,)) <= limit < _six_species((128, 128))
    assert speedup.cell_fn_rule(_published("feb")) == {"cell_work": work["feb"], "cell_work_max": limit}


def test_auto_takes_the_model_above_the_threshold_before_compiling(monkeypatch):
    pytest.importorskip("aipf.rollout.cell_kernels")
    from aipf.rollout import _nvrtc
    from aipf.rollout.speedup import CELL_KERNEL_MAX_WORK, auto_cell_kernel, cell_work

    def not_reached(*a, **k):
        raise AssertionError("NVRTC reached")
    monkeypatch.setattr(_nvrtc, "unavailable_reason", not_reached)
    feb = _published("feb")
    kern, why = auto_cell_kernel(feb, 1e-3)
    assert kern is None
    assert why.startswith(f"{cell_work(feb)} multiply-adds per cell, above CELL_KERNEL_MAX_WORK = "
                          f"{CELL_KERNEL_MAX_WORK}")


def test_info_records_the_rule_and_kernel_or_model_still_force_a_side():
    pytest.importorskip("aipf.rollout.cell_kernels")
    from aipf.rollout.speedup import CELL_KERNEL_MAX_WORK, cell_work
    model, rows, box, T, kw, _ = _hhe()
    kw = dict(kw, noise=None)
    eng = SpeedUpSPDE(model, rhs="fused", cell_fn="model", **kw)
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    assert eng.info["cell_fn"] == "model"
    assert eng.info["cell_work"] == cell_work(model) and eng.info["cell_work_max"] == CELL_KERNEL_MAX_WORK


@cuda
def test_cuda_auto_takes_the_model_for_feb_and_kernel_forces_the_kernel():
    pytest.importorskip("aipf.rollout.cell_kernels")
    from aipf.rollout.speedup import CELL_KERNEL_MAX_WORK
    model = _published("feb").cuda()
    grid = (8, 8, 8)
    g = torch.Generator().manual_seed(3)
    rho = torch.tensor((0.10, 0.04)).view(1, 2, 1, 1, 1) + 0.004 * torch.randn((1, 2, *grid), generator=g)
    h = (torch.fft.rfftn(rho, dim=(-3, -2, -1)) / math.prod(grid)).cuda()
    box = torch.tensor([1.4 * x for x in grid]).view(1, 3)
    from aipf.system import load
    kw = dict(kB=float(load("feb").constants["kB"]), m_stab="mean", state_proj="floor", state_clamp=1e-3,
              domain=None, mass_restore="shift", clamp_rho=1e-3, noise=None)
    eng = SpeedUpSPDE(model, rhs="fused", **kw)
    auto = eng.run(h, box, [1800.0], [2e-3], 3)
    assert eng.info["cell_fn"] == "model" and "CELL_KERNEL_MAX_WORK" in eng.info["cell_fn_auto"]
    assert eng.info["cell_work"] > CELL_KERNEL_MAX_WORK
    forced = SpeedUpSPDE(model, rhs="fused", cell_fn="kernel", **kw)
    kern = forced.run(h, box, [1800.0], [2e-3], 3)
    assert forced.info["cell_fn"] == "cell_kernels"
    # the same scheme: the two differ only at round-off
    assert float((kern - auto).abs().max() / auto.abs().max()) < 1e-5


# -- cuBLAS's 32-bit leading dimension ---------------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_apply_mobility_copies_the_gradient_only_above_the_blas_limit(monkeypatch, ndim):
    from aipf.rollout import speedup
    from aipf.spectral import FLUX_EINSUM
    gen = torch.Generator().manual_seed(1)
    grid = (5, 4, 3)[:ndim]
    M = torch.randn((2, 3, 3, *grid), generator=gen)
    grad = torch.randn((2, 3, ndim, *grid), generator=gen)
    seen = []
    real = torch.einsum

    def spy(eq, a, b):
        seen.append(b.is_contiguous())
        return real(eq, a, b)
    monkeypatch.setattr(speedup.torch, "einsum", spy)
    g = grad[:, :, 1]                              # a direction of the stacked gradient: species stride ndim * cells
    plain = real(FLUX_EINSUM[ndim], M, g)
    below = speedup.apply_mobility(M, g, ndim)
    monkeypatch.setattr(speedup, "BLAS_LD_MAX", g.stride(1) - 1)
    above = speedup.apply_mobility(M, g, ndim)
    assert seen == [False, True]
    assert torch.equal(below, plain) and torch.equal(above, plain)


# -- precision: reduced-precision products in the cell kernel, TF32 off ---------------------------------------

#: largest per-frame error (:func:`_err`) over 20 noisy steps of a reduced-precision kernel against the float32
#: one on the small H/He box
REDUCED_TOL = {"tf32x3": 2e-4, "fp16": 5e-2}


@cuda
@pytest.mark.parametrize("mode", ["tf32x3", "fp16"])
def test_cuda_reduced_precision_is_opt_in_and_close(mode):
    pytest.importorskip("triton")
    from aipf.rollout.speedup import PRECISION_CHECK_RTOL
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    model = model.cuda()
    h = rows[0].cuda()
    ref_eng = SpeedUpSPDE(model, rhs="fused", cell_fn="kernel", **kw)
    ref = ref_eng.run(h, box.view(1, 3), [T], [5e-3], 20, save_every=5, generators=_gens([80], "cuda"))
    eng = SpeedUpSPDE(model, rhs="fused", cell_fn="kernel", precision=mode, **kw)
    out = eng.run(h, box.view(1, 3), [T], [5e-3], 20, save_every=5, generators=_gens([80], "cuda"))
    assert ref_eng.info["precision"] == "fp32" and "cell_fn_check" not in ref_eng.info
    assert eng.info["precision"] == mode and eng.info["cell_fn"] == "cell_kernels" and eng.info["graph"] is True
    assert eng.info["cell_fn_check"] <= PRECISION_CHECK_RTOL[mode]
    assert bool(torch.isfinite(torch.view_as_real(out)).all())
    err = _err(out[:, 0], ref[:, 0])
    assert err < REDUCED_TOL[mode], (mode, err, eng.info["cell_fn_check"])


@cuda
@pytest.mark.parametrize("arm", ["model", "fused_model", "kernel", "tf32x3", "fp16"])
def test_cuda_tf32_set_by_the_caller_changes_no_bit(arm, _caller_flags):
    opts = {"model": dict(rhs="model"), "fused_model": dict(rhs="fused", cell_fn="model"),
            "kernel": dict(rhs="fused", cell_fn="kernel"),
            "tf32x3": dict(rhs="fused", cell_fn="kernel", precision="tf32x3"),
            "fp16": dict(rhs="fused", cell_fn="kernel", precision="fp16")}[arm]
    if arm != "model":
        pytest.importorskip("aipf.rollout.cell_kernels")
    if arm in ("tf32x3", "fp16"):
        pytest.importorskip("triton")
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    model, h = model.cuda(), rows[0].cuda()

    def run():
        eng = SpeedUpSPDE(model, **opts, **kw)
        out = eng.run(h, box.view(1, 3), [T], [5e-3], 6, save_every=3, generators=_gens([41], "cuda"))
        return out, eng.info

    def imex():
        return rollout_imex(model, h, box, T, 5e-3, 6, save_every=3, generator=_gens([41], "cuda")[0], **kw)

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    run()                       # on CUDA the first calls in a process can round their last bits differently
    off, info_off = run()
    imex_off = imex()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    on, info_on = run()
    imex_on = imex()
    assert _tf32_flags() == ("high", True, True)
    assert info_off["tf32_caller"] == {"matmul": False, "cudnn": False}
    assert info_on["tf32_caller"] == {"matmul": True, "cudnn": True}
    assert info_on["graph"] is True and info_on["precision"] == opts.get("precision", "fp32")
    assert torch.equal(on, off)
    if torch.cuda.get_device_capability(h.device) >= (8, 0):
        # TF32 exists on this GPU and reaches this model's products: rollout_imex, run under the caller's
        # flags, moves
        assert not torch.equal(imex_on, imex_off)
