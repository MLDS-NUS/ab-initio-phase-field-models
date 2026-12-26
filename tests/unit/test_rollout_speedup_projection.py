"""The state projection's exit in :class:`aipf.rollout.speedup.SpeedUpSPDE`.

With the exit a step ends after the projection's first admissibility test, and the host reads one flag, whether a
row failed it, before it runs the rest of the projection (with a graph, a second graph). A row that passes the test
keeps its state bit for bit in every pass, so skipping the rest where no row failed changes no bit, and where a row
failed the same operations run. Each case here runs the engine with the exit forced on and forced off (off, every
pass runs inside the step, as without the exit) and asserts the frames equal bit for bit: the trust-domain projection
active from the initial state (Fe/B, active in some steps and not in others), the floor with a high ``state_clamp``
(H/He, active in every step), the trust-domain projection inactive (H/He from a state well inside the domain), and a
batch of three whose middle row alone is active; on both right-hand sides, on the CPU and on CUDA with and without a
graph, and with both kinds of refresh (the batched bound refresh inside the graph, the eager one between steps).
``info`` records that the exit ran (``projection_exit``, ``None`` without a projection) and in how many steps a row
failed the first test (``projection_steps``); the engine takes the exit by default, on the CPU and on CUDA."""
from __future__ import annotations

import pytest
import torch

import aipf.rollout.imex as imex
from aipf.rollout import speedup
from aipf.rollout.speedup import SpeedUpSPDE
from test_rollout_speedup import _hhe
from test_rollout_speedup_generality import case, _state

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
#: (device, graph) of each run
PATHS = [("cpu", False), pytest.param("cuda", False, marks=cuda), pytest.param("cuda", True, marks=cuda)]
GRID = (6, 6, 6)
STEPS = 6


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def _shared_hessian(monkeypatch):
    """``local_hessian`` evaluated once per (model, rho_bar, kBT) and reused by both arms of a comparison: on CUDA
    it can change in its last bit from one call to the next in the same process."""
    real = imex.local_hessian
    cache = {}

    def shared(model, rho_bar, kBT):
        key = (id(model), str(rho_bar.device), rho_bar.dtype, tuple(rho_bar.flatten().tolist()), float(kBT))
        if key not in cache:
            cache[key] = real(model, rho_bar, kBT)
        return cache[key]

    monkeypatch.setattr(imex, "local_hessian", shared)


def _run(model, h0, box, Ts, dt, kw, device, graph, proj_exit, monkeypatch, n_steps=STEPS, seeds=(40, 41, 42),
         **opts):
    """``(frames, info)`` of the engine on ``h0`` ``(B, n, ...)``, every frame saved, the exit forced to
    ``proj_exit``; where the run is noisy row ``b`` draws from a generator seeded ``seeds[b]``."""
    monkeypatch.setattr(speedup, "_FORCE_PROJECTION_EXIT", proj_exit)
    B = int(h0.shape[0])
    model, h0 = model.to(device), h0.to(device)
    gens = ([torch.Generator(device).manual_seed(seeds[b]) for b in range(B)] if kw.get("noise") is not None
            else None)
    eng = SpeedUpSPDE(model, graph=graph, **opts, **kw)
    out = eng.run(h0, box.view(1, -1).expand(B, -1), Ts, [dt] * B, n_steps, save_every=1, generators=gens)
    monkeypatch.setattr(speedup, "_FORCE_PROJECTION_EXIT", None)
    return out, eng.info


def _on_off(model, h0, box, Ts, dt, kw, device, graph, monkeypatch, **opts):
    """The engine with the exit on and off: the frames equal bit for bit; returns the run with the exit's
    ``info``."""
    on, info = _run(model, h0, box, Ts, dt, kw, device, graph, True, monkeypatch, **opts)
    off, info_off = _run(model, h0, box, Ts, dt, kw, device, graph, False, monkeypatch, **opts)
    assert info["graph"] is graph and info_off["graph"] is graph, (info["graph_error"], info_off["graph_error"])
    assert info["projection_exit"] is True and info_off["projection_exit"] is False
    assert info_off["projection_steps"] is None
    assert bool(torch.isfinite(torch.view_as_real(on)).all())
    assert torch.equal(on, off)
    return info


def _hhe_rows(rows, B):
    """H/He rows: the profiling state (mean densities 0.354 and 0.354, fluctuations of 0.01, well inside the trust
    domain), and in the middle of a batch of three the test state (0.40 and 0.38, fluctuations of 0.02), which
    leaves the domain in every step."""
    inside = [_state((0.354, 0.354), 0.01, GRID, seed) for seed in (5, 7)]
    if B == 1:
        return inside[0]
    return torch.cat([inside[0], rows[0], inside[1]])


# -- the frames, bit for bit -------------------------------------------------------------------------------------

@pytest.mark.parametrize("rhs", ["fused", "model"])
@pytest.mark.parametrize("device, graph", PATHS)
def test_feb_domain_projection_from_the_initial_state(device, graph, rhs, monkeypatch):
    """Fe/B's trust-domain projection is active in some of the first steps and not in others."""
    from aipf.rollout.spinodal import trust_domain
    from aipf.system import load
    model, rows, box, Ts, dt, kw = case("feb")
    kw = dict(kw, state_proj="domain", domain=trust_domain(load("feb")))
    info = _on_off(model, torch.cat(rows), box, Ts, dt, kw, device, graph, monkeypatch, rhs=rhs)
    assert info["rhs"] == rhs
    assert 0 < info["projection_steps"] < STEPS, info["projection_steps"]


@pytest.mark.parametrize("rhs", ["fused", "model"])
@pytest.mark.parametrize("device, graph", PATHS)
def test_hhe_floor_with_a_high_state_clamp_is_active_in_every_step(device, graph, rhs, monkeypatch):
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kw = dict(kw, state_clamp=0.39)
    info = _on_off(model, rows[0], box, [T], 5e-3, kw, device, graph, monkeypatch, rhs=rhs)
    assert info["projection_steps"] == STEPS


@pytest.mark.parametrize("rhs", ["fused", "model"])
@pytest.mark.parametrize("device, graph", PATHS)
def test_hhe_domain_projection_inactive(device, graph, rhs, monkeypatch):
    model, rows, box, T, kw, dom = _hhe(grid=GRID)
    kw = dict(kw, state_proj="domain", domain=dom)
    info = _on_off(model, _hhe_rows(rows, 1), box, [T], 5e-3, kw, device, graph, monkeypatch, rhs=rhs)
    assert info["projection_steps"] == 0


@pytest.mark.parametrize("rhs", ["fused", "model"])
@pytest.mark.parametrize("device, graph", PATHS)
def test_a_batch_of_three_with_one_active_row(device, graph, rhs, monkeypatch):
    model, rows, box, T, kw, dom = _hhe(grid=GRID)
    kw = dict(kw, state_proj="domain", domain=dom)
    h3, Ts = _hhe_rows(rows, 3), [T, 6500.0, 7500.0]
    info = _on_off(model, h3, box, Ts, 5e-3, kw, device, graph, monkeypatch, rhs=rhs)
    assert info["projection_steps"] == STEPS
    # the middle row alone fails the first test: run alone (its own T and noise stream), the others never do
    alone = [_run(model, h3[b:b + 1], box, [Ts[b]], 5e-3, kw, device, graph, True, monkeypatch, seeds=(40 + b,),
                  rhs=rhs)[1] for b in range(3)]
    assert [i["projection_steps"] for i in alone] == [0, STEPS, 0]


#: the two kinds of refresh, with the projection active: (knobs, info["bound_eig"])
REFRESH = {"batched": ({"m_stab": "bound", "bound_margin": 1.5, "refresh_every": 2}, "batched"),
           "eager": ({"m_stab": "mean", "refresh_every": 2}, None),
           "eager_bound": ({"m_stab": "bound", "bound_margin": 1.5, "refresh_every": 2}, "exact")}


@pytest.mark.parametrize("kind", list(REFRESH))
@pytest.mark.parametrize("device, graph", PATHS)
def test_both_kinds_of_refresh(device, graph, kind, monkeypatch):
    """The batched bound refresh runs inside the step (with a graph, a graph of its own for the steps that
    refresh); the eager refreshes run between steps, on the projected state."""
    over, bound_eig = REFRESH[kind]
    model, rows, box, T, kw, dom = _hhe(grid=GRID)
    kw = dict(kw, state_proj="domain", domain=dom, **over)
    opts = {"bound_eig": "exact"} if kind == "eager_bound" else {}
    info = _on_off(model, _hhe_rows(rows, 3), box, [T, 6500.0, 7500.0], 5e-3, kw, device, graph, monkeypatch,
                   **opts)
    assert info["bound_eig"] == bound_eig and info["refresh_every"] == 2
    assert info["projection_steps"] == STEPS


# -- info and the rule -------------------------------------------------------------------------------------------

def test_a_run_without_a_projection_has_no_exit(monkeypatch):
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kw = dict(kw, state_proj="floor", state_clamp=0.0)
    for force in (None, True):
        _, info = _run(model, rows[0], box, [T], 5e-3, kw, "cpu", False, force, monkeypatch, n_steps=2)
        assert info["projection_exit"] is None and info["projection_steps"] is None


@pytest.mark.parametrize("device, graph", PATHS)
def test_the_exit_is_taken_by_default(device, graph, monkeypatch):
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kw = dict(kw, state_clamp=0.39)
    _, info = _run(model, rows[0], box, [T], 5e-3, kw, device, graph, None, monkeypatch, n_steps=3)
    assert info["graph"] is graph
    assert info["projection_exit"] is True and info["projection_steps"] == 3
