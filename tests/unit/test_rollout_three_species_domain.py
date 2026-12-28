"""The trust-domain state projection on a three-species rollout: :func:`aipf.rollout.speedup.rollout_speedup`, and
its slab loop in one process and over two, against :func:`aipf.rollout.imex.rollout_imex`.

Three rows of one small model leave the domain in different ways: ``low`` has its mean density just above the inner
plane, so its thin cells fall below it; ``high`` just under the outer plane; ``absent`` has no third species (exactly
zero in every cell). Every row is ``rollout_imex`` on that row alone at round-off, with both kinds of mass restore, on
both right-hand sides, in float32 and float64, on the CPU and on CUDA with and without a graph; the projection acts in
every step and changes every row. A species that is absent gains density where a cell falls below the inner plane;
``headroom`` drains it again and ``shift`` does not."""
from __future__ import annotations

import math

import pytest
import torch

import dist_checks
from aipf.rollout._multigpu.distributed import SlabGroup
from aipf.rollout._multigpu.speedup_slab import rollout_speedup_slab
from aipf.rollout.imex import rollout_imex
from aipf.rollout.speedup import rollout_speedup
from aipf.solve.trust_domain import in_domain
from aipf.system import TrustDomain
from test_rollout_speedup import TOL, _err
from test_rollout_speedup_generality import _noise, near_threshold_model

GRID = (8, 8, 8)
STEPS, T, DT = 6, 1.0, 1e-2
DOMAIN = TrustDomain(inner=(0.40, 0.50, 0.45), outer=(0.80, 0.90, 0.85))
MEANS = {"low": (0.15, 0.15, 0.15), "high": (0.28, 0.28, 0.28), "absent": (0.20, 0.26, 0.0)}
BOX = torch.tensor([float(g) for g in GRID])

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
#: (device, graph) of each run
PATHS = [("cpu", False), pytest.param("cuda", False, marks=cuda), pytest.param("cuda", True, marks=cuda)]


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def _shared_hessian():
    with dist_checks.shared_hessian():
        yield


def _cells(name, dtype=torch.float32):
    """One row's densities ``(1, 3, *GRID)``: its means with fluctuations of 0.03, none for a species at zero."""
    g = torch.Generator().manual_seed(list(MEANS).index(name))
    mean = torch.tensor(MEANS[name], dtype=dtype).view(1, 3, 1, 1, 1)
    rho = mean + 0.03 * (mean > 0) * torch.randn((1, 3, *GRID), dtype=dtype, generator=g)
    return rho.clamp(min=0.0)


def _rows(device, dtype=torch.float32, names=tuple(MEANS)):
    return [(torch.fft.rfftn(_cells(name, dtype), dim=(-3, -2, -1)) / math.prod(GRID)).to(device) for name in names]


def _kw(mass_restore, **over):
    return {**dict(kB=1.0, m_stab="max", state_proj="domain", domain=DOMAIN, state_clamp=1e-3, clamp_rho=1e-3,
                   mass_restore=mass_restore, noise=_noise(T, 2.0), save_every=2), **over}


def _gens(device, B=len(MEANS)):
    return [torch.Generator(device).manual_seed(30 + b) for b in range(B)]


def test_the_rows_leave_the_domain_as_named():
    inner, outer = torch.tensor(DOMAIN.inner), torch.tensor(DOMAIN.outer)
    for name in MEANS:
        rho = _cells(name)[0].flatten(1).T                                       # (cells, 3)
        below, above = (rho / inner).sum(-1) < 1.0, (rho / outer).sum(-1) > 1.0
        assert bool(in_domain(rho.mean(0), DOMAIN)) and not bool(in_domain(rho, DOMAIN).all())
        assert (int(below.sum()) > 0, int(above.sum()) > 0) == (name != "high", name == "high")
        assert bool((rho[:, 2] == 0.0).all()) is (name == "absent")


@pytest.mark.parametrize("rhs", ["fused", "model"])
@pytest.mark.parametrize("mass_restore", ["shift", "headroom"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device, graph", PATHS)
def test_every_row_is_rollout_imex(device, graph, dtype, mass_restore, rhs):
    model = near_threshold_model(3, 16, 2, "mlp").to(device, dtype)
    rows, kw, info = _rows(device, dtype), _kw(mass_restore), {}

    def fast(**over):
        return rollout_speedup(model, torch.cat(rows), BOX, T, DT, STEPS, generator=_gens(device), info=info,
                               graph=graph, rhs=rhs, **dict(kw, **over))
    free = fast(state_proj="floor", state_clamp=0.0, domain=None)                # no projection
    out = fast()
    assert info["graph"] is graph, info["graph_error"]
    assert info["rhs"] == rhs and info["projection_steps"] == STEPS
    assert bool(torch.isfinite(torch.view_as_real(out)).all())
    for b, (h0, g) in enumerate(zip(rows, _gens(device))):
        ref = rollout_imex(model, h0, BOX, T, DT, STEPS, generator=g, **kw)
        assert _err(out[:, b], ref.to(out.device)) < TOL[dtype], list(MEANS)[b]
        assert _err(free[:, b], ref.to(out.device)) > 1e-2, list(MEANS)[b]       # the projection changed the row
    third = float(out[-1, list(MEANS).index("absent"), 2].abs().max())           # the absent species' largest mode
    assert third < 1e-7 if mass_restore == "headroom" else third > 1e-5, third


@pytest.mark.parametrize("mass_restore", ["shift", "headroom"])
@pytest.mark.parametrize("name", list(MEANS))
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_the_slab_loop_in_one_process_is_rollout_imex(device, name, mass_restore):
    """What a box split over GPUs, or chunked on one, runs: the slab loop's projection calls the same function."""
    model = near_threshold_model(3, 16, 2, "mlp").to(device)
    h0, = _rows(device, names=(name,))
    kw, stats = _kw(mass_restore), {}
    ref = rollout_imex(model, h0, BOX, T, DT, STEPS, generator=_gens(device)[0], **kw)
    out = rollout_speedup_slab(model, h0, BOX, T, DT, STEPS, generator=_gens(device)[0], stats=stats,
                               cell_chunk=128, group=SlabGroup(alone=True), **kw)
    assert stats["projection_steps"] == STEPS
    assert _err(out, ref.to(out.device)) < TOL[torch.float32]


def split_box(dev):
    """What each rank of the split-box test runs (:func:`dist_checks.check_three_species_domain`): every row with both
    mass restores as one box over the ranks; ``{case: (error against rollout_imex, steps the projection acted in)}``."""
    out = {}
    for dtype in (torch.float32, torch.float64):
        model = near_threshold_model(3, 16, 2, "mlp").to(dev, dtype)
        for name, h0 in zip(MEANS, _rows(dev, dtype)):
            for mass_restore in ("shift", "headroom"):
                kw, stats = _kw(mass_restore), {}
                got = rollout_speedup_slab(model, h0, BOX, T, DT, STEPS, generator=_gens(dev)[0], stats=stats,
                                           group=SlabGroup(), **kw)
                ref = rollout_imex(model, h0, BOX, T, DT, STEPS, generator=_gens(dev)[0], **kw)
                out[str(dtype), name, mass_restore] = (None if got is None else _err(got, ref.to(got.device)),
                                                       stats["projection_steps"])
    return out


def test_a_box_split_over_two_processes_is_rollout_imex(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), names={"three_species_domain"})["three_species_domain"]
    assert "error" not in res, res.get("error")
    assert len(res) == 2 * 2 * len(MEANS) and all(steps == STEPS for _, steps in res.values())
    for (dtype, name, mass_restore), (err, _) in res.items():
        assert err < {str(d): tol for d, tol in TOL.items()}[dtype], (dtype, name, mass_restore, err)


@pytest.mark.parametrize("fast", [False, True])
def test_a_domain_of_another_number_of_species_is_refused(fast):
    model = near_threshold_model(3, 16, 2, "mlp")
    kw = _kw("shift", domain=TrustDomain(inner=(0.4, 0.5), outer=(0.8, 0.9)))
    run = rollout_speedup if fast else rollout_imex
    with pytest.raises(ValueError, match="3 channels but domain declares 2"):
        run(model, _rows("cpu")[0], BOX, T, DT, 1, generator=_gens("cpu")[0], **kw)
