"""What every rank of a multi-process test runs, and how a test starts the ranks.

:func:`spawn` starts ``P`` processes (gloo on the CPU, or NCCL with one GPU each), each runs :func:`run_checks`
and saves what it measured to ``out/rank<r>.pt``; the tests read rank 0's file. The checks compare the
slab-decomposed transforms with :class:`aipf.spectral.SpectralOps`, the slab noise with ``torch.randn``, and
:func:`slab_reference.rollout_imex_slab` (the slab time loop with the reference physics) with
:func:`aipf.rollout.imex.rollout_imex` (which every
rank runs alone, so rank 0 holds the reference). Lives on the path ``conftest.py`` sets, so the spawned
processes import it by name."""
from __future__ import annotations

import contextlib
import math
import os
import time
import traceback
from datetime import timedelta

import torch
import torch.distributed as dist


#: A check that leaves ranks waiting fails after this, not after torch's default half hour.
TIMEOUT = timedelta(seconds=180)


def spawn(P: int, out: str, backend: str = "gloo", names=None) -> dict:
    """Run the checks on ``P`` ranks; rank 0's results."""
    import torch.multiprocessing as mp
    mp.spawn(_rank_main, args=(P, out, backend, names), nprocs=P, join=True)
    return torch.load(os.path.join(out, "rank0.pt"), weights_only=False)


def _rank_main(rank: int, P: int, out: str, backend: str, names) -> None:
    torch.set_num_threads(1)
    init = f"file://{os.path.join(out, 'rendezvous')}"
    if backend == "nccl":
        dev = torch.device("cuda", rank)
        torch.cuda.set_device(dev)
        dist.init_process_group("nccl", init_method=init, rank=rank, world_size=P, device_id=dev,
                                timeout=TIMEOUT)
    else:
        dev = torch.device("cpu")
        dist.init_process_group("gloo", init_method=init, rank=rank, world_size=P, timeout=TIMEOUT)
    res = {}
    for name, fn in {**CHECKS, **EXTRA}.items():
        if (name not in names) if names is not None else (name in EXTRA):
            continue
        try:
            res[name] = fn(dev)
        except Exception:
            res[name] = {"error": traceback.format_exc()}
    torch.save(res, os.path.join(out, f"rank{rank}.pt"))
    dist.barrier()
    dist.destroy_process_group()


def _rel(a, b) -> float:
    return float((a - b).abs().max() / b.abs().max())


# -- transforms, reductions, noise -------------------------------------------------------------------------

GRIDS = ((8, 6, 10), (7, 5, 9), (9, 8, 8), (6, 10), (7, 9))


def check_transforms(dev) -> dict:
    from aipf.rollout._multigpu.distributed import SlabGroup, SlabOps
    from aipf.spectral import make_ops
    out = {}
    for grid in GRIDS:
        for dtype in (torch.float32, torch.float64):
            kw = {} if dtype == torch.float32 else {"dtype": dtype}
            full = make_ops(grid, 2, nyquist_mask=True, **kw).to(dev)
            ops = SlabOps(full, SlabGroup())
            alone = SlabOps(full, SlabGroup(alone=True), split=True)
            g = torch.Generator().manual_seed(1)
            f = torch.randn((1, 3, *grid), generator=g, dtype=dtype).to(dev)
            f2 = torch.randn((2, 2, 2, *grid), generator=g, dtype=dtype).to(dev)
            ref, ref2 = full.rfft(f), full.rfft(f2)
            a, b = ops.rfft_many([ops.local_real(f), ops.local_real(f2)])
            back_a, back_b = ops.irfft_many([a, b])
            h = (torch.randn(ref.shape, generator=g, dtype=dtype)
                 + 1j * torch.randn(ref.shape, generator=g, dtype=dtype)).to(dev)
            whole_h = full.irfft(h)
            mean = ops.mean_cells(ops.local_real(f))
            out[(grid, str(dtype))] = {
                "rfft": max(_rel(a, ops.local_modes(ref)), _rel(b, ops.local_modes(ref2))),
                "roundtrip": max(_rel(back_a, ops.local_real(f)), _rel(back_b, ops.local_real(f2))),
                "irfft_any": _rel(ops.irfft(ops.local_modes(h)), ops.local_real(whole_h)),
                "gather_modes": _rel(ops.gather_modes(a), ref),
                **_gathered_on_rank0(ops, a, ref),
                "gather_real": _rel(ops.gather_real(back_a), f),
                "one_rank_split": bool(torch.equal(ops.local_modes(alone.rfft(f)), a)),
                "one_rank_split_inverse": bool(torch.equal(
                    ops.local_real(alone.irfft(alone.local_modes(h))), ops.irfft(ops.local_modes(h)))),
                "mean": _rel(mean, f.mean(dim=tuple(range(-len(grid), 0)))),
                "dc": bool(torch.equal(ops.dc_values(a), ref[(Ellipsis,) + (0,) * len(grid)])),
                "dc_rel": _rel(ops.dc_values(a), ref[(Ellipsis,) + (0,) * len(grid)]),
                "shapes": (ops.real_shape, ops.mode_shape),
            }
    return out


def _gathered_on_rank0(ops, a, ref) -> dict:
    """``gather_modes(..., dst=0)``: the whole half spectrum on rank 0, ``None`` on every other rank."""
    got = ops.gather_modes(a, dst=0)
    flags = [None] * dist.get_world_size()
    dist.all_gather_object(flags, got is None)
    return {"gather_modes_rank0": _rel(got, ref) if got is not None else float("inf"),
            "gather_modes_others_none": all(flags[1:])}


def check_noise(dev) -> dict:
    """Each rank's slab of three successive draws against the same draws of ``torch.randn`` on the whole grid,
    and the generator's state after them. Seeds above ``2**63`` are what ``Generator.seed()`` often returns."""
    from aipf.rollout._multigpu.distributed import SlabGroup, SlabOps
    from aipf.rollout._multigpu.distributed_noise import SlabNoise
    from aipf.spectral import make_ops
    out = {}
    for grid in ((9, 4, 6), (7, 5), (33, 20, 17)):
        for seed in (4, 2**63 + 977):
            ops = SlabOps(make_ops(grid, 3, nyquist_mask=True).to(dev), SlabGroup())
            g = torch.Generator(device=dev).manual_seed(seed)
            ref = torch.Generator(device=dev).manual_seed(seed)
            stream = SlabNoise(ops, 3, g, dev, torch.float32)
            same = []
            for _ in range(3):
                w = stream.draw()
                whole = torch.randn((1, 3, len(grid), *grid), generator=ref, device=dev)
                same.append(bool(torch.equal(w, whole[:, :, :, ops.x0:ops.x1])))
            stream.finish()
            after = torch.randn(5, generator=g, device=dev), torch.randn(5, generator=ref, device=dev)
            out[(grid, seed)] = {"mode": stream.mode, "draws_equal": same,
                                 "generator_equal": bool(torch.equal(g.get_state(), ref.get_state())
                                                         and torch.equal(*after))}
    return out


def check_noise_cuda(dev) -> dict:
    """:func:`check_noise` on a GPU (rank r on GPU ``r % count``): needs no communication, so it runs beside
    a CPU process group on one GPU."""
    return check_noise(torch.device("cuda", dist.get_rank() % torch.cuda.device_count()))


# -- rollouts ------------------------------------------------------------------------------------------------

def hhe_case(dev, grid=(9, 8, 6), mean=(0.40, 0.38), amp=0.02, seed=5):
    """The published H/He model, a perturbed uniform state near the trust domain's outer edge (so the
    projection acts), and the declared solver knobs."""
    from aipf.rollout.spinodal import load_model, trust_domain
    from aipf.system import load
    system = load("hhe")
    model = load_model(system, system.resolve_checkpoint()).to(dev)
    g = torch.Generator().manual_seed(seed)
    rho = torch.tensor(mean).view(1, 2, 1, 1, 1) + amp * torch.randn((1, 2, *grid), generator=g)
    h0 = (torch.fft.rfftn(rho, dim=(-3, -2, -1)) / math.prod(grid)).to(dev)
    box = torch.tensor([0.7071 * gg for gg in grid])
    kB, T = float(system.constants["kB"]), 7000.0
    noise = {"kBT_noise": kB * T, "noise_scale": 1.0, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "ito", "predictor_floor": 1e-4}
    kw = dict(kB=kB, m_stab="max", state_proj="domain", state_clamp=1e-3, domain=trust_domain(system),
              mass_restore="shift", clamp_rho=1e-3, noise=noise, save_every=4)
    return model, h0, box, T, kw


def _compare(model, h0, box, T, dt, steps, dev, kw, seed=11, ref_kw=None, slab_kw=None):
    """The slab run on every rank against rollout_imex (rank 0) and against the slab code alone (one process,
    whole-grid transforms). On a GPU every arm first runs twice briefly: a GPU library can round its first calls
    in a process differently from later ones, and each arm should meet it in the same state."""
    from aipf.rollout._multigpu.distributed import SlabGroup
    from slab_reference import rollout_imex_slab
    from aipf.rollout.imex import rollout_imex

    slab_kw = slab_kw or {}

    def gen():
        return None if kw.get("noise") is None else torch.Generator(device=dev).manual_seed(seed)

    def ref_run(n, **extra):
        return rollout_imex(model, h0, box, T, dt, n, generator=gen(), **(ref_kw or kw), **extra)

    def one_run(n, **extra):
        return rollout_imex_slab(model, h0, box, T, dt, n, generator=gen(), group=SlabGroup(alone=True),
                                 **kw, **slab_kw, **extra)

    if dev.type == "cuda":
        for _ in range(2):
            rollout_imex_slab(model, h0, box, T, dt, 2, generator=gen(), **kw, **slab_kw)
            if dist.get_rank() == 0:
                ref_run(2)
                one_run(2)
    g_slab, stats, log = gen(), {}, [] if kw.get("m_stab") == "bound" else None
    extra = {} if log is None else {"stabiliser_log": log}
    slab = rollout_imex_slab(model, h0, box, T, dt, steps, generator=g_slab, stats=stats, **kw, **slab_kw,
                             **extra)
    if dist.get_rank() != 0:
        return {"stats": stats}
    g_ref, ref_log = gen(), [] if log is not None else None
    ref = rollout_imex(model, h0, box, T, dt, steps, generator=g_ref, **(ref_kw or kw),
                       **({} if ref_log is None else {"stabiliser_log": ref_log}))
    one = one_run(steps)
    dc = (Ellipsis,) + (0,) * (h0.dim() - 2)            # the k = 0 mode of each saved frame

    def drift(tr):
        return float((tr[dc] - tr[:1][dc]).abs().max())
    out = {"stats": stats, "frames": int(ref.shape[0]),
           "rel": [_rel(a, b) for a, b in zip(slab, ref)],
           "one_rank_bitwise": bool(torch.equal(one, ref)),
           "one_rank_rel": max(_rel(a, b) for a, b in zip(one, ref)),
           "generator": (g_ref is None) or bool(torch.equal(g_slab.get_state(), g_ref.get_state())),
           "mass_drift": (drift(slab), drift(ref)),
           "mass_vs_ref": float((slab[dc] - ref[dc]).abs().max())}
    if log is not None:
        out["log"], out["ref_log"] = log, ref_log
    return out


def check_rollout_3d(dev) -> dict:
    model, h0, box, T, kw = hhe_case(dev)
    out = {"ito_max": _compare(model, h0, box, T, 5e-3, 24, dev, kw)}
    mid = dict(kw, m_stab="bound", bound_margin=1.5, refresh_every=5,
               noise=dict(kw["noise"], noise_eval="midpoint"))
    out["midpoint_bound_refresh"] = _compare(model, h0, box, T, 5e-3, 16, dev, mid)
    head = dict(kw, m_stab="mean", mass_restore="headroom")
    out["mean_headroom"] = _compare(model, h0, box, T, 5e-3, 12, dev, head)
    grid = (9, 8, 6)
    g = torch.Generator().manual_seed(3)
    kbt = kw["kB"] * T * (1.0 + 0.05 * torch.rand(grid, generator=g))
    vext = 0.01 * torch.randn((2, *grid), generator=g)
    fields = dict(kw, kbt_field=kbt, v_ext=vext)
    out["kbt_vext"] = _compare(model, h0, box, T, 5e-3, 8, dev, fields)
    m64 = model.double()
    det64 = dict(kw, noise=None)
    out["fp64_det"] = _compare(m64, h0.to(torch.complex128), box.double(), T, 5e-3, 12, dev, det64)
    model.float()
    return out


def six_species_case(dev, grid=(10, 9), seed=2, floor_cells=False):
    from toy_slab_model import N_SPECIES, SixSpecies2D
    model = SixSpecies2D(grid, box=(float(grid[0]), float(grid[1]))).to(dev)
    g = torch.Generator().manual_seed(seed)
    rho = torch.full((1, N_SPECIES, *grid), 1.0 / N_SPECIES) + 0.03 * torch.randn((1, N_SPECIES, *grid),
                                                                                      generator=g)
    if floor_cells:
        rho = rho.clamp(min=0.005)
        rho[0, 0, :3, :2] = 0.004
    h0 = (torch.fft.rfftn(rho, dim=(-2, -1)) / math.prod(grid)).to(dev)
    box = torch.tensor([float(grid[0]), float(grid[1])])
    return model, h0, box


def check_rollout_2d(dev) -> dict:
    model, h0, box = six_species_case(dev)
    base = dict(kB=1.0, m_stab="bound", bound_margin=1.0, refresh_every=1, state_proj="floor",
                state_clamp=0.0, mass_restore="shift", clamp_rho=None, noise=None, save_every=5)
    out = {"bound_refresh": _compare(model, h0, box, 0.2, 0.01, 30, dev, base)}
    model, h0, box = six_species_case(dev, floor_cells=True)
    proj = dict(base, state_clamp=0.01, mass_restore="headroom", m_stab="mean", refresh_every=None,
                bound_margin=None, clamp_rho=1e-3)
    out["floor_headroom"] = _compare(model, h0, box, 0.2, 0.01, 20, dev, proj)
    noisy = dict(proj, mass_restore="shift", depth=1.0,
                 noise={"kBT_noise": 0.01, "noise_scale": 1.0, "noise_mode": "none", "sigma_noise": None,
                        "noise_eval": "ito", "predictor_floor": 1e-3})
    out["noisy_shift"] = _compare(model, h0, box, 0.2, 0.01, 10, dev, noisy)
    return out


def check_rows(dev) -> dict:
    from aipf.rollout._multigpu.distributed_rows import run_rows
    from slab_reference import imex_rows
    model, h0, box, T, kw = hhe_case(dev, grid=(6, 6, 6))
    rows = [{"rho_hat0": h0.cpu(), "box": box, "T": T, "seed": s} for s in (1, 2, 3)]
    block = imex_rows(model, dt=5e-3, n_steps=6, device=dev, **kw)
    got = run_rows(rows, block)
    if dist.get_rank() != 0:
        return {}
    alone = block(rows)
    return {"n": len(got), "bitwise": [bool(torch.equal(a, b)) for a, b in zip(got, alone)]}


def check_three_species_domain(dev) -> dict:
    """The three-species rows of ``tests/unit/test_rollout_three_species_domain.py``, each a box split over the ranks."""
    import test_rollout_three_species_domain as cases    # on the path a spawned process takes from the test's
    return cases.split_box(dev)


def check_options(dev) -> dict:
    """The run options the other checks leave out: ``m_stab="max"`` re-frozen, ``cell_chunk``, a
    ``stabilizer_mobility`` hook (re-frozen too), and a run handed this rank's modes (``grid=``) returning them
    (``frames="local"``)."""
    from aipf.rollout._multigpu.distributed import SlabGroup, SlabOps
    from slab_reference import rollout_imex_slab
    from aipf.spectral import make_ops
    model, h0, box, T, kw = hhe_case(dev)
    out = {"max_refresh": _compare(model, h0, box, T, 5e-3, 12, dev, dict(kw, refresh_every=4)),
           "cell_chunk": _compare(model, h0, box, T, 5e-3, 12, dev, kw, slab_kw={"cell_chunk": 2 * 8 * 6})}

    def hook(rho, T_t):
        return 1.5 * model.mobility(rho.clamp(min=1e-3), T_t).mean(dim=(-3, -2, -1))[0]
    model.stabilizer_mobility = hook
    try:
        hook_kw = {k: v for k, v in kw.items() if k != "m_stab"}
        out["hook_refresh"] = _compare(model, h0, box, T, 5e-3, 12, dev, dict(hook_kw, refresh_every=4))
    finally:
        del model.stabilizer_mobility
    grid = (9, 8, 6)
    ops = SlabOps(make_ops(grid, 2, nyquist_mask=model.ops.nyquist_mask).to(dev), SlabGroup())

    def gen():
        return torch.Generator(device=dev).manual_seed(11)
    whole = rollout_imex_slab(model, h0, box, T, 5e-3, 8, generator=gen(), **kw)
    local = rollout_imex_slab(model, ops.local_modes(h0).clone(), box, T, 5e-3, 8, generator=gen(), grid=grid,
                              frames="local", **kw)
    gathered = ops.gather_modes(local.to(dev)).cpu()
    if dist.get_rank() == 0:
        out["local_frames_and_grid_input_bitwise"] = bool(torch.equal(gathered, whole))
    return out


def _outcome(fn) -> tuple:
    t0 = time.time()
    try:
        fn()
        return None, "", time.time() - t0
    except Exception as exc:
        return type(exc).__name__, str(exc)[:600], time.time() - t0


def check_failures(dev) -> dict:
    """An exception on rank 1 alone (in the model's mobility, during the set-up or during a step) must reach
    every rank quickly, not leave rank 0 waiting for the timeout. Every rank's outcome, gathered."""
    from slab_reference import rollout_imex_slab
    model, h0, box, T, kw = hhe_case(dev)
    rank = dist.get_rank()
    out = {}
    for name, at_call in (("setup", 1), ("step", 3)):
        calls = [0]
        base = type(model).mobility.__get__(model)

        def mobility(rho, T_t, calls=calls, at_call=at_call, base=base):
            calls[0] += 1
            if rank == 1 and calls[0] == at_call:
                raise RuntimeError("injected failure")
            return base(rho, T_t)
        model.mobility = mobility
        try:
            mine = _outcome(lambda: rollout_imex_slab(model, h0, box, T, 5e-3, 6,
                                                      generator=torch.Generator(device=dev).manual_seed(1),
                                                      **kw))
        finally:
            del model.mobility
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, mine)
        out[name] = everyone
    return out


def _one_cell_off(kBT: float, grid, rank: int) -> torch.Tensor:
    kbt = torch.full(grid, kBT, dtype=torch.float64)
    if rank == 1:
        kbt[0, 0, 0] *= 1.01
    return kbt


def check_arguments(dev) -> dict:
    """Arguments that differ between ranks (or generators that do) must raise the same error on every rank
    before any rank waits in a collective the others never make."""
    from slab_reference import rollout_imex_slab
    model, h0, box, T, kw = hhe_case(dev)
    rank = dist.get_rank()

    def gen(seed=1):
        return torch.Generator(device=dev).manual_seed(seed)
    cases = {
        "save_every": lambda: rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=gen(),
                                                **dict(kw, save_every=4 if rank == 0 else 2)),
        "stabiliser_log": lambda: rollout_imex_slab(
            model, h0, box, T, 5e-3, 4, generator=gen(), stabiliser_log=[] if rank == 0 else None,
            **dict(kw, m_stab="bound", bound_margin=1.5)),
        "frames": lambda: rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=gen(),
                                            frames="rank0" if rank == 0 else "local", **kw),
        "generator_state": lambda: rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=gen(1 + rank),
                                                     **kw),
        "no_generator": lambda: rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=None, **kw),
        # one cell of the field differs on rank 1: the shapes agree, the float64 sums do not
        "kbt_field": lambda: rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=gen(),
                                               kbt_field=_one_cell_off(kw["kB"] * T, (9, 8, 6), rank), **kw),
        "same_arguments": lambda: rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=gen(), **kw),
    }
    out = {}
    for name, fn in cases.items():
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, _outcome(fn))
        out[name] = everyone
    return out


def feb_case(dev, grid=(8, 6, 6), mean=(0.10, 0.04), amp=0.004, seed=7):
    """The published Fe/B model (one net over two densities and the temperature, four hidden layers), a
    perturbed uniform state, the floor projection and no noise."""
    from aipf.rollout.spinodal import load_model
    from aipf.system import load
    system = load("feb")
    model = load_model(system, system.resolve_checkpoint()).to(dev)
    g = torch.Generator().manual_seed(seed)
    rho = torch.tensor(mean).view(1, 2, 1, 1, 1) + amp * torch.randn((1, 2, *grid), generator=g)
    h0 = (torch.fft.rfftn(rho, dim=(-3, -2, -1)) / math.prod(grid)).to(dev)
    box = torch.tensor([1.4 * gg for gg in grid])
    kw = dict(kB=float(system.constants["kB"]), m_stab="mean", state_proj="floor", state_clamp=1e-3, domain=None,
              mass_restore="shift", clamp_rho=1e-3, noise=None, save_every=3)
    return model, h0, box, 1800.0, kw


def case_fields(kB: float, T: float, grid, n: int = 2, seed: int = 3):
    """A per-cell kBT within 20% of ``kB T`` and an external potential of 0.05 (energy), float64 (each run casts
    them to its own dtype)."""
    g = torch.Generator().manual_seed(seed)
    kbt = kB * T * (1.0 + 0.2 * (2.0 * torch.rand(grid, generator=g, dtype=torch.float64) - 1.0))
    vext = 0.05 * torch.randn((n, *grid), generator=g, dtype=torch.float64)
    return kbt, vext


def check_speedup_slab(dev) -> dict:
    """The fast slab physics (what ``n_gpus > 1`` runs for one box) over the ranks against itself in one process
    and against :func:`aipf.rollout.speedup.rollout_speedup` (rank 0); the reference slab physics over the same
    ranks against one process, for the level the decomposition reaches. Two published models (H/He with a
    projection that acts, Fe/B), H/He also with a per-cell kBT and an external potential (float32, and float64
    with the model's functions); on CUDA each float32 case runs with its cell kernel too, when it builds."""
    model, h0, box, T, kw = hhe_case(dev)
    mid = dict(kw, m_stab="bound", bound_margin=1.5, refresh_every=5,
               noise=dict(kw["noise"], noise_eval="midpoint"))
    head = dict(kw, m_stab="mean", mass_restore="headroom")
    kbt, vext = case_fields(kw["kB"], T, (9, 8, 6))
    fields = dict(kw, kbt_field=kbt, v_ext=vext)
    feb, feb_h0, feb_box, feb_T, feb_kw = feb_case(dev)
    m64 = load_hhe(dev).double()
    cases = {"ito_max": (model, h0, box, T, 5e-3, 12, kw),
             "midpoint_bound_refresh": (model, h0, box, T, 5e-3, 10, mid),
             "mean_headroom": (model, h0, box, T, 5e-3, 8, head),
             "fields_ito": (model, h0, box, T, 5e-3, 10, fields),
             "feb_mean": (feb, feb_h0, feb_box, feb_T, 2e-3, 6, feb_kw),
             "fp64_fields": (m64, h0.to(torch.complex128), box.double(), T, 5e-3, 8, dict(fields, noise=None))}
    out = {}
    with shared_hessian():
        _speedup_slab_cases(dev, cases, out)
    return out


def _factor_failing_class():
    """:class:`FactorFailingSlab`, built on first use (the slab physics imports the package)."""
    from aipf.rollout._multigpu.speedup_slab import SpeedUpSlabPhysics

    class _FactorFailingSlab(SpeedUpSlabPhysics):
        made: list = []

        def __init__(self, model, ops, *, bad_cell: int, bad_step: int, predictor: bool = False, also=(),
                     on_device: bool = False, **kw):
            super().__init__(model, ops, **kw)
            self.bad = [(int(bad_cell), int(bad_step))] + [(int(c), int(s)) for c, s in also]
            self.predictor, self.on_device = bool(predictor), bool(on_device)
            self.raised_at = None
            type(self).made.append(self)

        def _spoil(self, M):
            """``M`` with each bad cell's matrix negated, from its bad step on, where this slab holds the cell; with
            ``on_device`` the step is compared on the device (the step tensor the failure records read), so that a
            captured step holds the comparison and a replay fails from the bad step on."""
            plane = math.prod(self.ops.real_shape[1:])
            for cell, step in self.bad:
                local = cell - self.ops.x0 * plane
                if not 0 <= local < self.ops.n_local or (not self.on_device and self._step < step):
                    continue
                idx, rem = [], local
                for size in reversed(self.ops.real_shape):
                    idx.append(rem % size)
                    rem //= size
                M = M.clone()
                at = (slice(None), slice(None), slice(None)) + tuple(reversed(idx))
                if self.on_device:
                    self._failure_records(M.device)
                    M[at] *= torch.where(self._step_t >= step, -1.0, 1.0).to(M.dtype)
                else:
                    M[at] *= -1.0
            return M

        def mobility(self, rho, T):
            M = super().mobility(rho, T)
            return M if self.predictor else self._spoil(M)

        def model_mobility(self, rho, T):
            M = super().model_mobility(rho, T)
            return self._spoil(M) if self.predictor else M

        def raise_failures(self):
            try:
                super().raise_failures()
            except torch.linalg.LinAlgError:
                self.raised_at = self._step
                raise
    return _FactorFailingSlab


_FACTOR_FAILING = []


def factor_failing_slab():
    """SpeedUpSPDE's slab physics whose mobility is negated at one cell of the whole grid (``bad_cell``, C order)
    from step ``bad_step`` on, so that the noise factor fails there, and at each further ``(cell, step)`` of
    ``also``: the step's mobility, or with ``predictor`` the mobility at the predicted state of a ``noise_eval``
    predictor. ``made`` lists the instances built, ``raised_at`` the step at which an instance raised the
    failure."""
    if not _FACTOR_FAILING:
        _FACTOR_FAILING.append(_factor_failing_class())
    return _FACTOR_FAILING[0]


def check_noise_factor_failures(dev, graph: bool = False) -> dict:
    """A noise factor that fails at one cell (its mobility negated from step 2 on) on the ranks: the rank whose slab
    holds the cell raises the engine's ``LinAlgError`` (the cell in C order of the whole grid, the step) at the
    first saved frame from that step on, the other ranks :class:`SlabRunError`; one process (rank 0) raises the same
    message. The cell in the last rank's slab with the step's mobility, and in rank 0's with the predicted state's;
    each with the frames gathered on rank 0 (``frames="rank0"``, the save a collective) and kept on each rank
    (``"local"``, the spawn launcher's, the save no collective), a frame saved every second step and only at the
    end. Then cells in both slabs, the last rank's failing first (step 2, rank 0's from step 3) and both from step
    2: the grid's first failure is raised (the earlier step, else the first cell in C order), by its rank alone.
    Last, the cell failing from step 4 by a comparison on the device, so that with ``graph`` (each step captured in a
    CUDA graph, the capture at step 2) a replayed step fails and must name its own step. Every rank's outcome (and the
    step at which its physics raised), gathered."""
    from functools import partial
    from aipf.rollout._multigpu.distributed import SlabGroup
    from aipf.rollout._multigpu.distributed_imex import rollout_imex_slab
    model, h0, box, T, kw = hhe_case(dev)
    grid = (9, 8, 6)
    kw = dict(kw, m_stab="mean")
    rank, P = dist.get_rank(), dist.get_world_size()
    cls = factor_failing_slab()
    out = {}
    plane = grid[1] * grid[2]
    last, first = (grid[0] - 1) * plane + 7, 1 * plane + 5
    cases = [(f"{name}/{frames}/{save_every}", cell, 2, predictor, (), frames, save_every)
             for name, cell, predictor in (("last_rank_step", last, False), ("rank0_predictor", first, True))
             for frames, save_every in (("rank0", 2), ("local", 2), ("local", 4))]
    cases += [("both_last_first/local/4", last, 2, False, ((first, 3),), "local", 4),
              ("both_same_step/local/4", last, 2, False, ((first, 2),), "local", 4),
              ("on_device_step4/local/4", last, 4, False, (), "local", 4)]
    for name, cell, bad_step, predictor, also, frames, save_every in cases:
        noise = dict(kw["noise"], noise_eval="midpoint" if predictor else "ito")

        def run(**extra):
            cls.made.clear()
            return rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=torch.Generator(device=dev).manual_seed(1),
                                     physics=partial(cls, cell_fn="model", bad_cell=cell, bad_step=bad_step,
                                                     predictor=predictor, also=also,
                                                     on_device=name.startswith("on_device")), graph=graph,
                                     frames=frames,
                                     **dict(kw, noise=noise, save_every=save_every), **extra)
        mine = _outcome(run)
        raised_at = cls.made[-1].raised_at if cls.made else None
        everyone = [None] * P
        dist.all_gather_object(everyone, (mine, raised_at))
        alone = None
        if rank == 0:
            alone = (_outcome(lambda: run(group=SlabGroup(alone=True))), cls.made[-1].raised_at)
        want_cell = first if name.startswith("both_same_step") else cell
        out[name] = {"ranks": everyone, "alone": alone, "cell": want_cell, "predictor": predictor,
                     "step": bad_step, "raised_at": save_every}
    return out


def noise_factor_failure_failures(res) -> list:
    """What :func:`check_noise_factor_failures` must find: one rank raises the engine's message for the cell and
    its bad step at the first saved frame from that step on, the others :class:`SlabRunError` naming it; one
    process raises the same message."""
    from aipf.rollout.speedup import noise_factor_message
    bad = []
    if "error" in res:
        return [res["error"]]
    for name, r in res.items():
        want = noise_factor_message(r["cell"], 1, 0, r["step"], r["predictor"])
        kinds = [o[0][0] for o in r["ranks"]]
        holder = [i for i, k in enumerate(kinds) if k is not None and k.endswith("LinAlgError")]
        if len(holder) != 1:
            # each rank's message, so that an unexpected error names its cause
            said = "; ".join(f"rank {i}: {o[0][1][:300]!r}" for i, o in enumerate(r["ranks"]))
            bad.append(f"{name}: ranks raised {kinds} ({said})")
            continue
        (outcome, raised_at) = r["ranks"][holder[0]]
        if outcome[1] != want or raised_at != r["raised_at"]:
            bad.append(f"{name}: rank {holder[0]} raised {outcome[1]!r} at step {raised_at}, want {want!r} at "
                       f"{r['raised_at']}")
        for i, (o, _) in enumerate(r["ranks"]):
            if i != holder[0] and (o[0] != "SlabRunError" or want[:200] not in o[1]):
                bad.append(f"{name}: rank {i} raised {o[0]}: {o[1][:300]!r}, want SlabRunError naming the failure")
        (a_outcome, a_raised) = r["alone"]
        if not str(a_outcome[0]).endswith("LinAlgError") or a_outcome[1] != want or a_raised != r["raised_at"]:
            bad.append(f"{name}: one process raised {a_outcome[:2]} at step {a_raised}, want {want!r} at "
                       f"{r['raised_at']}")
    return bad


def check_slab_graph(dev) -> dict:
    """A split box's step captured in a CUDA graph (``graph`` of
    :func:`aipf.rollout._multigpu.speedup_slab.rollout_speedup_slab`) over the ranks against the same run without
    it: rank 0's frames bit for bit, and every rank's record of the graph and the projection. H/He near the trust
    domain's edge (the projection acting) and with the floor (not acting), both fields with the predictor, a
    refreshed ``"bound"`` stabiliser, and Fe/B (the model's own functions, no noise); 16^3 cells."""
    from aipf.rollout._multigpu.speedup_slab import rollout_speedup_slab
    grid = (16, 16, 16)
    model, h0, box, T, kw = hhe_case(dev, grid=grid)
    kbt, vext = case_fields(kw["kB"], T, grid)
    feb, feb_h0, feb_box, feb_T, feb_kw = feb_case(dev, grid=grid)
    cases = {"domain_ito": (model, h0, box, T, 5e-3, kw),
             "floor_still": (model, h0, box, T, 5e-3, dict(kw, state_proj="floor", domain=None)),
             "fields_midpoint": (model, h0, box, T, 5e-3, dict(kw, kbt_field=kbt, v_ext=vext,
                                                               noise=dict(kw["noise"], noise_eval="midpoint"))),
             "bound_refresh": (model, h0, box, T, 5e-3, dict(kw, m_stab="bound", bound_margin=1.5, refresh_every=3)),
             "feb_det": (feb, feb_h0, feb_box, feb_T, 2e-3, feb_kw)}
    keys = ("graph", "graph_error", "projection_steps", "projection_passes", "group_size", "split", "cell_fn")
    out = {}
    with shared_hessian():
        for name, (m, h, b, Tc, dt, k) in cases.items():

            def gen():
                return None if k.get("noise") is None else torch.Generator(device=dev).manual_seed(11)

            def run(graph, n, stats=None):
                return rollout_speedup_slab(m, h, b, Tc, dt, n, generator=gen(), graph=graph, stats=stats, **k)
            for _ in range(2):
                run(False, 3)
                run(True, 3)
            st_on, st_off = {}, {}
            on = run(True, 9, st_on)
            off = run(False, 9, st_off)
            ranks = [None] * dist.get_world_size()
            dist.all_gather_object(ranks, ({x: st_on.get(x) for x in keys}, {x: st_off.get(x) for x in keys}))
            out[name] = {"ranks": ranks}
            if dist.get_rank() == 0:
                out[name]["bitwise"] = bool(torch.equal(on, off))
    return out


def slab_graph_failures(res) -> list:
    """What :func:`check_slab_graph` must find: on every rank the graph taken (and not where it was off), the same
    projection record with it and without, the projection acting where it is built to; rank 0's frames bit for bit."""
    if "error" in res:
        return [res["error"]]
    bad = []
    for name, r in res.items():
        for rank, (on, off) in enumerate(r["ranks"]):
            if on["graph"] is not True or on["graph_error"] is not None:
                bad.append(f"{name}: rank {rank} took no graph ({on['graph_error']})")
            if off["graph"] is not False:
                bad.append(f"{name}: rank {rank} took a graph with graph=False")
            if (on["projection_steps"], on["projection_passes"]) != (off["projection_steps"], off["projection_passes"]):
                bad.append(f"{name}: rank {rank} projection record {on['projection_steps'], on['projection_passes']} "
                           f"with the graph, {off['projection_steps'], off['projection_passes']} without")
            if on["group_size"] != 2 or on["split"] is not True:
                bad.append(f"{name}: rank {rank} ran on a group of {on['group_size']} (split {on['split']})")
        if name == "domain_ito" and not r["ranks"][0][0]["projection_steps"] > 0:
            bad.append(f"{name}: the projection never acted")
        if not r.get("bitwise"):
            bad.append(f"{name}: rank 0's frames with the graph are not bit for bit those without")
    return bad


def load_hhe(dev):
    """The published H/He model on ``dev`` (a copy of its own)."""
    from aipf.rollout.spinodal import load_model
    from aipf.system import load
    system = load("hhe")
    return load_model(system, system.resolve_checkpoint()).to(dev)


@contextlib.contextmanager
def shared_hessian():
    """``local_hessian`` evaluated once per (model, rho_bar, kBT) and reused by every arm: on CUDA it can change
    in its last bit from one call to the next in the same process."""
    import aipf.rollout._multigpu.distributed_imex as dimex
    import aipf.rollout.imex as imex
    real, cache = imex.local_hessian, {}

    def shared(model, rho_bar, kBT):
        key = (id(model), str(rho_bar.device), rho_bar.dtype, tuple(rho_bar.flatten().tolist()), float(kBT))
        if key not in cache:
            cache[key] = real(model, rho_bar, kBT)
        return cache[key]

    imex.local_hessian = dimex.local_hessian = shared
    try:
        yield
    finally:
        imex.local_hessian = dimex.local_hessian = real


def _kernel_builds(model, clamp_rho) -> bool:
    try:
        from aipf.rollout.cell_kernels import build_cell_fn
        return build_cell_fn(model, clamp_rho=clamp_rho) is not None
    except Exception:
        return False


def _speedup_slab_cases(dev, cases, out) -> None:
    from aipf.rollout._multigpu.distributed import SlabGroup
    from aipf.rollout._multigpu.speedup_slab import rollout_speedup_slab
    from aipf.rollout.speedup import rollout_speedup
    from slab_reference import rollout_imex_slab
    for name, (m, h, b, Tc, dt, steps, k) in cases.items():
        cell_fns = ["model"] + (["kernel"] if dev.type == "cuda" and not name.startswith("fp64")
                                and _kernel_builds(m, k["clamp_rho"]) else [])
        for cf in cell_fns:

            def gen():
                return None if k.get("noise") is None else torch.Generator(device=dev).manual_seed(11)

            def new(n, **extra):
                return rollout_speedup_slab(m, h, b, Tc, dt, n, generator=gen(), cell_fn=cf, **k, **extra)

            def ref(n, **extra):
                return rollout_imex_slab(m, h, b, Tc, dt, n, generator=gen(), **k, **extra)

            def engine(n):
                eng_kw = dict(k, bound_eig="exact") if k.get("refresh_every") else dict(k)
                return rollout_speedup(m, h, b, Tc, dt, n, generator=gen(), rhs="fused", cell_fn=cf, **eng_kw)
            alone = {"group": SlabGroup(alone=True)}
            if dev.type == "cuda":
                for _ in range(2):
                    new(2)
                    ref(2)
                    if dist.get_rank() == 0:
                        new(2, **alone)
                        ref(2, **alone)
                        engine(2)
            st = {}
            new_P = new(steps, stats=st)
            ref_P = ref(steps)
            if dist.get_rank() != 0:
                out[(name, cf)] = {"stats": st}
                continue
            new_1, ref_1, eng = new(steps, **alone), ref(steps, **alone), engine(steps)
            out[(name, cf)] = {
                "stats": st, "frames": int(new_P.shape[0]),
                "new_P_vs_1": max(_rel(a, c) for a, c in zip(new_P, new_1)),
                "new_P_bitwise_1": bool(torch.equal(new_P, new_1)),
                "ref_P_vs_1": max(_rel(a, c) for a, c in zip(ref_P, ref_1)),
                "ref_P_bitwise_1": bool(torch.equal(ref_P, ref_1)),
                "new_1_vs_engine": max(_rel(a, c) for a, c in zip(new_1, eng)),
                "new_1_bitwise_engine": bool(torch.equal(new_1, eng)),
                "new_vs_ref_P": max(_rel(a, c) for a, c in zip(new_P, ref_P)),
            }


def check_n_gpus(dev) -> dict:
    """``n_gpus`` inside a running process group (as under ``torchrun``): one box split over the ranks against
    :func:`aipf.rollout.speedup.rollout_speedup` in one process, a batch of three boxes given to ``rollout_speedup``
    and split by rows against each rank's block run alone, and an ``n_gpus`` that is not the group's size refused
    on every rank (a noisy batch with one noise amplitude per row, and every rank's generators of every row
    against those of the blocks run alone). H/He also with a per-cell kBT and an external potential
    (``"hhe_fields"``), which every rank holds whole; on CUDA the boxes have 16^3 cells, each case runs with the
    cell kernel too, when it builds, and the split box also with the kernel's ``tf32x3`` products, under the
    caller's TF32 flags on and off."""
    from aipf.rollout._multigpu.distributed_rows import row_blocks
    from aipf.rollout.speedup import SpeedUpSPDE, rollout_speedup
    P = dist.get_world_size()
    out = {}
    cuda = dev.type == "cuda"
    with shared_hessian():
        for name, case, grid in (("hhe", hhe_case, (9, 8, 6)), ("hhe_fields", hhe_case, (9, 8, 6)),
                                 ("feb", feb_case, (8, 6, 6))):
            grid = (16, 16, 16) if cuda else grid
            model, h0, box, T, kw = case(dev, grid=grid)
            if name == "hhe_fields":
                kbt, vext = case_fields(kw["kB"], T, grid)
                kw = dict(kw, kbt_field=kbt, v_ext=vext)
            dt = 2e-3 if name == "feb" else 5e-3
            noisy = kw.get("noise") is not None
            kw = dict(kw)
            save_every = kw.pop("save_every")
            cell_fns = ["model"] + (["kernel"] if cuda and _kernel_builds(model, kw["clamp_rho"]) else [])
            for cf in cell_fns:
                def gen(seed=11):
                    return torch.Generator(device=dev).manual_seed(seed) if noisy else None
                info, split_info = {}, {}
                split = rollout_speedup(model, h0, box, T, dt, 6, save_every=save_every, generator=gen(),
                                        cell_fn=cf, n_gpus=P, info=split_info, **kw)
                # rows: three boxes with their own temperatures, seeds and (noisy) noise amplitudes, as one batch
                # of rollout_speedup
                B = 3
                hb = torch.cat([h0] * B)
                boxes = torch.stack([box] * B)
                Ts = [T, 0.98 * T, 1.02 * T]
                kw_rows = dict(kw, noise=dict(kw["noise"], kBT_noise=[kw["kB"] * t for t in Ts])) if noisy else kw
                gens = [gen(20 + b) for b in range(B)]
                rows = rollout_speedup(model, hb, boxes, Ts, dt, 6, save_every=save_every, generator=gens, cell_fn=cf,
                                       n_gpus=P, info=info, **kw_rows)
                states = [None] * P
                dist.all_gather_object(states, [g.get_state() for g in gens] if noisy else [])
                if dist.get_rank() != 0:
                    out[(name, cf)] = {"split_is_none": split is None, "rows_is_none": rows is None}
                    continue
                one = rollout_speedup(model, h0, box, T, dt, 6, save_every=save_every, generator=gen(), cell_fn=cf,
                                      **kw)
                blocks, alone_gens = [], []
                for lo, hi in row_blocks(B, P):
                    kw_block = dict(kw, noise=dict(kw["noise"], kBT_noise=kw_rows["noise"]["kBT_noise"][lo:hi])
                                    ) if noisy else kw
                    e1 = SpeedUpSPDE(model, cell_fn=cf, **kw_block)
                    block_gens = [gen(20 + b) for b in range(lo, hi)]
                    blocks.append(e1.run(hb[lo:hi], boxes[lo:hi], Ts[lo:hi], dt, 6, save_every=save_every,
                                         generators=block_gens))
                    alone_gens += block_gens
                alone = torch.cat(blocks, dim=1)
                gens_end = all(len(r) == len(alone_gens) and all(torch.equal(a, g.get_state())
                                                                  for a, g in zip(r, alone_gens))
                               for r in states) if noisy else True
                out[(name, cf)] = {"split_vs_one": max(_rel(a, c) for a, c in zip(split, one)),
                                   "split_shape": tuple(split.shape) == tuple(one.shape),
                                   "rows_vs_alone": max(_rel(a, c) for a, c in zip(rows, alone)),
                                   "rows_bitwise": bool(torch.equal(rows, alone)), "rows_info": info,
                                   "rows_generators_end": gens_end,
                                   "fields": split_info.get("fields"),
                                   "split_loop": split_info.get("loop_seconds"),
                                   "rows_loop": info.get("loop_seconds"),
                                   "rank_loops": [r.get("loop_seconds") for r in info.get("ranks") or [] if r]}
            if cuda and name == "hhe" and _kernel_builds(model, kw["clamp_rho"]):
                out[(name, "tf32x3")] = _split_precision(model, h0, box, T, dt, save_every, kw, dev, P)
    try:
        model, h0, box, T, kw = hhe_case(dev)
        kw.pop("save_every")
        rollout_speedup(model, h0, box, T, 5e-3, 2, n_gpus=P + 1, **dict(kw, noise=None))
        out["wrong_size"] = None
    except ValueError as exc:
        out["wrong_size"] = str(exc)
    return out


#: The process group's timeout of :func:`rows_wait_main`, and how much longer than that rank 0's block runs.
ROWS_WAIT_TIMEOUT_S, ROWS_WAIT_LONGER_S = 3.0, 6.0


def rows_wait_main(rank: int, P: int, out: str) -> None:
    """A batch split by rows inside a gloo group whose timeout (:data:`ROWS_WAIT_TIMEOUT_S`) is shorter than the
    time rank 0's block runs beyond the other's: rank 1, done first, must wait without a collective of that group
    timing out. Each rank saves ``"ok"`` or its error to ``out/rows_wait<r>.pt``."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{os.path.join(out, 'rendezvous')}", rank=rank,
                            world_size=P, timeout=timedelta(seconds=ROWS_WAIT_TIMEOUT_S))
    from aipf.rollout import speedup
    from aipf.rollout.speedup import rollout_speedup
    run = speedup.SpeedUpSPDE.run

    def slower(self, h, *a, **k):                    # rank 0's block, two rows against one, made far longer
        got = run(self, h, *a, **k)
        if int(h.shape[0]) == 2:
            time.sleep(ROWS_WAIT_LONGER_S)
        return got
    speedup.SpeedUpSPDE.run = slower
    try:
        model, h0, box, T, kw = hhe_case(torch.device("cpu"), grid=(6, 6, 6))
        kw.pop("save_every")
        got = rollout_speedup(model, torch.cat([h0] * 3), torch.stack([box] * 3), T, 5e-3, 2,
                              **dict(kw, noise=None), n_gpus=P)
        res = {"ok": True, "shape": None if got is None else tuple(got.shape)}
    except Exception:
        res = {"ok": False, "error": traceback.format_exc()}
    torch.save(res, os.path.join(out, f"rows_wait{rank}.pt"))
    dist.destroy_process_group()


def _failing_class():
    from aipf.functional.nonlocal_kernel import NonlocalKernel

    class MobilityFailsOnSecondGPU(NonlocalKernel):
        """A :class:`NonlocalKernel` whose mobility raises on ``cuda:1`` (a worker that fails)."""

        def mobility(self, rho, T):
            if rho.device.type == "cuda" and rho.device.index == 1:
                raise RuntimeError("the mobility failed on cuda:1")
            return super().mobility(rho, T)
    MobilityFailsOnSecondGPU.__qualname__ = "MobilityFailsOnSecondGPU"
    return MobilityFailsOnSecondGPU


#: A model class of this module (so that it pickles by module path) whose mobility raises on ``cuda:1``.
MobilityFailsOnSecondGPU = _failing_class()


def failing_on_second_gpu(model):
    """``model`` (a :class:`NonlocalKernel`) as a :class:`MobilityFailsOnSecondGPU`."""
    model.__class__ = MobilityFailsOnSecondGPU
    return model


def _split_precision(model, h0, box, T, dt, save_every, kw, dev, P) -> dict:
    """One box split over the ranks with ``precision="tf32x3"``, 20 noisy steps: against one process with the
    same products, against float32, and under the caller's TF32 flags on against off (every rank)."""
    from aipf.rollout.speedup import rollout_speedup

    def run(n_gpus, precision="tf32x3", info=None):
        g = torch.Generator(device=dev).manual_seed(31)
        return rollout_speedup(model, h0, box, T, dt, 20, save_every=save_every, generator=g, cell_fn="kernel",
                               precision=precision, n_gpus=n_gpus, info=info, **kw)
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    info_off, info_on = {}, {}
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        off = run(P, info=info_off)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        on = run(P, info=info_on)
        back = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    if dist.get_rank() != 0:
        return {"split_is_none": off is None and on is None}
    one, fp32 = run(1), run(1, "fp32")
    return {"split_vs_one": max(_rel(a, c) for a, c in zip(off, one)),
            "split_shape": tuple(off.shape) == tuple(one.shape),
            "tf32_on_bitwise_off": bool(torch.equal(on, off)), "flags_back": back == (True, True),
            "tf32_caller": (info_off.get("tf32_caller"), info_on.get("tf32_caller")),
            "precision": info_off.get("precision"), "cell_fn_check": info_off.get("cell_fn_check"),
            "vs_fp32": max(_rel(a, c) for a, c in zip(off, fp32))}


#: How far the ``tf32x3`` products may move a 20-step run from float32 (largest relative difference of a saved
#: frame): the products agree with float32 at round-off level, which a run carries through its steps.
TF32X3_VS_FP32 = 2e-4


def n_gpus_failures(res, device_type: str) -> list:
    """A split box agrees with one process at the rollout tolerance, and so does a row with its block run alone,
    bit for bit; the ranks other than 0 return ``None``; a wrong ``n_gpus`` is refused; a run with the fields
    records them; a split box records the wall time of its stepping loop, and rows the slowest rank's; the rows'
    generators (each with its own noise amplitude) end on every rank where their blocks run alone leave them.
    ``tf32x3`` on a split box: one process at the rollout tolerance, float32 within :data:`TF32X3_VS_FP32`, the
    caller's TF32 flags change no bit and come back."""
    bad = []
    tol = TOL["rollout"]["torch.float32"]
    for key, r in res.items():
        if key == "wrong_size":
            if r is None or "n_gpus must be" not in r:
                bad.append(f"n_gpus not the group's size: {r!r}")
            continue
        if "split_vs_one" not in r:
            if not all(v for k, v in r.items() if k.endswith("_is_none")):
                bad.append(f"{key}: a rank other than 0 returned frames: {r}")
            continue
        if not r["split_vs_one"] <= tol:
            bad.append(f"{key}: split box vs one process {r['split_vs_one']:.3g} > {tol:g}")
        if not r["split_shape"]:
            bad.append(f"{key}: split box returned another shape")
        if key[1] == "tf32x3":
            if not r["tf32_on_bitwise_off"] or not r["flags_back"]:
                bad.append(f"{key}: the caller's TF32 flags changed the run or did not come back: {r}")
            if tuple({k: c[k] for k in ("matmul", "cudnn")} for c in r["tf32_caller"]) != (
                    {"matmul": False, "cudnn": False}, {"matmul": True, "cudnn": True}):
                bad.append(f"{key}: tf32_caller recorded {r['tf32_caller']}")
            if r["precision"] != "tf32x3" or r["cell_fn_check"] is None:
                bad.append(f"{key}: precision {r['precision']!r}, cell_fn_check {r['cell_fn_check']!r}")
            if not r["vs_fp32"] <= TF32X3_VS_FP32:
                bad.append(f"{key}: tf32x3 vs float32 {r['vs_fp32']:.3g} > {TF32X3_VS_FP32:g}")
            continue
        if not r["rows_vs_alone"] <= tol:
            bad.append(f"{key}: rows vs their blocks run alone {r['rows_vs_alone']:.3g} > {tol:g}")
        if not r["rows_bitwise"]:
            bad.append(f"{key}: rows are not bitwise equal to their blocks run alone")
        if not r["rows_generators_end"]:
            bad.append(f"{key}: the rows' generators do not end, on every rank, where their blocks run alone leave "
                       f"them")
        want = ("v_ext", "kbt_field") if key[0] == "hhe_fields" else ()
        if tuple(r["fields"] or ()) != want:
            bad.append(f"{key}: info['fields'] is {r['fields']!r}, expected {want!r}")
        if not (isinstance(r["split_loop"], float) and r["split_loop"] > 0.0):
            bad.append(f"{key}: a split box's info['loop_seconds'] is {r['split_loop']!r}")
        if not (r["rank_loops"] and r["rows_loop"] == max(r["rank_loops"])):
            bad.append(f"{key}: rows' info['loop_seconds'] {r['rows_loop']!r} is not the slowest rank's of "
                       f"{r['rank_loops']!r}")
    return bad


CHECKS = {"transforms": check_transforms, "noise": check_noise, "rollout_3d": check_rollout_3d,
          "rollout_2d": check_rollout_2d, "rows": check_rows, "options": check_options,
          "failures": check_failures, "arguments": check_arguments}
#: Run only when named.
EXTRA = {"noise_cuda": check_noise_cuda, "speedup_slab": check_speedup_slab, "n_gpus": check_n_gpus,
         "noise_factor_failures": check_noise_factor_failures, "slab_graph": check_slab_graph,
         "three_species_domain": check_three_species_domain,
         "noise_factor_failures_graph": lambda dev: check_noise_factor_failures(dev, graph=True)}


# -- judging the results -------------------------------------------------------------------------------------

#: Largest relative difference allowed between the slab-decomposed and the one-process result: the transforms
#: add their terms in another order, so they agree to a few units of round-off; a rollout carries that through
#: its steps (and through the networks), so its saved frames agree to some tens.
TOL = {"transform": {"torch.float32": 1e-6, "torch.float64": 1e-14},
       "rollout": {"torch.float32": 1e-5, "torch.float64": 1e-12}}

#: Rollout cases in which the state projection is built to act.
PROJECTING = {"ito_max", "midpoint_bound_refresh", "mean_headroom", "kbt_vext", "fp64_det", "floor_headroom",
              "noisy_shift"}


#: Bit-for-bit comparisons that hold only where the platform's libraries round alike. A comparison stays bitwise
#: where both sides make the same library calls on the same data (one process repeating a run; the decomposed
#: transforms run by one process or by several, which differ only in how many transforms a call batches). Two
#: comparisons do not: the ``k = 0`` mode summed by the slab transforms (each plane, then along ``x``) against
#: the whole-grid transform, and the networks evaluated in cell chunks (matrix products with other row counts)
#: against one call. Their rounding is the FFT or BLAS library's choice and differs between CPU platforms, so on
#: the CPU they are held to round-off (:data:`TOL`); on CUDA (cuFFT, cuBLAS), where they were measured equal,
#: they are checked bit for bit.
CPU_ROUNDED = {"transform": {"dc"}, "rollout": {"cell_chunk"}}


def transform_failures(res, device_type: str) -> list:
    bad = []
    for (grid, dtype), r in res.items():
        tol = TOL["transform"][dtype]
        for key in ("rfft", "roundtrip", "irfft_any", "gather_modes", "gather_modes_rank0", "gather_real", "mean"):
            if not r[key] <= tol:
                bad.append(f"{grid} {dtype} {key}: {r[key]:.3g} > {tol:g}")
        if not r["gather_modes_others_none"]:
            bad.append(f"{grid} {dtype}: gather_modes(dst=0) returned a frame on a rank other than 0")
        for key in ("one_rank_split", "one_rank_split_inverse", "dc"):
            if device_type == "cpu" and key in CPU_ROUNDED["transform"]:
                if not r[f"{key}_rel"] <= tol:
                    bad.append(f"{grid} {dtype} {key}: {r[f'{key}_rel']:.3g} > {tol:g}")
            elif not r[key]:
                bad.append(f"{grid} {dtype} {key} is not bitwise")
    return bad


def noise_failures(res, mode: str) -> list:
    bad = []
    for key, r in res.items():
        if r["mode"] != mode:
            bad.append(f"{key}: drew {r['mode']!r}, expected {mode!r}")
        if not all(r["draws_equal"]):
            bad.append(f"{key}: draws differ from torch.randn: {r['draws_equal']}")
        if not r["generator_equal"]:
            bad.append(f"{key}: generator state differs after the draws")
    return bad


def rollout_failures(res, device_type: str, one_rank_bitwise: bool = True) -> list:
    """``one_rank_bitwise``: the slab code alone must reproduce rollout_imex bit for bit (true wherever one
    process repeats its own run bit for bit; on the CPU, to round-off in the cases of :data:`CPU_ROUNDED`)."""
    bad = []
    for name, r in res.items():
        dtype = "torch.float64" if name.startswith("fp64") else "torch.float32"
        tol = TOL["rollout"][dtype]
        worst = max(r["rel"])
        if not worst <= tol:
            bad.append(f"{name}: frame difference {worst:.3g} > {tol:g} ({r['rel']})")
        if not one_rank_bitwise:
            pass
        elif device_type == "cpu" and name in CPU_ROUNDED["rollout"]:
            if not r["one_rank_rel"] <= tol:
                bad.append(f"{name}: the slab code alone differs from rollout_imex by {r['one_rank_rel']:.3g}")
        elif not r["one_rank_bitwise"]:
            bad.append(f"{name}: the slab code alone is not bitwise equal to rollout_imex")
        if not r["generator"]:
            bad.append(f"{name}: generator state differs from rollout_imex's")
        drift, ref_drift = r["mass_drift"]
        if not drift <= ref_drift + 1e-6:
            bad.append(f"{name}: mean density drifts by {drift:.3g} (rollout_imex {ref_drift:.3g})")
        if not r["mass_vs_ref"] <= 1e-6:
            bad.append(f"{name}: mean density differs from rollout_imex's by {r['mass_vs_ref']:.3g}")
        if name in PROJECTING and not r["stats"]["projection_steps"] > 0:
            bad.append(f"{name}: the projection never acted")
        if "log" in r:
            mine = [(e["step"], e["cell"]) for e in r["log"]]
            theirs = [(e["step"], e["cell"]) for e in r["ref_log"]]
            if mine != theirs:
                bad.append(f"{name}: stabiliser log steps/cells differ: {mine} vs {theirs}")
            for a, b in zip(r["log"], r["ref_log"]):
                if not abs(a["r_used"] - b["r_used"]) <= tol * abs(b["r_used"]):
                    bad.append(f"{name}: step {a['step']} stabiliser ratio {a['r_used']} vs {b['r_used']}")
    return bad


def failure_failures(res) -> list:
    """Rank 1 raised the injected error; every other rank raised SlabRunError naming it; nobody waited."""
    bad = []
    for name, everyone in res.items():
        for rank, (kind, msg, seconds) in enumerate(everyone):
            want = "RuntimeError" if rank == 1 else "SlabRunError"
            if kind != want or "injected failure" not in msg:
                bad.append(f"{name}: rank {rank} raised {kind}: {msg!r}, expected {want} naming the failure")
            if seconds > 60:
                bad.append(f"{name}: rank {rank} took {seconds:.0f} s to fail")
    return bad


def argument_failures(res) -> list:
    """Every mismatch raises ValueError on every rank, naming what differs; equal arguments run."""
    names = {"save_every": "save_every", "stabiliser_log": "stabiliser_log", "frames": "frames",
             "generator_state": "generator", "no_generator": "generator=", "kbt_field": "kbt_field"}
    bad = []
    for name, everyone in res.items():
        for rank, (kind, msg, _) in enumerate(everyone):
            if name == "same_arguments":
                if kind is not None:
                    bad.append(f"equal arguments: rank {rank} raised {kind}: {msg}")
            elif kind != "ValueError" or names[name] not in msg:
                bad.append(f"{name}: rank {rank} raised {kind}: {msg!r}")
    return bad


def speedup_slab_failures(res, device_type: str) -> list:
    """The fast slab physics over the ranks agrees with one process at the rollout tolerance, and bit for bit
    where the reference slab physics does; in one process it is the batch-of-one engine (bit for bit on CUDA,
    where both project the same cells the same way); it agrees with the reference slab physics over the ranks."""
    bad = []
    for (name, cf), r in res.items():
        tag = f"{name}/{cf}"
        tol = TOL["rollout"]["torch.float64" if name.startswith("fp64") else "torch.float32"]
        if "error" in r:
            bad.append(f"{tag}: {r['error']}")
            continue
        for key in ("new_P_vs_1", "new_1_vs_engine", "new_vs_ref_P"):
            if not r[key] <= tol:
                bad.append(f"{tag}: {key} {r[key]:.3g} > {tol:g}")
        if r["ref_P_bitwise_1"] and not r["new_P_bitwise_1"]:
            bad.append(f"{tag}: the reference slab physics is bitwise over the ranks, the fast one is not")
        if device_type == "cuda" and not r["new_1_bitwise_engine"]:
            bad.append(f"{tag}: one process is not bitwise equal to the batch-of-one engine")
        want = {"model": "model", "kernel": "cell_kernels"}[cf]
        if r["stats"].get("cell_fn") != want:
            bad.append(f"{tag}: ran with cell_fn {r['stats'].get('cell_fn')!r}")
        want_ops = "kernel" if device_type == "cuda" else "torch"
        if r["stats"].get("matrix_ops") != want_ops:
            bad.append(f"{tag}: ran with matrix_ops {r['stats'].get('matrix_ops')!r}, want {want_ops!r}")
        if name in PROJECTING and not r["stats"].get("projection_steps", 0) > 0:
            bad.append(f"{tag}: the projection never acted")
    return bad
