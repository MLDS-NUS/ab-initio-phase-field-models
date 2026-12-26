"""The fast per-cell physics on a slab-decomposed box (what ``n_gpus > 1`` runs for one box).

In one process it is :func:`aipf.rollout.speedup.rollout_speedup` with the same per-cell function, bit for bit
where the projection is the floor (the trust-domain projection rounds differently on the CPU, as there), for the
published H/He and Fe/B models. Over two CPU processes (gloo, :func:`dist_checks.spawn`) it agrees with itself in
one process at the level the reference slab physics reaches, and with the reference slab physics over the same
processes; on two GPUs the same check runs with the cell kernel too. The per-cell matrix products are the engine's
(:mod:`aipf.rollout.cell_matrix`: the generated kernels on CUDA, the torch products elsewhere or where forced), and a
failed noise factor raises the engine's message at the saved frame on the rank whose slab holds the cell, the
others :class:`SlabRunError`. A model whose drift is not the fused form (``tests/toy_gradient_mobility_model.py``, a
gradient-dependent mobility) is refused."""
from __future__ import annotations

import math

import pytest
import torch

import dist_checks
from aipf.rollout._multigpu.distributed import SlabGroup
from aipf.rollout._multigpu.speedup_slab import SpeedUpSlabPhysics, rollout_speedup_slab
from aipf.rollout.speedup import rollout_speedup
from toy_gradient_mobility_model import GradientMobilityToy, initial_state

GRID2 = (12, 10)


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


def _hhe(grid=(6, 6, 6)):
    from aipf.rollout.spinodal import load_model
    from aipf.system import load
    system = load("hhe")
    model = load_model(system, system.resolve_checkpoint())
    kB, T = float(system.constants["kB"]), 7000.0
    g = torch.Generator().manual_seed(5)
    rho = torch.tensor((0.40, 0.38)).view(1, 2, 1, 1, 1) + 0.02 * torch.randn((1, 2, *grid), generator=g)
    h0 = torch.fft.rfftn(rho, dim=(-3, -2, -1)) / math.prod(grid)
    noise = {"kBT_noise": kB * T, "noise_scale": 1.0, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "ito", "predictor_floor": 1e-4}
    kw = dict(kB=kB, m_stab="max", state_proj="floor", state_clamp=1e-3, domain=None, mass_restore="shift",
              clamp_rho=1e-3, noise=noise, save_every=2)
    return model, h0, torch.tensor([0.7071 * x for x in grid]), T, kw


def _feb(grid=(6, 6, 6)):
    from aipf.rollout.spinodal import load_model
    from aipf.system import load
    system = load("feb")
    model = load_model(system, system.resolve_checkpoint())
    kB, T = float(system.constants["kB"]), 1800.0
    g = torch.Generator().manual_seed(7)
    rho = torch.tensor((0.10, 0.04)).view(1, 2, 1, 1, 1) + 0.004 * torch.randn((1, 2, *grid), generator=g)
    h0 = torch.fft.rfftn(rho, dim=(-3, -2, -1)) / math.prod(grid)
    noise = {"kBT_noise": kB * T, "noise_scale": 1.0, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "ito", "predictor_floor": 1e-4}
    kw = dict(kB=kB, m_stab="mean", state_proj="floor", state_clamp=1e-3, domain=None, mass_restore="shift",
              clamp_rho=1e-3, noise=noise, save_every=2)
    return model, h0, torch.tensor([1.4 * x for x in grid]), T, kw


def _alone(**kw):
    return dict(group=SlabGroup(alone=True), **kw)


@pytest.mark.parametrize("system, noise_eval", [("hhe", "ito"), ("hhe", "midpoint"), ("hhe", None),
                                                ("feb", "ito"), ("feb", None)])
def test_one_process_is_the_batch_of_one_engine_bitwise(system, noise_eval):
    model, h0, box, T, kw = {"hhe": _hhe, "feb": _feb}[system]()
    dt = {"hhe": 5e-3, "feb": 2e-3}[system]
    kw = dict(kw, noise=None if noise_eval is None else dict(kw["noise"], noise_eval=noise_eval))

    def gen():
        return torch.Generator().manual_seed(11)
    eng = rollout_speedup(model, h0, box, T, dt, 6, generator=gen(), rhs="fused", cell_fn="model", **kw)
    st = {}
    out = rollout_speedup_slab(model, h0, box, T, dt, 6, generator=gen(), cell_fn="model", stats=st,
                               **_alone(**kw))
    assert st["cell_fn"] == "model" and st["matrix_ops"] == "torch"
    assert torch.equal(out, eng)


def _with_fields(kw, T, which, grid=(6, 6, 6)):
    kbt, v = dist_checks.case_fields(kw["kB"], T, grid)
    return dict(kw, **{"kbt": {"kbt_field": kbt}, "v": {"v_ext": v}, "both": {"kbt_field": kbt, "v_ext": v}}[which])


@pytest.mark.parametrize("system, noise_eval", [("hhe", "ito"), ("hhe", "midpoint"), ("hhe", None),
                                                ("feb", "ito"), ("feb", "kinetic")])
@pytest.mark.parametrize("which", ["kbt", "v", "both"])
def test_one_process_with_fields_is_the_batch_of_one_engine_bitwise(system, noise_eval, which):
    """The slab physics hands its per-cell function each cell's kBT and adds v_ext to its mu_loc as the engine's
    fused path does; the loop scales the noise draw and takes the mean kBT as the engine does."""
    model, h0, box, T, kw = {"hhe": _hhe, "feb": _feb}[system]()
    dt = {"hhe": 5e-3, "feb": 2e-3}[system]
    kw = _with_fields(dict(kw, noise=None if noise_eval is None else dict(kw["noise"], noise_eval=noise_eval)),
                      T, which)

    def gen():
        return torch.Generator().manual_seed(11)
    eng = rollout_speedup(model, h0, box, T, dt, 6, generator=gen(), rhs="fused", cell_fn="model", **kw)
    out = rollout_speedup_slab(model, h0, box, T, dt, 6, generator=gen(), cell_fn="model", **_alone(**kw))
    assert torch.equal(out, eng)
    # and the fields change the run: without them it is another trajectory
    plain = {k: v for k, v in kw.items() if k not in ("kbt_field", "v_ext")}
    other = rollout_speedup_slab(model, h0, box, T, dt, 6, generator=gen(), cell_fn="model", **_alone(**plain))
    assert not torch.equal(other, out)


def test_the_fields_entry_is_the_whole_field_entry():
    """``fields=``: the whole fields already checked (the run's dtype, with their float64 sums), of which each rank
    moves only its own slab to its device; the same run as ``kbt_field`` and ``v_ext``, bit for bit."""
    model, h0, box, T, kw = _hhe()
    kbt, v = dist_checks.case_fields(kw["kB"], T, (6, 6, 6))
    k32, v32 = kbt.float(), v.float()
    given = {"kbt": k32, "v": v32, "checksum": {"kbt": float(k32.sum(dtype=torch.float64)),
                                                 "v": float(v32.sum(dtype=torch.float64))}}

    def run(**extra):
        return rollout_speedup_slab(model, h0, box, T, 5e-3, 4, generator=torch.Generator().manual_seed(2),
                                    cell_fn="model", **_alone(**kw, **extra))
    assert torch.equal(run(fields=given), run(kbt_field=kbt, v_ext=v))
    assert torch.equal(run(fields=dict(given, v=None)), run(kbt_field=kbt))
    with pytest.raises(ValueError, match="not both"):
        run(fields=given, kbt_field=kbt)
    with pytest.raises(ValueError, match="kbt_field must have shape"):
        run(fields=dict(given, kbt=k32[:5]))
    with pytest.raises(ValueError, match="v_ext must have shape"):
        run(fields=dict(given, v=v32[:1]))


def test_the_fingerprint_reads_each_fields_shape_and_sum():
    """What the ranks compare before their first collective: a field that differs in one cell, or in shape, is
    seen; the ``fields=`` entry gives its checksums."""
    from aipf.rollout._multigpu.distributed_imex import _fingerprint
    model, h0, box, T, kw = _hhe()
    kbt, v = dist_checks.case_fields(kw["kB"], T, (6, 6, 6))
    kw = {k: val for k, val in kw.items() if k != "save_every"}

    def fp(**fields):
        args = {"v_ext": None, "kbt_field": None, "fields": None, **fields}
        return _fingerprint(model, h0, box, T, 5e-3, 4, generator=None, stabiliser_log=None, physics=None,
                            grid=None, **args, **kw)
    base = fp(kbt_field=kbt, v_ext=v)
    assert base["kbt_field"] == ((6, 6, 6), repr(float(kbt.sum(dtype=torch.float64))))
    assert base["v_ext"] == ((2, 6, 6, 6), repr(float(v.sum(dtype=torch.float64))))
    off = kbt.clone()
    off[1, 2, 3] *= 1.0 + 1e-9
    assert fp(kbt_field=off, v_ext=v) != base and fp(kbt_field=kbt, v_ext=v) == base
    assert fp(kbt_field=kbt)["v_ext"] is None
    given = fp(fields={"kbt": kbt.float(), "v": None, "checksum": {"kbt": 1.25}})
    assert given["kbt_field"] == ((6, 6, 6), repr(1.25)) and given["v_ext"] is None


def test_a_per_cell_hook_with_a_field_is_refused():
    model, h0, box, T, kw = _hhe()

    def hook(rho, kBT, T):
        from aipf.rollout.speedup import model_cell_fn
        return model_cell_fn(model, 3, mobility=False)(rho, kBT, T)
    for which in ("kbt", "v"):
        with pytest.raises(ValueError, match="hook"):
            rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=torch.Generator().manual_seed(1),
                                 cell_fn=hook, **_alone(**_with_fields(kw, T, which)))


def test_precision_on_the_slab_is_checked_as_on_the_engine():
    model, h0, box, T, kw = _hhe()
    g = torch.Generator().manual_seed(1)
    with pytest.raises(ValueError, match=r"precision must be one of \['fp32', 'tf32x3', 'fp16'\]"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=g, precision="fp64", **_alone(**kw))
    with pytest.raises(ValueError, match="needs cell_fn='auto' or 'kernel'"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=g, precision="tf32x3", cell_fn="model",
                             **_alone(**kw))
    with pytest.raises(ValueError, match="precision='tf32x3' needs a float32 state on CUDA"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=g, precision="tf32x3", **_alone(**kw))


def test_a_model_whose_drift_is_not_the_fused_form_is_refused():
    model = GradientMobilityToy(grid=GRID2, n=6, box=tuple(float(g) for g in GRID2), hidden=16)
    h0 = initial_state(GRID2, 6, seed=0, amp=0.3)
    box = torch.tensor([float(g) for g in GRID2])
    kw = dict(kB=1.0, m_stab="bound", bound_margin=1.0, refresh_every=1, state_proj="floor", state_clamp=0.06,
              mass_restore="shift", clamp_rho=1e-6, noise=None, depth=1.0)
    with pytest.raises(NotImplementedError, match="fused right-hand side"):
        rollout_speedup_slab(model, h0, box, 0.5, 0.05, 2, cell_fn="model", **_alone(**kw))


def test_auto_takes_the_model_off_cuda_and_says_why():
    model, h0, box, T, kw = _hhe()
    st = {}
    rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=torch.Generator().manual_seed(1), stats=st,
                         **_alone(**kw))
    assert st["cell_fn"] == "model"
    assert "CUDA" in st["cell_fn_auto"]


def test_refusals():
    model, h0, box, T, kw = _hhe()
    g = torch.Generator().manual_seed(1)
    with pytest.raises(ValueError, match="cell_fn"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=g, cell_fn="fast", **_alone(**kw))
    with pytest.raises(ValueError, match="builds its own physics"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=g, physics=object(), **_alone(**kw))
    with pytest.raises(ValueError, match="kernel"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=g, cell_fn="kernel", **_alone(**kw))


def test_a_per_cell_function_that_is_not_the_model_is_refused():
    model, h0, box, T, kw = _hhe()

    def wrong(rho, kBT, T):
        from aipf.rollout.speedup import model_cell_fn
        mu, _ = model_cell_fn(model, 3, mobility=False)(rho, kBT, T)
        return 1.1 * mu, None
    with pytest.raises(ValueError, match="does not reproduce"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=torch.Generator().manual_seed(1),
                             cell_fn=wrong, **_alone(**kw))


def test_the_physics_holds_mu_only_for_the_state_it_was_computed_on():
    model, h0, box, T, kw = _hhe()
    calls = []

    def counted(rho, kBT, T):
        from aipf.rollout.speedup import model_cell_fn
        calls.append(rho)
        return model_cell_fn(model, 3, mobility=False)(rho, kBT, T)
    st = {}
    out = rollout_speedup_slab(model, h0, box, T, 5e-3, 3, generator=torch.Generator().manual_seed(1),
                               cell_fn=counted, stats=st, **_alone(**kw))
    assert st["cell_fn"] == "callable"
    ref = rollout_speedup_slab(model, h0, box, T, 5e-3, 3, generator=torch.Generator().manual_seed(1),
                               cell_fn="model", **_alone(**kw))
    assert torch.equal(out, ref)
    # the check on the initial state, then one call per step (the initial stabiliser reads the model's mobility)
    assert len(calls) == 1 + 3


def test_cell_chunks_change_nothing():
    model, h0, box, T, kw = _hhe()

    def run(chunk):
        return rollout_speedup_slab(model, h0, box, T, 5e-3, 3, generator=torch.Generator().manual_seed(1),
                                    cell_fn="model", cell_chunk=chunk, **_alone(**kw))
    a, b = run(None), run(72)
    assert float((a - b).abs().max() / b.abs().max()) < 1e-6


def test_the_physics_is_a_slab_physics():
    from aipf.rollout._multigpu.distributed import SlabOps
    from aipf.spectral import make_ops
    model, h0, box, T, kw = _hhe()
    ops = SlabOps(make_ops((6, 6, 6), 2, nyquist_mask=True), SlabGroup(alone=True))
    phys = SpeedUpSlabPhysics(model, ops)
    with pytest.raises(RuntimeError, match="prepare"):
        phys.mobility(torch.ones(1, 2, 6, 6, 6), torch.tensor([T]))


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("noise_eval", ["ito", "midpoint"])
def test_cuda_one_process_is_the_engine_bitwise_with_the_trust_domain(noise_eval):
    # on CUDA a batched FFT over the flux and the noise together rounds unlike two separate ones: the slab
    # physics transforms them together as the engine does (drift_and_noise)
    from aipf.rollout.spinodal import trust_domain
    from aipf.system import load
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    kw = dict(kw, state_proj="domain", domain=trust_domain(load("hhe")),
              noise=dict(kw["noise"], noise_eval=noise_eval))

    def gen():
        return torch.Generator("cuda").manual_seed(11)

    def eng(n):
        return rollout_speedup(model, h0, box, T, 5e-3, n, generator=gen(), rhs="fused", cell_fn="model", **kw)

    def slab(n):
        return rollout_speedup_slab(model, h0, box, T, 5e-3, n, generator=gen(), cell_fn="model", **_alone(**kw))
    for _ in range(2):
        eng(2), slab(2)
    assert torch.equal(slab(8), eng(8))


@cuda
@pytest.mark.parametrize("cell_fn", ["model", "kernel"])
@pytest.mark.parametrize("noise_eval", ["ito", "midpoint"])
def test_cuda_one_process_with_fields_is_the_engine_bitwise(cell_fn, noise_eval):
    from aipf.rollout.spinodal import trust_domain
    from aipf.system import load
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    kw = _with_fields(dict(kw, state_proj="domain", domain=trust_domain(load("hhe")),
                           noise=dict(kw["noise"], noise_eval=noise_eval)), T, "both", (16, 16, 16))

    def gen():
        return torch.Generator("cuda").manual_seed(11)

    def eng(n):
        return rollout_speedup(model, h0, box, T, 5e-3, n, generator=gen(), rhs="fused", cell_fn=cell_fn, **kw)

    def slab(n, stats=None):
        return rollout_speedup_slab(model, h0, box, T, 5e-3, n, generator=gen(), cell_fn=cell_fn, stats=stats,
                                    **_alone(**kw))
    for _ in range(2):
        eng(2), slab(2)
    st = {}
    assert torch.equal(slab(8, st), eng(8))
    assert st["cell_fn"] == {"model": "model", "kernel": "cell_kernels"}[cell_fn]
    assert st["matrix_ops"] == "kernel"


@cuda
@pytest.mark.parametrize("noise_eval", ["ito", "midpoint"])
def test_cuda_one_process_with_the_torch_matrix_products_is_the_engine_bitwise(noise_eval, monkeypatch):
    """With the matrix kernels forced off on both, the slab loop in one process and the engine run the same
    torch products (the slab's noise factor now ``cholesky_ex`` with its failures on the device), bit for bit."""
    from aipf.rollout import cell_matrix as cm
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    kw = _with_fields(dict(kw, noise=dict(kw["noise"], noise_eval=noise_eval)), T, "both", (16, 16, 16))
    monkeypatch.setattr(cm, "_FORCE_MATRIX_OPS", "torch")

    def gen():
        return torch.Generator("cuda").manual_seed(11)

    def eng(n, info=None):
        return rollout_speedup(model, h0, box, T, 5e-3, n, generator=gen(), rhs="fused", cell_fn="kernel", info=info,
                               **kw)

    def slab(n, stats=None):
        return rollout_speedup_slab(model, h0, box, T, 5e-3, n, generator=gen(), cell_fn="kernel", stats=stats,
                                    **_alone(**kw))
    for _ in range(2):
        eng(2), slab(2)
    st, info = {}, {}
    assert torch.equal(slab(8, st), eng(8, info))
    assert st["matrix_ops"] == info["matrix_ops"] == "torch"


@cuda
@pytest.mark.parametrize("mode", ["tf32x3", "fp16"])
def test_cuda_reduced_precision_on_the_slab_is_the_engines(mode):
    pytest.importorskip("triton")
    from aipf.rollout.speedup import PRECISION_CHECK_RTOL, SpeedUpSPDE
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    kw = _with_fields(kw, T, "both", (16, 16, 16))

    def gen():
        return torch.Generator("cuda").manual_seed(13)
    se = kw.pop("save_every")
    e = SpeedUpSPDE(model, precision=mode, **kw)
    e.run(h0, box.view(1, 3), [T], [5e-3], 2, generators=[gen()])
    eng = e.run(h0, box.view(1, 3), [T], [5e-3], 8, save_every=se, generators=[gen()])[:, 0]
    st = {}
    out = rollout_speedup_slab(model, h0, box, T, 5e-3, 8, save_every=se, generator=gen(), precision=mode,
                               stats=st, **_alone(**kw))
    assert st["cell_fn"] == "cell_kernels" and st["cell_fn_check"] == e.info["cell_fn_check"]
    assert st["cell_fn_check"] <= PRECISION_CHECK_RTOL[mode]
    assert torch.equal(out, eng)


@cuda
def test_cuda_auto_takes_the_kernel_and_falls_back_to_the_model_without_nvrtc(monkeypatch):
    from aipf.rollout import _nvrtc
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    kw = dict(kw, noise=None)
    st = {}
    a = rollout_speedup_slab(model, h0, box, T, 5e-3, 3, stats=st, **_alone(**kw))
    assert st["cell_fn"] == "cell_kernels" and "cell_fn_auto" not in st
    assert torch.equal(rollout_speedup_slab(model, h0, box, T, 5e-3, 3, **_alone(**kw)), a)
    monkeypatch.setattr(_nvrtc, "unavailable_reason", lambda: "libnvrtc not found")
    st = {}
    rollout_speedup_slab(model, h0, box, T, 5e-3, 3, stats=st, **_alone(**kw))
    assert st["cell_fn"] == "model" and st["cell_fn_auto"] == "NVRTC unavailable: libnvrtc not found"


# -- over two processes ------------------------------------------------------------------------------------

def test_two_cpu_processes_match_one_and_the_reference_slab_physics(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), names={"speedup_slab"})["speedup_slab"]
    assert "error" not in res, res.get("error")
    assert dist_checks.speedup_slab_failures(res, "cpu") == []


def test_two_cpu_processes_raise_a_failed_noise_factor_on_the_rank_that_holds_the_cell(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), names={"noise_factor_failures"})["noise_factor_failures"]
    assert dist_checks.noise_factor_failure_failures(res) == []


two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")


@two_gpus
def test_two_gpus_match_one_and_the_engine(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), backend="nccl", names={"speedup_slab"})["speedup_slab"]
    assert "error" not in res, res.get("error")
    assert dist_checks.speedup_slab_failures(res, "cuda") == []


@two_gpus
def test_two_gpus_raise_a_failed_noise_factor_on_the_rank_that_holds_the_cell(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), backend="nccl",
                            names={"noise_factor_failures"})["noise_factor_failures"]
    assert dist_checks.noise_factor_failure_failures(res) == []
