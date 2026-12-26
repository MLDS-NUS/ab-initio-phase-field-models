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


# -- memory -------------------------------------------------------------------------------------------------

def _physics(grid=(6, 6, 6)):
    from aipf.rollout._multigpu.distributed import SlabOps
    from aipf.spectral import make_ops
    model, h0, box, T, kw = _hhe(grid)
    return SpeedUpSlabPhysics(model, SlabOps(make_ops(grid, 2, nyquist_mask=True), SlabGroup(alone=True))), model


@pytest.mark.parametrize("frac", [None, 0.5])
def test_the_frozen_operators_are_stored_real_for_the_per_mode_kernels(frac):
    """With the per-mode kernels the physics stores the loop's frozen operators real (the real parts of what the
    loop builds, bit for bit: dtL is real); with the torch expressions it hands back the loop's complex ones."""
    from aipf.rollout.imex import _operators
    phys, model = _physics()
    g = torch.Generator().manual_seed(3)
    k2 = torch.rand((1, 6, 6, 4, 1, 1), generator=g)
    H_k = torch.randn((1, 6, 6, 4, 2, 2), generator=g)
    H_k = H_k + H_k.transpose(-1, -2)
    M_s = torch.tensor([[1.0, 0.2], [0.2, 0.5]])
    args = (M_s, H_k, k2, 5e-3, 2, torch.device("cpu"), torch.float32, torch.complex64, frac)
    ref = _operators(*args)
    phys.mode_ops = "torch"
    for a, b in zip(phys.operators(*args), ref):
        assert (a is None and b is None) or (a.dtype == torch.complex64 and torch.equal(a, b))
    phys.mode_ops = "kernel"
    got = phys.operators(*args)
    assert (got[2] is None) == (frac is None)
    for a, b in zip(got, ref):
        if b is not None:
            assert a.dtype == torch.float32 and torch.equal(a, b.real)


def test_the_largest_cells_mobility_is_a_copy():
    """``m_stab="max"`` on one process hands back the largest cell's ``M`` as a matrix of its own, so that it does
    not keep the whole per-cell array alive for the run."""
    from aipf.rollout._multigpu import distributed_imex
    from aipf.rollout._multigpu.distributed import SlabOps
    from aipf.spectral import make_ops
    ops = SlabOps(make_ops((4, 4, 4), 2, nyquist_mask=True), SlabGroup(alone=True))
    g = torch.Generator().manual_seed(1)
    A = torch.randn((4 * 4 * 4, 2, 2), generator=g)
    cells = A @ A.transpose(-1, -2) + 0.1 * torch.eye(2)
    M = cells.reshape(1, 4, 4, 4, 2, 2).permute(0, 4, 5, 1, 2, 3)            # (1, n, n, *grid), cell-last memory
    M_s = distributed_imex._max_norm(ops, M, 2, 3)
    i = int(torch.argmax(torch.linalg.eigvalsh(cells)[:, -1]))
    assert torch.equal(M_s, cells[i])
    assert M_s.untyped_storage().nbytes() == 4 * M_s.element_size()


@pytest.mark.parametrize("refresh_every", [None, 2])
def test_without_a_refresh_the_loop_keeps_nothing_only_a_refresh_reads(refresh_every):
    """The loop's kernel ``W(|k|)``, the stabiliser ``M_s`` it froze and what holds them are freed once the frozen
    operators are built, unless a refresh rebuilds them (``refresh_every``)."""
    import gc
    import weakref
    from aipf.rollout._multigpu import distributed_imex
    model, h0, box, T, kw = _hhe()
    held = {}
    w_hat = model.kernel.w_hat

    def tracked_w_hat(k, *a, **k2):
        out = w_hat(k, *a, **k2)
        if not a and not k2:                    # the loop's own call (the drift's reads the grid)
            held["W_k"] = weakref.ref(out)
        return out
    frozen = distributed_imex._frozen_mobility

    def tracked_frozen(*a, **k):
        out = frozen(*a, **k)
        held.setdefault("M_s", weakref.ref(out))
        return out
    alive = []
    begin = SpeedUpSlabPhysics.begin_step

    def at_begin(self, step):
        if step == 1:
            gc.collect()
            alive.append({k: r() is not None for k, r in held.items()})
        return begin(self, step)
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(model.kernel, "w_hat", tracked_w_hat)
        mp.setattr(distributed_imex, "_frozen_mobility", tracked_frozen)
        mp.setattr(SpeedUpSlabPhysics, "begin_step", at_begin)
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=torch.Generator().manual_seed(1),
                             refresh_every=refresh_every, **_alone(**kw))
    finally:
        mp.undo()
    assert alive == [{"W_k": refresh_every is not None, "M_s": refresh_every is not None}]


@pytest.mark.parametrize("cell_fn", ["model", "auto"])
def test_prepare_leaves_the_drift_built_so_that_a_step_reads_no_box_back(cell_fn, monkeypatch):
    """After ``prepare`` the drift's spectral part is built on the run's box: the step's ``_drift_op`` with that
    ``boxes`` tensor returns it without reading the box back from the device (a host wait in a captured step)."""
    phys, model = _physics()
    phys.cell_fn_req = cell_fn
    model_, h0, box, T, kw = _hhe()
    boxes = box.view(1, -1)
    phys.prepare(h0, boxes, torch.tensor([T]))
    built = phys._fused
    assert built is not None
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: pytest.fail("the step read the box back"))
    assert phys._drift_op(boxes, h0.dtype) is built


def test_the_drift_wavenumbers_are_broadcast_views_of_the_same_values():
    """The slab drift's ``k`` times its axis's Nyquist mask holds one value per index of that axis, broadcast to
    the modes: the products the drift reads are those of the whole arrays, bit for bit."""
    phys, model = _physics((6, 8, 10))
    phys.matrix_ops = phys.mode_ops = "torch"
    box = torch.tensor([[4.2, 5.6, 7.0]])
    fd = phys._drift_op(box, torch.complex64)
    ops = phys.ops
    for k, m, km in zip(ops.k_axes(box), (ops.MX_ODD, ops.MY_ODD, ops.MZ_ODD), fd.km):
        assert km.shape == k.shape and torch.equal(km, k * m)
        assert km.untyped_storage().nbytes() < (k * m).untyped_storage().nbytes()


def test_flux_and_noise_builds_its_buffer_when_none_is_given():
    """``FusedDrift.flux_and_noise`` with ``out=None`` returns a new contiguous ``(B, n, 2 ndim, *grid)`` buffer, the
    values written into a given one bit for bit."""
    from aipf.rollout import cell_matrix
    phys, model = _physics()
    phys.matrix_ops = phys.mode_ops = "torch"
    box = torch.tensor([[4.2, 4.2, 4.2]])
    fd = phys._drift_op(box, torch.complex64)
    g = torch.Generator().manual_seed(2)
    rho = 0.4 + 0.02 * torch.randn((1, 2, 6, 6, 6), generator=g)
    h = torch.fft.rfftn(rho, dim=(-3, -2, -1)) / 216
    mu = torch.randn((1, 2, 6, 6, 6), generator=g)
    A = torch.randn((1, 6, 6, 6, 2, 2), generator=g)
    M = (A @ A.transpose(-1, -2) + 0.1 * torch.eye(2)).permute(0, 4, 5, 1, 2, 3)
    w = torch.randn((1, 2, 3, 6, 6, 6), generator=g)
    given = torch.empty((1, 2, 6, 6, 6, 6))
    fd.flux_and_noise(h, mu, M, w, 0.3, given, cell_matrix.CellFailures.empty(1, "cpu"))
    new = fd.flux_and_noise(h, mu, M, w, 0.3, None, cell_matrix.CellFailures.empty(1, "cpu"))
    assert new.shape == given.shape and new.is_contiguous() and torch.equal(new, given)


def _gradient_by_direction(device, grid):
    """The slab drift's gradient of ``mu``, inverse-transformed one direction at a time, against the batched inverse
    transform, bit for bit."""
    from aipf.rollout._multigpu.distributed import SlabOps
    from aipf.spectral import make_ops
    model = _hhe()[0].to(device)
    ops = SlabOps(make_ops(grid, 2, nyquist_mask=True).to(device), SlabGroup(alone=True))
    phys = SpeedUpSlabPhysics(model, ops)
    phys.matrix_ops = phys.mode_ops = "torch"
    fd = phys._drift_op(torch.tensor([[0.7 * g for g in grid]], device=device), torch.complex64)
    assert fd.per_direction
    g = torch.Generator(device).manual_seed(4)
    h = ops.rfft(0.4 + 0.02 * torch.randn((1, 2, *grid), generator=g, device=device)) / math.prod(grid)
    mu = torch.randn((1, 2, *grid), generator=g, device=device)
    got = fd._grad_mu(h, mu)
    fd.per_direction = False
    assert torch.equal(got, fd._grad_mu(h, mu))


@pytest.mark.parametrize("grid", [(6, 6, 6), (8, 6, 10), GRID2])
def test_the_gradient_by_direction_is_the_batched_one(grid):
    _gradient_by_direction("cpu", grid)


@pytest.mark.parametrize("grid", [(6, 6, 6), (8, 6, 10), GRID2])
def test_a_chunked_or_split_box_transforms_the_flux_one_channel_at_a_time(grid):
    """On a chunked or a split box the step transforms its flux and noise one channel at a time (the transform's
    buffers hold one channel), the batched transform's values up to rounding; a whole box in one process keeps the
    batched transform, the engine's."""
    from aipf.rollout._multigpu import speedup_slab
    from aipf.rollout._multigpu.distributed import SlabOps
    from aipf.spectral import make_ops
    full = make_ops(grid, 2, nyquist_mask=True)
    g = torch.Generator().manual_seed(6)
    f = torch.randn((1, 2, 2 * len(grid), *grid), generator=g)
    N = math.prod(grid)
    split = SlabOps(full, SlabGroup(alone=True), split=True)
    got, ref = speedup_slab._rfft_by_channel(split, f, N), split.rfft(f) / N
    assert got.shape == ref.shape and float((got - ref).abs().max() / ref.abs().max()) < 1e-6
    calls = []
    real = speedup_slab._rfft_by_channel

    def spy(*a):
        calls.append(a[0].split)
        return real(*a)
    model, h0, box, T, kw = _hhe()
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(speedup_slab, "_rfft_by_channel", spy)
        mp.setattr(SpeedUpSlabPhysics, "imex_update", property(lambda self: self._imex_update))
        for s, chunk in ((False, None), (True, None), (False, 72)):
            calls.append(("run", s, chunk))
            rollout_speedup_slab(model, h0, box, T, 5e-3, 2, generator=torch.Generator().manual_seed(1),
                                 split=s, cell_chunk=chunk, **_alone(**kw))
    finally:
        mp.undo()
    runs = [i for i, c in enumerate(calls) if isinstance(c, tuple)]
    per_run = [calls[i + 1:j] for i, j in zip(runs, runs[1:] + [len(calls)])]
    assert per_run[0] == [] and per_run[1] and per_run[2]
    assert set(per_run[1]) == {True} and set(per_run[2]) == {False}


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("grid", [(6, 6, 6), (16, 16, 24), (64, 64, 80), GRID2])
def test_cuda_the_gradient_by_direction_is_the_batched_one(grid):
    _gradient_by_direction("cuda", grid)


@cuda
def test_cuda_the_per_mode_kernels_read_real_operators_on_the_slab():
    """The slab loop's per-mode kernels read the frozen operators stored real, as the engine's do, and the frames
    are the engine's bit for bit (the floor projection)."""
    from aipf.rollout import mode_update
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    kinds = []
    real = mode_update.imex_update

    def spy(h, fh, km, km_noise, filt, dc_mask, MH, A_inv, *a, **k):
        kinds.append((MH.dtype, A_inv.dtype))
        return real(h, fh, km, km_noise, filt, dc_mask, MH, A_inv, *a, **k)

    def gen():
        return torch.Generator("cuda").manual_seed(11)

    def eng(n):
        return rollout_speedup(model, h0, box, T, 5e-3, n, generator=gen(), rhs="fused", cell_fn="kernel", **kw)

    def slab(n, stats=None):
        return rollout_speedup_slab(model, h0, box, T, 5e-3, n, generator=gen(), cell_fn="kernel", stats=stats,
                                    **_alone(**kw))
    for _ in range(2):
        eng(2), slab(2)
    ref = eng(4)
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(mode_update, "imex_update", spy)
        st = {}
        out = slab(4, st)
    finally:
        mp.undo()
    assert st["mode_ops"] == "kernel" and kinds and set(kinds) == {(torch.float32, torch.float32)}
    assert torch.equal(out, ref)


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
@pytest.mark.parametrize("noise_eval", ["ito", "midpoint", None])
def test_cuda_one_process_with_fields_is_the_engine_bitwise(cell_fn, noise_eval):
    """The slab loop in one process and the engine with both fields, each step's update by the per-mode kernels
    (the slab physics' ``imex_update``): bit for bit, deterministic, Ito and with the predictor."""
    from aipf.rollout.spinodal import trust_domain
    from aipf.system import load
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    noise = None if noise_eval is None else dict(kw["noise"], noise_eval=noise_eval)
    kw = _with_fields(dict(kw, state_proj="domain", domain=trust_domain(load("hhe")), noise=noise), T, "both",
                      (16, 16, 16))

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
    assert st["matrix_ops"] == st["mode_ops"] == "kernel"


@cuda
@pytest.mark.parametrize("noise_eval", ["ito", "midpoint", None])
def test_cuda_one_process_with_the_torch_mode_expressions_is_the_engine_bitwise(noise_eval, monkeypatch):
    """With the per-mode kernels forced off on both, the slab loop runs its own drift, noise and update (the
    physics has no ``imex_update``) and the engine the torch expressions of its update: bit for bit, with the
    matrix kernels on."""
    from aipf.rollout import mode_update
    from aipf.rollout._multigpu import speedup_slab
    model, h0, box, T, kw = _hhe(grid=(16, 16, 16))
    model, h0 = model.cuda(), h0.cuda()
    noise = None if noise_eval is None else dict(kw["noise"], noise_eval=noise_eval)
    kw = _with_fields(dict(kw, noise=noise), T, "both", (16, 16, 16))
    monkeypatch.setattr(mode_update, "_FORCE_MODE_OPS", "torch")
    hooked = []
    real = speedup_slab.SpeedUpSlabPhysics._imex_update

    def spy(self, *args, **kwargs):
        hooked.append(1)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(speedup_slab.SpeedUpSlabPhysics, "_imex_update", spy)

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
    assert st["mode_ops"] == info["mode_ops"] == "torch" and st["matrix_ops"] == info["matrix_ops"] == "kernel"
    assert not hooked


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


# -- the step captured in a CUDA graph ---------------------------------------------------------------------

@pytest.mark.parametrize("grid", [(6, 8, 10), (7, 9)])
def test_kept_exchange_buffers_give_the_transforms_bit_for_bit_and_are_reused(grid):
    """``SlabOps.reuse_exchange`` (on while a step is captured): the decomposed transforms give what they give with
    buffers made per transform, bit for bit; the kept buffer is the same memory from one transform to the next of
    the same size or smaller, and is made anew only for a larger one; off, nothing is kept."""
    from aipf.rollout._multigpu.distributed import SlabOps
    from aipf.spectral import make_ops
    ops = SlabOps(make_ops(grid, 2, nyquist_mask=True), SlabGroup(alone=True), split=True)
    g = torch.Generator().manual_seed(3)
    f2 = torch.randn((1, 2, *grid), generator=g)
    f6 = torch.randn((1, 6, *grid), generator=g)
    want = (ops.rfft_many([f2]), ops.rfft_many([f6, f2]), ops.irfft_many([ops.rfft(f2)]))
    assert ops._exchange_buffers == {}
    ops.reuse_exchange = True
    got2 = ops.rfft_many([f2])
    first = ops._exchange_buffers["send"]
    assert set(ops._exchange_buffers) == {"send"}           # one process: the send buffer is the one received
    again = ops.rfft_many([f2])
    assert ops._exchange_buffers["send"] is first
    got6 = ops.rfft_many([f6, f2])
    grown = ops._exchange_buffers["send"]
    assert grown is not first and grown.numel() == 4 * first.numel()
    spec = ops.rfft(f2)
    back = ops.irfft_many([spec])
    assert ops._exchange_buffers["send"] is grown            # the inverse's smaller block reuses it
    for a, b in zip(want[0] + want[1] + want[2], got2 + got6 + back):
        assert torch.equal(a, b)
    assert all(torch.equal(a, b) for a, b in zip(want[0], again))
    ops.reuse_exchange = False
    ops._exchange_buffers.clear()
    ops.rfft_many([f2])
    assert ops._exchange_buffers == {}


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_graph_must_be_auto_true_or_false(bad):
    model, h0, box, T, kw = _hhe()
    with pytest.raises(ValueError, match="graph must be one of"):
        rollout_speedup_slab(model, h0, box, T, 5e-3, 2, graph=bad, **_alone(**kw))


def test_off_cuda_the_graph_is_not_taken_and_says_why():
    """``"auto"`` asks for the graph only where the box is not chunked; on the CPU it is never taken, the frames those
    without it."""
    model, h0, box, T, kw = _hhe()

    def run(**extra):
        st = {}
        out = rollout_speedup_slab(model, h0, box, T, 5e-3, 4, generator=torch.Generator().manual_seed(1), stats=st,
                                   **_alone(**kw), **extra)
        return out, st
    off, st_off = run(graph=False)
    chunked_off, _ = run(graph=False, cell_chunk=72)
    for extra in ({}, {"graph": True}, {"graph": True, "cell_chunk": 72}):
        out, st = run(**extra)
        assert st["graph"] is False and "CUDA device" in st["graph_error"], (extra, st)
        assert torch.equal(out, chunked_off if "cell_chunk" in extra else off)
    out, st = run(cell_chunk=72)
    assert st["graph"] is False and st["graph_error"] is None
    assert torch.equal(out, chunked_off)
    assert st_off["graph"] is False and st_off["graph_error"] is None


@pytest.mark.parametrize("P", [1, 2])
def test_auto_takes_the_graph_only_where_its_estimated_peak_with_the_graph_fits(P, monkeypatch):
    """``graph_auto``: the rank's cells (whole ``x`` planes, the larger slab) times the ``"slab"`` estimate plus
    ``GRAPH_BYTES_PER_CELL_SPECIES`` per cell and species, against the share of the GPU's total memory (patched
    here, never read as free memory); refused just above the boundary, with the reason; off CUDA no refusal."""
    from types import SimpleNamespace
    import aipf.rollout._multigpu.speedup_slab as ss
    from aipf.rollout.speedup import AUTO_CHUNK_MEMORY_SHARE, cell_activations, run_bytes_per_cell
    grid = (9, 8, 6)
    model, h0, box, T, kw = _hhe(grid)
    n = h0.shape[1]
    cells = -(-grid[0] // P) * grid[1] * grid[2]
    need = cells * (run_bytes_per_cell("slab", n, cell_activations(model)) + ss.GRAPH_BYTES_PER_CELL_SPECIES * n)
    group = SimpleNamespace(size=P)
    assert ss.graph_auto(model, h0, group=group) == (True, None)          # a CPU state: no refusal
    share = AUTO_CHUNK_MEMORY_SHARE
    for total, take in ((need / share * 1.001, True), (need / share * 0.999, False)):
        monkeypatch.setattr(ss, "device_total_memory", lambda devices, t=total: int(t))
        got, why = ss.graph_auto(model, h0, group=group, device="cuda:0")
        assert got is take, (total, need)
        assert (why is None) if take else ("graph='auto'" in why and "graph=True" in why)
        assert ss.graph_auto(model, h0, group=group, grid=grid, device="cuda:0")[0] is take
    # the smallest of the rank's GPU and every GPU it sees, so that the ranks of one machine decide alike
    seen = []
    monkeypatch.setattr(ss, "device_total_memory", lambda devices: seen.append(list(devices)) or 10 ** 15)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert ss.graph_auto(model, h0, group=group, device="cuda:1") == (True, None)
    assert seen == [[torch.device("cuda", 1), torch.device("cuda", 0), torch.device("cuda", 1)]]


def test_a_graph_auto_refuses_for_its_memory_is_recorded_and_changes_no_frame(monkeypatch):
    import aipf.rollout._multigpu.speedup_slab as ss
    model, h0, box, T, kw = _hhe()
    monkeypatch.setattr(ss, "graph_auto", lambda *a, **k: (False, "graph='auto': too large here"))
    runs = {}
    for graph in ("auto", False):
        st = {}
        runs[graph] = (rollout_speedup_slab(model, h0, box, T, 5e-3, 3, generator=torch.Generator().manual_seed(1),
                                            graph=graph, stats=st, **_alone(**kw)), st)
    assert runs["auto"][1]["graph"] is False and runs["auto"][1]["graph_error"] == "graph='auto': too large here"
    assert runs[False][1]["graph_error"] is None
    assert torch.equal(runs["auto"][0], runs[False][0])


def _graph_case(name):
    """``(model, h0, box, T, dt, kw)`` of a case the graph is checked on, 16^3 cells on CUDA."""
    from aipf.rollout.spinodal import trust_domain
    from aipf.system import load
    grid = (16, 16, 16)
    if name == "feb":
        model, h0, box, T, kw = _feb(grid=grid)
        dt = 2e-3
    else:
        model, h0, box, T, kw = _hhe(grid=grid)
        dt = 5e-3
    if name == "floor_acting":
        kw = dict(kw, state_clamp=0.37)                    # cells below the floor in every step
    elif name == "domain":
        kw = dict(kw, state_proj="domain", domain=trust_domain(load("hhe")))
    elif name == "fields_midpoint":
        kw = _with_fields(dict(kw, noise=dict(kw["noise"], noise_eval="midpoint")), T, "both", grid)
    elif name == "deterministic":
        kw = dict(kw, noise=None)
    elif name == "bound_refresh":
        kw = dict(kw, m_stab="bound", bound_margin=1.5, refresh_every=2)
    elif name == "max_refresh":
        kw = dict(kw, refresh_every=3)
    return model.cuda(), h0.cuda(), box, T, dt, kw


#: Cases whose state projection acts in some step (``projection_steps > 0``).
_GRAPH_PROJECTING = {"floor_acting", "domain"}


def _graph_against_eager(model, h0, box, T, dt, kw, n_steps=9, **extra):
    """The frames with the graph and without, after a warm-up of both, and the stats of each."""
    def gen():
        return None if kw.get("noise") is None else torch.Generator("cuda").manual_seed(11)

    def run(graph, n, stats=None):
        return rollout_speedup_slab(model, h0, box, T, dt, n, generator=gen(), graph=graph, stats=stats,
                                    **_alone(**kw), **extra)
    for _ in range(2):
        run(False, 3), run(True, 3)
    st_on, st_off = {}, {}
    on = run(True, n_steps, st_on)
    off = run(False, n_steps, st_off)
    return on, off, st_on, st_off


@cuda
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("name", ["floor_still", "floor_acting", "domain", "fields_midpoint", "deterministic", "feb",
                                  "bound_refresh", "max_refresh"])
def test_cuda_the_graph_replays_the_steps_bit_for_bit(name, split):
    """One process, the whole-grid transforms and the decomposed ones (``split``): the step captured up to the state
    projection and replayed gives the frames of the step run as it is, bit for bit, with the projection acting and
    not, both fields with the predictor, without noise, the model's own functions (Fe/B) and a stabiliser refreshed
    into the operators the graph reads."""
    model, h0, box, T, dt, kw = _graph_case(name)
    on, off, st_on, st_off = _graph_against_eager(model, h0, box, T, dt, kw, split=split)
    assert st_on["graph"] is True and st_on["graph_error"] is None, st_on
    assert st_off["graph"] is False and st_off["graph_error"] is None
    assert st_on["projection_steps"] == st_off["projection_steps"]
    assert st_on["projection_passes"] == st_off["projection_passes"]
    if name in _GRAPH_PROJECTING:
        assert st_on["projection_steps"] > 0
    assert torch.equal(on, off)


@cuda
@pytest.mark.parametrize("ops", ["torch_mode", "torch_matrix"])
def test_cuda_the_graph_replays_the_torch_products_bit_for_bit(ops, monkeypatch):
    """With the per-mode kernels off (the loop's own update in the graph) or the matrix kernels off (the batched
    ``cholesky_ex`` with its failures on the device): bit for bit the steps without the graph."""
    from aipf.rollout import cell_matrix, mode_update
    if ops == "torch_mode":
        monkeypatch.setattr(mode_update, "_FORCE_MODE_OPS", "torch")
    else:
        monkeypatch.setattr(cell_matrix, "_FORCE_MATRIX_OPS", "torch")
    for name in ("fields_midpoint", "floor_still"):
        model, h0, box, T, dt, kw = _graph_case(name)
        on, off, st_on, _ = _graph_against_eager(model, h0, box, T, dt, kw, cell_fn="kernel")
        assert st_on["graph"] is True, st_on
        assert st_on["mode_ops" if ops == "torch_mode" else "matrix_ops"] == "torch"
        assert torch.equal(on, off)


@cuda
def test_cuda_a_chunked_box_takes_the_graph_only_when_asked():
    model, h0, box, T, dt, kw = _graph_case("domain")
    on, off, st_on, st_off = _graph_against_eager(model, h0, box, T, dt, kw, cell_chunk=512)
    assert st_on["graph"] is True and torch.equal(on, off)
    st = {}
    rollout_speedup_slab(model, h0, box, T, dt, 3, generator=torch.Generator("cuda").manual_seed(1), cell_chunk=512,
                         stats=st, **_alone(**kw))
    assert st["graph"] is False and st["graph_error"] is None
    info = {}
    kw = dict(kw)
    se = kw.pop("save_every")
    rollout_speedup(model, h0, box, T, dt, 3, save_every=se, generator=torch.Generator("cuda").manual_seed(1),
                    cell_chunk=512, info=info, **kw)
    assert info["launch"] == "this process" and info["graph"] is False


def _host_reading_physics():
    class _HostReading(SpeedUpSlabPhysics):
        def mobility(self, rho, T):
            M = super().mobility(rho, T)
            self.seen = float(M.abs().max())                 # waits on the host in the step
            return M
    return _HostReading


def _capture_failing_physics():
    class _CaptureFailing(SpeedUpSlabPhysics):
        def mobility(self, rho, T):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("this mobility refuses a capture")
            return super().mobility(rho, T)
    return _CaptureFailing


@cuda
def test_cuda_a_failed_capture_steps_without_the_graph_bit_for_bit():
    """A physics that raises only while its step is captured: the loop records why, steps without the graph from
    the capture's step on, and gives the frames and leaves the generator where the run without the graph does."""
    from functools import partial
    from aipf.rollout._multigpu.distributed_imex import rollout_imex_slab
    model, h0, box, T, dt, kw = _graph_case("fields_midpoint")

    def run(graph, stats=None):
        gen = torch.Generator("cuda").manual_seed(3)
        out = rollout_imex_slab(model, h0, box, T, dt, 6, generator=gen,
                                physics=partial(_capture_failing_physics(), cell_fn="kernel"), graph=graph,
                                stats=stats, **_alone(**kw))
        return out, gen.get_state()
    run(False), run(True)
    st = {}
    on, gen_on = run(True, st)
    assert st["graph"] is False and st["graph_error"].startswith("the capture failed: RuntimeError: this mobility"), st
    off, gen_off = run(False)
    assert torch.equal(on, off) and torch.equal(gen_on, gen_off)


@cuda
def test_cuda_the_warm_up_reissues_warnings_other_than_host_waits():
    import warnings
    from aipf.rollout._multigpu.distributed_imex import _host_waits
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with _host_waits() as waits:
            torch.ones(1, device="cuda").item()
            warnings.warn("a model's own warning", RuntimeWarning)
    assert waits and all("synchroniz" in w for w in waits)
    assert [str(w.message) for w in seen] == ["a model's own warning"]


@cuda
def test_cuda_a_step_that_waits_on_the_host_steps_without_the_graph():
    from functools import partial
    from aipf.rollout._multigpu.distributed_imex import rollout_imex_slab
    model, h0, box, T, dt, kw = _graph_case("fields_midpoint")

    def run(graph, stats=None):
        return rollout_imex_slab(model, h0, box, T, dt, 6, generator=torch.Generator("cuda").manual_seed(3),
                                 physics=partial(_host_reading_physics(), cell_fn="kernel"), graph=graph, stats=stats,
                                 **_alone(**kw))
    run(False), run(True)
    st = {}
    on = run(True, st)
    assert st["graph"] is False and "waits on the host" in st["graph_error"], st
    assert torch.equal(on, run(False))
    assert torch.cuda.get_sync_debug_mode() == 0


@cuda
@pytest.mark.parametrize("predictor", [False, True])
def test_cuda_a_failed_noise_factor_is_raised_with_the_graph(predictor):
    """A noise factor that fails from step 2 on (the step the graph is captured at, so the capture holds the failing
    mobility): the engine's message, naming the cell and step 2, at step 2's saved frame, as without the graph."""
    from functools import partial
    from aipf.rollout._multigpu.distributed_imex import rollout_imex_slab
    from aipf.rollout.speedup import noise_factor_message
    model, h0, box, T, kw = dist_checks.hhe_case(torch.device("cuda"))
    grid = (9, 8, 6)
    cell = 5 * grid[1] * grid[2] + 7
    cls = dist_checks.factor_failing_slab()
    kw = dict(kw, m_stab="mean", save_every=2, noise=dict(kw["noise"], noise_eval="midpoint" if predictor else "ito"))
    want = noise_factor_message(cell, 1, 0, 2, predictor)
    for graph in (False, True):
        cls.made.clear()
        st = {}
        with pytest.raises(torch.linalg.LinAlgError) as err:
            rollout_imex_slab(model, h0, box, T, 5e-3, 6, generator=torch.Generator("cuda").manual_seed(1),
                              physics=partial(cls, cell_fn="model", bad_cell=cell, bad_step=2, predictor=predictor),
                              graph=graph, stats=st, **_alone(**kw))
        assert str(err.value) == want and cls.made[-1].raised_at == 2
        assert st["graph"] is graph


@cuda
def test_cuda_a_replayed_step_names_its_own_step_in_a_failed_noise_factor():
    """The mobility negated from step 4 by a comparison on the device (so that the graph captured at step 2 holds
    it): the replay of step 4 fails, and the message names step 4, with the graph as without it."""
    from functools import partial
    from aipf.rollout._multigpu.distributed_imex import rollout_imex_slab
    from aipf.rollout.speedup import noise_factor_message
    model, h0, box, T, kw = dist_checks.hhe_case(torch.device("cuda"))
    grid = (9, 8, 6)
    cell = 5 * grid[1] * grid[2] + 7
    cls = dist_checks.factor_failing_slab()
    kw = dict(kw, m_stab="mean", save_every=4)
    for graph in (False, True):
        cls.made.clear()
        st = {}
        with pytest.raises(torch.linalg.LinAlgError) as err:
            rollout_imex_slab(model, h0, box, T, 5e-3, 4, generator=torch.Generator("cuda").manual_seed(1),
                              physics=partial(cls, cell_fn="model", bad_cell=cell, bad_step=4, on_device=True),
                              graph=graph, stats=st, **_alone(**kw))
        assert str(err.value) == noise_factor_message(cell, 1, 0, 4, False) and cls.made[-1].raised_at == 4
        assert st["graph"] is graph


def test_a_failed_noise_factor_before_a_refresh_is_raised_there():
    """A noise factor failing at step 2 with the stabiliser refreshed every step and frames every fourth: the loop
    raises the failure before the refresh of step 3 (whose state need not be finite), the engine's message."""
    from functools import partial
    from aipf.rollout._multigpu.distributed_imex import rollout_imex_slab
    from aipf.rollout.speedup import noise_factor_message
    model, h0, box, T, kw = dist_checks.hhe_case(torch.device("cpu"))
    grid = (9, 8, 6)
    cell = 5 * grid[1] * grid[2] + 7
    cls = dist_checks.factor_failing_slab()
    kw = dict(kw, m_stab="mean", refresh_every=1, save_every=4)
    cls.made.clear()
    with pytest.raises(torch.linalg.LinAlgError) as err:
        rollout_imex_slab(model, h0, box, T, 5e-3, 6, generator=torch.Generator().manual_seed(1),
                          physics=partial(cls, cell_fn="model", bad_cell=cell, bad_step=2), **_alone(**kw))
    assert str(err.value) == noise_factor_message(cell, 1, 0, 2, False) and cls.made[-1].raised_at == 3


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


@two_gpus
def test_two_gpus_the_graph_replays_the_steps_bit_for_bit(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), backend="nccl", names={"slab_graph"})["slab_graph"]
    assert dist_checks.slab_graph_failures(res) == []


@two_gpus
def test_two_gpus_raise_a_failed_noise_factor_with_the_graph(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), backend="nccl",
                            names={"noise_factor_failures_graph"})["noise_factor_failures_graph"]
    assert dist_checks.noise_factor_failure_failures(res) == []
