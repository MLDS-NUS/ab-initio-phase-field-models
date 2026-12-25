"""A slab-decomposed run over two CPU processes (gloo) against the one-process code.

Two processes start once per module (:func:`dist_checks.spawn`) and run every check of ``tests/dist_checks.py``:
the distributed transforms against :class:`aipf.spectral.SpectralOps` on even and odd grids in 2D and 3D, the
slab noise against ``torch.randn``, and the slab time loop with the reference physics (``slab_reference.py``) against
:func:`aipf.rollout.imex.rollout_imex` for the published H/He model (noisy, with the projection acting, the
``max``, ``mean`` and ``bound`` stabilisers, midpoint noise, a temperature field and an external potential,
float64) and for a six-species 2D model with a gradient-dependent mobility. Frames agree to round-off (the
transforms sum in another order); the slab code in one process reproduces rollout_imex bit for bit, except
where the bits are the CPU library's choice (``dist_checks.CPU_ROUNDED``: the ``k = 0`` mode of the slab
transforms, cell chunks), which is held to round-off here because it differs between CPU platforms."""
import pytest
import torch

import dist_checks
from aipf.rollout._multigpu.distributed import SlabGroup, SlabOps, split_sizes
from aipf.rollout._multigpu.distributed_rows import row_blocks
from aipf.spectral import make_ops


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return dist_checks.spawn(2, str(tmp_path_factory.mktemp("slab")))


def _ok(res, name):
    r = res[name]
    assert "error" not in r, r.get("error")
    return r


def test_split_sizes_are_contiguous_and_balanced():
    assert split_sizes(9, 2) == [5, 4]
    assert split_sizes(10, 3) == [4, 3, 3]
    assert split_sizes(4, 4) == [1, 1, 1, 1]
    assert row_blocks(5, 2) == [(0, 3), (3, 5)]
    with pytest.raises(ValueError):
        split_sizes(3, 4)


def test_one_process_uses_the_whole_grid_transforms():
    full = make_ops((6, 5, 4), 2, nyquist_mask=True)
    ops = SlabOps(full, SlabGroup(alone=True))
    f = torch.randn(1, 2, 6, 5, 4)
    assert not ops.split
    assert torch.equal(ops.rfft(f), full.rfft(f))
    assert torch.equal(ops.irfft(full.rfft(f)), full.irfft(full.rfft(f)))


def test_transforms_match_the_whole_grid(results):
    assert dist_checks.transform_failures(_ok(results, "transforms"), "cpu") == []


def test_noise_slabs_are_the_whole_draw(results):
    assert dist_checks.noise_failures(_ok(results, "noise"), "full") == []


def test_hhe_rollouts_match_rollout_imex(results):
    assert dist_checks.rollout_failures(_ok(results, "rollout_3d"), "cpu") == []


def test_six_species_2d_rollouts_match_rollout_imex(results):
    assert dist_checks.rollout_failures(_ok(results, "rollout_2d"), "cpu") == []


def test_rows_split_over_ranks_are_the_rows_run_alone(results):
    r = _ok(results, "rows")
    assert r["n"] == 3 and all(r["bitwise"])


def test_cells_are_factorised_in_batches_and_a_last_single_cell_joins_the_one_before(monkeypatch):
    from aipf.rollout._multigpu import distributed_physics as dp
    monkeypatch.setattr(dp, "LINALG_BATCH", 4)
    sizes = []

    def fn(c, extra):
        sizes.append(c.shape[0])
        return torch.linalg.eigvalsh(c) + extra[:, None]
    a = torch.randn(9, 3, 3, dtype=torch.float64)
    cells = a @ a.transpose(-1, -2)
    extra = torch.arange(9, dtype=torch.float64)
    got = dp.in_cell_batches(fn, cells, extra)
    assert sizes == [4, 5]
    assert torch.equal(got, torch.linalg.eigvalsh(cells) + extra[:, None])


def test_rollout_options_match_rollout_imex(results):
    r = _ok(results, "options")
    assert r.pop("local_frames_and_grid_input_bitwise") is True
    assert dist_checks.rollout_failures(r, "cpu") == []


def test_a_failure_on_one_rank_is_raised_on_every_rank_at_once(results):
    assert dist_checks.failure_failures(_ok(results, "failures")) == []


def test_arguments_or_generators_that_differ_between_ranks_raise_on_every_rank(results):
    assert dist_checks.argument_failures(_ok(results, "arguments")) == []


@pytest.fixture(scope="module")
def hhe_model():
    from aipf.rollout.spinodal import load_model
    from aipf.system import load
    system = load("hhe")
    return load_model(system, system.resolve_checkpoint())


@pytest.mark.parametrize("method", ["forward", "_mu_hat", "kernel_offset", "mobility"])
def test_a_subclass_that_changes_what_the_slab_reproduces_is_refused(hhe_model, method):
    from slab_reference import slab_physics
    base = type(hhe_model)
    changed = type("Changed", (base,), {method: lambda self, *a, **k: getattr(base, method)(self, *a, **k)})
    model = changed.__new__(changed)
    model.__dict__.update(hhe_model.__dict__)
    ops = SlabOps(make_ops((6, 6, 6), 2, nyquist_mask=True), SlabGroup(alone=True))
    with pytest.raises(NotImplementedError, match=f"overrides {method}"):
        slab_physics(model, ops)
    slab_physics(hhe_model, ops)                        # the class itself runs


def test_the_kernel_transform_is_evaluated_again_when_the_box_or_the_kernel_changes(hhe_model):
    from slab_reference import slab_physics
    from aipf.spectral import k_squared
    ops = SlabOps(make_ops((6, 6, 6), 2, nyquist_mask=True), SlabGroup(alone=True))
    phys = slab_physics(hhe_model, ops)
    boxes = torch.tensor([[4.2, 4.2, 4.2]])

    def w():
        kmag = torch.sqrt(k_squared(ops.k_axes(boxes)))[:, 0]
        return phys._w_hat(kmag, boxes)
    first = w()
    assert w() is first                                  # same box, same kernel: kept
    boxes.mul_(1.1)                                      # the same tensor, other values
    second = w()
    assert second is not first and not torch.equal(second, first)
    p = next(hhe_model.kernel.parameters())
    saved = p.detach().clone()
    with torch.no_grad():
        p.mul_(1.01)                                     # an in-place update, as an optimiser makes
    try:
        third = w()
        assert third is not second and not torch.equal(third, second)
    finally:
        with torch.no_grad():
            p.copy_(saved)


def test_the_slab_rollout_records_no_autograd_graph(hhe_model):
    # with autograd on, every network evaluation would keep its activations for the whole step
    from slab_reference import rollout_imex_slab
    from aipf.rollout.spinodal import trust_domain
    from aipf.system import load
    system = load("hhe")
    grid = (6, 6, 6)
    g = torch.Generator().manual_seed(3)
    rho = torch.tensor((0.40, 0.38)).view(1, 2, 1, 1, 1) + 0.02 * torch.randn((1, 2, *grid), generator=g)
    h0 = torch.fft.rfftn(rho, dim=(-3, -2, -1)) / 216
    seen = []
    base = type(hhe_model).mobility.__get__(hhe_model)

    def mobility(rho, T):
        out = base(rho, T)
        seen.append((torch.is_grad_enabled(), out.requires_grad))
        return out
    hhe_model.mobility = mobility
    try:
        out = rollout_imex_slab(hhe_model, h0, torch.tensor([4.2, 4.2, 4.2]), 7000.0, 5e-3, 2,
                                kB=float(system.constants["kB"]), m_stab="max", state_proj="domain",
                                state_clamp=1e-3, domain=trust_domain(system), mass_restore="shift",
                                clamp_rho=1e-3, group=SlabGroup(alone=True))
    finally:
        del hhe_model.mobility
    assert seen and not any(enabled or grad for enabled, grad in seen)
    assert not out.requires_grad


@pytest.mark.parametrize("species_major", [False, True])
def test_chunked_mu_keeps_the_layout_the_networks_return(species_major):
    # on CUDA a large call returns mu species-major, and cuFFT rounds a transform of another layout differently
    from types import SimpleNamespace
    from aipf.rollout._multigpu.distributed_physics import SlabPhysics

    def mu_pointwise(rho, kBT):
        out = rho * kBT.unsqueeze(-1) + rho ** 2
        return out.t().contiguous().t() if species_major else out
    model = SimpleNamespace(f_local=SimpleNamespace(mu_pointwise=mu_pointwise))
    ops = SlabOps(make_ops((7, 4, 6), 2, nyquist_mask=True), SlabGroup(alone=True))
    rows = 7 * 4 * 6
    rho = torch.rand(rows, 2)
    kBT = torch.rand(rows)
    whole = SlabPhysics(model, ops).pointwise_mu(rho, kBT)
    runs = SlabPhysics(model, ops, cell_chunk=2 * 24 + 5)          # runs of two planes, a last one of one
    assert len(runs._plane_runs()) == 4
    got = runs.pointwise_mu(rho, kBT)
    assert torch.equal(got, whole) and got.stride() == whole.stride()
