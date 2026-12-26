"""The setup of :class:`aipf.rollout.speedup.SpeedUpSPDE` for large boxes: the bounded check of the fused
right-hand side, and the out-of-memory error of a box that ``cell_chunk="auto"`` would chunk but cannot.

Above :data:`SETUP_CHECK_MAX_CELLS` cells (rows times the cells of a box) the engine checks its per-cell function
against the model's own functions on every cell, in runs of whole ``x`` planes, and the fused drift against the model's
forward on a crop of the initial state. On the CPU the limit is lowered to 512 cells. A small rain column (8 x 8 x 32
cells, the column's solver settings and both fields) takes the bounded check, records it, steps bit for bit as with the
whole check and matches ``rollout_imex`` at round-off; either field dropped from the forward's side of the check fails
it. The column's near-uniform start without fields on 32^3 cells passes it, the crop the whole box or 16 cells per axis:
the crop's density is the one the forward reads. With the crop narrowed to 4 cells per axis, on the published H/He model
with random fields, the forward sees the crop of the state at the box's spacing, and dropping either field still fails.
A per-cell function handed in as a callable is checked in runs of at most 512 cells that cover every plane once, and one
off in a single cell outside the crop (in ``mu_loc`` or in ``M``) fails the check; the model's own functions are not
compared with themselves. A batch of three rows, and a two-dimensional nonlocal-kernel model, whose crop is 32 x 32.
Below the limit the whole check runs as before; the model's right-hand side has none.

On CUDA: the rain column at its full grid (192 x 192 x 256 cells, above the limit as it is) with both fields and the
cell kernel passes, matches ``rollout_imex`` and fails with a field dropped from either side (the forward's, or the
model's functions in the per-cell check); ``precision="tf32x3"`` compares its kernel with the model's functions on
the crop; and Fe/B at 384^3 with ``cell_chunk=None``, whose whole-box check ran out of memory, runs (in a process
of its own): its setup takes under a fifth of the GPU's memory, and its steps fit uncaptured.

The error: with the GPU said to be small (``device_total_memory`` patched), each option the slab loop does not run
(``rhs="model"``, ``graph=True``, ``cell_fn="compile"``, ``bound_eig="batched"``, a model the fused right-hand side
is not the drift of) raises :class:`torch.cuda.OutOfMemoryError` naming ``cell_chunk`` and the option, before the
setup runs and without reading the free memory; ``cell_chunk=None`` runs the box whole."""
from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys

import pytest
import torch

import aipf.rollout.imex as imex
from aipf.rollout import speedup
from aipf.rollout.imex import rollout_imex
from aipf.rollout.speedup import SpeedUpSPDE, model_cell_fn
from test_rollout_speedup import GRID2, TOL, TOY_KW, _err, _hhe, _toy, _toy_rows
from test_rollout_speedup_fields import _column, _fields

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

#: the limit the CPU tests lower :data:`SETUP_CHECK_MAX_CELLS` to
LIMIT = 512


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def _shared_hessian(monkeypatch):
    """``local_hessian`` evaluated once per (model, rho_bar, kBT) and reused by both arms of a comparison: on
    CUDA it can change in its last bit from one call to the next in the same process."""
    real = imex.local_hessian
    cache = {}

    def shared(model, rho_bar, kBT):
        key = (id(model), str(rho_bar.device), rho_bar.dtype, tuple(rho_bar.flatten().tolist()), float(kBT))
        if key not in cache:
            cache[key] = real(model, rho_bar, kBT)
        return cache[key]

    monkeypatch.setattr(imex, "local_hessian", shared)


def _gen(seed, device):
    return torch.Generator(device).manual_seed(seed)


def _run(model, h0, box, T, kw, n_steps=6, save_every=2, seed=15, **opts):
    """``(frames (S, B, n, ...), info)`` of the engine on ``h0`` ``(B, n, ...)``, one generator per row."""
    B = int(h0.shape[0])
    eng = SpeedUpSPDE(model, **opts, **kw)
    Ts = T if isinstance(T, (list, tuple)) else [T] * B
    gens = [_gen(seed + b, h0.device.type) for b in range(B)] if kw.get("noise") is not None else None
    out = eng.run(h0, box.view(1, -1).expand(B, -1), Ts, [5e-3] * B, n_steps, save_every=save_every,
                  generators=gens)
    return out, eng.info


def _drop(monkeypatch, name):
    """The forward's side of the check without the field ``name`` (``"kbt_field"`` or ``"v_ext"``)."""
    real = imex.pointwise_fields

    def without(model, rho_hat0, kbt_field=None, v_ext=None, *args, **kw):
        fields = {"kbt_field": kbt_field, "v_ext": v_ext, name: None}
        return real(model, rho_hat0, fields["kbt_field"], fields["v_ext"], *args, **kw)

    monkeypatch.setattr(imex, "pointwise_fields", without)


def _forward_inputs(model):
    """A list that receives ``(state shape, boxes)`` of every call of ``model``'s forward, and the hook's handle."""
    seen = []
    handle = model.register_forward_pre_hook(lambda mod, args: seen.append((tuple(args[0].shape),
                                                                            args[1].detach().cpu().clone())))
    return seen, handle


# -- the CPU, the limit lowered ---------------------------------------------------------------------------------

def test_below_the_limit_the_whole_check_runs_and_the_model_rhs_has_none():
    model, rows, box, T, kw, _ = _hhe(grid=(6, 6, 6))
    assert 216 <= speedup.SETUP_CHECK_MAX_CELLS == 2 ** 23
    _, info = _run(model, rows[0], box, T, kw, cell_fn="model")
    assert (info["rhs"], info["setup_check"]) == ("fused", "whole")
    _, info = _run(model, rows[0], box, T, kw, rhs="model")
    assert info["setup_check"] is None


@pytest.mark.parametrize("state_proj", ["domain", "floor"])
def test_a_column_above_the_limit_is_checked_on_its_cells_and_a_crop(state_proj, monkeypatch):
    """The small rain column with both fields, above the lowered limit: the bounded check passes and is recorded,
    the frames are those of the whole check bit for bit, and each row is ``rollout_imex`` at round-off."""
    model, h0, box, T, kw = _column("cpu", state_proj)
    whole, info = _run(model, h0, box, T, kw)
    assert (info["rhs"], info["cell_fn"], info["setup_check"]) == ("fused", "model", "whole")
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    out, info = _run(model, h0, box, T, kw)
    assert (info["rhs"], info["cell_fn"], info["setup_check"]) == ("fused", "model", "cells+crop")
    assert info["fields"] == ("v_ext", "kbt_field")
    assert torch.equal(out, whole)
    ref = rollout_imex(model, h0, box, T, 5e-3, 6, save_every=2, generator=_gen(15, "cpu"), **kw)
    assert _err(out[:, 0], ref) < TOL[torch.float32]


@pytest.mark.parametrize("crop", [None, 16])
def test_a_near_uniform_column_without_fields_passes_the_bounded_check(crop, monkeypatch):
    """The column's near-uniform start (fluctuation 0.005) on 32^3 cells without fields, whose drift is small next
    to ``mu``: the crop's density is the one the forward reads (the inverse transform of the crop's spectrum), so
    the bounded check passes as the whole check does, with the crop the whole box (``None``) or 16 cells per axis.
    Comparing at the raw crop of the density instead, about 2e-7 away, gave 2e-4 of the drift."""
    model, h0, box, T, kw = _column_at((32, 32, 32), "cpu")
    kw = dict(kw, v_ext=None, kbt_field=None)
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    if crop is not None:
        monkeypatch.setattr(speedup, "SETUP_CHECK_CROP", crop)
    _, info = _run(model, h0, box, T, kw, n_steps=1, save_every=1, cell_fn="model")
    assert info["setup_check"] == "cells+crop"


@pytest.mark.parametrize("field", ["kbt_field", "v_ext"])
def test_a_field_dropped_from_the_forwards_side_fails_the_bounded_check(field, monkeypatch):
    model, h0, box, T, kw = _column("cpu", "domain")
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    _drop(monkeypatch, field)
    with pytest.raises(ValueError, match="does not reproduce"):
        _run(model, h0, box, T, kw)


def _hhe_fields(grid, B=1):
    """``(model, h0 (B, n, ...), box, Ts, kw)``: the published H/He model on ``grid`` with a random ``kbt_field`` and
    ``v_ext``, which differ from cell to cell, so that a crop of the wrong cells of either shows."""
    model, rows, box, T, kw, _ = _hhe(grid=grid)
    kbt, v = _fields(grid, 2, kw["kB"] * T, spread=0.3)
    Ts = [T, 6400.0, 7600.0][:B]
    return model, torch.cat(rows[:B]), box, Ts, dict(kw, kbt_field=kbt, v_ext=v)


@pytest.mark.parametrize("B", [1, 3])
def test_the_crop_is_the_states_first_cells_at_the_boxs_spacing_with_the_fields_cropped(B, monkeypatch):
    """With the crop narrowed to 4 cells per axis the forward of the check sees the crop of every row, in the box
    that keeps the spacing; the check passes (the fields are cropped as the state is), and fails with either field
    dropped from the forward's side. The frames are those of the whole check bit for bit."""
    grid = (8, 8, 16)
    model, h0, box, Ts, kw = _hhe_fields(grid, B)
    whole, info = _run(model, h0, box, Ts, kw, rhs="fused", cell_fn="model")
    assert info["setup_check"] == "whole"
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    monkeypatch.setattr(speedup, "SETUP_CHECK_CROP", 4)
    seen, handle = _forward_inputs(model)
    fields = []
    real = imex.pointwise_fields

    def recording(model, rho_hat0, kbt_field=None, v_ext=None, *args, **k):
        fields.append((kbt_field, v_ext))
        return real(model, rho_hat0, kbt_field, v_ext, *args, **k)

    monkeypatch.setattr(imex, "pointwise_fields", recording)
    try:
        out, info = _run(model, h0, box, Ts, kw, rhs="fused", cell_fn="model")
    finally:
        handle.remove()
    monkeypatch.setattr(imex, "pointwise_fields", real)
    assert info["setup_check"] == "cells+crop"
    assert [s for s, _ in seen] == [(B, 2, 4, 4, 3)]
    want = (box * torch.tensor([4 / g for g in grid])).view(1, 3).expand(B, 3)
    assert torch.allclose(seen[0][1].to(torch.float64), want.to(torch.float64), rtol=1e-6, atol=0)
    (kbt_c, v_c), = fields                     # the forward's fields: the crops of the run's (float32) fields
    assert torch.equal(kbt_c, kw["kbt_field"].float()[:4, :4, :4])
    assert torch.equal(v_c, kw["v_ext"].float()[:, :4, :4, :4])
    assert torch.equal(out, whole)
    for b in range(B):
        ref = rollout_imex(model, h0[b:b + 1], box, Ts[b], 5e-3, 6, save_every=2, generator=_gen(15 + b, "cpu"),
                           **kw)
        assert _err(out[:, b], ref) < TOL[torch.float32]
    for field in ("kbt_field", "v_ext"):
        with monkeypatch.context() as m:
            _drop(m, field)
            with pytest.raises(ValueError, match="does not reproduce"):
                _run(model, h0, box, Ts, kw, rhs="fused", cell_fn="model")


class _Recording:
    """The model's own per-cell functions as a callable hook (so the check compares them), recording the grid of
    every call, with ``mu_loc`` (or ``M``) moved by ``bump`` of its largest value in the last cell of the grid."""

    def __init__(self, model, ndim, bump=0.0, which="mu"):
        self.fn = model_cell_fn(model, ndim)
        self.calls, self.bump, self.which = [], bump, which

    def __call__(self, rho, kBT, T):
        self.calls.append(tuple(rho.shape))
        mu, M = self.fn(rho, kBT, T)
        if self.bump:
            t = mu if self.which == "mu" else M
            t = t.clone()
            t[(Ellipsis,) + (-1,) * (rho.dim() - 2)] += self.bump * float(t.abs().max())
            mu, M = (t, M) if self.which == "mu" else (mu, t)
        return mu, M


def test_a_per_cell_hook_is_checked_on_every_cell_in_runs_of_whole_planes(monkeypatch):
    grid = (8, 8, 16)
    model, rows, box, T, kw, _ = _hhe(grid=grid)
    h0 = rows[0]
    own, info = _run(model, h0, box, T, kw, rhs="fused", cell_fn="model")
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    monkeypatch.setattr(speedup, "SETUP_CHECK_CROP", 4)
    hook = _Recording(model, 3)
    out, info = _run(model, h0, box, T, kw, cell_fn=hook)
    assert (info["cell_fn"], info["setup_check"]) == ("callable", "cells+crop")
    plane = grid[1] * grid[2]
    runs = [s for s in hook.calls if s[2:] != grid and s[2:] != (4, 4, 4)]
    assert runs and all(s[0] * s[2] * plane <= LIMIT for s in runs) and sum(s[2] for s in runs) == grid[0]
    assert all(s[3:] == grid[1:] for s in runs)
    assert (1, 2, 4, 4, 4) in hook.calls
    assert torch.equal(out, own)              # the same functions step the same way


@pytest.mark.parametrize("which", ["mu", "M"])
def test_a_hook_off_in_one_cell_outside_the_crop_fails_the_per_cell_check(which, monkeypatch):
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 16))
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    monkeypatch.setattr(speedup, "SETUP_CHECK_CROP", 4)
    with pytest.raises(ValueError, match=rf"per-cell function .*: '{which}' off by"):
        _run(model, rows[0], box, T, kw, cell_fn=_Recording(model, 3, bump=1e-2, which=which))


def test_the_model_s_own_functions_are_not_compared_with_themselves(monkeypatch):
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 16))
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    calls = []
    real = speedup.SpeedUpSPDE._check_cells
    monkeypatch.setattr(speedup.SpeedUpSPDE, "_check_cells", lambda self, *a: calls.append(a) or real(self, *a))
    _, info = _run(model, rows[0], box, T, kw, rhs="fused", cell_fn="model")
    assert info["setup_check"] == "cells+crop" and calls == []
    _run(model, rows[0], box, T, kw, cell_fn=_Recording(model, 3))
    assert len(calls) == 1


def _nonlocal_2d(grid):
    from aipf.functional.nonlocal_kernel import NonlocalKernel
    torch.manual_seed(0)
    return NonlocalKernel(grid, 2, 1.0, [0.5, 0.4], 8, 2.5, kernel_n_quad=64, kernel_n_k_table=128,
                          kernel_k_table_max=12.0, ideal_form="gas", kBT_ref=1.0, h_u=8, nyquist_mask=True,
                          mobility_input_ref=None).float().eval()


def test_a_two_dimensional_model_above_the_limit_takes_a_32_by_32_crop(monkeypatch):
    grid = (40, 36)
    model = _nonlocal_2d(grid)
    g = torch.Generator().manual_seed(3)
    rho = torch.tensor([0.5, 0.4]).view(1, 2, 1, 1) + 0.03 * torch.randn((1, 2, *grid), generator=g)
    h0 = torch.fft.rfftn(rho, dim=(-2, -1)) / math.prod(grid)
    box = torch.tensor([float(g) for g in grid])
    kw = dict(kB=1.0, m_stab="max", state_proj="floor", state_clamp=1e-3, domain=None, mass_restore="shift",
              clamp_rho=1e-3, noise=None)
    whole, info = _run(model, h0, box, 1.0, kw)
    assert (info["rhs"], info["setup_check"]) == ("fused", "whole")
    monkeypatch.setattr(speedup, "SETUP_CHECK_MAX_CELLS", LIMIT)
    seen, handle = _forward_inputs(model)
    try:
        out, info = _run(model, h0, box, 1.0, kw, rhs="fused")      # "auto" takes the model's rhs with a hook
    finally:
        handle.remove()
    assert info["setup_check"] == "cells+crop"
    assert [s for s, _ in seen] == [(1, 2, 32, 17)]
    assert torch.allclose(seen[0][1], torch.tensor([[32.0, 32.0]]))
    assert torch.equal(out, whole)
    ref = rollout_imex(model, h0, box, 1.0, 5e-3, 6, save_every=2, **kw)
    assert _err(out[:, 0], ref) < TOL[torch.float32]


# -- the out-of-memory error of a box that cannot be chunked ----------------------------------------------------

#: option -> (engine keywords, words of the error that name it)
REFUSED = {"rhs_model": ({"rhs": "model"}, "rhs='model'"), "graph": ({"graph": True}, "graph=True"),
           "compile": ({"cell_fn": "compile"}, "compile"), "bound_batched": ({"bound_eig": "batched"}, "bound_eig")}


def _say_small(monkeypatch):
    """A GPU said to be small, whose free memory must never be read."""
    monkeypatch.setattr(speedup, "device_total_memory", lambda devices: 1000)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: pytest.fail("free memory read"))


@pytest.mark.parametrize("name", list(REFUSED))
def test_an_option_the_chunked_loop_refuses_raises_out_of_memory_naming_cell_chunk(name, monkeypatch):
    model, rows, box, T, kw, _ = _hhe()
    opts, words = REFUSED[name]
    runs_here = name not in ("graph", "compile")      # graph=True needs CUDA; compile is slow and not the point
    whole = _run(model, rows[0], box, T, kw, n_steps=2, **opts)[0] if runs_here else None
    _say_small(monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(SpeedUpSPDE, "_setup", lambda *a, **k: pytest.fail("the setup ran"))
        with pytest.raises(torch.cuda.OutOfMemoryError, match="cell_chunk") as err:
            _run(model, rows[0], box, T, kw, n_steps=2, **opts)
    assert words in str(err.value) and "cell_chunk=None" in str(err.value)
    assert "mu_pointwise" not in model.f_local.__dict__ and "mobility" not in model.__dict__
    if runs_here:
        out, info = _run(model, rows[0], box, T, kw, n_steps=2, cell_chunk=None, **opts)
        assert info["cell_chunk"] is None and torch.equal(out, whole)


def test_a_model_the_fused_step_is_not_the_drift_of_raises_out_of_memory_naming_cell_chunk(monkeypatch):
    model = _toy()
    h0 = _toy_rows(1)[0]
    box = torch.tensor([float(g) for g in GRID2]).view(1, 2)
    whole = SpeedUpSPDE(model, **TOY_KW).run(h0, box, [0.5], [0.05], 2)
    _say_small(monkeypatch)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="cell_chunk") as err:
        SpeedUpSPDE(model, **TOY_KW).run(h0, box, [0.5], [0.05], 2)
    assert "not a NonlocalKernel" in str(err.value)
    assert torch.equal(SpeedUpSPDE(model, cell_chunk=None, **TOY_KW).run(h0, box, [0.5], [0.05], 2), whole)


@pytest.mark.filterwarnings("ignore:cell_chunk='auto'; even chunked")
def test_a_box_that_can_be_chunked_still_is_and_says_why(monkeypatch):
    model, rows, box, T, kw, _ = _hhe()
    _say_small(monkeypatch)
    _, info = _run(model, rows[0], box, T, kw, n_steps=2, cell_fn="model")
    assert info["cell_chunk"] is not None and info["launch"] == "this process" and "above" in info["cell_chunk_why"]


# -- CUDA -------------------------------------------------------------------------------------------------------

COLUMN_GRID = (192, 192, 256)

#: largest per-frame error (:func:`_err`) of ``precision="tf32x3"`` against the float32 kernel over five noisy steps of
#: the full column: 1.2e-4 in a fresh process and 2.3e-4 after other tests (the local Hessian's last bit depends on
#: what ran before), where two float32 runs whose matrix products differ only at round-off are 1.2e-4 apart
COLUMN_TF32X3_TOL = 4e-4

#: largest per-frame error (:func:`_err`) of the float32 engine with the per-mode kernels against float32 rollout_imex
#: over five noisy steps of the full column: 2.3e-4, where the torch expressions (rollout_imex's own order of
#: operations) give 6e-5. The column is near uniform: its largest fluctuation is about 1e-4 of the density, and the
#: two runs part in low modes by about 1e-8 (one ulp of the density is 3e-8). Without noise, float32 rollout_imex and
#: the engine either way are 5.8e-4 to 1.4e-3 from float64 rollout_imex over the five steps, the same to four digits.
COLUMN_KERNEL_TOL = 4e-4


def _column_at(grid, device, state_proj="domain"):
    """:func:`test_rollout_speedup_fields._column` on ``grid`` (the same mirror potential and temperature profile,
    the column's solver settings and noise, 0.7 A cells)."""
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from experiments.hhe import column as col
    from aipf.rollout.spinodal import load_model, noise_for, trust_domain
    from aipf.system import load
    system = load("hhe")
    c, kB = system.defaults["column"], float(system.constants["kB"])
    s = c["solver"]
    box = tuple(g * 0.7 for g in grid)
    v, _, _ = col.mirror_vext(grid, box, 7000.0, bond=1.0, smooth_width=4.0, kB=kB, masses=c["masses"])
    kbt, _ = col.t_profile_mirror(grid, box, 6000.0, 9000.0, smooth_width=4.0, t_range=c["T_window"], kB=kB)
    T = float(kbt.mean(dtype=torch.float64)) / kB
    model = load_model(system, system.resolve_checkpoint())
    rho0 = col.uniform_ic(grid, 0.275, 0.275, 0.005, 1)
    h0 = (torch.fft.rfftn(rho0, dim=(-3, -2, -1)) / math.prod(grid)).to(torch.complex64)
    noise = dict(noise_for(system, {"solver": s}, T), noise_mode=c["noise"].mode)
    kw = dict(kB=kB, m_stab=c["noise"].m_stab, state_proj=state_proj, state_clamp=s["state_clamp"],
              domain=trust_domain(system) if state_proj == "domain" else None, mass_restore=s["mass_restore"],
              clamp_rho=s["clamp_rho"], noise=noise, v_ext=v, kbt_field=kbt)
    return model.to(device), h0.to(device), torch.tensor(box, dtype=torch.float32), T, kw


@pytest.fixture
def column():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("aipf.rollout.cell_kernels")
    return _column_at(COLUMN_GRID, "cuda")


@cuda
def test_cuda_the_full_column_takes_the_bounded_check_with_the_kernel_and_matches_rollout_imex(column, monkeypatch):
    """The engine's choices on the full column against rollout_imex: within :data:`COLUMN_KERNEL_TOL` with the
    per-mode kernels, within ``TOL`` with the torch expressions of the update. The crop's drift in the check runs
    the products the steps run (the matrix and per-mode kernels)."""
    from aipf.rollout import mode_update
    model, h0, box, T, kw = column
    assert math.prod(COLUMN_GRID) > speedup.SETUP_CHECK_MAX_CELLS
    rollout_imex(model, h0, box, T, 5e-3, 1, generator=_gen(1, "cuda"), **kw)
    ref = rollout_imex(model, h0, box, T, 5e-3, 5, save_every=5, generator=_gen(15, "cuda"), **kw).cpu()
    real_crop, crop_ops = SpeedUpSPDE._crop, []

    def recording(self, rho):
        c = real_crop(self, rho)
        crop_ops.append((c["drift"].matrix_ops, c["drift"].mode_ops))
        return c
    monkeypatch.setattr(SpeedUpSPDE, "_crop", recording)
    out, info = _run(model, h0, box, T, kw, n_steps=5, save_every=5)
    monkeypatch.setattr(SpeedUpSPDE, "_crop", real_crop)
    assert (info["rhs"], info["cell_fn"], info["setup_check"], info["graph"], info["mode_ops"]) == \
        ("fused", "cell_kernels", "cells+crop", True, "kernel"), info
    assert crop_ops and set(crop_ops) == {(info["matrix_ops"], info["mode_ops"])} == {("kernel", "kernel")}
    assert "cell_fn_auto" not in info and info["cell_chunk"] is None
    assert _err(out[:, 0], ref) < COLUMN_KERNEL_TOL
    monkeypatch.setattr(mode_update, "_FORCE_MODE_OPS", "torch")
    out, info = _run(model, h0, box, T, kw, n_steps=5, save_every=5)
    assert info["mode_ops"] == "torch" and _err(out[:, 0], ref) < TOL[torch.float32]


@cuda
@pytest.mark.parametrize("field", ["kbt_field", "v_ext"])
def test_cuda_the_full_column_with_a_field_dropped_from_the_forwards_side_fails(column, field, monkeypatch):
    model, h0, box, T, kw = column
    _drop(monkeypatch, field)
    for opts in ({"cell_fn": "kernel"}, {"cell_fn": "model"}, {}):
        with pytest.raises(ValueError, match="does not reproduce"):
            _run(model, h0, box, T, kw, n_steps=1, **opts)


@cuda
def test_cuda_the_full_column_with_the_kbt_field_dropped_from_the_model_functions_fails_the_per_cell_check(
        column, monkeypatch):
    """The reference of the per-cell check, the model's own functions, handed no per-cell ``kBT``: the kernel, which
    reads it, then differs in ``mu_loc`` (the crop's drift check alone passes, its forward reading the field)."""
    model, h0, box, T, kw = column
    real = speedup.model_cell_fn

    def without_kbt(model, ndim, **k):
        fn = real(model, ndim, **k)
        return lambda rho, kBT, T, *, cell_kbt=None: fn(rho, kBT, T)

    monkeypatch.setattr(speedup, "model_cell_fn", without_kbt)
    with pytest.raises(ValueError, match=r"per-cell function .*: 'mu' off by"):
        _run(model, h0, box, T, kw, n_steps=1, cell_fn="kernel")


@cuda
def test_cuda_tf32x3_compares_its_kernel_with_the_model_functions_on_the_crop(column, monkeypatch):
    pytest.importorskip("triton")
    model, h0, box, T, kw = column
    crop = (1, 2) + tuple(min(speedup.SETUP_CHECK_CROP, g) for g in COLUMN_GRID)
    real = speedup._external_cell_fn
    calls = {}

    def recording(model, clamp_rho, matmul="ieee"):
        fn = real(model, clamp_rho, matmul)
        seen = calls.setdefault(matmul, [])

        def wrapped(rho, *a, **k):
            seen.append(tuple(rho.shape))
            return fn(rho, *a, **k)
        return wrapped

    monkeypatch.setattr(speedup, "_external_cell_fn", recording)
    ref, _ = _run(model, h0, box, T, kw, n_steps=5, save_every=5, cell_fn="kernel", graph=False)
    out, info = _run(model, h0, box, T, kw, n_steps=5, save_every=5, precision="tf32x3", graph=False)
    assert (info["precision"], info["cell_fn"], info["setup_check"]) == ("tf32x3", "cell_kernels", "cells+crop")
    assert info["cell_fn_check"] <= speedup.PRECISION_CHECK_RTOL["tf32x3"]
    assert calls["tf32x3"][0] == crop                       # compared on the crop, before the first step
    assert all(s == crop or s[2:] == COLUMN_GRID for s in calls["tf32x3"])
    assert _err(out[:, 0], ref[:, 0]) < COLUMN_TF32X3_TOL


def _feb_large(grid, device):
    """Fe/B with the large-box knobs (noisy, Ito, ``m_stab="max"``, the trust-domain projection, 5 fs steps at
    1800 K, 1.0009 A cells, mean densities 0.0525 with fluctuations of 0.01)."""
    from aipf.rollout.spinodal import load_model, trust_domain
    from aipf.system import load
    system = load("feb")
    model = load_model(system, system.resolve_checkpoint()).to(device).eval()
    kB, T = float(system.constants["kB"]), 1800.0
    noise = {"kBT_noise": kB * T, "noise_scale": 1.0, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "ito", "predictor_floor": 1e-4}
    kw = dict(kB=kB, m_stab="max", state_proj="domain", state_clamp=1e-3, domain=trust_domain(system),
              mass_restore="shift", clamp_rho=1e-3, noise=noise)
    g = torch.Generator(device).manual_seed(5)
    rho = (torch.tensor([0.0525, 0.0525], device=device).view(1, 2, 1, 1, 1)
           + 0.01 * torch.randn((1, 2, *grid), generator=g, device=device)).clamp(min=1e-3)
    h0 = torch.fft.rfftn(rho, dim=(-3, -2, -1)) / math.prod(grid)
    del rho
    return model, h0, torch.tensor([1.0009 * g for g in grid]), T, kw


_FEB_384 = """
import json, sys
import torch
sys.path[:0] = json.loads(sys.argv[1])
from test_rollout_speedup_setup import _feb_large, _run
model, h0, box, T, kw = _feb_large((384, 384, 384), "cuda")
base = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
_, setup = _run(model, h0, box, T, kw, n_steps=0, save_every=1, cell_chunk=None, graph=False)
setup_peak = torch.cuda.max_memory_allocated() - base
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
out, info = _run(model, h0, box, T, kw, n_steps=2, save_every=2, cell_chunk=None, graph=False)
print(json.dumps({"setup_check": setup["setup_check"], "setup_peak": setup_peak,
                  "run_peak": torch.cuda.max_memory_allocated(),
                  "total": torch.cuda.get_device_properties(0).total_memory,
                  "finite": bool(torch.isfinite(torch.view_as_real(out)).all()),
                  "info": {k: info.get(k) for k in ("rhs", "setup_check", "cell_chunk", "graph", "graph_error")},
                  "split": "split" in info}))
"""


@cuda
def test_cuda_feb_384_cubed_unchunked_runs():
    """The whole-box check of Fe/B at 384^3 ran out of memory on an H200 (the model's forward on the whole box).
    The bounded check takes under a fifth of the memory, and two uncaptured steps fit (capturing them takes more
    than an H200 has left). In a process of its own, with this one's cached memory handed back first, as the steps
    need nearly all of an H200."""
    if torch.cuda.get_device_properties(0).total_memory < 140e9:
        pytest.skip("needs a GPU with at least 140 GB")
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < 136 * 2 ** 30:
        pytest.skip(f"needs 136 GiB free on the GPU; {free / 2 ** 30:.1f} GiB are "
                    f"({torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB held by this process)")
    path = [os.path.dirname(os.path.abspath(__file__)), *sys.path]
    r = subprocess.run([sys.executable, "-c", _FEB_384, json.dumps(path)], capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"Fe/B 384^3 unchunked: {res}")
    assert res["setup_check"] == "cells+crop"
    assert res["setup_peak"] < 0.2 * res["total"], res
    assert (res["info"]["rhs"], res["info"]["setup_check"], res["info"]["cell_chunk"]) == \
        ("fused", "cells+crop", None), res
    assert not res["split"] and res["finite"], res
