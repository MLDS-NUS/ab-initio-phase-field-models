""":class:`aipf.rollout.speedup.SpeedUpSPDE` and its slab physics with the per-cell matrix products of
:mod:`aipf.rollout.cell_matrix`: the flux ``M grad(mu)`` and the noise field ``amp L w`` (``L L^T = M + 1e-12 I``) of
the fused right-hand side, on CUDA by the generated kernels (``info["matrix_ops"] == "kernel"``), elsewhere and on
the model's right-hand side by the batched ``cholesky_ex`` and ``einsum`` products (``"torch"``).

Each fused row is :func:`aipf.rollout.imex.rollout_imex` on that row alone at round-off (:func:`_err`, :data:`TOL`)
for the published H/He, Fe/B and Lennard-Jones models, a three-species and a six-species model on a nonlocal kernel
and a two-dimensional nonlocal-kernel model, two rows at different ``T``; H/He also with both external fields, with
every ``m_stab``, every ``noise_eval`` and both projections, the three-species model with both fields, and Fe/B for
twenty deterministic steps. The checks fail where they should: a transposed factor ``L^T w``, a wrong ``T`` in a
noisy run and a dropped field; a deterministic run with a ``kbt_field`` reads no ``T``, also on the kernels. The torch
products are chosen where the kernels are forced off or the species limit is patched below the model's, and run the
same bits either way; the model's right-hand side always takes them. A failed noise factor (a mobility made
negative at one cell from a given step on, in the step's mobility or at the predicted state) raises the same
``LinAlgError`` (the cell, the step) at the next saved frame on the engine and on the slab loop in one process, which
keeps it on the device (the slab's noise factor waits on nothing; over two processes:
``test_rollout_speedup_slab.py``). A box run in chunks reports the products it ran."""
from __future__ import annotations

import math
from functools import partial

import pytest
import torch

import aipf.rollout.imex as imex
import dist_checks
from aipf.rollout import cell_matrix as cm
from aipf.rollout import mode_update
from aipf.rollout.imex import rollout_imex
from aipf.rollout.speedup import SpeedUpSPDE, _host_syncs_raise, noise_factor_message, rollout_speedup
from test_rollout_speedup import TOL, _err, _hhe
from test_rollout_speedup_generality import GRID, case

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
FUSED_MODELS = ["hhe", "feb", "lj", "n3_w64_d3_constant", "six_icnn64"]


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


def _want_ops(device) -> str:
    return "kernel" if torch.device(device).type == "cuda" else "torch"


def _gens(seeds, device):
    return [torch.Generator(device).manual_seed(s) for s in seeds]


def _fields(grid, n, kBT, seed=3):
    """A ``kbt_field`` within 20% of ``kBT`` and a ``v_ext`` of 0.05 (energy), float64."""
    g = torch.Generator().manual_seed(seed)
    kbt = kBT * (1.0 + 0.2 * (2.0 * torch.rand(grid, generator=g, dtype=torch.float64) - 1.0))
    return kbt, 0.05 * torch.randn(n, *grid, generator=g, dtype=torch.float64)


def _rows_vs_imex(model, rows, box, Ts, dt, n_steps, kw, device, seeds=(60, 61), save_every=2, **opts):
    """The engine on the rows (fused path) against ``rollout_imex`` on each row; ``(errors, info, out)``."""
    noisy = kw.get("noise") is not None
    gens = _gens(seeds[:len(rows)], device) if noisy else None
    info = {}
    out = rollout_speedup(model, torch.cat(rows), box, Ts, dt, n_steps, save_every=save_every, generator=gens,
                          info=info, rhs="fused", **opts, **kw)
    errs = []
    for b in range(len(rows)):
        g = torch.Generator(device).manual_seed(seeds[b]) if noisy else None
        ref = rollout_imex(model, rows[b], box, Ts[b], dt, n_steps, save_every=save_every, generator=g, **kw)
        errs.append(_err(out[:, b], ref.to(out.device)))
    return errs, info, out


def _on(device, model, rows):
    return model.to(device), [r.to(device) for r in rows]


# -- each fused row against rollout_imex, with the products the rule takes ---------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", FUSED_MODELS)
def test_fused_rows_are_rollout_imex_with_the_matrix_products_the_rule_takes(name, device):
    model, rows, box, Ts, dt, kw = case(name)
    model, rows = _on(device, model, rows)
    errs, info, out = _rows_vs_imex(model, rows, box, Ts, dt, 6, kw, device)
    assert info["rhs"] == "fused" and info["matrix_ops"] == info["mode_ops"] == _want_ops(device), info
    assert ("generated kernels" in info["matrix_ops_why"]) is (device == "cuda"), info["matrix_ops_why"]
    assert bool(torch.isfinite(torch.view_as_real(out)).all())
    assert max(errs) < TOL[torch.float32], errs


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["hhe", "n3_w64_d3_constant"])
def test_fused_rows_with_both_fields_are_rollout_imex(name, device):
    model, rows, box, Ts, dt, kw = case(name)
    model, rows = _on(device, model, rows)
    kbt, v = _fields(GRID, int(rows[0].shape[1]), kw["kB"] * Ts[0])
    kw = dict(kw, kbt_field=kbt, v_ext=v)
    errs, info, _ = _rows_vs_imex(model, rows, box, Ts, dt, 6, kw, device)
    assert info["matrix_ops"] == info["mode_ops"] == _want_ops(device), info
    assert info["fields"] == ("v_ext", "kbt_field"), info
    assert max(errs) < TOL[torch.float32], errs


def _nonlocal_2d():
    from test_kernels_2d import _nonlocal
    return _nonlocal((8, 6)).float().eval()


def _rows_2d(n_rows=2):
    rows = []
    for seed in range(n_rows):
        g = torch.Generator().manual_seed(20 + seed)
        rho = torch.tensor([0.5, 0.4]).view(1, 2, 1, 1) + 0.02 * torch.randn((1, 2, 8, 6), generator=g)
        rows.append(torch.fft.rfftn(rho, dim=(-2, -1)) / 48)
    return rows


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("noise_eval", ["ito", "midpoint"])
def test_a_two_dimensional_fused_model_is_rollout_imex(noise_eval, device):
    from aipf.rollout.speedup import fused_form_refusal
    model = _nonlocal_2d()
    assert fused_form_refusal(model) is None
    model, rows = _on(device, model, _rows_2d())
    noise = {"kBT_noise": 1.0, "noise_scale": 0.2, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": noise_eval, "predictor_floor": 1e-4}
    kw = dict(kB=1.0, m_stab="max", state_proj="floor", state_clamp=1e-3, domain=None, mass_restore="shift",
              clamp_rho=1e-3, noise=noise, depth=1.0)
    errs, info, out = _rows_vs_imex(model, rows, torch.tensor([8.0, 6.5]), [1.0, 0.9], 1e-2, 6, kw, device)
    assert info["rhs"] == "fused" and info["matrix_ops"] == info["mode_ops"] == _want_ops(device), info
    assert max(errs) < TOL[torch.float32], errs


#: H/He knobs: (m_stab and its options, noise_eval, projection)
HHE_KNOBS = {
    "max_ito_floor": ({"m_stab": "max"}, "ito", "floor"),
    "max_ito_domain": ({"m_stab": "max"}, "ito", "domain"),
    "mean_midpoint_domain": ({"m_stab": "mean", "refresh_every": 2}, "midpoint", "domain"),
    "bound_kinetic_floor": ({"m_stab": "bound", "bound_margin": 1.5, "refresh_every": 2}, "kinetic", "floor"),
    "bound_ito_domain_headroom": ({"m_stab": "bound", "bound_margin": 1.5, "refresh_every": 2,
                                   "mass_restore": "headroom"}, "ito", "domain"),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("knobs", list(HHE_KNOBS))
def test_hhe_rows_across_the_stabiliser_the_noise_and_the_projection(knobs, device):
    over, noise_eval, proj = HHE_KNOBS[knobs]
    model, rows, box, T, kw, dom = _hhe()
    model, rows = _on(device, model, rows[:2])
    kw = dict(kw, noise=dict(kw["noise"], noise_eval=noise_eval), **over)
    if proj == "domain":
        kw.update(state_proj="domain", domain=dom)
    errs, info, _ = _rows_vs_imex(model, rows, box, [T, 6500.0], 5e-3, 6, kw, device, seeds=(70, 71))
    assert info["matrix_ops"] == info["mode_ops"] == _want_ops(device), info
    assert max(errs) < TOL[torch.float32], errs


@pytest.mark.parametrize("device", DEVICES)
def test_feb_twenty_deterministic_steps_stay_at_round_off(device):
    model, rows, box, Ts, dt, kw = case("feb")
    assert kw["noise"] is None
    model, rows = _on(device, model, rows)
    errs, info, _ = _rows_vs_imex(model, rows, box, Ts, dt, 20, kw, device, save_every=5)
    assert info["matrix_ops"] == info["mode_ops"] == _want_ops(device), info
    assert max(errs) < TOL[torch.float32], errs


# -- the checks fail where they should ---------------------------------------------------------------------------

def _transposed_noise(M, w, amp, out, fail, mode, *, scale=None):
    """``amp L^T w``: the factor's transpose, a wrong noise field of the right covariance only where ``L`` is
    diagonal."""
    if scale is not None:
        w = w * scale
    B, n = int(M.shape[0]), int(M.shape[1])
    ndim = M.dim() - 3
    grid = tuple(M.shape[3:])
    cells = M.permute(0, *range(3, 3 + ndim), 1, 2).reshape(-1, n, n)
    L, _ = torch.linalg.cholesky_ex(cells + cm.JITTER * torch.eye(n, dtype=M.dtype, device=M.device))
    Lt = L.transpose(-1, -2).reshape(B, *grid, n, n)
    z = torch.einsum({3: "bxyzij,bjdxyz->bidxyz", 2: "bxyij,bjdxy->bidxy"}[ndim], Lt, w)
    out.copy_(cm._amp_view(amp, ndim) * z)
    if fail is not None:
        fail.first.fill_(-1)
        fail.code.fill_(0)
    return out


def _transposed_flux_noise(M, g, w, amp, out, fail, mode, *, scale=None):
    ndim = M.dim() - 3
    cm.cell_flux(M, g, out[:, :, :ndim], mode)
    _transposed_noise(M, w, amp, out[:, :, ndim:], fail, mode, scale=scale)
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_a_transposed_noise_factor_fails_the_row_check(device, monkeypatch):
    model, rows, box, T, kw, _ = _hhe()
    model, rows = _on(device, model, rows[:2])
    Ts = [T, 6500.0]
    errs, info, _ = _rows_vs_imex(model, rows, box, Ts, 5e-3, 6, kw, device)
    assert max(errs) < TOL[torch.float32] and info["matrix_ops"] == info["mode_ops"] == _want_ops(device)
    monkeypatch.setattr(cm, "cell_noise", _transposed_noise)
    monkeypatch.setattr(cm, "cell_flux_noise", _transposed_flux_noise)
    errs, _, _ = _rows_vs_imex(model, rows, box, Ts, 5e-3, 6, kw, device)
    assert min(errs) > 3 * TOL[torch.float32], errs


@pytest.mark.parametrize("device", DEVICES)
def test_a_wrong_T_or_a_dropped_field_fails_the_row_check_and_a_deterministic_field_run_reads_no_T(device):
    model, rows, box, T, kw, _ = _hhe(grid=(8, 8, 8))
    model, h0 = model.to(device), rows[0].to(device)
    kbt, v = _fields((8, 8, 8), 2, kw["kB"] * T)
    tol = TOL[torch.float32]

    def ref(T_, noise=kw["noise"], **fields):
        return rollout_imex(model, h0, box, T_, 5e-3, 6, save_every=2, generator=_gens([11], device)[0],
                            **dict(kw, noise=noise), **fields)

    def run(T_, noise=kw["noise"], **fields):
        info = {}
        out = rollout_speedup(model, h0, box, T_, 5e-3, 6, save_every=2, generator=_gens([11], device)[0],
                              info=info, rhs="fused", **dict(kw, noise=noise), **fields)
        assert info["matrix_ops"] == info["mode_ops"] == _want_ops(device)
        return out
    both = ref(T, kbt_field=kbt, v_ext=v)
    assert _err(run(T, kbt_field=kbt, v_ext=v), both) < tol
    assert _err(run(1.1 * T, kbt_field=kbt, v_ext=v), both) > 3 * tol
    assert _err(run(T, kbt_field=kbt), both) > 3 * tol
    assert _err(run(T, v_ext=v), both) > 3 * tol
    plain = ref(T)
    assert _err(run(T), plain) < tol and _err(run(1.1 * T), plain) > 3 * tol
    # without noise a kbt_field replaces kB T everywhere it is read: the caller's T enters nowhere
    assert torch.equal(run(1.1 * T, noise=None, kbt_field=kbt, v_ext=v), run(T, noise=None, kbt_field=kbt, v_ext=v))


# -- the choice of products, and the torch products ---------------------------------------------------------------

def test_the_model_right_hand_side_keeps_the_torch_products(monkeypatch):
    for name in ("toy2d", "hhe"):
        model, rows, box, Ts, dt, kw = case(name)
        for force in (None, "kernel"):
            monkeypatch.setattr(cm, "_FORCE_MATRIX_OPS", force)
            monkeypatch.setattr(mode_update, "_FORCE_MODE_OPS", force)
            info = {}
            gens = None if kw["noise"] is None else _gens([1, 2], "cpu")
            rollout_speedup(model, torch.cat(rows), box, Ts, dt, 2, generator=gens, info=info, rhs="model", **kw)
            assert info["rhs"] == "model" and info["matrix_ops"] == info["mode_ops"] == "torch", info
            assert "rhs='model'" in info["matrix_ops_why"] and "rhs='model'" in info["mode_ops_why"]


@cuda
@pytest.mark.parametrize("name", ["hhe", "six_icnn64"])
def test_cuda_forced_torch_products_and_a_lower_species_limit_run_the_same_bits(name, monkeypatch):
    """With the kernels forced off, or the species limit patched to one, the engine takes the torch products, the
    same either way bit for bit, and agrees with the kernels at round-off."""
    model, rows, box, Ts, dt, kw = case(name)
    model, rows = _on("cuda", model, rows)

    def run(**patch):
        for key, value in patch.items():
            monkeypatch.setattr(cm, key, value)
        info = {}
        out = rollout_speedup(model, torch.cat(rows), box, Ts, dt, 6, save_every=2,
                              generator=_gens([60, 61], "cuda"), info=info, rhs="fused", **kw)
        monkeypatch.undo()
        return out, info
    kern, info_k = run()
    forced, info_f = run(_FORCE_MATRIX_OPS="torch")
    limited, info_l = run(MATRIX_KERNEL_MAX_N={torch.float32: 1, torch.float64: 1})
    assert info_k["matrix_ops"] == "kernel"
    assert info_f["matrix_ops"] == "torch" and "forced" in info_f["matrix_ops_why"]
    assert info_l["matrix_ops"] == "torch" and "MATRIX_KERNEL_MAX_N" in info_l["matrix_ops_why"]
    assert torch.equal(forced, limited)
    assert max(_err(kern[:, b], forced[:, b]) for b in range(2)) < TOL[torch.float32]
    assert not torch.equal(kern, forced)


def _mode_case(name):
    """``case(name)``, or ``"nonlocal_2d_midpoint"``: the two-dimensional nonlocal-kernel model with the midpoint
    predictor."""
    if name != "nonlocal_2d_midpoint":
        return case(name)
    noise = {"kBT_noise": 1.0, "noise_scale": 0.2, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "midpoint", "predictor_floor": 1e-4}
    kw = dict(kB=1.0, m_stab="max", state_proj="floor", state_clamp=1e-3, domain=None, mass_restore="shift",
              clamp_rho=1e-3, noise=noise, depth=1.0)
    return _nonlocal_2d(), _rows_2d(), torch.tensor([8.0, 6.5]), [1.0, 0.9], 1e-2, kw


@cuda
@pytest.mark.parametrize("name", ["hhe", "feb", "six_icnn64", "nonlocal_2d_midpoint"])
def test_cuda_the_per_mode_kernels_store_real_operators_and_agree_with_the_torch_expressions(name, monkeypatch):
    """The per-mode kernels (``info["mode_ops"] == "kernel"``, the rule's choice on CUDA) read the operators stored
    real; with the torch expressions forced (or the species limit patched to one) they stay complex as
    ``rollout_imex`` builds them, the same bits either way, and the two agree at round-off, graph or not."""
    model, rows, box, Ts, dt, kw = _mode_case(name)
    model, rows = _on("cuda", model, rows)
    B = len(rows)
    boxes = box.reshape(1, -1).expand(B, -1)
    gens = None if kw["noise"] is None else (lambda: _gens([60, 61][:B], "cuda"))

    def run(graph=True, **patch):
        with monkeypatch.context() as m:
            for key, value in patch.items():
                m.setattr(mode_update, key, value)
            eng = SpeedUpSPDE(model, rhs="fused", graph=graph, **kw)
            out = eng.run(torch.cat(rows), boxes, Ts, dt, 6, save_every=2, generators=None if gens is None else gens())
        return eng, out
    eng_k, kern = run()
    assert eng_k.info["mode_ops"] == "kernel" and eng_k.info["graph"] is True
    ops = [eng_k.A_inv, eng_k.MH] + ([eng_k.A_pred_inv, eng_k.MH_pred] if eng_k.frac is not None else [])
    assert eng_k.real_ops and not any(t.is_complex() for t in ops)
    assert not eng_k.drift.W.is_complex() or bool(eng_k.drift.W.imag.any())
    _, kern_eager = run(graph=False)
    assert torch.equal(kern, kern_eager)
    eng_f, forced = run(_FORCE_MODE_OPS="torch")
    _, limited = run(MODE_KERNEL_MAX_N={torch.float32: 1, torch.float64: 1})
    assert eng_f.info["mode_ops"] == "torch" and "forced" in eng_f.info["mode_ops_why"]
    assert not eng_f.real_ops and eng_f.A_inv.is_complex() and eng_f.MH.is_complex()
    assert torch.equal(forced, limited)
    assert max(_err(kern[:, b], forced[:, b]) for b in range(B)) < TOL[torch.float32]


def test_the_rows_hold_no_copy_of_what_the_batch_holds_and_a_run_frees_what_no_refresh_reads():
    """The per-row operators, kernels and wavenumbers live once, in the batch; a run without a refresh frees the
    stabiliser's Hessian and ``dt k^2``, one with the batched refresh keeps them and frees what only
    ``rollout_imex``'s own refresh reads; the frames do not change."""
    model, rows, box, T, kw, _ = _hhe()
    gens = lambda: _gens([5], "cpu")[0]
    eng = SpeedUpSPDE(model, rhs="fused", **kw)
    out = eng.run(rows[0], box.view(1, 3), [T], [5e-3], 4, save_every=2, generators=[gens()])
    for k in ("A_inv", "MH", "W_fwd", "km", "km_noise", "filt", "boxes", "H_k", "W_k", "k2"):
        assert k not in eng.rows[0], k
    assert eng.H_k is None and eng.dtk2 is None
    assert eng.km_noise is eng.drift.km
    ref = rollout_speedup(model, rows[0], box, T, 5e-3, 4, save_every=2, generator=gens(), rhs="fused", **kw)
    assert torch.equal(out.reshape(ref.shape), ref)
    eng = SpeedUpSPDE(model, rhs="fused", **dict(kw, m_stab="bound", bound_margin=1.5, refresh_every=2))
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 4, save_every=2, generators=[gens()])
    assert eng.H_k is not None and eng.dtk2 is not None and "H_k" not in eng.rows[0]
    eng = SpeedUpSPDE(model, rhs="fused", **dict(kw, m_stab="mean", refresh_every=2))
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 4, save_every=2, generators=[gens()])
    assert eng.H_k is None and all(k in eng.rows[0] for k in ("H_k", "W_k", "k2"))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")
@pytest.mark.parametrize("name", ["hhe", "n3_w64_d3_constant"])
def test_two_gpus_the_matrix_kernels_run_on_the_device_of_the_state(name):
    """Rows on ``cuda:1`` while ``cuda:0`` is current run their matrix kernels on ``cuda:1``: the same frames as
    with ``cuda:1`` current."""
    model, rows, box, Ts, dt, kw = case(name)
    model, rows = _on("cuda:1", model, rows)

    def run():
        info = {}
        out = rollout_speedup(model, torch.cat(rows), box, Ts, dt, 6, save_every=2,
                              generator=_gens([60, 61], "cuda:1"), info=info, rhs="fused", **kw)
        assert info["matrix_ops"] == "kernel", info
        return out
    with torch.cuda.device(1):
        run()                               # the first calls in a process can round their last bits differently
        ref = run()
    with torch.cuda.device(0):
        got = run()
    assert torch.equal(got, ref)


@pytest.mark.parametrize("device", DEVICES)
def test_a_chunked_box_reports_the_products_it_ran(device):
    model, rows, box, T, kw, _ = _hhe()
    model, h0 = model.to(device), rows[0].to(device)
    info = {}
    rollout_speedup(model, h0, box, T, 5e-3, 2, generator=_gens([3], device)[0], info=info, cell_chunk=72, **kw)
    assert info["split"] == "box" and info["cell_chunk"] == 72
    assert info["matrix_ops"] == info["mode_ops"] == _want_ops(device), info


@cuda
@pytest.mark.parametrize("ops", ["kernel", "torch"])
def test_cuda_the_slab_noise_factor_waits_on_nothing(ops, monkeypatch):
    from aipf.rollout._multigpu.distributed import SlabGroup, SlabOps
    from aipf.rollout._multigpu.speedup_slab import SpeedUpSlabPhysics
    from aipf.spectral import make_ops
    if ops == "torch":
        monkeypatch.setattr(cm, "MATRIX_KERNEL_MAX_N", {torch.float32: 1, torch.float64: 1})
    model, rows, box, T, kw, _ = _hhe(grid=(16, 16, 16))
    model = model.cuda()
    sops = SlabOps(make_ops((16, 16, 16), 2, nyquist_mask=True).to("cuda"), SlabGroup(alone=True))
    phys = SpeedUpSlabPhysics(model, sops)
    rho = sops.irfft(rows[0].cuda() * 4096)
    phys._prepare_matrix_ops(rho)
    assert phys.matrix_ops == ops
    M = model.mobility(rho, torch.tensor([T], device="cuda"))
    w = torch.randn((1, 2, 3, 16, 16, 16), device="cuda", generator=torch.Generator("cuda").manual_seed(4))
    phys.begin_step(1)
    phys.noise_field(M, w, 0.5)                  # first calls (compiles, plans) outside the check
    torch.cuda.synchronize()
    with _host_syncs_raise():
        phys.begin_step(2)
        z = phys.noise_field(M, w, 0.5)
    ref = cm.reference_noise(M, w, 0.5)
    assert float((z - ref).abs().max()) <= 1e-5 * float(ref.abs().max())
    phys.raise_failures()                        # nothing failed


# -- a failed noise factor, on the engine and on the slab loop ---------------------------------------------------

class _FactorFailingEngine(SpeedUpSPDE):
    """The engine with the mobility negated at one cell (C order of the grid, row 0) from step ``bad_step`` on: the
    step's mobility, or with ``predictor`` the one at the predicted state."""

    def __init__(self, model, *, bad_cell, bad_step, predictor=False, **kw):
        super().__init__(model, **kw)
        self.bad_cell, self.bad_step, self.predictor = bad_cell, bad_step, predictor

    def _spoil(self, M):
        mask = torch.zeros(M.shape[3:], dtype=torch.bool, device=M.device)
        mask.view(-1)[self.bad_cell] = True
        rows = torch.arange(M.shape[0], device=M.device).view(-1, *(1,) * (M.dim() - 1)) == 0
        return torch.where(mask & rows & (self.step_t >= self.bad_step), -M, M)

    def _cells(self, cell_fn, rho):
        mu, M = super()._cells(cell_fn, rho)
        return mu, (M if self.predictor or M is None else self._spoil(M))

    def _mobility(self, rho):
        M = super()._mobility(rho)
        return self._spoil(M) if self.predictor else M


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ops", ["kernel", "torch"])
@pytest.mark.parametrize("factor", ["step", "predictor"])
def test_a_failed_noise_factor_is_raised_alike_by_the_engine_and_the_slab_loop(factor, ops, device, monkeypatch):
    if device == "cpu" and ops == "kernel":
        pytest.skip("the kernels run on CUDA only")
    if ops == "torch":
        monkeypatch.setattr(cm, "_FORCE_MATRIX_OPS", "torch")
    from aipf.rollout._multigpu.distributed import SlabGroup
    from aipf.rollout._multigpu.distributed_imex import rollout_imex_slab
    predictor = factor == "predictor"
    model, rows, box, T, kw, _ = _hhe()
    model, h0 = model.to(device), rows[0].to(device)
    kw = dict(kw, m_stab="mean", noise=dict(kw["noise"], noise_eval="midpoint" if predictor else "ito"))
    cell, step = 4 * 36 + 2 * 6 + 5, 2
    want = noise_factor_message(cell, 1, 0, step, predictor)
    eng = _FactorFailingEngine(model, bad_cell=cell, bad_step=step, predictor=predictor, rhs="fused",
                               cell_fn="model", **kw)
    with pytest.raises(torch.linalg.LinAlgError) as got:
        eng.run(h0, box.view(1, 3), [T], [5e-3], 6, save_every=3, generators=_gens([5], device))
    assert str(got.value) == want
    cls = dist_checks.factor_failing_slab()
    cls.made.clear()
    with pytest.raises(torch.linalg.LinAlgError) as got:
        rollout_imex_slab(model, h0, box, T, 5e-3, 6, save_every=3, generator=_gens([5], device)[0],
                          physics=partial(cls, cell_fn="model", bad_cell=cell, bad_step=step, predictor=predictor),
                          group=SlabGroup(alone=True), **kw)
    assert str(got.value) == want
    assert cls.made[-1].raised_at == 3 and cls.made[-1].matrix_ops == ops
    # untouched, both run through
    out = rollout_speedup(model, h0, box, T, 5e-3, 6, save_every=3, generator=_gens([5], device)[0], **kw)
    assert bool(torch.isfinite(torch.view_as_real(out)).all())


def test_the_noise_factor_message_is_the_engines():
    assert noise_factor_message(17, 2, 1, 4, False) == (
        "linalg.cholesky: (Batch element 17): The factorization could not be completed because the input is not "
        "positive-definite (the leading minor of order 2 is not positive). [SpeedUpSPDE: row 1, step 4]")
    assert noise_factor_message(3, 1, 0, 2, True).endswith(
        "is not positive). (the predictor's mobility) [SpeedUpSPDE: row 0, step 2]")
    assert math.isfinite(TOL[torch.float32])
