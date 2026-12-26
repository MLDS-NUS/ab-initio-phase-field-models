""":class:`aipf.rollout.speedup.SpeedUpSPDE` with ``rollout_imex``'s external fields, a static potential ``v_ext``
and a per-cell ``kbt_field``, on the model's own right-hand side (``rhs="model"``) and on the fused one with the
model's per-cell functions (``rhs="fused"``, ``cell_fn="model"``) or the cell kernel (``cell_fn="kernel"``).

``rollout_imex`` reads the fields in three places: the pointwise ``mu`` (the per-cell ``kBT`` and ``+ v_ext``,
:func:`aipf.rollout.imex.pointwise_fields`), the operator, mobility and Hessian at the field's mean ``kBT``,
and the noise, whose raw draw is scaled per cell by ``sqrt(kbt / (kB T))`` with the caller's ``T``. A batch of
one on the model's right-hand side runs the same kernels as ``rollout_imex`` and is checked bit for bit with the
floor projection, on the published H/He model (each field, both, every ``noise_eval``, every ``m_stab``,
refreshed, float32 and float64), on the two-dimensional six-species toy, and on the golden field cases of
``tests/golden/cases.py`` (those with the floor projection as they are, the others with the floor in place of
the trust domain). With the trust-domain projection the engine projects every cell, ``rollout_imex`` only the
cells outside, so those golden cases agree at round-off (:func:`_err`), as does a batch of several rows and
the fused right-hand side, whose transforms are batched differently. Dropping a field, or a row's ``T`` 10% off
in a noisy run, fails that check; in a deterministic run with a ``kbt_field`` the caller's ``T`` does not enter
at all. The fused path: the model's per-cell function hands the pointwise ``mu`` the per-cell ``kBT`` (tiled
over the rows) and ``v_ext`` is added to its ``mu``, checked on three rows of different ``T`` for each noise
branch, on a small rain column (the mirror potential and temperature profile of ``experiments/hhe/column.py``
with the column's solver settings; with the floor projection the model's right-hand side stays bit for bit),
and against a ``kbt_field`` replaced by its mean. The cell kernel, which reads its chemical potential's slots
(``kBT`` and what the model derives from it) at each cell's ``kBT``: three rows of different ``T`` on both of
its backends, on the published model and on a local free energy that reads ``kBT`` in every way (a joint net
with ``T ln T`` and ``T^2`` heads); the derived slots taken at the field's mean fail that check; ``cell_fn="auto"``
takes the kernel with a field as without one; the reduced-precision products hand every per-cell call the
per-cell ``kBT``. Graph replay against no graph and ``refresh_every`` against chained calls, bit for bit on
either right-hand side; the refusals, raised before anything runs or is installed."""
from __future__ import annotations

import pytest
import torch

import aipf.rollout.imex as imex
from aipf.rollout.imex import pointwise_fields, rollout_imex
from aipf.rollout.speedup import SpeedUpSPDE, rollout_speedup
from test_cell_kernels import JointWithTHeads, _randomize
from test_rollout_speedup import GRID2, REDUCED_TOL, TOL, TOY_KW, _err, _hhe, _toy, _toy_rows

GRID = (8, 8, 8)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]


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


def _fields(grid, n, kBT, *, seed=3, spread=0.2, amp=0.05):
    """A ``kbt_field`` within ``spread`` of ``kBT`` and a ``v_ext`` of ``amp`` (energy), both float64: the run
    casts them to its own dtype, as ``rollout_imex`` does."""
    g = torch.Generator().manual_seed(seed)
    kbt = kBT * (1.0 + spread * (2.0 * torch.rand(grid, generator=g, dtype=torch.float64) - 1.0))
    v = amp * torch.randn(n, *grid, generator=g, dtype=torch.float64)
    return kbt, v


def _nothing_installed(model):
    assert "mu_pointwise" not in model.f_local.__dict__
    assert "mobility" not in model.__dict__


def _gen(seed, device):
    return torch.Generator(device).manual_seed(seed)


# -- a batch of one on the model's right-hand side: bit for bit -------------------------------------------

#: name -> (fields, knob changes): every field alone and both; every noise_eval; every m_stab, refreshed;
#: deterministic; float64
CASES = {
    "kbt_ito_max": ("kbt", {}),
    "vext_ito_max": ("v", {}),
    "both_ito_max": ("both", {}),
    "both_midpoint_max": ("both", {"noise_eval": "midpoint"}),
    "both_kinetic_max": ("both", {"noise_eval": "kinetic"}),
    "both_ito_max_refresh": ("both", {"refresh_every": 2}),
    "both_ito_mean_refresh": ("both", {"m_stab": "mean", "refresh_every": 2}),
    "both_midpoint_bound_exact_refresh": ("both", {"m_stab": "bound", "bound_margin": 1.5, "refresh_every": 2,
                                                   "noise_eval": "midpoint", "bound_eig": "exact"}),
    "both_ito_bound_batched_refresh": ("both", {"m_stab": "bound", "bound_margin": 1.5, "refresh_every": 2,
                                                "bound_eig": "batched"}),
    "both_deterministic_max": ("both", {"noise": None}),
    "both_ito_max_fp64": ("both", {"fp64": True}),
}


def _case(name, device):
    """``(model, h0, box, T, kw, engine options)`` of case ``name`` on ``device``."""
    which, over = CASES[name]
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    over = dict(over)
    opts = {"rhs": "model"}
    if "bound_eig" in over:
        opts["bound_eig"] = over.pop("bound_eig")
    if "noise_eval" in over:
        kw = dict(kw, noise=dict(kw["noise"], noise_eval=over.pop("noise_eval")))
    h0 = rows[0]
    if over.pop("fp64", False):
        model, h0, box = model.double(), h0.to(torch.complex128), box.double()
    kw = dict(kw, **over)
    kbt, v = _fields(GRID, 2, kw["kB"] * T)
    kw.update({"kbt": {"kbt_field": kbt}, "v": {"v_ext": v}, "both": {"kbt_field": kbt, "v_ext": v}}[which])
    return model.to(device), h0.to(device), box, T, kw, opts


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(CASES))
def test_batch_of_one_with_fields_is_rollout_imex_bit_for_bit(name, device):
    model, h0, box, T, kw, opts = _case(name, device)
    if device == "cuda":                # on CUDA the first calls in a process can round their last bits differently
        rollout_imex(model, h0, box, T, 5e-3, 2, generator=_gen(1, device), **kw)
    ref = rollout_imex(model, h0, box, T, 5e-3, 6, save_every=2, generator=_gen(11, device), **kw)
    eng = SpeedUpSPDE(model, **opts, **kw)
    out = eng.run(h0, box.view(1, 3), [T], [5e-3], 6, save_every=2, generators=[_gen(11, device)])
    assert eng.info["rhs"] == "model"
    assert eng.info["graph"] is (device == "cuda")
    _nothing_installed(model)
    if device == "cuda" and opts.get("bound_eig") == "batched":
        assert _err(out[:, 0], ref) < TOL[torch.float32]       # the Jacobi solve rounds r unlike eigvalsh
    else:
        assert torch.equal(out[:, 0], ref.to(out.device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bound_eig", ["exact", "batched"])
def test_two_dimensional_six_species_with_fields_is_rollout_imex_bit_for_bit(bound_eig, device):
    model = _toy().to(device)
    h0 = _toy_rows(1)[0].to(device)
    box = torch.tensor([float(g) for g in GRID2])
    kbt, v = _fields(GRID2, 6, 0.5, seed=4)
    noise = {"kBT_noise": 0.5, "noise_scale": 0.05, "noise_mode": "gaussian", "sigma_noise": 2.0,
             "noise_eval": "midpoint", "predictor_floor": 1e-4}
    kw = dict(TOY_KW, noise=noise, depth=2.0, kbt_field=kbt, v_ext=v)
    if device == "cuda":
        rollout_imex(model, h0, box, 0.5, 0.05, 2, generator=_gen(1, device), **kw)
    ref = rollout_imex(model, h0, box, 0.5, 0.05, 6, save_every=2, generator=_gen(12, device), **kw)
    eng = SpeedUpSPDE(model, bound_eig=bound_eig, **kw)
    out = eng.run(h0, box.view(1, 2), [0.5], [0.05], 6, save_every=2, generators=[_gen(12, device)])
    assert eng.info["rhs"] == "model" and eng.info["graph"] is (device == "cuda")
    if device == "cuda" and bound_eig == "batched":
        assert _err(out[:, 0], ref) < TOL[torch.float32]
    else:
        assert torch.equal(out[:, 0], ref.to(out.device))


# -- the golden field cases: floor bit for bit, trust domain at round-off -----------------------------------

def _golden_field_cases(state_proj=None):
    """The golden ``rollout_imex`` cases with a field, those with ``state_proj`` only when it is given."""
    from golden import cases
    return [k for k, kw in cases._IMEX.items() if (kw.get("kbt_field") or kw.get("v_ext"))
            and state_proj in (None, kw.get("state_proj", "floor"))]


def _golden(key, state_proj=None):
    """The golden case ``key`` (its own seeds), with ``state_proj`` in place of its own when given."""
    from golden import cases
    seed = list(cases._IMEX).index(key)
    kw = dict(cases._IMEX[key])
    name = kw.pop("name")
    if state_proj is not None:
        kw["state_proj"] = state_proj
    return cases._imex_case(name, seed=seed, **kw)


def _both_arms(case, monkeypatch, **opts):
    """``case()`` as written (``rollout_imex``) and with ``rollout_imex`` replaced by ``rollout_speedup`` with the
    engine options ``opts``."""
    ref = case()

    def engine(model, rho_hat0, box, T, dt, n_steps, *, save_every=1, generator=None, **kw):
        return rollout_speedup(model, rho_hat0, box, T, dt, n_steps, save_every=save_every, generator=generator,
                               **opts, **kw)
    with monkeypatch.context() as m:
        m.setattr(imex, "rollout_imex", engine)
        got = case()
    assert torch.equal(got["generator_state"], ref["generator_state"])
    return got["traj"], ref["traj"]


def test_the_golden_field_cases_are_the_ten_expected():
    assert len(_golden_field_cases()) == 10 and len(_golden_field_cases("domain")) == 8
    assert sorted(_golden_field_cases("floor")) == ["nk_gas_n1/noisy/v_ext_kbt_field_unclamped",
                                                    "nk_gas_n2/det/v_ext"]


@pytest.mark.parametrize("key", _golden_field_cases())
def test_golden_field_cases_with_the_floor_projection_are_bit_for_bit(key, monkeypatch):
    got, ref = _both_arms(_golden(key, "floor"), monkeypatch, rhs="model")
    assert torch.equal(got, ref)


@pytest.mark.parametrize("key", _golden_field_cases())
def test_golden_field_cases_on_the_fused_path_agree_at_round_off(key, monkeypatch):
    got, ref = _both_arms(_golden(key, "floor"), monkeypatch, rhs="fused", cell_fn="model")
    assert _err(got, ref) < TOL[torch.float32]


@pytest.mark.parametrize("rhs", ["model", "auto"])
@pytest.mark.parametrize("key", _golden_field_cases("domain"))
def test_golden_field_cases_with_the_trust_domain_agree_at_round_off(key, rhs, monkeypatch):
    got, ref = _both_arms(_golden(key), monkeypatch, rhs=rhs)
    assert _err(got, ref) < TOL[torch.float32]


# -- what must fail the check, and what must not move -----------------------------------------------------

def test_dropping_a_field_or_a_wrong_T_in_a_noisy_run_fails_the_row_check():
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kbt, v = _fields(GRID, 2, kw["kB"] * T)
    ref = rollout_imex(model, rows[0], box, T, 5e-3, 6, save_every=2, generator=_gen(11, "cpu"),
                       kbt_field=kbt, v_ext=v, **kw)

    def run(T_, **fields):
        return rollout_speedup(model, rows[0], box, T_, 5e-3, 6, save_every=2, generator=_gen(11, "cpu"),
                               rhs="model", **fields, **kw)
    assert torch.equal(run(T, kbt_field=kbt, v_ext=v), ref)
    tol = TOL[torch.float32]
    assert _err(run(T, v_ext=v), ref) > 3 * tol
    assert _err(run(T, kbt_field=kbt), ref) > 3 * tol
    # the caller's T sets the noise's per-cell scale sqrt(kbt / (kB T))
    assert _err(run(1.1 * T, kbt_field=kbt, v_ext=v), ref) > 3 * tol


def test_with_a_kbt_field_a_deterministic_run_does_not_read_T():
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kw = dict(kw, noise=None)
    kbt, v = _fields(GRID, 2, kw["kB"] * T)
    ref = rollout_imex(model, rows[0], box, T, 5e-3, 6, save_every=2, kbt_field=kbt, v_ext=v, **kw)
    assert torch.equal(rollout_imex(model, rows[0], box, 1.1 * T, 5e-3, 6, save_every=2, kbt_field=kbt,
                                    v_ext=v, **kw), ref)
    out = rollout_speedup(model, rows[0], box, 1.1 * T, 5e-3, 6, save_every=2, rhs="model", kbt_field=kbt,
                          v_ext=v, **kw)
    assert torch.equal(out, ref)


# -- several rows: the fields shared, each row's T in its noise ---------------------------------------------

@pytest.mark.parametrize("rhs", ["model", "auto"])
def test_rows_with_fields_match_separate_calls_and_auto_takes_the_fused_path(rhs):
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kbt, v = _fields(GRID, 2, kw["kB"] * T)
    kw = dict(kw, kbt_field=kbt, v_ext=v)
    Ts = [T, 6500.0]
    eng = SpeedUpSPDE(model, rhs=rhs, **kw)
    out = eng.run(torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), Ts, 5e-3, 4, save_every=2,
                  generators=[_gen(20 + b, "cpu") for b in range(2)])
    assert eng.info["rhs"] == ("model" if rhs == "model" else "fused")
    assert eng.info["cell_fn"] == (None if rhs == "model" else "model")
    _nothing_installed(model)
    for b in range(2):
        ref = rollout_imex(model, rows[b], box, Ts[b], 5e-3, 4, save_every=2, generator=_gen(20 + b, "cpu"),
                           **kw)
        assert _err(out[:, b], ref) < TOL[torch.float32]


def test_the_field_bundle_is_built_once_before_the_steps():
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kbt, v = _fields(GRID, 2, kw["kB"] * T)
    Ts = [T, 6500.0]
    eng = SpeedUpSPDE(model, kbt_field=kbt, v_ext=v, **kw)
    eng.run(torch.cat(rows[:2]), box.view(1, 3).expand(2, 3), Ts, 5e-3, 1,
            generators=[_gen(20 + b, "cpu") for b in range(2)])
    f, N = eng._fields, 8 ** 3
    k32, v32 = kbt.float(), v.float()
    assert torch.equal(f.kbt, k32) and torch.equal(f.v, v32)
    assert torch.equal(f.kbt_cells, k32.reshape(-1))
    assert f.v_rows.shape == (2 * N, 2) and f.v_rows.is_contiguous()
    assert torch.equal(f.v_rows, v32.permute(1, 2, 3, 0).reshape(-1, 2).repeat(2, 1))
    assert f.w_scale.shape == (2, 1, 1, *GRID)
    for b in range(2):
        assert torch.equal(f.w_scale[b, 0, 0], torch.sqrt(k32 / (kw["kB"] * Ts[b])))
    assert f.kBT_mean == float(k32.mean(dtype=torch.float64)) and isinstance(f.kBT_mean, float)
    assert f.checksum == {"kbt": float(k32.sum(dtype=torch.float64)), "v": float(v32.sum(dtype=torch.float64))}
    assert torch.equal(eng.T_t, torch.tensor([f.kBT_mean / kw["kB"]] * 2))
    assert eng.info["fields"] == ("v_ext", "kbt_field")
    # without fields every entry is empty; a deterministic run has no noise scale
    eng = SpeedUpSPDE(model, rhs="model", v_ext=v, **dict(kw, noise=None))
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 1)
    assert eng._fields.kbt is None and eng._fields.w_scale is None and eng._fields.kBT_mean is None
    assert eng._fields.v_rows.shape == (N, 2) and eng.info["fields"] == ("v_ext",)
    eng = SpeedUpSPDE(model, rhs="model", **kw)
    eng.run(rows[0], box.view(1, 3), [T], [5e-3], 1, generators=[_gen(1, "cpu")])
    assert eng._fields.v is None and eng._fields.checksum == {} and eng.info["fields"] == ()


def test_pointwise_fields_rows_tiles_the_fields_over_a_batch():
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kbt, V = _fields(GRID, 2, kw["kB"] * T)
    kbt, V = kbt.float(), V.float()
    N = 8 ** 3
    g = torch.Generator().manual_seed(2)
    cells = 0.4 + 0.02 * torch.randn(2 * N, 2, generator=g)
    k_row = torch.full((2 * N,), kw["kB"] * T)
    plain = model.f_local.mu_pointwise(cells, kbt.reshape(-1).repeat(2))
    probe = model.f_local.mu_pointwise(cells[:N], k_row[:N])
    with pointwise_fields(model, torch.cat(rows[:2]), kbt, V, torch.float32, rows=2):
        got = model.f_local.mu_pointwise(cells, k_row)
        assert torch.equal(model.f_local.mu_pointwise(cells[:N], k_row[:N]), probe)
    _nothing_installed(model)
    assert torch.equal(got, plain + V.permute(1, 2, 3, 0).reshape(-1, 2).repeat(2, 1))
    with pytest.raises(ValueError, match="single-field; got batch 2"):
        with pointwise_fields(model, torch.cat(rows[:2]), kbt, V, torch.float32):
            pass
    with pytest.raises(ValueError, match="rows must be an int >= 1"):
        with pointwise_fields(model, rows[0], kbt, V, torch.float32, rows=0):
            pass
    with pytest.raises(ValueError, match=r"pointwise_fields\(rows=3\) tiles the fields over a batch of 3 boxes; "
                                         r"rho_hat0 has a batch of 2"):
        with pointwise_fields(model, torch.cat(rows[:2]), kbt, V, torch.float32, rows=3):
            pass
    _nothing_installed(model)


# -- the fused right-hand side with the model's per-cell functions -----------------------------------------

def test_model_cell_fn_takes_a_per_cell_kbt_tiled_over_the_rows():
    from aipf.rollout.speedup import model_cell_fn
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kbt, _ = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    k = kbt.float().reshape(-1)
    g = torch.Generator().manual_seed(2)
    rho = 0.4 + 0.02 * torch.randn(2, 2, *GRID, generator=g)
    kBT, T_t = torch.full((2,), kw["kB"] * T), torch.full((2,), T)
    fn = model_cell_fn(model, 3)
    for B in (1, 2):
        flat = rho[:B].permute(0, 2, 3, 4, 1).reshape(-1, 2)
        mu, M = fn(rho[:B], kBT[:B], T_t[:B], cell_kbt=k)
        want = model.f_local.mu_pointwise(flat, k.repeat(B))
        assert torch.equal(mu, want.view(B, *GRID, 2).permute(0, 4, 1, 2, 3))
        assert torch.equal(M, model.mobility(rho[:B], T_t[:B]))          # the mobility keeps the row's T
        # without it, the row's kBT in every cell, as before
        plain = model.f_local.mu_pointwise(flat, kBT[:B].repeat_interleave(8 ** 3))
        assert torch.equal(fn(rho[:B], kBT[:B], T_t[:B], cell_kbt=None)[0],
                           plain.view(B, *GRID, 2).permute(0, 4, 1, 2, 3))
    with pytest.raises(ValueError, match="cell_kbt must have shape"):
        fn(rho, kBT, T_t, cell_kbt=k[:-1])


#: name -> (noise_eval or None for no noise, float64): the fused step's noise branches (Ito, whose drift and
#: noise are transformed together; a predictor; none) and float64
FUSED_CASES = {"ito": ("ito", False), "kinetic": ("kinetic", False), "deterministic": (None, False),
               "ito_fp64": ("ito", True)}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(FUSED_CASES))
def test_fused_rows_of_different_T_with_fields_match_rollout_imex_row_by_row(name, device, monkeypatch):
    """Three rows of different ``T``, a ``kbt_field`` within 30% of ``kB T`` and a ``v_ext``, ``cell_chunk`` left
    at ``"auto"`` on a GPU taken to be far too small (a batch of boxes is never chunked: it runs whole)."""
    from aipf.rollout import speedup
    noise_eval, fp64 = FUSED_CASES[name]
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    if fp64:
        model, rows, box = model.double(), [r.to(torch.complex128) for r in rows], box.double()
    model = model.to(device)
    kbt, v = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    noise = None if noise_eval is None else dict(kw["noise"], noise_eval=noise_eval)
    kw = dict(kw, noise=noise, kbt_field=kbt, v_ext=v)
    Ts = [T, 6200.0, 7800.0]
    monkeypatch.setattr(speedup, "device_total_memory", lambda devices: 1000)
    eng = SpeedUpSPDE(model, rhs="fused", cell_fn="model", **kw)
    assert eng.cell_chunk == "auto"
    out = eng.run(torch.cat(rows).to(device), box.view(1, 3).expand(3, 3), Ts, 5e-3, 6, save_every=2,
                  generators=[_gen(30 + b, device) for b in range(3)])
    assert (eng.info["rhs"], eng.info["cell_fn"], eng.info["cell_chunk"]) == ("fused", "model", None)
    assert "batch" in eng.info["cell_chunk_why"] and eng.info["graph"] is (device == "cuda")
    _nothing_installed(model)
    for b in range(3):
        ref = rollout_imex(model, rows[b].to(device), box, Ts[b], 5e-3, 6, save_every=2,
                           generator=_gen(30 + b, device), **kw)
        assert _err(out[:, b], ref) < TOL[torch.float64 if fp64 else torch.float32]


def test_the_fused_path_reads_each_field_in_the_pointwise_mu():
    """Without noise the per-cell ``kBT`` enters only the pointwise ``mu``: the field replaced by its mean (the
    same operator, mobility and Hessian), or ``v_ext`` dropped, must fail the row check."""
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kw = dict(kw, noise=None)
    kbt, v = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    ref = rollout_imex(model, rows[0], box, T, 5e-3, 6, save_every=2, kbt_field=kbt, v_ext=v, **kw)

    def run(**fields):
        return rollout_speedup(model, rows[0], box, T, 5e-3, 6, save_every=2, rhs="fused", cell_fn="model",
                               **fields, **kw)
    tol = TOL[torch.float32]
    assert _err(run(kbt_field=kbt, v_ext=v), ref) < tol
    flat = torch.full(GRID, float(kbt.float().mean(dtype=torch.float64)), dtype=torch.float64)
    assert _err(run(kbt_field=flat, v_ext=v), ref) > 3 * tol
    assert _err(run(kbt_field=kbt), ref) > 3 * tol


def _column(device, state_proj):
    """A small rain column set up as ``experiments/hhe/column.py`` sets one up: the mirror potential (Bond number
    1) and the mirror temperature profile (6000 K at the wrap, 9000 K at the mirror plane) on 8 x 8 x 32 cells of
    0.7 A, equal H and He densities, the column's solver settings and noise (``m_stab="mean"``), ``T`` the
    profile's mean; ``state_proj`` the column's ``"domain"`` or ``"floor"``. ``(model, h0, box, T, kw)``."""
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[2])           # experiments/ is a package of the repository root
    if root not in sys.path:
        sys.path.insert(0, root)
    from experiments.hhe import column as col
    from aipf.rollout.spinodal import load_model, noise_for, trust_domain
    from aipf.spectral import SpectralOps
    from aipf.system import load
    system = load("hhe")
    c, kB = system.defaults["column"], float(system.constants["kB"])
    s = c["solver"]
    grid, dx = (8, 8, 32), 0.7
    box = tuple(g * dx for g in grid)
    v, _, _ = col.mirror_vext(grid, box, 7000.0, bond=1.0, smooth_width=4.0, kB=kB, masses=c["masses"])
    kbt, _ = col.t_profile_mirror(grid, box, 6000.0, 9000.0, smooth_width=4.0, t_range=c["T_window"], kB=kB)
    T = float(kbt.mean(dtype=torch.float64)) / kB
    model = load_model(system, system.resolve_checkpoint())
    rho0 = col.uniform_ic(grid, 0.275, 0.275, 0.005, 1)
    ops = SpectralOps(grid, 2, nyquist_mask=model.ops.nyquist_mask)
    h0 = (ops.rfft(rho0) / (grid[0] * grid[1] * grid[2])).to(torch.complex64)
    noise = dict(noise_for(system, {"solver": s}, T), noise_mode=c["noise"].mode)
    kw = dict(kB=kB, m_stab=c["noise"].m_stab, state_proj=state_proj, state_clamp=s["state_clamp"],
              domain=trust_domain(system) if state_proj == "domain" else None, mass_restore=s["mass_restore"],
              clamp_rho=s["clamp_rho"], noise=noise, v_ext=v, kbt_field=kbt)
    return model.to(device), h0.to(device), torch.tensor(box, dtype=torch.float32), T, kw


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("state_proj", ["domain", "floor"])
def test_a_small_rain_column_matches_rollout_imex(state_proj, device):
    """Ten noisy steps of :func:`_column`: at round-off on every path; with the floor projection the model's
    right-hand side bit for bit."""
    model, h0, box, T, kw = _column(device, state_proj)
    assert kw["m_stab"] == "mean" and kw["noise"]["noise_eval"] == "ito"
    if device == "cuda":
        rollout_imex(model, h0, box, T, 5e-3, 2, generator=_gen(1, device), **kw)
    ref = rollout_imex(model, h0, box, T, 5e-3, 10, save_every=2, generator=_gen(15, device), **kw)
    for opts in ({}, {"rhs": "model"}, {"rhs": "fused", "cell_fn": "model"}):
        eng = SpeedUpSPDE(model, **opts, **kw)
        out = eng.run(h0, box.view(1, 3), [T], [5e-3], 10, save_every=2, generators=[_gen(15, device)])[:, 0]
        assert eng.info["rhs"] == opts.get("rhs", "fused") and eng.info["graph"] is (device == "cuda")
        _nothing_installed(model)
        if state_proj == "floor" and eng.info["rhs"] == "model":
            assert torch.equal(out, ref)
        else:
            assert _err(out, ref) < TOL[torch.float32]


@cuda
def test_cuda_auto_takes_the_kernel_with_either_field_and_reads_the_same_cell_work():
    """The rule reads the model's structure only, so a field changes neither its input nor its choice: the cell
    kernel for the published H/He model with ``v_ext``, a ``kbt_field`` or both, as without them."""
    from aipf.rollout.speedup import CELL_KERNEL_MAX_WORK, cell_work
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    model = model.cuda()
    kbt, v = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    Ts = [T, 6200.0]
    work = None
    for fields in ({}, {"v_ext": v}, {"kbt_field": kbt}, {"v_ext": v, "kbt_field": kbt}):
        kw_f = dict(kw, **fields)
        eng = SpeedUpSPDE(model, **kw_f)
        out = eng.run(torch.cat(rows[:2]).cuda(), box.view(1, 3).expand(2, 3), Ts, 5e-3, 6, save_every=2,
                      generators=[_gen(40 + b, "cuda") for b in range(2)])
        assert (eng.info["rhs"], eng.info["cell_fn"], eng.info["graph"]) == ("fused", "cell_kernels", True)
        assert "cell_fn_auto" not in eng.info and eng.info["fields"] == tuple(k for k in ("v_ext", "kbt_field")
                                                                                if k in fields)
        work = eng.info["cell_work"] if work is None else work
        assert eng.info["cell_work"] == work == cell_work(model) <= CELL_KERNEL_MAX_WORK
        _nothing_installed(model)
        for b in range(2):
            ref = rollout_imex(model, rows[b].cuda(), box, Ts[b], 5e-3, 6, save_every=2,
                               generator=_gen(40 + b, "cuda"), **kw_f)
            assert _err(out[:, b], ref) < TOL[torch.float32]


# -- the fused right-hand side with the cell kernel, which reads one kBT per cell -----------------------------

class JointTHeadsLocal(JointWithTHeads):
    """The cell-kernel tests' local free energy whose chemical potential reads ``kBT`` in every way one can:
    ``kBT`` itself (the ideal and ``kBT g`` terms), the joint net's input ``kBT / kBT_ref`` and the ``T ln T`` and
    ``T^2`` coefficients; here with the free energy whose second derivative the frozen operator takes."""

    def f_pointwise(self, rho, kBT):
        return self.joint.f_pointwise(rho, kBT) + self.split.f_pointwise(rho, kBT) - self.split._f_id(rho, kBT)


def _model_with_local(local, device):
    """``(model, rows, box, T, kw)``: the published H/He model on :data:`GRID`, with its own local free energy
    (``local="hhe"``) or with :class:`JointTHeadsLocal` of random weights in its place (``"joint_t_heads"``)."""
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    if local == "joint_t_heads":
        model.f_local = _randomize(JointTHeadsLocal(), 7)
    return model.to(device).eval(), rows, box, T, kw


#: the fused path's per-cell functions, as ``(cell_fn, cell kernel backend)``: the model's own, and the cell
#: kernel built with NVRTC (one thread per cell) or with Triton (a block of cells per program)
CELL_ARMS = {"model": ("model", None), "nvrtc": ("kernel", "thread"), "triton": ("kernel", "tiled")}
CELL_ARM_DEVICES = [("model", "cpu"), pytest.param("model", "cuda", marks=cuda),
                    pytest.param("nvrtc", "cuda", marks=cuda), pytest.param("triton", "cuda", marks=cuda)]


def _cell_arm(arm, monkeypatch):
    """The engine's ``cell_fn`` for ``arm``; the Triton arm makes ``build_cell_fn`` take that backend."""
    cell_fn, backend = CELL_ARMS[arm]
    if backend == "tiled":
        pytest.importorskip("triton")
        from aipf.rollout import cell_kernels
        monkeypatch.setattr(cell_kernels, "choose_backend", lambda *args, **kwargs: "tiled")
    return cell_fn


@pytest.mark.parametrize("noise_eval", ["ito", "kinetic", None])
@pytest.mark.parametrize("local", ["hhe", "joint_t_heads"])
@pytest.mark.parametrize("arm,device", CELL_ARM_DEVICES)
def test_fused_rows_with_fields_match_rollout_imex_with_each_per_cell_function(arm, device, local, noise_eval,
                                                                               monkeypatch):
    """Three rows of different ``T``, a ``kbt_field`` within 30% of ``kB T`` and a ``v_ext``, on the published H/He
    model and on :class:`JointTHeadsLocal`: each row is ``rollout_imex`` on that row with the same fields at
    round-off, with the model's per-cell functions and with either backend of the cell kernel, whose chemical
    potential reads its slots at each cell's ``kBT``."""
    cell_fn = _cell_arm(arm, monkeypatch)
    model, rows, box, T, kw = _model_with_local(local, device)
    kbt, v = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    noise = None if noise_eval is None else dict(kw["noise"], noise_eval=noise_eval)
    kw = dict(kw, noise=noise, kbt_field=kbt, v_ext=v)
    Ts = [T, 6200.0, 7800.0]
    eng = SpeedUpSPDE(model, rhs="fused", cell_fn=cell_fn, **kw)
    out = eng.run(torch.cat(rows).to(device), box.view(1, 3).expand(3, 3), Ts, 5e-3, 6, save_every=2,
                  generators=[_gen(50 + b, device) for b in range(3)])
    assert (eng.info["rhs"], eng.info["cell_fn"]) == ("fused", "model" if arm == "model" else "cell_kernels")
    assert eng.info["graph"] is (device == "cuda")
    if arm != "model":
        assert type(eng.cell_fn).__name__ == {"nvrtc": "CellFn", "triton": "TiledCellFn"}[arm]
    _nothing_installed(model)
    for b in range(3):
        ref = rollout_imex(model, rows[b].to(device), box, Ts[b], 5e-3, 6, save_every=2,
                           generator=_gen(50 + b, device), **kw)
        assert _err(out[:, b], ref) < TOL[torch.float32]


@cuda
@pytest.mark.parametrize("arm", ["nvrtc", "triton"])
def test_cuda_the_kernel_reads_every_slot_at_each_cells_kbt(arm, monkeypatch):
    """Without noise the per-cell ``kBT`` enters only the pointwise ``mu``. On :class:`JointTHeadsLocal` the
    kernel fails the row check with the field replaced by its mean, and with the slots derived from ``kBT`` (the
    joint net's input, the ``T ln T`` and ``T^2`` coefficients) taken at the field's mean while ``kBT`` itself
    stays per cell (the initial drift check is skipped there, so that the steps show the error)."""
    from aipf.rollout import cell_kernels
    cell_fn = _cell_arm(arm, monkeypatch)
    model, rows, box, T, kw = _model_with_local("joint_t_heads", "cuda")
    kw = dict(kw, noise=None)
    kbt, v = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    h0 = rows[0].cuda()
    ref = rollout_imex(model, h0, box, T, 5e-3, 6, save_every=2, kbt_field=kbt, v_ext=v, **kw)

    def run(**fields):
        info = {}
        out = rollout_speedup(model, h0, box, T, 5e-3, 6, save_every=2, rhs="fused", cell_fn=cell_fn, info=info,
                              **fields, **kw)
        assert info["cell_fn"] == "cell_kernels"
        return out
    tol = TOL[torch.float32]
    assert _err(run(kbt_field=kbt, v_ext=v), ref) < tol
    flat = torch.full(GRID, float(kbt.float().mean(dtype=torch.float64)), dtype=torch.float64)
    assert _err(run(kbt_field=flat, v_ext=v), ref) > 3 * tol
    slots = cell_kernels.CellFn._cell_rows

    def derived_at_the_mean(self, cell_kbt, ncell):
        at_mean = slots(self, cell_kbt.mean().expand(ncell).contiguous(), ncell)
        return torch.cat([cell_kbt.view(-1, 1), at_mean[:, 1:]], dim=1).contiguous()
    monkeypatch.setattr(cell_kernels.CellFn, "_cell_rows", derived_at_the_mean)
    monkeypatch.setattr(SpeedUpSPDE, "_check_fused", lambda self, fn: None)
    assert _err(run(kbt_field=kbt, v_ext=v), ref) > 3 * tol


@cuda
@pytest.mark.parametrize("noise_eval", ["ito", "kinetic"])
@pytest.mark.parametrize("arm", ["nvrtc", "triton"])
def test_cuda_the_kbt_slots_are_built_once_per_run_bit_for_bit(arm, noise_eval, monkeypatch):
    """The cell kernel's slots of a ``kbt_field`` are built once per run (the field is the same at every step)
    and handed to every step's call: the frames are those of the steps that hand it the field at each call, bit
    for bit, with and without a graph."""
    from aipf.rollout import cell_kernels
    cell_fn = _cell_arm(arm, monkeypatch)
    model, rows, box, T, kw = _model_with_local("joint_t_heads", "cuda")
    kbt, v = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    kw = dict(kw, kbt_field=kbt, v_ext=v, noise=dict(kw["noise"], noise_eval=noise_eval))
    Ts = [T, 6200.0]
    built = []
    real = cell_kernels.CellFn.cell_slots

    def counted(self, cell_kbt):
        built.append(tuple(cell_kbt.shape))
        return real(self, cell_kbt)
    monkeypatch.setattr(cell_kernels.CellFn, "cell_slots", counted)

    def run(graph, n_steps=6):
        eng = SpeedUpSPDE(model, rhs="fused", cell_fn=cell_fn, graph=graph, **kw)
        out = eng.run(torch.cat(rows[:2]).cuda(), box.view(1, 3).expand(2, 3), Ts, 5e-3, n_steps, save_every=2,
                      generators=[_gen(60 + b, "cuda") for b in range(2)])
        assert eng.info["cell_fn"] == "cell_kernels" and eng.info["graph"] is graph
        return eng, out
    once = {}
    for graph in (True, False):
        built.clear()
        eng, once[graph] = run(graph)
        assert built == [(512,)] and eng._cell_slots is not None
        built.clear()
        run(graph, n_steps=2)
        assert built == [(512,)]
    with monkeypatch.context() as m:
        m.setattr(SpeedUpSPDE, "_run_cell_slots", lambda self: None)
        for graph in (True, False):
            eng, each = run(graph)
            assert eng._cell_slots is None
            assert torch.equal(each, once[graph])


@cuda
@pytest.mark.parametrize("mode", ["tf32x3", "fp16"])
def test_cuda_reduced_precision_with_fields_hands_each_per_cell_call_the_cells_kbt(mode, monkeypatch):
    """``precision``'s tensor-core kernel with both fields: its comparison with the model's per-cell functions
    on the initial state (``info["cell_fn_check"]``) and the steps hand every per-cell call the per-cell
    ``kBT``, and the run stays within the mode's distance of the float32 kernel's run with the same fields."""
    pytest.importorskip("triton")
    from aipf.rollout import speedup
    from aipf.rollout._cell_triton import TiledCellFn
    from aipf.rollout.speedup import PRECISION_CHECK_RTOL
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    model, h0 = model.cuda(), rows[0].cuda()
    kbt, v = _fields(GRID, 2, kw["kB"] * T, spread=0.3)
    kw = dict(kw, kbt_field=kbt, v_ext=v)
    ref_eng = SpeedUpSPDE(model, rhs="fused", cell_fn="kernel", **kw)
    ref = ref_eng.run(h0, box.view(1, 3), [T], [5e-3], 10, save_every=5, generators=[_gen(80, "cuda")])
    seen = []
    kernel_call, model_fn = TiledCellFn.__call__, speedup.model_cell_fn

    def kernel_spy(self, *args, **kwargs):
        # the per-cell kBT, or the slots built once from it (cell_slots)
        seen.append(("kernel", kwargs.get("cell_kbt") is not None or kwargs.get("cell_slots") is not None))
        return kernel_call(self, *args, **kwargs)

    def model_fn_spy(*args, **kwargs):
        fn = model_fn(*args, **kwargs)

        def call(*a, **k):
            seen.append(("model", k.get("cell_kbt") is not None))
            return fn(*a, **k)
        return call
    monkeypatch.setattr(TiledCellFn, "__call__", kernel_spy)
    monkeypatch.setattr(speedup, "model_cell_fn", model_fn_spy)
    eng = SpeedUpSPDE(model, rhs="fused", cell_fn="kernel", precision=mode, **kw)
    out = eng.run(h0, box.view(1, 3), [T], [5e-3], 10, save_every=5, generators=[_gen(80, "cuda")])
    assert eng.info["precision"] == mode and eng.info["cell_fn"] == "cell_kernels" and eng.info["graph"] is True
    assert eng.info["cell_fn_check"] <= PRECISION_CHECK_RTOL[mode]
    assert {who for who, _ in seen} == {"kernel", "model"} and all(given for _, given in seen), seen
    assert bool(torch.isfinite(torch.view_as_real(out)).all())
    assert _err(out[:, 0], ref[:, 0]) < REDUCED_TOL[mode]


# -- graph replay and refresh against chained calls -------------------------------------------------------

#: the two right-hand sides that read the fields, as engine options
RHS_OPTS = {"model": {"rhs": "model"}, "fused": {"rhs": "fused", "cell_fn": "model"}}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rhs", list(RHS_OPTS))
def test_refresh_with_fields_is_the_chained_calls_bit_for_bit(rhs, device):
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    model, h0 = model.to(device), rows[0].to(device)
    kbt, v = _fields(GRID, 2, kw["kB"] * T)
    kw = dict(kw, kbt_field=kbt, v_ext=v, noise=dict(kw["noise"], noise_eval="kinetic"), **RHS_OPTS[rhs])
    g = _gen(13, device)
    one = rollout_speedup(model, h0, box, T, 5e-3, 6, refresh_every=2, generator=g, **kw)
    g = _gen(13, device)
    chain, state = [one[0]], h0
    for _ in range(3):
        part = rollout_speedup(model, state, box, T, 5e-3, 2, generator=g, **kw)
        chain += [part[1], part[2]]
        state = part[-1:].to(device)
    assert torch.equal(one, torch.stack(chain))


@cuda
@pytest.mark.parametrize("rhs", list(RHS_OPTS))
def test_cuda_graph_on_and_off_with_fields_are_bit_for_bit(rhs):
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    model, h0 = model.cuda(), rows[0].cuda()
    kbt, v = _fields(GRID, 2, kw["kB"] * T)
    kw = dict(kw, kbt_field=kbt, v_ext=v, noise=dict(kw["noise"], noise_eval="midpoint"), refresh_every=3,
              **RHS_OPTS[rhs])
    outs = {}
    SpeedUpSPDE(model, graph=False, **kw).run(h0, box.view(1, 3), [T], [5e-3], 2, generators=[_gen(1, "cuda")])
    for graph in (True, False):
        eng = SpeedUpSPDE(model, graph=graph, **kw)
        outs[graph] = eng.run(h0, box.view(1, 3), [T], [5e-3], 7, save_every=2, generators=[_gen(14, "cuda")])
        assert eng.info["graph"] is graph and eng.info["rhs"] == rhs
    assert torch.equal(outs[True], outs[False])


# -- refusals ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_gpus", [1, 2])
@pytest.mark.parametrize("fields,match", [
    ({"v_ext": torch.zeros(2, 8, 8, 4)}, "v_ext must have shape"),
    ({"v_ext": torch.zeros(1, 2, 8, 8, 8)}, "v_ext must have shape"),
    ({"kbt_field": torch.ones(2, 8, 8, 8)}, "kbt_field must have shape"),
    ({"kbt_field": torch.ones(1, 8, 8, 8)}, "kbt_field must have shape"),
    ({"kbt_field": torch.zeros(8, 8, 8)}, "finite and positive"),
    ({"kbt_field": -torch.ones(8, 8, 8)}, "finite and positive"),
    ({"kbt_field": torch.full((8, 8, 8), float("nan"))}, "finite and positive"),
    ({"kbt_field": torch.ones(8, 8, 8), "v_ext": torch.zeros(3, 8, 8, 8)}, "v_ext must have shape"),
])
def test_a_wrong_field_is_refused_with_rollout_imex_message_before_anything_runs(fields, match, n_gpus,
                                                                                   monkeypatch):
    from aipf.rollout._multigpu import launch
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    with pytest.raises(ValueError, match=match):
        rollout_imex(model, rows[0], box, T, 5e-3, 1, **fields, **kw)
    # a split run raises it in the calling process, before any worker starts
    monkeypatch.setattr(launch, "run_split", lambda *a, **k: pytest.fail("the split run started"))
    eng = SpeedUpSPDE(model, n_gpus=n_gpus, **fields, **kw)
    with pytest.raises(ValueError, match=match):
        eng.run(rows[0], box.view(1, 3), [T], [5e-3], 1, generators=[_gen(1, "cpu")])
    _nothing_installed(model)


def test_refusals_with_fields():
    model, rows, box, T, kw, _ = _hhe(grid=GRID)
    kbt, v = _fields(GRID, 2, kw["kB"] * T)

    def cell_fn(rho, kBT, T_):
        raise AssertionError("not called")
    for fields in ({"kbt_field": kbt}, {"v_ext": v}):
        for fn in (cell_fn, "compile"):
            with pytest.raises(ValueError, match="cell_fn"):
                SpeedUpSPDE(model, cell_fn=fn, **fields, **kw)
        SpeedUpSPDE(model, rhs="fused", cell_fn="model", **fields, **kw)
        _nothing_installed(model)
    # the cell kernel reads one kBT per cell, so it takes either field, as do the reduced-precision products
    # that need it
    for opts in ({"cell_fn": "kernel"}, {"precision": "tf32x3"}, {"precision": "fp16"}):
        for fields in ({"kbt_field": kbt}, {"v_ext": v}, {"kbt_field": kbt, "v_ext": v}):
            SpeedUpSPDE(model, **fields, **opts, **kw)
