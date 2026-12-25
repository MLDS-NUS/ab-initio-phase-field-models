"""``aipf.diagnose.parallel``: independent rows over spawned processes, the serial rows bit for bit.

The worker count is read from the argument, then the site fact ``diagnose_workers``, then 1. A run
with workers returns what the serial loop returns, in the serial order, from workers that start with
one OpenMP/BLAS thread and one torch thread. The stage checks run ``phase_diagram``,
``stability_map`` and ``dome`` with one and with two processes on a toy two-channel model whose
isobar has a miscibility gap (a regular solution with an ideal-gas entropy), on the closed-form
pressure route, so that ties, spinodals and unstable Hessians are finite numbers, and ask for equal
bytes; the published Fe-B and H/He models do the same on two pressures and three temperatures
(``-m slow``: about a minute each, most of it starting the workers).

``W_hat(0)`` is evaluated once per kernel weights, dtype and device, and each stage hands its value to
every row: the checks count the evaluations, change a weight, a dtype and a device, ask that the held
value is the one a row evaluates for itself, and that a worker never evaluates it."""
import multiprocessing
import operator
import os
import time
import weakref

import numpy as np
import pytest
import torch

from aipf import paths, site
from aipf.diagnose import parallel
from aipf.diagnose import run as run_module
from aipf.paths import Paths
from aipf.system import AnchorRules, Functional, Mobility, System, load

import declared_roots


@pytest.fixture
def own_checkout(monkeypatch, tmp_path):
    """``tmp_path`` as the repository root, with no ``aipf.toml`` and no raw-root variables."""
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    for name in ("AIPF_RAW", "AIPF_RAW_DEMO_PARALLEL", site.FACTS[parallel.WORKERS_FACT]):
        monkeypatch.delenv(name, raising=False)
    paths.config.cache_clear()
    yield
    paths.config.cache_clear()


def test_the_worker_count_is_the_argument_then_the_site_fact_then_one(own_checkout, monkeypatch,
                                                                      tmp_path):
    variable = site.FACTS[parallel.WORKERS_FACT]
    assert parallel.worker_count() == 1
    assert parallel.worker_count(3) == 3
    (tmp_path / "aipf.toml").write_text("[site]\ndiagnose_workers = 5\n")
    paths.config.cache_clear()
    assert parallel.worker_count() == 5
    monkeypatch.setenv(variable, "4")
    assert parallel.worker_count() == 4
    assert parallel.worker_count(2) == 2


@pytest.mark.parametrize("bad", [0, -1])
def test_a_worker_count_below_one_is_refused(bad):
    with pytest.raises(ValueError, match="at least 1"):
        parallel.worker_count(bad)


def test_a_count_that_is_not_an_integer_is_refused_naming_its_variable(own_checkout, monkeypatch):
    monkeypatch.setenv(site.FACTS[parallel.WORKERS_FACT], "many")
    with pytest.raises(site.MissingSiteFact, match="AIPF_DIAGNOSE_WORKERS"):
        parallel.worker_count()


def test_one_worker_is_the_plain_loop():
    assert parallel.map_rows(operator.mul, 3, [1, 2, 5], workers=1) == [3, 6, 15]


def test_workers_return_the_serial_rows_in_the_serial_order():
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((5, 5))
    tasks = [rng.standard_normal(5) for _ in range(6)]
    serial = parallel.map_rows(operator.matmul, matrix, tasks, workers=1)
    spread = parallel.map_rows(operator.matmul, matrix, tasks, workers=2)
    assert len(spread) == len(serial)
    for a, b in zip(serial, spread):
        assert a.tobytes() == b.tobytes()


def _thread_settings(names, _task):
    """The thread variables and torch's thread count of the process a row runs in."""
    return {name: os.environ.get(name) for name in names}, torch.get_num_threads()


def test_workers_start_with_one_thread_whatever_the_caller_has(monkeypatch):
    for name in site.THREAD_VARIABLES:
        monkeypatch.setenv(name, "7")
    rows = parallel.map_rows(_thread_settings, site.THREAD_VARIABLES, range(5), workers=2)
    for variables, torch_threads in rows[1:]:  # the first row runs in this process
        assert variables == {name: "1" for name in site.THREAD_VARIABLES}
        assert torch_threads == 1
    assert all(os.environ[name] == "7" for name in site.THREAD_VARIABLES)


#: What a process evaluated, in order (each worker process has its own).
_EVALUATED: list = []


def _warm_marker(_payload, task):
    _EVALUATED.append(("warm", task))


def _evaluations(_payload, task):
    """The process a row runs in, what that process evaluated before it, and torch's thread count there."""
    _EVALUATED.append(("row", task))
    return os.getpid(), list(_EVALUATED), torch.get_num_threads()


def test_every_worker_warms_up_before_its_first_row_and_the_first_row_runs_on_one_thread():
    """The two things the bit-for-bit claim rests on: the first row runs in this process on one torch thread,
    and each worker evaluates a throwaway row (``warm``, or by default its first row once more) before the rows
    it returns."""
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        rows = parallel.map_rows(_evaluations, None, range(6), workers=2, warm=_warm_marker)
        default = parallel.map_rows(_evaluations, None, range(10, 16), workers=2)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(threads)
    for got in (rows, default):
        pid, _, first_threads = got[0]
        assert pid == os.getpid() and first_threads == 1
        assert all(p != os.getpid() and n == 1 for p, _, n in got[1:])
    for pid, before, _ in rows[1:]:
        assert before[0][0] == "warm"
    for pid in {p for p, _, _ in default[1:]}:
        before = max((b for p, b, _ in default[1:] if p == pid), key=len)
        first = before[0]
        assert first[0] == "row" and before.count(first) == 2 and before[1] == first


def _explode(limit, task):
    if task >= limit:
        raise ArithmeticError(f"row {task}")
    return task


def test_a_row_that_raises_reaches_the_caller():
    with pytest.raises(ArithmeticError, match="row 3"):
        parallel.map_rows(_explode, 3, range(8), workers=2)


def _consume_until_the_second_row(rows):
    for row in rows:
        if row >= 1:
            raise LookupError(f"the caller stopped at row {row}")


def test_an_iterator_left_open_holds_no_thread_settings_and_no_workers(monkeypatch):
    """A caller that raises while reading the rows and keeps its exception keeps the iterator open
    (the traceback holds the caller's frame); this process keeps its own settings meanwhile, and the
    workers leave once their rows are done."""
    for name in site.THREAD_VARIABLES:
        monkeypatch.setenv(name, "7")
    threads = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        rows = parallel.iter_rows(operator.mul, 1, range(6), workers=2)
        alive = weakref.ref(rows)
        try:
            _consume_until_the_second_row(rows)
        except LookupError as error:
            kept = error
        del rows
        assert alive() is not None and alive().gi_frame is not None      # open, not closed
        assert torch.get_num_threads() == 3
        assert all(os.environ[name] == "7" for name in site.THREAD_VARIABLES)
        deadline = time.monotonic() + 120.0
        while multiprocessing.active_children() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not multiprocessing.active_children()
        assert alive() is not None
        del kept
    finally:
        torch.set_num_threads(threads)


# --------------------------------------------------------------------------
# the stages, on a toy with a miscibility gap
# --------------------------------------------------------------------------

class _RegularLocal(torch.nn.Module):
    """``f = kBT sum rho_i (ln rho_i - 1) + a rho_0 rho_1 / n + b n^2 / 2``, ``n = rho_0 + rho_1``."""

    a, b = 2.5, 1.0

    def f_pointwise(self, r, kBT):
        n = r.sum(-1)
        return (kBT * (r * (torch.log(r) - 1.0)).sum(-1)
                + self.a * r[:, 0] * r[:, 1] / n + 0.5 * self.b * n ** 2)

    def mu_pointwise(self, r, kBT):
        n = r.sum(-1, keepdim=True)
        return (kBT[:, None] * torch.log(r) + self.a * r.flip(-1) ** 2 / n ** 2
                + self.b * n)


class _ConstantKernel(torch.nn.Module):
    """``W_hat(k) = W0`` at every ``k``; its evaluator reads ``|k|`` alone."""

    evaluator = None

    def __init__(self):
        super().__init__()
        self.register_buffer("W0", torch.tensor([[0.10, 0.05], [0.05, 0.10]],
                                                dtype=torch.float64))

    def w_hat(self, k):
        return self.W0.to(k.dtype).expand(k.shape[0], 2, 2)


class _RegularSolution(torch.nn.Module):
    """A two-channel pair-kernel toy: a regular-solution local part and a constant ``W_hat``."""

    kB = 1.0
    kernel_centre = None

    def __init__(self):
        super().__init__()
        self.f_local = _RegularLocal()
        self.kernel = _ConstantKernel()

    def bulk_free_energy_density(self, rho, T):
        flat = rho.reshape(rho.shape[0], 2)
        return self.f_local.f_pointwise(flat, self.kB * T).reshape(rho.shape[0], 1, 1, 1, 1)

    def chemical_potential(self, rho, boxes, T):
        flat = rho.reshape(rho.shape[0], 2)
        mu = self.f_local.mu_pointwise(flat, self.kB * T) + flat @ self.kernel.W0.to(flat.dtype)
        return mu.reshape(rho.shape)


def _toy_system(tmp_path):
    for name, n in (("manifold1.csv", 1.0), ("manifold2.csv", 1.4)):
        lines = ["x,T,n,status"]
        for x in np.linspace(0.0, 1.0, 11):
            for T in (0.0, 2.0):
                lines.append(f"{x:.3f},{T:.1f},{n},ok")
        (tmp_path / name).write_text("\n".join(lines) + "\n")
    system = System(
        name="demo_parallel", n_species=2, species=("A", "B"),
        masses={"A": 1.0, "B": 2.0}, atom_types={"A": 1, "B": 2},
        table_keys={"rho": ("rho_A", "rho_B"), "x": "x_B", "x_channel": 1},
        paths=Paths(system="demo_parallel", raw_default=str(tmp_path)),
        anchor_rules=AnchorRules({}), constants={"kB": 1.0}, defaults={},
        functional=Functional(
            form="nonlocal_kernel", local="mlp", kernel="radial_mlp",
            kwargs=dict(
                grid=(4, 4, 4), R_cut=2.0, rho_ref=(0.3, 0.3),
                h_u=4, h_g=4, h_w=4, h_m=4,
                fexc_T_ref=1.0, rho_eps=1e-5, activation="gelu",
                g_form="mlp", ideal_form="gas", f_exc_form="split", nyquist_mask=True,
                gauge_fix=False, enable_TlnT=False, enable_T2=False,
                tbasis_ortho=False, kernel_n_quad=16, kernel_n_k_table=17,
                kernel_k_table_max=8.0, h_g_hat=4, h_g_tilde=4, T_ref=1000.0,
                local_input_scale=False)),
        mobility=Mobility(form="mlp_scaled", T_form="none",
                          kwargs=dict(mobility_prefactor="mole_fraction",
                                      mobility_input_ref=None)))
    declared = dict(
        eos_csvs={1.0: "manifold1.csv", 2.0: "manifold2.csv"},
        eos_columns=dict(x_column="x", T_column="T", n_columns=("n",),
                         status_column="status", status_ok="ok"),
        manifold_fit="column", poly_degree=4, pressure_unit=1.0,
        isobar=dict(s_lo=0.30, s_hi=1.30, n_scan=41, n_iter=30, pressure_route="closed_form"),
        x_grid=(0.05, 0.95, 0.01), iso_x_grid=(0.1, 0.9, 0.2), x_bar=0.5,
        binodal_route="convex_hull", min_path_points=8, min_tie_gap=0.015,
        central_lo_max=0.6, central_width_max=0.95,
        tc_method="dome_apex",
        apex=dict(central_lo_max=0.6, tail_fraction=0.5, min_tail_points=4,
                  max_overshoot_steps=10.0),
        stability_map=dict(x_points=(0.05, 0.95, 19), min_points=5, hessian_dtype="float64"),
        dome=dict(pressures=(1.0, 2.0, 0.5), T_grid=(0.4, 1.6, 0.1), anchor_pressures=(1.0, 2.0),
                  x_grid=(0.05, 0.95, 0.01), close_after=2))
    return system, declared


def _same_bytes(serial, spread):
    assert sorted(serial) == sorted(spread)
    for key in serial:
        assert np.asarray(serial[key]).tobytes() == np.asarray(spread[key]).tobytes(), key


def test_the_stages_with_workers_are_the_serial_ones_bit_for_bit(own_checkout, tmp_path):
    system, declared = _toy_system(tmp_path)
    model = _RegularSolution()
    T_grid = np.array([0.4, 0.55, 0.7, 0.85, 1.0])
    runs = {}
    for workers in (1, 2):
        out_dir = tmp_path / f"w{workers}"
        out_dir.mkdir()
        diagram = run_module._phase_diagram(model, system, (1.0, 2.0), T_grid, declared,
                                            out_dir, workers=workers)
        stability = run_module._stability_map(model, system, (1.0, 2.0), T_grid, declared,
                                              out_dir, workers=workers)
        dome = run_module._dome_scan(model, system, declared, out_dir, workers=workers)
        runs[workers] = (diagram, dict(np.load(stability)), dome)

    (diagram, stability, dome), (diagram2, stability2, dome2) = runs[1], runs[2]
    # the toy has a gap, so the read-offs are numbers, not a page of NaN
    for res in diagram:
        for key in ("bin_lo", "bin_hi", "bin1d_lo", "bin1d_hi", "spmat_lo", "spmat_hi"):
            assert np.isfinite(res[key]).any(), key
    for P in (1, 2):
        assert (stability[f"lam_P{P}"] < 0.0).any() and np.isfinite(stability[f"Gamma_P{P}"]).any()
    assert np.isfinite(dome["bin_lo"]).any()

    for serial, spread in zip(diagram, diagram2):
        _same_bytes(serial, spread)
    _same_bytes(stability, stability2)
    _same_bytes(dome, dome2)


# --------------------------------------------------------------------------
# W_hat(0): once per kernel weights, dtype and device, handed to every row
# --------------------------------------------------------------------------

class _CountingKernel(_ConstantKernel):
    """:class:`_ConstantKernel`, counting its ``w_hat`` calls over every copy (a class attribute), and
    refusing to run in any process but the one that built it."""

    calls = 0

    def __init__(self):
        super().__init__()
        self.home = os.getpid()

    def w_hat(self, k):
        if os.getpid() != self.home:
            raise AssertionError("a worker evaluated W_hat(0)")
        type(self).calls += 1
        return super().w_hat(k)


class _CountingSolution(_RegularSolution):
    def __init__(self):
        super().__init__()
        self.kernel = _CountingKernel()


@pytest.fixture
def counted(monkeypatch):
    monkeypatch.setattr(_CountingKernel, "calls", 0)
    return _CountingKernel


def test_w_hat_zero_is_evaluated_once_per_kernel_weights_and_dtype(counted):
    model = _CountingSolution()
    first = run_module._w_hat_zero(model, torch.float64, "the check")
    again = run_module._w_hat_zero(model, torch.float64, "the check")
    assert counted.calls == 1
    assert torch.equal(first, model.kernel.W0) and torch.equal(again, first)

    single = run_module._w_hat_zero(model, torch.float32, "the check")
    assert counted.calls == 2 and single.dtype == torch.float32
    run_module._w_hat_zero(model, torch.float64, "the check")
    assert counted.calls == 2

    again.zero_()  # each caller gets its own copy; the held value is untouched
    assert torch.equal(run_module._w_hat_zero(model, torch.float64, "the check"), first)
    assert counted.calls == 2

    with torch.no_grad():
        model.kernel.W0[0, 1] += 0.25            # a weight changed in place
    moved = run_module._w_hat_zero(model, torch.float64, "the check")
    assert counted.calls == 3
    assert torch.equal(moved, model.kernel.W0) and not torch.equal(moved, first)

    model.kernel.W0.data[1, 0] += 0.25           # through .data, which no version counter sees
    assert torch.equal(run_module._w_hat_zero(model, torch.float64, "the check"), model.kernel.W0)
    assert counted.calls == 4

    model.load_state_dict(_CountingSolution().state_dict())   # the first weights, loaded
    assert torch.equal(run_module._w_hat_zero(model, torch.float64, "the check"), first)
    assert counted.calls == 5


def test_a_kernel_moved_to_another_device_evaluates_w_hat_zero_again(counted):
    declared_roots.gpu_or_skip("W_hat(0) is held per device")
    model = _CountingSolution()
    on_cpu = run_module._w_hat_zero(model, torch.float64, "the check")
    model.to("cuda")
    on_gpu = run_module._w_hat_zero(model, torch.float64, "the check")
    assert counted.calls == 2 and on_gpu.device.type == "cuda"
    assert torch.equal(on_gpu.cpu(), on_cpu)
    model.to("cpu")
    back = run_module._w_hat_zero(model, torch.float64, "the check")
    assert counted.calls == 3 and back.device.type == "cpu" and torch.equal(back, on_cpu)


def test_a_lattice_sum_kernel_is_refused_before_anything_is_held():
    class _Lattice:
        reads_geometry = True

    model = _RegularSolution()
    model.kernel.evaluator = _Lattice()
    for _ in range(2):
        with pytest.raises(NotImplementedError, match="lattice_sum"):
            run_module._w_hat_zero(model, torch.float64, "the check")
        assert model.kernel not in run_module._W_HAT_ZERO


def test_each_stage_evaluates_w_hat_zero_once_and_no_worker_evaluates_it(own_checkout, tmp_path,
                                                                         counted):
    system, declared = _toy_system(tmp_path)
    T_grid = np.array([0.4, 0.7, 1.0])
    for workers in (1, 2):
        counted.calls = 0
        model = _CountingSolution()
        out_dir = tmp_path / f"w{workers}"
        out_dir.mkdir()
        run_module._phase_diagram(model, system, (1.0, 2.0), T_grid, declared, out_dir,
                                  workers=workers)
        assert counted.calls == 1       # the closed-form pressure's, in float64
        run_module._dome_scan(model, system, declared, out_dir, workers=workers)
        assert counted.calls == 1       # held: the same weights and dtype
        run_module._stability_map(model, system, (1.0, 2.0), T_grid, declared, out_dir,
                                  workers=workers)
        assert counted.calls == 2       # and the Hessian's, on the stage's copy of the model


#: Two pressures and three temperatures of each published two-channel model, with the declared
#: blocks a stage needs and the system does not declare (H/He has no stability map, Fe-B no dome).
PUBLISHED_ROWS = {
    "feb": dict(pressures=(5.0, 10.0), T=(1150.0, 1450.0, 1750.0),
                declared=dict(central_lo_max=0.6, central_width_max=0.95,
                              dome=dict(pressures=(5.0, 10.0, 5.0), T_grid=(1150.0, 1750.0, 300.0),
                                        anchor_pressures=(5.0, 10.0),
                                        x_grid=(0.05, 0.95, 0.005), close_after=2))),
    "hhe": dict(pressures=(200.0, 400.0), T=(4000.0, 5000.0, 6000.0),
                declared=dict(stability_map=dict(x_points=(0.02, 0.98, 97), min_points=10,
                                                 hessian_dtype="float64"),
                              dome=dict(pressures=(200.0, 400.0, 200.0),
                                        T_grid=(4000.0, 6000.0, 1000.0),
                                        anchor_pressures=(200.0, 400.0, 600.0, 800.0),
                                        x_grid=(0.02, 0.98, 0.005), close_after=2))),
}


@pytest.fixture
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("name", sorted(PUBLISHED_ROWS))
def test_the_held_w_hat_zero_is_the_one_each_row_evaluates(name):
    """A row used to evaluate ``W_hat(0)`` itself: under ``no_grad`` for the closed-form pressure, with
    autograd on for the Hessian, in the model's float64 and in the stability map's float32 copy."""
    declared_roots.published_or_skip(name)
    import copy

    system = load(name)
    model = run_module.load_model(system, system.resolve_checkpoint())
    for dtype in (torch.float64, torch.float32):
        m = model if dtype == torch.float64 else copy.deepcopy(model).to(dtype)
        held = run_module._w_hat_zero(m, dtype, "the check")
        with torch.no_grad():
            assert torch.equal(held, m.kernel.w_hat(torch.zeros(1, dtype=dtype))[0])
        with torch.enable_grad():
            assert torch.equal(held, m.kernel.w_hat(torch.zeros(1, dtype=dtype))[0].detach())

    weight = model.kernel.radial_set.nets[0][0].weight
    before = run_module._w_hat_zero(model, torch.float64, "the check")
    with torch.no_grad():
        weight[0, 0] += 1e-3
    after = run_module._w_hat_zero(model, torch.float64, "the check")
    assert not torch.equal(after, before)
    with torch.no_grad():
        assert torch.equal(after, model.kernel.w_hat(torch.zeros(1, dtype=torch.float64))[0])


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(PUBLISHED_ROWS))
def test_the_published_models_stages_with_workers_are_the_serial_ones_bit_for_bit(name, tmp_path,
                                                                                  one_thread):
    declared_roots.published_or_skip(name)
    rows = PUBLISHED_ROWS[name]
    system = load(name)
    model = run_module.load_model(system, system.resolve_checkpoint())
    declared = dict(system.defaults["diagnose"], **rows["declared"])
    T_grid = np.asarray(rows["T"])
    runs = {}
    for workers in (1, 3):
        out_dir = tmp_path / f"w{workers}"
        out_dir.mkdir()
        diagram = run_module._phase_diagram(model, system, rows["pressures"], T_grid, declared,
                                            out_dir, workers=workers)
        stability = run_module._stability_map(model, system, rows["pressures"], T_grid, declared,
                                              out_dir, workers=workers)
        dome = run_module._dome_scan(model, system, declared, out_dir, workers=workers)
        runs[workers] = (diagram, dict(np.load(stability)), dome)

    (diagram, stability, dome), (diagram3, stability3, dome3) = runs[1], runs[3]
    for res in diagram:
        assert np.isfinite(res["bin_lo"]).any()
    for P in rows["pressures"]:
        assert (stability[f"lam_P{int(P)}"] < 0.0).any()
    assert np.isfinite(dome["bin_lo"]).any()
    for serial, spread in zip(diagram, diagram3):
        _same_bytes(serial, spread)
    _same_bytes(stability, stability3)
    _same_bytes(dome, dome3)
