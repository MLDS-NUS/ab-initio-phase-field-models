"""``n_gpus`` (and ``cell_chunk``) of :func:`aipf.rollout.speedup.rollout_speedup` and :class:`SpeedUpSPDE`.

On the CPU: the arguments are checked; ``n_gpus=1`` is the one-GPU engine; ``cell_chunk="auto"`` chunks one box exactly
where the estimate of its unchunked run exceeds the share of the GPU's total memory (several model shapes, one GPU and
two, batches, the CPU; a run that cannot be chunked raises), reads the total memory and never the free memory, and
records why; an int ``cell_chunk`` runs one box through the slab loop in this process, bit for bit the engine where the
chunk holds every cell, the projection is the floor and the grid is one where the chunked box's per-channel transforms
round as the engine's batched ones, at round-off with smaller chunks; what a split box does not run is refused before
any process starts; a model that does not pickle is refused with the reason; and inside a process group (two gloo
processes, as ``torchrun`` would start them) a split box agrees with one process, and split rows with their blocks run
alone. On one GPU: ``"auto"`` on a GPU said to be small chunks the box (into single planes), bit for bit the same chunk
given as an int, and the unchunked slab loop where the cell kernels run (at round-off where the model's own functions
do), at round-off the engine. On two GPUs: the same through the worker processes ``n_gpus=2`` starts."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import dist_checks
from aipf.functional.nonlocal_kernel import NonlocalKernel
from test_rollout_speedup import REDUCED_TOL, TOL, _err
from aipf.rollout import speedup
from aipf.rollout.speedup import (AUTO_CELL_CHUNK, AUTO_CHUNK_MEMORY_SHARE, CHUNKED_WARN_SHARE, RUN_BYTES_PER_CELL,
                                  SpeedUpSPDE, auto_cell_chunk, cell_activations, rollout_speedup,
                                  run_bytes_per_cell)

#: An H200's total memory in bytes, as torch reports it.
H200 = 150_111_977_472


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


def _case(name, dev="cpu", grid=(6, 6, 6)):
    model, h0, box, T, kw = {"hhe": dist_checks.hhe_case, "feb": dist_checks.feb_case}[name](
        torch.device(dev), grid=grid)
    kw = dict(kw, state_proj="floor", domain=None)
    save_every = kw.pop("save_every")
    return model, h0, box, T, {"hhe": 5e-3, "feb": 2e-3}[name], save_every, kw


def _gen(kw, seed=11, dev="cpu"):
    return torch.Generator(device=dev).manual_seed(seed) if kw.get("noise") is not None else None


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_n_gpus_must_be_a_positive_int(bad):
    model, h0, box, T, dt, se, kw = _case("hhe")
    with pytest.raises(ValueError, match="n_gpus"):
        SpeedUpSPDE(model, n_gpus=bad, **kw)


@pytest.mark.parametrize("bad", [0, 2.0, False, "Auto", "never"])
def test_cell_chunk_must_be_auto_none_or_a_positive_int(bad):
    model, h0, box, T, dt, se, kw = _case("hhe")
    with pytest.raises(ValueError, match="cell_chunk"):
        SpeedUpSPDE(model, cell_chunk=bad, **kw)
    assert SpeedUpSPDE(model, **kw).cell_chunk == "auto"
    assert SpeedUpSPDE(model, cell_chunk=None, **kw).cell_chunk is None


def _nonlocal(n, width):
    torch.manual_seed(0)
    return NonlocalKernel((8, 8, 8), n, kB=1.0, rho_ref=[0.3] * n, kBT_ref=1.0, h_u=width, h_g=width, R_cut=3.0,
                          kernel_n_quad=17, kernel_n_k_table=17, kernel_k_table_max=8.0, kernel_hidden=8,
                          mobility_prefactor="mole_fraction", mobility_shape="mlp_rho", mobility_t_form="none",
                          mobility_hidden=16, ideal_form="gas", nyquist_mask=True).float().eval()


@pytest.mark.parametrize("n,width", [(1, 16), (2, 64), (3, 32), (6, 32)])
def test_auto_chunks_one_box_exactly_where_its_estimate_exceeds_the_share(n, width):
    model = _nonlocal(n, width)
    K = cell_activations(model)
    assert K == 2 * width                    # the largest net: two hidden layers of this width
    a, b, c, d = RUN_BYTES_PER_CELL["engine"]
    per_cell = run_bytes_per_cell("engine", n, K)
    assert per_cell == a + b * n + c * n * n + d * K
    assert run_bytes_per_cell("engine", n, K, itemsize=8) == 2 * per_cell
    limit = AUTO_CHUNK_MEMORY_SHARE * H200
    edge = int((limit / per_cell) ** (1 / 3))
    while (edge + 1) ** 3 * per_cell <= limit:
        edge += 1
    whole, rec = auto_cell_chunk(model, (edge,) * 3, n, 1, 1, H200)
    assert whole is None and rec["cell_chunk"] is None and rec["memory_estimate"] <= limit
    assert rec["cell_chunk_why"].startswith("auto: ") and rec["memory_total"] == H200
    chunk, rec = auto_cell_chunk(model, (edge + 1,) * 3, n, 1, 1, H200)
    assert chunk is not None and rec["cell_chunk"] == chunk and rec["memory_estimate"] > limit
    assert chunk & (chunk - 1) == 0 and chunk <= AUTO_CELL_CHUNK and rec["cell_activations"] == K
    # the same inputs, the same choice, whatever is free
    assert auto_cell_chunk(model, (edge + 1,) * 3, n, 1, 1, H200) == (chunk, rec)
    # two GPUs: each holds a slab, which fits
    assert auto_cell_chunk(model, (edge + 1,) * 3, n, 1, 2, H200)[0] is None
    # a batch is never chunked, nor off CUDA; a run that cannot be raises, naming cell_chunk
    rows, rec = auto_cell_chunk(model, (edge,) * 3, n, 2, 1, H200)
    assert rows is None and "batch" in rec["cell_chunk_why"]
    with pytest.raises(torch.cuda.OutOfMemoryError, match="cannot be chunked: no chunks here.*cell_chunk=None"):
        auto_cell_chunk(model, (edge + 1,) * 3, n, 1, 1, H200, refusal="no chunks here")
    assert auto_cell_chunk(model, (edge,) * 3, n, 1, 1, H200, refusal="no chunks here")[0] is None
    assert auto_cell_chunk(model, (edge + 1,) * 3, n, 1, 1, None)[0] is None
    # a smaller GPU takes smaller chunks, whose activations stay within their share
    small = auto_cell_chunk(model, (edge,) * 3, n, 1, 1, 2 ** 30)[0]
    assert small < chunk and small * d * K <= speedup.AUTO_CHUNK_NET_SHARE * 2 ** 30


def test_auto_says_where_even_the_chunked_run_would_not_fit():
    """Chunks bound only the networks' activations: where the chunked run's estimate (the slab loop's whole-box
    arrays and one chunk) is above :data:`CHUNKED_WARN_SHARE` of the memory, the box is still chunked, with a
    warning and a note naming an n_gpus to split it over if it runs out of memory."""
    model = _nonlocal(2, 16)
    base = run_bytes_per_cell("chunked", 2, 0)
    assert base == sum(c * m for c, m in zip(RUN_BYTES_PER_CELL["chunked"][:3], (1, 2, 4)))
    assert AUTO_CHUNK_MEMORY_SHARE < CHUNKED_WARN_SHARE < 1
    edge = int((CHUNKED_WARN_SHARE * H200 / base) ** (1 / 3)) + 2
    with pytest.warns(RuntimeWarning, match=r"even chunked .*upper bound.*\(n_gpus=2 or more\)"):
        chunk, rec = auto_cell_chunk(model, (edge,) * 3, 2, 1, 1, H200)
    assert chunk is not None and rec["memory_estimate_chunked"] > CHUNKED_WARN_SHARE * H200
    assert "even chunked" in rec["cell_chunk_why"]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits = int((AUTO_CHUNK_MEMORY_SHARE * H200 / run_bytes_per_cell("engine", 2, cell_activations(model)))
                   ** (1 / 3)) + 2                     # chunked, and the chunked run fits
        chunk, rec = auto_cell_chunk(model, (fits,) * 3, 2, 1, 1, H200)
    assert chunk is not None and rec["memory_estimate_chunked"] <= CHUNKED_WARN_SHARE * H200
    assert "even chunked" not in rec["cell_chunk_why"]


#: Peaks of one H/He box in the chunked slab loop on H200s (the published model, two species, 5 steps, noise
#: on, both fields given, the cell kernels, chunks of 2^23 cells): grid, GPUs, the peak bytes PyTorch's allocator
#: had allocated on each GPU above what was allocated before the call (on two GPUs nothing was, so a rank's peak
#: holds its slab of the state), and whether the run finished. Where it ran out of memory the number is the peak
#: before it failed, less than the run needed.
CHUNKED_PEAKS = [(832, 1, 107.59e9, True), (864, 1, 115.31e9, False), (1000, 2, 101.42e9, True),
                 (1056, 2, 119.40e9, True), (1080, 2, 126.50e9, False)]


def test_auto_estimates_bound_the_measured_large_boxes():
    """The estimates of ``cell_chunk="auto"`` against runs of an H/He-sized box (two species, ``K`` = 64) on H200s: the
    engine at 480^3 stays whole; each large box is chunked, and the rule warns and names ``n_gpus`` exactly where the
    chunked estimate is above :data:`CHUNKED_WARN_SHARE` of the memory, as it is for every run that ran out of memory
    and for none that finished (they took 68-80% of the memory). Where the run finished, the whole-box part of the
    chunked estimate alone (the cell kernels keep no chunk activations) is at least the peak measured on each GPU, for
    that GPU's cells, and within 30% of it."""
    import warnings
    model = _nonlocal(2, 32)
    assert cell_activations(model) == 64
    assert auto_cell_chunk(model, (480,) * 3, 2, 1, 1, H200)[0] is None
    for G, gpus, peak, finished in CHUNKED_PEAKS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            chunk, rec = auto_cell_chunk(model, (G,) * 3, 2, 1, gpus, H200)
        assert chunk == AUTO_CELL_CHUNK
        above = rec["memory_estimate_chunked"] > CHUNKED_WARN_SHARE * H200
        named = [w for w in caught if issubclass(w.category, RuntimeWarning) and "even chunked" in str(w.message)]
        assert bool(named) == above and (not above or "n_gpus=" in str(named[0].message))
        assert above != finished, (G, gpus)
        cells = -(-G // gpus) * G * G
        if finished:
            assert peak <= cells * run_bytes_per_cell("chunked", 2, 0) <= 1.3 * peak


def test_auto_reads_the_total_memory_of_the_devices_never_the_free_memory(monkeypatch):
    model, h0, box, T, dt, se, kw = _case("hhe")
    totals = {0: 10 ** 12, 1: 10 ** 4}
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(
        total_memory=totals[torch.device(d).index]))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: pytest.fail("free memory read"))
    e = SpeedUpSPDE(model, **kw)
    big, small = torch.device("cuda", 0), torch.device("cuda", 1)
    assert e._resolve_cell_chunk(h0, [big])[0] is None
    chunk, rec = e._resolve_cell_chunk(h0, [big, small])           # the smallest GPU decides
    assert chunk is not None and rec["memory_total"] == 10 ** 4
    assert e._resolve_cell_chunk(h0, [big, small]) == (chunk, rec)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="rhs='model'.*cell_chunk=None"):
        SpeedUpSPDE(model, rhs="model", **kw)._resolve_cell_chunk(h0, [small])
    assert SpeedUpSPDE(model, cell_chunk=None, **kw)._resolve_cell_chunk(h0, [small]) == (
        None, {"cell_chunk": None, "cell_chunk_why": "given: None, never chunked"})
    assert SpeedUpSPDE(model, cell_chunk=64, **kw)._resolve_cell_chunk(h0, [big]) == (
        64, {"cell_chunk": 64, "cell_chunk_why": "given"})


@pytest.mark.parametrize("name", ["hhe", "feb"])
def test_auto_that_chunks_runs_the_slab_loop_in_this_process_and_records_why(name, monkeypatch):
    model, h0, box, T, dt, se, kw = _case(name)
    eng = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw), cell_fn="model", **kw)
    monkeypatch.setattr(speedup, "device_total_memory", lambda devices: 2 ** 16)   # a GPU said to be tiny
    e = SpeedUpSPDE(model, cell_fn="model", **kw)
    auto = e.run(h0, box.unsqueeze(0), [T], [dt], 6, save_every=se, generators=[_gen(kw)])[:, 0]
    chunk = e.info["cell_chunk"]
    assert chunk is not None and e.info["launch"] == "this process" and e.info["split"] == "box"
    assert "above" in e.info["cell_chunk_why"] and e.info["memory_total"] == 2 ** 16
    given = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw), cell_fn="model",
                            cell_chunk=chunk, **kw)
    assert torch.equal(auto, given)
    assert float((auto - eng).abs().max() / eng.abs().max()) < 1e-5


def test_auto_on_the_cpu_runs_the_engine_and_says_why():
    model, h0, box, T, dt, se, kw = _case("feb")
    e = SpeedUpSPDE(model, **kw)
    e.run(h0, box.unsqueeze(0), [T], [dt], 2, save_every=se, generators=[_gen(kw)])
    assert "split" not in e.info and e.info["cell_chunk"] is None
    assert e.info["cell_chunk_why"] == "auto: not on CUDA devices, nothing chunked"


def test_one_gpu_is_the_engine():
    model, h0, box, T, dt, se, kw = _case("hhe")
    a = rollout_speedup(model, h0, box, T, dt, 4, save_every=se, generator=_gen(kw), **kw)
    b = rollout_speedup(model, h0, box, T, dt, 4, save_every=se, generator=_gen(kw), n_gpus=1, **kw)
    assert torch.equal(a, b)


@pytest.mark.parametrize("name", ["hhe", "feb"])
def test_cell_chunk_runs_one_box_in_this_process(name):
    model, h0, box, T, dt, se, kw = _case(name)
    cells = math.prod(int(g) for g in h0.shape[2:-1]) * 2 * (int(h0.shape[-1]) - 1)
    eng = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw), rhs="fused",
                          cell_fn="model", **kw)
    e = SpeedUpSPDE(model, cell_fn="model", cell_chunk=cells, **kw)
    whole = e.run(h0, box.unsqueeze(0), [T], [dt], 6, save_every=se, generators=[_gen(kw)])[:, 0]
    assert e.info["split"] == "box" and e.info["launch"] == "this process" and e.info["cell_fn"] == "model"
    assert torch.equal(whole, eng)
    chunked = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw), cell_fn="model",
                              cell_chunk=50, **kw)
    assert float((chunked - eng).abs().max() / eng.abs().max()) < 1e-5


def test_a_chunked_box_reports_the_wall_time_of_its_stepping_loop():
    # the slab loop times its steps as the engine does (setup excluded), so a split run's speed is measured alike
    model, h0, box, T, dt, se, kw = _case("hhe")
    info = {}
    rollout_speedup(model, h0, box, T, dt, 3, save_every=se, generator=_gen(kw), cell_fn="model", cell_chunk=50,
                    info=info, **kw)
    assert info["launch"] == "this process"
    assert isinstance(info["loop_seconds"], float) and info["loop_seconds"] > 0.0


def test_what_a_split_box_does_not_run_is_refused_first():
    model, h0, box, T, dt, se, kw = _case("hhe")
    for extra, match in ((dict(rhs="model"), "rhs='model'"), (dict(graph=True), "graph=True"),
                         (dict(bound_eig="batched"), "bound_eig"), (dict(cell_fn="compile"), "compile")):
        with pytest.raises(NotImplementedError, match=match):
            rollout_speedup(model, h0, box, T, dt, 2, generator=_gen(kw), n_gpus=2, **kw, **extra)
    hb, boxes = torch.cat([h0, h0]), torch.stack([box, box])
    with pytest.raises(ValueError, match="cell_chunk"):
        SpeedUpSPDE(model, cell_chunk=100, **kw).run(hb, boxes, T, dt, 2, generators=[_gen(kw), _gen(kw, 12)])


def test_a_model_the_fused_step_is_not_the_drift_of_is_refused_before_any_process_starts(monkeypatch):
    """A split (or chunked) box runs the fused right-hand side; a model whose drift that is not is refused in the
    calling process with ``NotImplementedError``, before a worker starts."""
    import torch.multiprocessing as mp
    model, h0, box, T, dt, se, kw = _case("hhe")
    monkeypatch.setattr(mp, "start_processes", lambda *a, **k: pytest.fail("a worker process started"))
    handle = model.register_forward_hook(lambda mod, args, out: out)
    try:
        for extra in (dict(n_gpus=2), dict(cell_chunk=100)):
            with pytest.raises(NotImplementedError, match="a forward hook is registered"):
                rollout_speedup(model, h0, box, T, dt, 2, generator=_gen(kw), **kw, **extra)
    finally:
        handle.remove()


def test_a_chunked_box_takes_precision_where_the_engine_does():
    # the slab's cell kernel is built with the run's products; like the engine it needs a float32 state on CUDA
    model, h0, box, T, dt, se, kw = _case("hhe")
    for mode in ("tf32x3", "fp16"):
        with pytest.raises(ValueError, match=f"precision='{mode}' needs a float32 state on CUDA"):
            rollout_speedup(model, h0, box, T, dt, 2, generator=_gen(kw), precision=mode, cell_chunk=100, **kw)
        with pytest.raises(ValueError, match="needs cell_fn='auto' or 'kernel'"):
            rollout_speedup(model, h0, box, T, dt, 2, generator=_gen(kw), precision=mode, cell_fn="model",
                            cell_chunk=100, **kw)


def test_fp16_without_noise_is_refused_before_a_split_run_starts(monkeypatch):
    from aipf.rollout._multigpu import launch
    model, h0, box, T, dt, se, kw = _case("hhe")
    monkeypatch.setattr(launch, "run_split", lambda *a, **k: pytest.fail("the split run started"))
    for extra in (dict(n_gpus=2), dict(cell_chunk=100)):
        with pytest.raises(ValueError, match="stochastic ensemble runs only"):
            rollout_speedup(model, h0, box, T, dt, 2, precision="fp16", **dict(kw, noise=None), **extra)


def _fields(kw, T, grid=(6, 6, 6)):
    return dict(zip(("kbt_field", "v_ext"), dist_checks.case_fields(kw["kB"], T, grid)))


def _noise(kw, T, noise_eval="ito"):
    return {"kBT_noise": kw["kB"] * T, "noise_scale": 1.0, "noise_mode": "gaussian", "sigma_noise": 2.0,
            "noise_eval": noise_eval, "predictor_floor": 1e-4}


@pytest.mark.parametrize("name", ["hhe", "feb"])
@pytest.mark.parametrize("which", ["kbt_field", "v_ext", "both"])
@pytest.mark.parametrize("noise_eval", ["ito", "midpoint"])
def test_cell_chunk_with_fields_runs_one_box_in_this_process(name, which, noise_eval):
    """A chunked box reads both fields as the engine does: bit for bit where the chunk holds every cell, at
    round-off with smaller chunks; without the field the run moves far beyond that."""
    model, h0, box, T, dt, se, kw = _case(name)
    both = _fields(kw, T)
    fields = both if which == "both" else {which: both[which]}
    cells = math.prod(int(g) for g in h0.shape[2:-1]) * 2 * (int(h0.shape[-1]) - 1)
    kw = dict(kw, noise=_noise(kw, T, noise_eval))

    def run(**extra):
        return rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw), cell_fn="model",
                               **{**kw, **fields, **extra})
    eng = run(rhs="fused", cell_chunk=None)
    e = SpeedUpSPDE(model, cell_fn="model", cell_chunk=cells, **fields, **kw)
    whole = e.run(h0, box.unsqueeze(0), [T], [dt], 6, save_every=se, generators=[_gen(kw)])[:, 0]
    assert e.info["split"] == "box" and e.info["launch"] == "this process" and e.info["cell_fn"] == "model"
    assert e.info["fields"] == tuple(k for k in ("v_ext", "kbt_field") if k in fields)
    assert torch.equal(whole, eng)
    chunked = run(cell_chunk=50)
    assert float((chunked - eng).abs().max() / eng.abs().max()) < 1e-5
    plain = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw), cell_fn="model",
                            cell_chunk=50, **kw)
    assert _err(plain, eng) > 3 * TOL[torch.float32]


def test_auto_chunks_a_box_with_fields_as_without(monkeypatch):
    model, h0, box, T, dt, se, kw = _case("hhe")
    monkeypatch.setattr(speedup, "device_total_memory", lambda devices: 2 ** 16)   # a GPU said to be tiny
    plain, rec = SpeedUpSPDE(model, **kw)._resolve_cell_chunk(h0, ["cpu"])
    chunk, record = SpeedUpSPDE(model, **_fields(kw, T), **kw)._resolve_cell_chunk(h0, ["cpu"])
    assert chunk is not None and (chunk, record) == (plain, rec)


def test_the_spawn_payload_carries_the_whole_fields_once(monkeypatch):
    """The workers get the fields once, whole, on the CPU in the run's dtype, with their float64 sums, under
    one payload key and not among the knobs; each slices its own slab."""
    import torch.multiprocessing as mp
    model, h0, box, T, dt, se, kw = _case("hhe")
    kw = dict(kw, noise=None)
    fields = _fields(kw, T)
    seen = {}

    def start_processes(fn, args, **_):
        seen["payload"] = args[2]
        raise RuntimeError("stopped before the workers")
    monkeypatch.setattr(mp, "start_processes", start_processes)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(speedup, "device_total_memory", lambda devices: None)
    with pytest.raises(RuntimeError, match="stopped before the workers"):
        rollout_speedup(model, h0, box, T, dt, 2, n_gpus=2, **fields, **kw)
    payload = seen["payload"]
    assert not {"v_ext", "kbt_field"} & set(payload["knobs"]) and payload["options"] is not None
    got = payload["fields"]
    k32, v32 = fields["kbt_field"].float(), fields["v_ext"].float()
    assert got["kbt"].device.type == "cpu" and torch.equal(got["kbt"], k32)
    assert got["v"].device.type == "cpu" and torch.equal(got["v"], v32)
    assert got["checksum"] == {"kbt": float(k32.sum(dtype=torch.float64)), "v": float(v32.sum(dtype=torch.float64))}
    seen.clear()
    with pytest.raises(RuntimeError, match="stopped before the workers"):
        rollout_speedup(model, h0, box, T, dt, 2, n_gpus=2, **kw)
    assert seen["payload"]["fields"] is None


def test_a_model_that_does_not_pickle_is_refused_with_the_reason():
    model, h0, box, T, dt, se, kw = _case("hhe")
    kw = dict(kw, noise=None)
    model.not_picklable = lambda x: x
    with pytest.raises(ValueError, match="must pickle"):
        rollout_speedup(model, h0, box, T, dt, 2, n_gpus=2, **kw)


@pytest.mark.skipif(torch.cuda.device_count() >= 2, reason="checks the refusal without two GPUs")
def test_more_gpus_than_visible_is_refused():
    model, h0, box, T, dt, se, kw = _case("hhe")
    with pytest.raises(RuntimeError, match="CUDA GPUs are visible"):
        rollout_speedup(model, h0, box, T, dt, 2, n_gpus=64, **dict(kw, noise=None))


def test_inside_a_process_group_split_box_and_rows(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), names={"n_gpus"})["n_gpus"]
    assert "error" not in res, res.get("error")
    assert dist_checks.n_gpus_failures(res, "cpu") == []
    assert {k for k in res if k != "wrong_size"} == {("hhe", "model"), ("hhe_fields", "model"), ("feb", "model")}


def test_rows_wait_for_the_slowest_block_beyond_the_groups_timeout(tmp_path):
    """A rank whose block of rows is done waits for the slowest one outside the default group's collectives, so a
    block that runs longer than that group's timeout does not abort the run."""
    import torch.multiprocessing as mp
    mp.spawn(dist_checks.rows_wait_main, args=(2, str(tmp_path)), nprocs=2, join=True)
    res = [torch.load(tmp_path / f"rows_wait{r}.pt", weights_only=False) for r in range(2)]
    assert all(r["ok"] for r in res), [r.get("error") for r in res]
    assert res[0]["shape"] == (3, 3, 2, 6, 6, 4) and res[1]["shape"] is None


def test_under_torchrun_the_call_joins_the_launch(tmp_path):
    """``torchrun`` with two CPU processes and no process group before the call: ``n_gpus=2`` starts the group
    from the launch's environment, splits one box (at the rollout tolerance of one process) and a noisy batch of
    rows with one noise amplitude per row (at that tolerance of their blocks run alone), rank 0 returns the
    frames, and every rank's generators of every row end where the blocks run alone leave them."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    tests = Path(dist_checks.__file__).resolve().parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(tests.parent / "src"), str(tests), os.environ.get("PYTHONPATH", "")]))
    import socket
    with socket.socket() as sock:                   # a static rendezvous on this machine's loopback
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--node_rank=0", "--master_addr=127.0.0.1",
           f"--master_port={port}", "--nproc_per_node=2", str(tests / "torchrun_check.py"), str(tmp_path)]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    r0, r1 = (torch.load(tmp_path / f"rank{r}.pt", weights_only=False) for r in range(2))
    tol = dist_checks.TOL["rollout"]["torch.float32"]
    assert not r0["initialised_before"] and r0["world"] == 2
    assert r0["box_launch"] == r0["rows_launch"] == "torchrun" and r0["box_split"] == "box"
    assert not r0["box_is_none"] and r1["box_is_none"] and not r0["rows_is_none"] and r1["rows_is_none"]
    assert r0["box_vs_one"] <= tol and r0["rows_shape"] and r0["rows_vs_alone"] <= tol
    assert r0["rows_loops"] and r0["rows_loop"] == max(r0["rows_loops"])
    for r in (r0, r1):
        assert len(r["generators"]) == 3
        assert all(torch.equal(a, b) for a, b in zip(r["generators"], r0["alone_generators"]))


# -- one GPU ---------------------------------------------------------------------------------------------------

one_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@one_gpu
@pytest.mark.parametrize("name", ["hhe", "feb"])
def test_cuda_auto_chunks_a_box_on_a_gpu_said_to_be_small(name, monkeypatch):
    model, h0, box, T, dt, se, kw = _case(name, "cuda:0", grid=(16, 16, 16))
    dev = "cuda:0"
    ref = SpeedUpSPDE(model, **kw)
    eng = ref.run(h0, box.unsqueeze(0), [T], [dt], 6, save_every=se, generators=[_gen(kw, dev=dev)])[:, 0]
    assert ref.info["cell_chunk"] is None and "within" in ref.info["cell_chunk_why"]
    assert ref.info["memory_total"] == torch.cuda.get_device_properties(0).total_memory
    monkeypatch.setattr(speedup, "device_total_memory", lambda devices: 2 ** 20)
    e = SpeedUpSPDE(model, **kw)
    auto = e.run(h0, box.unsqueeze(0), [T], [dt], 6, save_every=se, generators=[_gen(kw, dev=dev)])[:, 0]
    chunk = e.info["cell_chunk"]
    assert chunk is not None and chunk < 16 ** 3 and e.info["launch"] == "this process"
    assert "above" in e.info["cell_chunk_why"] and e.info["memory_total"] == 2 ** 20
    given = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw, dev=dev),
                            cell_chunk=chunk, **kw)
    whole = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw, dev=dev),
                            cell_chunk=16 ** 3, **kw)
    assert torch.equal(auto, given)
    if e.info["cell_fn"] == "cell_kernels":          # each cell alone: the chunks change no bit
        assert torch.equal(auto, whole)
    else:                                            # the networks' products see one plane of rows at a time
        assert float((auto - whole).abs().max() / whole.abs().max()) < 1e-6
    assert float((auto - eng).abs().max() / eng.abs().max()) < 1e-5


@one_gpu
def test_cuda_auto_chunks_a_box_with_fields_on_a_gpu_said_to_be_small(monkeypatch):
    model, h0, box, T, dt, se, kw = _case("hhe", "cuda:0", grid=(16, 16, 16))
    kw = dict(kw, **_fields(kw, T, (16, 16, 16)))
    dev = "cuda:0"
    eng = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw, dev=dev), **kw)
    monkeypatch.setattr(speedup, "device_total_memory", lambda devices: 2 ** 20)
    e = SpeedUpSPDE(model, **kw)
    auto = e.run(h0, box.unsqueeze(0), [T], [dt], 6, save_every=se, generators=[_gen(kw, dev=dev)])[:, 0]
    chunk = e.info["cell_chunk"]
    assert chunk is not None and chunk < 16 ** 3 and e.info["launch"] == "this process"
    assert e.info["fields"] == ("v_ext", "kbt_field") and e.info["cell_fn"] == "cell_kernels"
    given = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw, dev=dev),
                            cell_chunk=chunk, **kw)
    whole = rollout_speedup(model, h0, box, T, dt, 6, save_every=se, generator=_gen(kw, dev=dev),
                            cell_chunk=16 ** 3, **kw)
    assert torch.equal(auto, given)
    assert torch.equal(auto, whole)                  # the kernel takes each cell alone: the chunks change no bit
    assert float((auto - eng).abs().max() / eng.abs().max()) < 1e-5


@one_gpu
@pytest.mark.parametrize("mode", ["tf32x3", "fp16"])
@pytest.mark.parametrize("fields", [False, True])
def test_cuda_a_chunked_box_runs_the_cell_kernel_with_the_runs_products(mode, fields):
    """The slab loop builds the kernel with ``precision``'s products and checks it as the engine does: with one
    chunk of every cell it is the engine with the same products, bit for bit on this 16^3 grid, where the chunked
    box's per-channel transforms round as the engine's batched ones (on some grids they differ at round-off)."""
    pytest.importorskip("triton")
    model, h0, box, T, dt, se, kw = _case("hhe", "cuda:0", grid=(16, 16, 16))
    if fields:
        kw = dict(kw, **_fields(kw, T, (16, 16, 16)))
    dev = "cuda:0"

    def run(**extra):
        e = SpeedUpSPDE(model, precision=mode, **kw, **extra)
        return e.run(h0, box.unsqueeze(0), [T], [dt], 10, save_every=5, generators=[_gen(kw, dev=dev)])[:, 0], e.info
    run(cell_chunk=None)              # on CUDA the first calls in a process can round their last bits differently
    eng, info_eng = run(cell_chunk=None)
    chunked, info = run(cell_chunk=16 ** 3)
    assert info["launch"] == "this process" and info["precision"] == mode and info["cell_fn"] == "cell_kernels"
    assert info["cell_fn_check"] == info_eng["cell_fn_check"] <= speedup.PRECISION_CHECK_RTOL[mode]
    assert torch.equal(chunked, eng)


# -- two GPUs: the worker processes n_gpus starts ------------------------------------------------------------

two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")


@two_gpus
@pytest.mark.parametrize("name", ["hhe", "feb"])
@pytest.mark.parametrize("cell_fn", ["model", "auto"])
@pytest.mark.parametrize("fields", [False, True])
def test_two_gpus_split_one_box(name, cell_fn, fields):
    model, h0, box, T, dt, se, kw = _case(name, "cuda:0", grid=(16, 16, 16))
    if fields:
        kw = dict(kw, noise=_noise(kw, T), **_fields(kw, T, (16, 16, 16)))
    g1, g2 = _gen(kw, dev="cuda:0"), _gen(kw, dev="cuda:0")
    one = rollout_speedup(model, h0, box, T, dt, 10, save_every=se, generator=g1, cell_fn=cell_fn, **kw)
    e = SpeedUpSPDE(model, cell_fn=cell_fn, n_gpus=2, **kw)
    two = e.run(h0, box.unsqueeze(0), [T], [dt], 10, save_every=se, generators=[g2])[:, 0]
    assert e.info["launch"] == "spawn" and e.info["split"] == "box"
    assert e.info["fields"] == (("v_ext", "kbt_field") if fields else ())
    assert isinstance(e.info["loop_seconds"], float) and e.info["loop_seconds"] > 0.0
    assert e.info["group_size"] == 2 and len(e.info["tf32_workers"]) == 2
    assert all(_tf32_off(w) for w in e.info["tf32_workers"])
    assert two.shape == one.shape
    assert float((two - one).abs().max() / one.abs().max()) < dist_checks.TOL["rollout"]["torch.float32"]
    if g1 is not None:
        assert torch.equal(g1.get_state(), g2.get_state())


@two_gpus
@pytest.mark.parametrize("name", ["hhe", "feb"])
def test_two_gpus_a_split_box_replays_its_step_in_a_graph_bit_for_bit(name):
    """``graph="auto"`` (the default) captures an unchunked split box's step up to the state projection on each
    worker: the frames and the generator's end state are those of ``graph=False``, bit for bit (both fields,
    noise)."""
    model, h0, box, T, dt, se, kw = _case(name, "cuda:0", grid=(16, 16, 16))
    kw = dict(kw, noise=_noise(kw, T), **_fields(kw, T, (16, 16, 16)))
    runs = {}
    for graph in ("auto", False):
        g = _gen(kw, dev="cuda:0")
        e = SpeedUpSPDE(model, n_gpus=2, graph=graph, **kw)
        out = e.run(h0, box.unsqueeze(0), [T], [dt], 10, save_every=se, generators=[g])[:, 0]
        runs[graph] = (out, e.info, g.get_state())
    on, off = runs["auto"], runs[False]
    assert on[1]["launch"] == "spawn" and on[1]["split"] == "box" and on[1]["cell_chunk"] is None
    assert on[1]["graph"] is True and on[1]["graph_error"] is None, on[1]
    assert off[1]["graph"] is False and off[1]["graph_error"] is None
    assert torch.equal(on[0], off[0])
    assert torch.equal(on[2], off[2])


@two_gpus
@pytest.mark.parametrize("name", ["hhe", "feb"])
@pytest.mark.parametrize("fields", [False, True])
def test_two_gpus_split_rows_match_their_blocks(name, fields):
    # a worker is a fresh process, and on CUDA the engine's last bits can depend on what ran before it in a
    # process: rows agree with their blocks at round-off, the saved initial states bit for bit
    model, h0, box, T, dt, se, kw = _case(name, "cuda:0", grid=(16, 16, 16))
    if fields:
        kw = dict(kw, noise=_noise(kw, T), **_fields(kw, T, (16, 16, 16)))
    B = 3
    hb, boxes, Ts = torch.cat([h0] * B), torch.stack([box] * B), [T, 0.98 * T, 1.02 * T]
    if fields:                     # noisy: one noise amplitude per row, each block given its own
        kw = dict(kw, noise=dict(kw["noise"], kBT_noise=[kw["kB"] * t for t in Ts]))
    gens = [_gen(kw, 20 + b, "cuda:0") for b in range(B)]
    e = SpeedUpSPDE(model, n_gpus=2, **kw)
    two = e.run(hb, boxes, Ts, dt, 8, save_every=se, generators=gens)
    assert e.info["split"] == "rows"
    assert e.info["loop_seconds"] == max(r["loop_seconds"] for r in e.info["ranks"])
    assert all(_tf32_off(w) for w in e.info["tf32_workers"])
    from aipf.rollout._multigpu.distributed_rows import row_blocks
    blocks, alone_gens = [], []
    for lo, hi in row_blocks(B, 2):
        kw_block = dict(kw, noise=dict(kw["noise"], kBT_noise=kw["noise"]["kBT_noise"][lo:hi])) if fields else kw
        e1 = SpeedUpSPDE(model, **kw_block)
        block_gens = [_gen(kw, 20 + b, "cuda:0") for b in range(lo, hi)]
        blocks.append(e1.run(hb[lo:hi], boxes[lo:hi], Ts[lo:hi], dt, 8, save_every=se, generators=block_gens))
        alone_gens += block_gens
    alone = torch.cat(blocks, dim=1)
    assert torch.equal(two[0], alone[0])
    assert float((two - alone).abs().max() / alone.abs().max()) < dist_checks.TOL["rollout"]["torch.float32"]
    if fields:
        assert all(torch.equal(g.get_state(), a.get_state()) for g, a in zip(gens, alone_gens))


def _tf32_off(state) -> bool:
    """A worker's record of its TF32 settings (``launch.tf32_state``) says TF32 was off."""
    if "precision" in state:
        return state == {"precision": "highest", "matmul": False, "cudnn": False}
    return all(v == "ieee" for v in state.values())


@two_gpus
def test_two_gpus_a_failing_worker_is_raised_and_leaves_no_file(tmp_path, monkeypatch):
    """A worker that raises (here the second GPU's mobility) ends the call with its error, and the frames' file and
    directory are gone."""
    import tempfile
    model, h0, box, T, dt, se, kw = _case("hhe", "cuda:0", grid=(16, 16, 16))
    model = dist_checks.failing_on_second_gpu(model)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(RuntimeError, match=r"(?s)a worker process failed.*the mobility failed on cuda:1"):
        rollout_speedup(model, torch.cat([h0, h0]), torch.stack([box, box]), T, dt, 2, n_gpus=2,
                        **dict(kw, noise=None))
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("aipf_frames_")]


@two_gpus
def test_two_gpus_a_chunked_box_on_another_gpu_than_the_current_one(monkeypatch):
    """A box chunked on ``cuda:1`` while ``cuda:0`` is current runs its kernels (the Triton ones of ``tf32x3``
    among them) on ``cuda:1``: the same frames as with ``cuda:1`` current."""
    pytest.importorskip("triton")
    model, h0, box, T, dt, se, kw = _case("hhe", "cuda:1", grid=(16, 16, 16))

    def run():
        return rollout_speedup(model, h0, box, T, dt, 6, save_every=3, generator=_gen(kw, 5, "cuda:1"),
                               precision="tf32x3", cell_chunk=16 ** 3, **kw)
    with torch.cuda.device(1):
        run()                               # the first calls in a process can round their last bits differently
        ref = run()
    with torch.cuda.device(0):
        got = run()
    assert torch.equal(got, ref)


@two_gpus
@pytest.mark.parametrize("mode", ["tf32x3", "fp16"])
def test_two_gpus_split_a_box_with_the_kernels_reduced_products(mode, _caller_tf32):
    """``precision`` reaches every worker's cell kernel: 20 noisy steps on two GPUs agree with one GPU with the same
    products at the rollout tolerance, and with float32 within the mode's tolerance; the caller's TF32 flags
    change no bit and come back, and each worker records that it ran with TF32 off."""
    pytest.importorskip("triton")
    model, h0, box, T, dt, se, kw = _case("hhe", "cuda:0", grid=(16, 16, 16))

    def run(n_gpus, precision=mode, info=None):
        return rollout_speedup(model, h0, box, T, dt, 20, save_every=5, generator=_gen(kw, 61, "cuda:0"),
                               cell_fn="kernel", precision=precision, n_gpus=n_gpus, info=info, **kw)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    info_off, info_on = {}, {}
    off = run(2, info=info_off)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    on = run(2, info=info_on)
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == (True, True)
    assert torch.equal(on, off)
    assert {k: info_off["tf32_caller"][k] for k in ("matmul", "cudnn")} == {"matmul": False, "cudnn": False}
    assert {k: info_on["tf32_caller"][k] for k in ("matmul", "cudnn")} == {"matmul": True, "cudnn": True}
    # each worker is a fresh process (cuDNN's TF32 on by default there) and records that it ran with TF32 off
    assert all(_tf32_off(w) for info in (info_off, info_on) for w in info["tf32_workers"])
    assert info_off["precision"] == mode and info_off["cell_fn"] == "cell_kernels" and info_off["launch"] == "spawn"
    assert info_off["cell_fn_check"] <= speedup.PRECISION_CHECK_RTOL[mode]
    one = run(1)
    assert float((off - one).abs().max() / one.abs().max()) < dist_checks.TOL["rollout"]["torch.float32"]
    assert _err(off, run(2, "fp32")) < REDUCED_TOL[mode]


@pytest.fixture
def _caller_tf32():
    flags = (torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32)
    yield
    torch.set_float32_matmul_precision(flags[0])
    torch.backends.cudnn.allow_tf32 = flags[1]


@two_gpus
def test_two_gpus_inside_a_process_group(tmp_path):
    res = dist_checks.spawn(2, str(tmp_path), backend="nccl", names={"n_gpus"})["n_gpus"]
    assert "error" not in res, res.get("error")
    assert dist_checks.n_gpus_failures(res, "cuda") == []
