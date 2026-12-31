"""SpeedUpSPDE on several GPUs (internal): what :meth:`aipf.rollout.SpeedUpSPDE.run` does with ``n_gpus > 1``, or
with one GPU and a chunked box.

**What is split.** One box (a batch of one row) is split into slabs, one per GPU: the slab time loop
(:mod:`.distributed_imex`) steps with SpeedUpSPDE's per-slab physics (:mod:`.speedup_slab`), the transforms
are the slab-decomposed ones and the noise is each GPU's slab of the one-GPU draw. Several boxes are spread
over the GPUs as contiguous blocks of rows (:func:`.distributed_rows.row_blocks`: balanced, the first
``B % n_gpus`` GPUs one row more), each block one SpeedUpSPDE batch on one GPU; a row's frames are then those
SpeedUpSPDE gives for the same block of rows on one GPU of the same kind (rows do not interact, but the batched
transforms and networks of a larger batch can round differently). They agree at round-off, and bit for bit where
both runs see the same process history: on CUDA the engine's last bits can depend on what ran before it in the
process (measured: the same block, fresh process against one that had run other rows first, up to 3e-7
relative over ten steps), and a spawned worker is a fresh process. A chunked box with ``n_gpus=1``
(``cell_chunk``; by default only a box that would not fit unchunked) runs through the slab loop in this process,
which bounds the per-cell memory; a block of rows always runs unchunked.

**Who the processes are.** Inside ``torch.distributed`` (a script started by ``torchrun``, its process group
initialised) the processes are that group's: ``n_gpus`` must equal its world size, every rank calls with the
same arguments, each rank runs on ``cuda:LOCAL_RANK`` (the current device without ``LOCAL_RANK``), with its own
copy of the model on that GPU, and rank 0 returns the frames while the others return ``None``. ``n_gpus=1``
under torchrun is a run of its own on each rank, as without ``n_gpus``. Otherwise ``n_gpus`` worker processes
are started with :mod:`torch.multiprocessing` (``spawn``), worker ``r`` on ``cuda:r`` of this node, and the call
returns when they finish; a script that does this must start from ``if __name__ == "__main__":`` (the spawned
workers import it).

**What crosses to the workers.** The model goes by :func:`torch.save` (pickle), so it must pickle: its class
importable by module path (defined at module level in a module, not in a function or a notebook cell), and no
lambdas, open files or other unpicklable attributes. A model that does not pickle can run under torchrun, where
each rank builds (or loads from a checkpoint path) its own. The initial state, the knobs and each generator's
state go with it; a noisy run needs a CUDA ``torch.Generator`` for every row, and each one ends where the
one-GPU run would leave it. ``v_ext`` and ``kbt_field`` are checked in the calling process (before any worker
starts) and go once, whole, on the CPU in the run's dtype with their float64 sums (:func:`whole_fields`); under
torchrun every rank holds them already. A split box's ranks each move only their slab of them to their GPU; a
block of rows runs them as one SpeedUpSPDE batch does. Each worker runs with TF32 off, as the calling process
does (:func:`aipf.rollout.speedup.tf32_off`), and records the settings it ran with (:func:`tf32_state`,
``info["tf32_workers"]``). A per-row ``noise["kBT_noise"]`` reaches each block cut to its rows.

**How the frames come back.** The workers write their parts of the saved frames (each its modes of a box, or
its rows) into one file in the temporary directory (:mod:`tempfile`, so ``TMPDIR``), which the call maps and
returns: one copy of the trajectory, held as file pages (which the system can write out under memory pressure)
rather than as private memory, its name removed before the call returns. A box of ``880^3`` cells holds about
5.5 GB per saved frame (two species, complex64 half spectrum), so ``save_every`` decides how large that is;
the call checks the free space first. Under torchrun rank 0 gathers the frames instead, one saved frame at a
time: a split box's modes over the GPUs (only rank 0 holds the whole frame), a batch's rows over a CPU (gloo)
group of the ranks, after every block is done. That group waits up to :data:`ROWS_WAIT_S` for the slowest block,
so a rank whose block is shorter (or that has none, ``B < n_gpus``) never sits in a collective of the default
group, whose timeout (ten minutes by default) would abort the run; under torchrun the generators of every row end,
on every rank, where the one-GPU run would leave them. The workers of a split box meet through a file store in
the frames' directory."""
from __future__ import annotations

import contextlib
import io
import math
import numbers
import os
import shutil
import tempfile
from datetime import timedelta
from typing import List, Optional, Sequence

import torch
import torch.distributed as dist

from aipf.solve.declare import UNDECLARED

from .distributed import DEFAULT_TIMEOUT_S, SlabGroup
from .distributed_rows import row_blocks

__all__ = ["run_split", "slab_options", "saved_count", "whole_fields"]

#: SpeedUpSPDE's keywords the slab loop takes as they are.
_SLAB_KNOBS = ("kB", "m_stab", "state_proj", "state_clamp", "domain", "mass_restore", "clamp_rho", "noise",
               "depth", "bound_margin", "refresh_every")

#: How long, in seconds, a rank of a batch split by rows under torchrun waits for the others once its own block is
#: done (or when it has none): as long as the slowest block runs, so far longer than a collective's timeout.
ROWS_WAIT_S = 7 * 24 * 3600.0

#: What an undeclared knob travels as (the marker is compared by identity, which pickling does not keep).
_UNDECLARED_TAG = ("aipf.solve.declare", "UNDECLARED")


def saved_count(n_steps: int, save_every: int) -> int:
    """Frames a run saves: the initial state, every ``save_every``-th step and the last one."""
    n_steps, save_every = int(n_steps), int(save_every)
    return 1 + n_steps // save_every + (1 if n_steps % save_every else 0)


def slab_options(knobs: dict, model=None):
    """The slab loop's keywords and ``cell_fn`` from SpeedUpSPDE's, refusing what a box split into slabs does
    not run: the options below, and (given ``model``) a model whose drift the fused right-hand side is not
    (:func:`aipf.rollout.speedup.fused_form_refusal`)."""
    if model is not None:
        from ..speedup import fused_form_refusal
        why = fused_form_refusal(model)
        if why is not None:
            raise NotImplementedError(
                f"a box split over GPUs (or cell_chunk) runs SpeedUpSPDE's fused right-hand side, which is not "
                f"{type(model).__name__}'s drift ({why}); run it on one GPU unchunked, or split a batch of boxes")
    from ..speedup import one_gpu_options_given
    given = one_gpu_options_given(knobs)
    if given:
        raise NotImplementedError(f"{', '.join(given)}: not for a box split over GPUs (or chunked)")
    if knobs["rhs"] == "model":
        raise NotImplementedError(
            "rhs='model' calls the model's forward on the whole grid; a box split over GPUs (or cell_chunk) runs "
            "the fused right-hand side: use rhs='auto' or 'fused'")
    if knobs["graph"] is True:
        raise NotImplementedError("graph=True: a box split over GPUs (or chunked) captures its steps up to the state "
                                  "projection where it can (graph='auto': on CUDA, an unchunked box); use graph='auto' "
                                  "or False")
    if knobs["bound_eig"] == "batched" or knobs["eig_method"] != "auto":
        raise NotImplementedError(
            "a box split over GPUs (or chunked) takes neither bound_eig='batched' nor an eig_method, whatever m_stab "
            "is: it refreshes m_stab='bound' with rollout_imex's exact eigenvalues (bound_eig='exact'); leave "
            "bound_eig and eig_method at 'auto'")
    if knobs["cell_fn"] == "compile":
        raise NotImplementedError("cell_fn='compile' is single-GPU only; use 'auto', 'kernel' or 'model'")
    options = {k: knobs[k] for k in _SLAB_KNOBS}
    noise = options["noise"]
    if noise is not None:
        noise = dict(noise)
        k = noise["kBT_noise"]
        if isinstance(k, torch.Tensor):
            k = k.detach().reshape(-1).tolist()
        if isinstance(k, (list, tuple)):
            if len(k) != 1:
                raise ValueError(f"noise['kBT_noise'] has {len(k)} entries for one box")
            k = k[0]
        noise["kBT_noise"] = float(k)
        options["noise"] = noise
    return options, knobs["cell_fn"]


def whole_fields(engine) -> Optional[dict]:
    """The fields a split run reads, ``None`` without any: ``{"kbt": (*grid) or None, "v": (n, *grid) or None,
    "checksum": {"kbt": float, "v": float}}``, the engine's checked fields (whole, in the run's real dtype) with
    each given field's float64 sum, which the ranks compare before their first collective."""
    kbt, V = engine._field_inputs
    if kbt is None and V is None:
        return None
    return {"kbt": kbt, "v": V,
            "checksum": {k: float(t.sum(dtype=torch.float64)) for k, t in (("kbt", kbt), ("v", V)) if t is not None}}


def _encode(d: dict) -> dict:
    return {k: (_UNDECLARED_TAG if v is UNDECLARED else v) for k, v in d.items()}


def _decode(d: dict) -> dict:
    return {k: (UNDECLARED if isinstance(v, tuple) and v == _UNDECLARED_TAG else v) for k, v in d.items()}


def _per_row(value, B: int, name: str) -> List[float]:
    from ..speedup import _per_row as per_row
    return per_row(value, B, name)


def _box_rows(boxes, B: int) -> List[torch.Tensor]:
    if isinstance(boxes, torch.Tensor):
        rows = [boxes[b] for b in range(B)] if boxes.dim() == 2 else [boxes] * B
    else:
        rows = [torch.as_tensor(b) for b in boxes]
    if len(rows) != B:
        raise ValueError(f"boxes has {len(rows)} rows for a batch of {B}")
    return rows


def _noisy(noise, B: int) -> bool:
    """Whether the run draws noise, with SpeedUpSPDE's refusal of a batch that mixes zero and nonzero
    amplitudes."""
    if noise is None:
        return False
    amp = [k * float(noise["noise_scale"]) for k in _per_row(noise["kBT_noise"], B, "noise['kBT_noise']")]
    zero = [a == 0.0 for a in amp]
    if all(zero):
        return False
    if any(zero):
        raise ValueError(
            "SpeedUpSPDE: some rows have zero noise amplitude (kBT_noise * noise_scale = 0) and others not; "
            "rollout_imex runs those rows deterministically, so give them a batch of their own")
    return True


def _check_generators(generators: Sequence, noisy: bool, B: int, device_type: str = "cuda") -> None:
    if not noisy:
        return
    if any(g is None for g in generators):
        raise ValueError(
            "a noisy run on several GPUs needs a torch.Generator for every row (each GPU rebuilds its rows' "
            "streams from their states; the default generator of one GPU is not another's)")
    if len({id(g) for g in generators}) < B:
        raise ValueError(
            "a noisy batch needs a different torch.Generator in every row: rows sharing one would draw from it "
            "in turn, not see the stream rollout_imex gives each of them")
    if any(g.device.type != device_type for g in generators):
        raise ValueError(f"a noisy run on {device_type} draws with {device_type} generators; got a generator on "
                         f"{sorted({g.device.type for g in generators})}")


def _rank_device() -> torch.device:
    """This rank's device under torchrun: ``cuda:<local rank>`` (the current device where torch cannot tell the
    local rank); the CPU in a gloo group, which runs the same code on the CPU (for tests)."""
    if dist.get_backend() == "gloo":
        return torch.device("cpu")
    local = getattr(dist, "get_node_local_rank", None)
    if local is not None:
        return torch.device("cuda", int(local(fallback_rank=torch.cuda.current_device())))
    return torch.device("cuda", torch.cuda.current_device())


def _slab(model, h0, box, T, dt, n_steps, save_every, generator, options, cell_fn, cell_chunk, *, group, device,
          frames, precision, fields, graph="auto"):
    from .speedup_slab import rollout_speedup_slab
    stats: dict = {}
    out = rollout_speedup_slab(model, h0, box, T, dt, n_steps, save_every=save_every, generator=generator,
                               cell_fn=cell_fn, precision=precision, cell_chunk=cell_chunk, group=group,
                               device=device, frames=frames, fields=fields, stats=stats, graph=graph, **options)
    return out, stats


def _block_knobs(knobs: dict, B: int, lo: int, hi: int) -> dict:
    """The knobs of the block of rows ``[lo, hi)`` of a batch of ``B``: a per-row ``noise["kBT_noise"]`` (one entry
    per row) cut to the block's rows, everything else as it is."""
    noise = knobs["noise"]
    if noise is None:
        return knobs
    k = noise["kBT_noise"]
    if isinstance(k, numbers.Real) or (isinstance(k, torch.Tensor) and k.dim() == 0):
        return knobs
    return {**knobs, "noise": {**noise, "kBT_noise": _per_row(k, B, "noise['kBT_noise']")[lo:hi]}}


def _block_engine(model, knobs: dict, fields: Optional[dict], B: int, lo: int, hi: int):
    """The engine of the block of rows ``[lo, hi)`` of a batch of ``B``."""
    from ..speedup import SpeedUpSPDE
    f = fields or {}
    # a block of rows runs whole, with the fields of every row
    return SpeedUpSPDE(model, cell_chunk=None, kbt_field=f.get("kbt"), v_ext=f.get("v"),
                       **_block_knobs(knobs, B, lo, hi))


# -----------------------------------------------------------------------------------------------------------
# the entry SpeedUpSPDE.run calls
# -----------------------------------------------------------------------------------------------------------

def run_split(engine, rho_hat0: torch.Tensor, boxes, T, dt, n_steps: int, *, save_every: int,
              generators: Optional[Sequence[Optional[torch.Generator]]], chunk=None) -> Optional[torch.Tensor]:
    """``engine.run`` with ``engine.n_gpus > 1``, or with one GPU and a chunked box (``chunk``: the engine's
    ``(cell_chunk, record)`` for this run; with several GPUs each launch resolves it for its own devices);
    returns ``(n_saved, B, n, ...)`` on the CPU (``None`` on the ranks other than 0 under torchrun) and fills
    ``engine.info``."""
    P = int(engine.n_gpus)
    B = int(rho_hat0.shape[0])
    n_steps, save_every = int(n_steps), int(save_every)
    if n_steps < 0 or save_every < 1:
        raise ValueError(f"n_steps must be >= 0 and save_every >= 1, got {n_steps} and {save_every}")
    box_rows = _box_rows(boxes, B)
    Ts, dts = _per_row(T, B, "T"), _per_row(dt, B, "dt")
    gens = [None] * B if generators is None else list(generators)
    if len(gens) != B:
        raise ValueError(f"generators has {len(gens)} entries for a batch of {B} rows")
    knobs = dict(engine._knobs)
    noisy = _noisy(knobs["noise"], B)
    fields = whole_fields(engine)
    if B == 1:
        options, cell_fn = slab_options(knobs, engine.model)
        mode = "box"
    elif engine.cell_chunk is not None and engine.cell_chunk != "auto":
        raise ValueError(f"cell_chunk bounds the per-cell memory of one box split into slabs; a batch of {B} "
                         f"boxes runs each block of rows as one SpeedUpSPDE batch (leave cell_chunk at 'auto' "
                         f"or None)")
    else:
        options, cell_fn, mode = None, None, "rows"
    base = {"engine": "SpeedUpSPDE", "B": B, "n_gpus": P, "split": mode, "fields": engine._field_names}
    if P == 1:                                                   # one chunked box, this process
        cell_chunk, record = chunk
        dev = rho_hat0.device
        # the state's device current, as in the engine: Triton kernels and the default generator act on it
        with (torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()):
            out, stats = _slab(engine.model, rho_hat0, box_rows[0], Ts[0], dts[0], n_steps, save_every, gens[0],
                               options, cell_fn, cell_chunk, group=SlabGroup(alone=True), device=dev,
                               frames="rank0", precision=knobs["precision"], fields=fields, graph=knobs["graph"])
        engine.info = {**stats, **base, **record, "launch": "this process", "rhs": "fused",
                       "graph": stats.get("graph", False)}
        return out.unsqueeze(1)
    if dist.is_available() and not dist.is_initialized() and dist.is_torchelastic_launched():
        from .distributed import init_slab_group
        init_slab_group()                       # started by torchrun: join its processes
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        if world != P:
            raise ValueError(f"n_gpus={P} inside a torch.distributed group of {world} processes: every process "
                             f"of the group takes part, so n_gpus must be {world} (or 1 for a run of its own "
                             f"on each process)")
        _check_generators(gens, noisy, B, _rank_device().type)
        cell_chunk, record = engine._resolve_cell_chunk(rho_hat0, [_rank_device()])
        return _under_torchrun(engine, mode, rho_hat0, box_rows, Ts, dts, n_steps, save_every, gens, options,
                               cell_fn, cell_chunk, fields, {**base, **record})
    _check_generators(gens, noisy, B)
    have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    cell_chunk, record = engine._resolve_cell_chunk(
        rho_hat0, [torch.device("cuda", i) for i in range(P)] if have >= P else [torch.device("cpu")])
    # a silent run draws nothing, so its generators (of whatever device) stay where they are
    return _spawned(engine, mode, rho_hat0, box_rows, Ts, dts, n_steps, save_every, gens if noisy else [None] * B,
                    options, cell_fn, cell_chunk, fields, {**base, **record})


# -----------------------------------------------------------------------------------------------------------
# under torchrun
# -----------------------------------------------------------------------------------------------------------

def _under_torchrun(engine, mode, rho_hat0, box_rows, Ts, dts, n_steps, save_every, gens, options, cell_fn,
                    cell_chunk, fields, base):
    dev = _rank_device()
    group = SlabGroup(device=dev)
    with (torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()):
        if mode == "box":
            out, stats = _slab(engine.model, rho_hat0, box_rows[0], Ts[0], dts[0], n_steps, save_every, gens[0],
                               options, cell_fn, cell_chunk, group=group, device=dev, frames="rank0",
                               precision=engine._knobs["precision"], fields=fields, graph=engine._knobs["graph"])
            engine.info = {**stats, **base, "launch": "torchrun", "rhs": "fused", "graph": stats.get("graph", False)}
            return None if out is None else out.unsqueeze(1)
        return _rows_under_torchrun(engine, rho_hat0, box_rows, Ts, dts, n_steps, save_every, gens, fields, base,
                                    dev, group.rank, group.size)


def _rows_under_torchrun(engine, rho_hat0, box_rows, Ts, dts, n_steps, save_every, gens, fields, base, dev,
                         rank: int, P: int):
    """A batch split by rows under torchrun. The ranks meet only in a CPU (gloo) group of their own with a timeout
    of :data:`ROWS_WAIT_S`: a rank whose block is done, or that has none, waits there for the slowest block, which
    in the default group would run into its timeout (and an NCCL group's watchdog would abort the run). A failure
    on one rank is reported to the others at that meeting. Then every rank sets its generators of the other
    ranks' rows to where those ended, and rank 0 collects the frames one saved frame at a time on the CPU, so no
    GPU holds more than its own block."""
    B = int(rho_hat0.shape[0])
    lo, hi = row_blocks(B, P)[rank]
    pg = dist.new_group(backend="gloo", timeout=timedelta(seconds=ROWS_WAIT_S))
    try:
        rows = SlabGroup(group=pg, device=torch.device("cpu"))
        mine, info = None, None
        with rows.guard():
            if hi > lo:
                eng = _block_engine(engine.model, engine._knobs, fields, B, lo, hi)
                mine = eng.run(rho_hat0[lo:hi].to(dev), torch.stack([b for b in box_rows[lo:hi]]), Ts[lo:hi],
                               dts[lo:hi], n_steps, save_every=save_every, generators=gens[lo:hi])
                info = eng.info
        states = [(lo + i, _state_bytes(g)) for i, g in enumerate(gens[lo:hi]) if g is not None]
        metas = rows.all_gather_objects((lo, hi, _plain(info), states))
        for r_lo, r_hi, _, r_states in metas:
            if (r_lo, r_hi) != (lo, hi):
                for row, state in r_states:
                    gens[row].set_state(_state_tensor(state))
        out = None
        if rank == 0:
            out = torch.empty((saved_count(n_steps, save_every), B, *rho_hat0.shape[1:]), dtype=rho_hat0.dtype)
        for s in range(saved_count(n_steps, save_every)):
            parts = rows.gather_objects(None if mine is None else mine[s].cpu(), dst=0)
            if parts is not None:
                for (r_lo, r_hi, _, _), part in zip(metas, parts):
                    if part is not None:
                        out[s, r_lo:r_hi].copy_(part)
    finally:
        dist.destroy_process_group(pg)
    ranks = [m[2] for m in metas]
    engine.info = {**base, "launch": "torchrun", "ranks": ranks, "loop_seconds": _slowest(ranks)}
    return out


# -----------------------------------------------------------------------------------------------------------
# spawned workers
# -----------------------------------------------------------------------------------------------------------

def _model_bytes(model) -> bytes:
    buf = io.BytesIO()
    try:
        torch.save(model, buf)
    except Exception as exc:
        raise ValueError(
            f"n_gpus > 1 sends the model to its worker processes with torch.save, which failed "
            f"({type(exc).__name__}: {exc}). The model must pickle: its class importable by module path (defined "
            f"at module level, not in a function or a notebook cell) and no lambdas or open handles among its "
            f"attributes. A model that cannot be pickled runs under torchrun, where each rank builds its own "
            f"(from a checkpoint path, say)") from exc
    return buf.getvalue()


def _frames_file(nbytes: int) -> str:
    """A file of ``nbytes`` in a new directory under the temporary directory (:mod:`tempfile`: ``TMPDIR``),
    which the workers map and write their frames into; refused when that file system has not the room."""
    where = tempfile.mkdtemp(prefix="aipf_frames_")
    free = shutil.disk_usage(where).free
    if nbytes > free:
        os.rmdir(where)
        raise RuntimeError(
            f"the saved frames need {nbytes / 1e9:.1f} GB and the temporary directory {where} has "
            f"{free / 1e9:.1f} GB free: save fewer frames (save_every), point TMPDIR at a larger file system, or "
            f"run under torchrun, where rank 0 gathers the frames")
    path = os.path.join(where, "frames.bin")
    with open(path, "wb") as f:
        f.truncate(nbytes)
    return path


def _map_frames(path: str, shape, dtype, shared: bool) -> torch.Tensor:
    return torch.from_file(path, shared=shared, size=math.prod(shape), dtype=dtype).view(shape)


def _spawned(engine, mode, rho_hat0, box_rows, Ts, dts, n_steps, save_every, gens, options, cell_fn, cell_chunk,
             fields, base):
    import torch.multiprocessing as mp
    P = int(engine.n_gpus)
    model_bytes = _model_bytes(engine.model)
    have = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if have < P:
        raise RuntimeError(f"n_gpus={P} starts one process per GPU on this node; {have} CUDA GPUs are visible")
    B = int(rho_hat0.shape[0])
    shape = (saved_count(n_steps, save_every), B, *rho_hat0.shape[1:])
    dtype = rho_hat0.dtype
    path = _frames_file(math.prod(shape) * torch.empty((), dtype=dtype).element_size())
    payload = {
        "mode": mode, "model": model_bytes, "knobs": _encode(engine._knobs),
        "options": None if options is None else _encode(options), "cell_fn": cell_fn,
        "cell_chunk": cell_chunk, "h0": rho_hat0.detach().to("cpu"),
        "boxes": [b.detach().to("cpu") for b in box_rows], "Ts": Ts, "dts": dts, "n_steps": n_steps,
        "save_every": save_every,
        "gens": [None if g is None else _state_bytes(g) for g in gens],
        "frames": (path, shape, dtype),
        # the whole fields once, on the CPU (each worker moves only what it reads to its GPU)
        "fields": None if fields is None else {
            "kbt": None if fields["kbt"] is None else fields["kbt"].detach().to("cpu"),
            "v": None if fields["v"] is None else fields["v"].detach().to("cpu"),
            "checksum": dict(fields["checksum"])},
    }
    queue = mp.get_context("spawn").SimpleQueue()
    msgs = {}

    def drain():
        while not queue.empty():
            rank, msg = queue.get()
            msgs[rank] = msg
    try:
        # the workers meet through a file store in the frames' own new directory: no port to race for
        init = "file://" + os.path.join(os.path.dirname(path), "rendezvous")
        ctx = mp.start_processes(_worker, args=(P, init, payload, queue), nprocs=P, join=False,
                                 start_method="spawn")
        try:
            while not ctx.join(timeout=0.5):
                drain()
        except mp.ProcessRaisedException as exc:
            raise RuntimeError(f"n_gpus={P}: a worker process failed:\n{exc}") from None
        drain()
        # a private map of the file the workers wrote; the file's name is removed at once, its pages stay
        # until the returned tensor is freed (in the page cache, not as private memory)
        out = _map_frames(path, shape, dtype, shared=False)
    finally:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)
    for rank in sorted(msgs):
        for row, state in msgs[rank]["gens"]:
            gens[row].set_state(_state_tensor(state))
    workers = {"tf32_workers": [msgs[r]["tf32"] for r in sorted(msgs)]}
    if mode == "box":
        engine.info = {**msgs[0]["info"], **base, **workers, "launch": "spawn", "rhs": "fused",
                       "graph": msgs[0]["info"].get("graph", False)}
    else:
        ranks = [msgs[r]["info"] for r in sorted(msgs)]
        engine.info = {**base, **workers, "launch": "spawn", "ranks": ranks, "loop_seconds": _slowest(ranks)}
    return out


def tf32_state() -> dict:
    """TF32 as this process has it set now: torch's newer settings by name (``torch.backends.fp32_precision`` and
    its children, torch 2.9 and later), else ``"precision"`` (the float32 matrix-product precision), ``"matmul"``
    and ``"cudnn"`` (``torch.backends.cuda.matmul.allow_tf32``, ``torch.backends.cudnn.allow_tf32``). A spawned
    worker records it inside its run (``info["tf32_workers"]``)."""
    from ..speedup import _fp32_precision_settings
    settings = _fp32_precision_settings()
    if settings:
        return {name: obj.fp32_precision for name, obj in settings.items()}
    return {"precision": torch.get_float32_matmul_precision(), "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn": bool(torch.backends.cudnn.allow_tf32)}


def _slowest(ranks) -> Optional[float]:
    """The longest stepping loop of the ranks that ran rows (``None`` where no rank reports one): a batch split
    by rows is done when its slowest block is."""
    loops = [r["loop_seconds"] for r in ranks or () if r and r.get("loop_seconds") is not None]
    return max(loops) if loops else None


def _state_bytes(g: torch.Generator) -> bytes:
    # plain bytes: a tensor on the result queue would be shared through a handle that dies with its worker
    return g.get_state().numpy().tobytes()


def _state_tensor(state: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(state), dtype=torch.uint8)


def _plain(obj):
    """``obj`` with every tensor replaced by its value as Python numbers (lists), for the result queue."""
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_plain(v) for v in obj)
    return obj


def _generator(state, dev: torch.device) -> Optional[torch.Generator]:
    if state is None:
        return None
    g = torch.Generator(device=dev)
    g.set_state(_state_tensor(state))
    return g


def _modes_slice(h0: torch.Tensor, ndim: int, P: int, rank: int):
    """This rank's part of the second spectral axis (the slab layout of :class:`.distributed.SlabOps`: ``y`` in
    three dimensions, the half axis in two)."""
    from .distributed import _starts, split_sizes
    second = int(h0.shape[-2]) if ndim == 3 else int(h0.shape[-1])
    sizes = split_sizes(second, P)
    y0 = _starts(sizes)[rank]
    return y0, y0 + sizes[rank]


def _worker(rank: int, P: int, init: str, payload: dict, queue) -> None:
    from ..speedup import tf32_off
    with tf32_off():            # as in the calling process: no TF32 in this worker's products
        _work(rank, P, init, payload, queue, tf32_state())


def _work(rank: int, P: int, init: str, payload: dict, queue, tf32: dict) -> None:
    out = _map_frames(*payload["frames"], shared=True)
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    try:
        model = torch.load(io.BytesIO(payload["model"]), map_location=dev, weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"the worker on {dev} could not rebuild the model ({type(exc).__name__}: {exc}); its class must be "
            f"importable by module path in a fresh process") from exc
    knobs = _decode(payload["knobs"])
    gens = payload["gens"]
    if payload["mode"] == "rows":
        lo, hi = row_blocks(len(payload["boxes"]), P)[rank]
        msg = {"info": None, "gens": []}
        if hi > lo:
            mine = [_generator(s, dev) for s in gens[lo:hi]]
            eng = _block_engine(model, knobs, payload["fields"], len(payload["boxes"]), lo, hi)
            frames = eng.run(payload["h0"][lo:hi].to(dev), torch.stack(payload["boxes"][lo:hi]),
                             payload["Ts"][lo:hi], payload["dts"][lo:hi], payload["n_steps"],
                             save_every=payload["save_every"], generators=mine)
            out[:, lo:hi].copy_(frames)
            msg = {"info": eng.info, "gens": [(lo + i, _state_bytes(g)) for i, g in enumerate(mine) if g is not None]}
        queue.put((rank, _plain({**msg, "tf32": tf32})))
        return
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=P,
                            device_id=dev, timeout=timedelta(seconds=DEFAULT_TIMEOUT_S))
    try:
        g = _generator(gens[0], dev)
        h0 = payload["h0"]
        frames, stats = _slab(model, h0, payload["boxes"][0], payload["Ts"][0], payload["dts"][0],
                              payload["n_steps"], payload["save_every"], g, _decode(payload["options"]),
                              payload["cell_fn"], payload["cell_chunk"], group=SlabGroup(device=dev), device=dev,
                              frames="local", precision=knobs["precision"], fields=payload["fields"],
                              graph=knobs["graph"])
        ndim = h0.dim() - 2
        y0, y1 = _modes_slice(h0, ndim, P, rank)
        if ndim == 3:
            out[:, 0, :, :, y0:y1, :].copy_(frames)
        else:
            out[:, 0, :, :, y0:y1].copy_(frames)
        queue.put((rank, _plain({"info": stats if rank == 0 else None, "tf32": tf32,
                                 "gens": [(0, _state_bytes(g))] if (rank == 0 and g is not None) else []})))
    finally:
        dist.destroy_process_group()
