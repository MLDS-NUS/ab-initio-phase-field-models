"""Independent rows of a diagnostic stage (one temperature, one pressure) spread over processes.

The stages loop over temperatures and pressures whose results do not depend on each other. With
``workers > 1`` the first row runs in this process, exactly where the serial loop runs it, and the
rest run in spawned worker processes; the results come back in the serial order. The workers start
with one OpenMP and BLAS thread (:func:`aipf.site.child_threads`, set while the rows are handed to the
pool, which starts its processes then) and one torch thread. Every row evaluates the same kernels on
the same inputs as the serial loop, so a run with workers equals, bit for bit, the serial run under
one thread (``OMP_NUM_THREADS=1`` before the process starts); this process runs its row on one torch
thread too. A multi-threaded serial run may differ from both in the last bit, where a matrix product
splits its sums over threads.

Each worker evaluates its first row once and discards the result before the rows it returns. On
some devices the first autograd Hessian of a fresh process rounds its last bit differently from every
later one; the serial loop meets that first evaluation only in its first row, which the calling
process keeps, so the workers start warm.

The worker count is ``aipf diagnose --workers N``, else the site fact ``diagnose_workers``
(``AIPF_DIAGNOSE_WORKERS``, or ``diagnose_workers`` under ``[site]`` in ``aipf.toml``), else 1, the
serial loop. Workers cost one process start and one copy of the model each, a few seconds; they pay
off on the stages that solve hundreds of isobars (``phase_diagram``, ``stability_map``, ``dome``)."""
from __future__ import annotations

import pickle
import warnings
from typing import Any, Callable, Iterator, Optional, Sequence

#: The site fact read when no worker count is passed (:mod:`aipf.site`).
WORKERS_FACT = "diagnose_workers"

_payload: Any = None
_warm: set = set()


def worker_count(workers: Optional[int] = None) -> int:
    """``workers`` when given, else the site fact ``diagnose_workers``, else 1; refuses anything below 1.

    A fact that is not an integer raises :class:`aipf.site.MissingSiteFact`, naming its variable."""
    if workers is None:
        from aipf import site

        workers = site.fact(WORKERS_FACT)
        if workers is None:
            return 1
    workers = int(workers)
    if workers < 1:
        raise ValueError(f"the worker count is at least 1 (1 is the serial loop); got {workers}")
    return workers


def _init(payload_bytes: bytes) -> None:
    import torch

    torch.set_num_threads(1)
    global _payload
    _payload = pickle.loads(payload_bytes)
    _warm.clear()


def _call(job) -> Any:
    fn, warm, task = job
    key = (fn.__module__, fn.__qualname__)
    if key not in _warm:
        (warm or fn)(_payload, task)
        _warm.add(key)
    return fn(_payload, task)


def iter_rows(fn: Callable[[Any, Any], Any], payload: Any, tasks: Sequence[Any], *,
              workers: int, warm: Optional[Callable[[Any, Any], Any]] = None) -> Iterator[Any]:
    """``fn(payload, task)`` for each task, yielded in the order of ``tasks`` as soon as each is done.

    ``fn``, ``warm``: module-level functions (a spawned process imports them by name).
    ``payload``: what every row reads (the model, the manifolds, the declared values), pickled once
    per worker. ``tasks``: one entry per row. ``workers``: 1 runs the plain loop here.
    ``warm``: the throwaway evaluation a worker runs before its first row; ``None`` runs that row
    once more. A payload that cannot be pickled runs the plain loop, with a warning.

    This process changes its thread settings only inside the iterator, never across a ``yield``: torch
    runs on one thread while this process evaluates the first row, and the thread variables are set
    while the rows are handed to the pool; the code that reads the rows runs under the caller's own
    settings. The pool is told to shut down once it has the rows, so its processes leave when the last
    row is done, even if the caller never finishes or closes the iterator. A row that raises cancels
    the rows not yet started before the exception reaches the caller; so does closing the iterator
    early (both wait for the rows already running)."""
    tasks = list(tasks)
    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield fn(payload, task)
        return
    try:
        payload_bytes = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as refused:  # an unpicklable model part: the serial loop gives the same rows
        warnings.warn(f"the diagnosis runs serially: its model cannot be sent to a worker "
                      f"process ({type(refused).__name__}: {refused})")
        for task in tasks:
            yield fn(payload, task)
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, wait

    import torch

    from aipf.site import child_threads

    rest = tasks[1:]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        first = fn(payload, tasks[0])
    finally:
        torch.set_num_threads(threads)
    yield first
    futures = []
    # The pool starts a process for a submitted row until it has its count, so every process starts
    # while the variables are set; the shutdown lets the rows already submitted finish.
    with child_threads(1):
        pool = ProcessPoolExecutor(max_workers=min(int(workers), len(rest)),
                                   mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init, initargs=(payload_bytes,))
        try:
            for task in rest:
                futures.append(pool.submit(_call, (fn, warm, task)))
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=False)
    try:
        for future in futures:
            yield future.result()
    finally:  # the rows not started are dropped; the ones running are waited for
        for future in futures:
            future.cancel()
        wait(futures)


def map_rows(fn: Callable[[Any, Any], Any], payload: Any, tasks: Sequence[Any], *,
             workers: int, warm: Optional[Callable[[Any, Any], Any]] = None) -> list:
    """``[fn(payload, task) for task in tasks]``, in that order, over ``workers`` processes
    (:func:`iter_rows`, collected)."""
    return list(iter_rows(fn, payload, tasks, workers=workers, warm=warm))
