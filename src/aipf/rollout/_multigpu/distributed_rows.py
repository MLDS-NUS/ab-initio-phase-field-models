"""Many independent trajectories over several processes: the rows are split across the ranks, one GPU each.

Rows (initial states with their own box, temperature and seed) do not interact, so ``P`` processes run ``P``
times as many rows in the same time. :func:`run_rows` hands rank ``r`` a contiguous block of the rows
(:func:`row_blocks`), calls ``run_block`` on the block, and gathers the results on rank 0 in row order.
``run_block`` steps a whole block at once (SpeedUpSPDE, a batch of the block's rows).

A row carries everything its trajectory depends on (its seed included), so its result does not depend on which
rank runs it: it is what ``run_block`` gives for the same block in one process (for SpeedUpSPDE, the same rows
batched together on one GPU of the same kind), up to the last bits a GPU run can take from what ran before it
in its process."""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

from .distributed import SlabGroup, split_sizes, _starts

__all__ = ["row_blocks", "run_rows"]


def row_blocks(n_rows: int, P: int) -> List[Tuple[int, int]]:
    """``[start, stop)`` of each rank's rows: contiguous, balanced, the first ``n_rows % P`` ranks one more;
    ranks beyond ``n_rows`` get none."""
    if n_rows < P:
        sizes = [1] * n_rows + [0] * (P - n_rows)
    else:
        sizes = split_sizes(n_rows, P)
    return [(s, s + n) for s, n in zip(_starts(sizes), sizes)]


def run_rows(rows: Sequence, run_block: Callable[[Sequence], list], *,
             group: Optional[SlabGroup] = None, gather: bool = True) -> Optional[list]:
    """``run_block`` on this rank's block of ``rows`` (every rank passes the same ``rows``); with ``gather``
    the results of all rows in row order on rank 0 and ``None`` elsewhere, else this rank's own list."""
    group = group if group is not None else SlabGroup()
    lo, hi = row_blocks(len(rows), group.size)[group.rank]
    with group.guard():                  # a failed row is reported to the other ranks at the gather
        mine = list(run_block(rows[lo:hi])) if hi > lo else []
        if len(mine) != hi - lo:
            raise ValueError(f"run_block returned {len(mine)} results for {hi - lo} rows")
    if not gather:
        return mine
    parts = group.gather_objects(mine, dst=0)
    if group.rank != 0:
        return None
    return [r for part in parts for r in part]
