"""What each process of a ``torchrun`` launch runs for :mod:`tests.unit.test_rollout_speedup_n_gpus` (two gloo
processes on the CPU): :func:`aipf.rollout.speedup.rollout_speedup` with ``n_gpus=2`` joins the launch's processes
itself (no process group is initialised before the call), splits one box over them, and splits a noisy batch of
three boxes (one noise amplitude per row) by rows. Rank 0 compares both with one process; every rank saves what it
measured to ``<out>/rank<r>.pt``. Usage: ``torchrun --nproc_per_node=2 tests/torchrun_check.py <out>``."""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist

import dist_checks


def main(out: str) -> None:
    from aipf.rollout._multigpu.distributed_rows import row_blocks
    from aipf.rollout.speedup import SpeedUpSPDE, rollout_speedup
    torch.set_num_threads(1)
    model, h0, box, T, kw = dist_checks.hhe_case(torch.device("cpu"), grid=(6, 6, 6))
    se = kw.pop("save_every")
    res = {"initialised_before": dist.is_initialized()}
    with dist_checks.shared_hessian():
        info = {}
        split = rollout_speedup(model, h0, box, T, 5e-3, 3, save_every=se, generator=torch.Generator().manual_seed(3),
                                n_gpus=2, info=info, **kw)
        rank, P = dist.get_rank(), dist.get_world_size()
        res.update(rank=rank, world=P, box_launch=info.get("launch"), box_split=info.get("split"),
                   box_is_none=split is None)
        B, Ts = 3, [T, 0.98 * T, 1.02 * T]
        hb, boxes = torch.cat([h0] * B), torch.stack([box] * B)
        noise = dict(kw["noise"], kBT_noise=[kw["kB"] * t for t in Ts])
        gens = [torch.Generator().manual_seed(20 + b) for b in range(B)]
        info = {}
        rows = rollout_speedup(model, hb, boxes, Ts, 5e-3, 3, save_every=se, generator=gens, n_gpus=2, info=info,
                               **dict(kw, noise=noise))
        res.update(rows_launch=info.get("launch"), rows_is_none=rows is None,
                   rows_loops=[r.get("loop_seconds") for r in info.get("ranks") or [] if r],
                   rows_loop=info.get("loop_seconds"))
        alone_gens = []
        if rank == 0:
            one = rollout_speedup(model, h0, box, T, 5e-3, 3, save_every=se,
                                  generator=torch.Generator().manual_seed(3), **kw)
            res["box_vs_one"] = float((split - one).abs().max() / one.abs().max())
            blocks = []
            for lo, hi in row_blocks(B, P):
                block_gens = [torch.Generator().manual_seed(20 + b) for b in range(lo, hi)]
                e = SpeedUpSPDE(model, **dict(kw, noise=dict(noise, kBT_noise=noise["kBT_noise"][lo:hi])))
                blocks.append(e.run(hb[lo:hi], boxes[lo:hi], Ts[lo:hi], 5e-3, 3, save_every=se,
                                    generators=block_gens))
                alone_gens += block_gens
            alone = torch.cat(blocks, dim=1)
            res["rows_vs_alone"] = float((rows - alone).abs().max() / alone.abs().max())
            res["rows_shape"] = tuple(rows.shape) == tuple(alone.shape)
        res["generators"] = [g.get_state() for g in gens]
        res["alone_generators"] = [g.get_state() for g in alone_gens]
    torch.save(res, os.path.join(out, f"rank{rank}.pt"))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
