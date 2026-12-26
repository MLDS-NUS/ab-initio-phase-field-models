"""The slab time loop: the semi-implicit scheme of :func:`aipf.rollout.imex.rollout_imex` on one box split over
several processes, one GPU each. Internal: :class:`aipf.rollout.SpeedUpSPDE` (``n_gpus``) calls it with its own
per-slab physics (:class:`~.speedup_slab.SpeedUpSlabPhysics`); the tests call it with a reference one.

:func:`rollout_imex_slab` takes every argument :func:`~aipf.rollout.imex.rollout_imex` takes and runs the same
step: frozen ``A = I + dt k^2 M_s H(k)``, the drift, the conserved noise, hermitianisation and the projection,
with the same ``m_stab`` sources (``"mean"``, ``"max"``, ``"bound"``, a ``stabilizer_mobility`` hook),
``refresh_every``, ``noise_eval``, ``kbt_field``, ``v_ext``, the density floor and both precisions. It is built
from :mod:`aipf.rollout.imex`'s own functions; what changes is where the data live (:mod:`.distributed`): the
state is this rank's modes, every transform is the decomposed one, and every quantity the single-process code
reads off the whole grid is reduced over the ranks:

- the mean density (the ``k = 0`` mode) is sent from the rank that holds it;
- ``m_stab="max"`` and ``"bound"`` take the largest cell over all ranks (ties to the first cell in C order, as
  ``torch.argmax``), and that cell's ``M`` is sent from its rank; ``"bound"``'s finiteness checks, ratio
  statistics and ``ratio_after`` are global; a ``stabilizer_mobility`` hook is handed the whole field;
- the projection stops when every rank's cells are admissible, and ``mass_restore="headroom"`` moves the global
  channel means (sums in float64 across ranks);
- the noise is this rank's slab of the one-process draw (:class:`~.distributed_noise.SlabNoise`).

The per-step physics is called through :class:`~.distributed_physics.SlabPhysics` (``mobility``, ``drift``,
``noise_field``); a physics may also run the whole step from the step's mobility on itself (``imex_update``, see
:func:`rollout_imex_slab`), in place of the loop's drift, noise and update.

With one process (no ``group``, or a group of one, ``split`` off) every transform is
:class:`~aipf.spectral.SpectralOps`' own and every reduction the single-process one, so the loop computes what
the single-process scheme computes with the same physics, bit for bit (``M`` is computed once per step and
shared by the drift and the noise, which reads the same values). With several processes the frames agree with
the one-process run to float32 round-off, and bit for bit where every operation computes the same sums as on the
whole grid: the decomposed transforms do wherever their one-dimensional FFTs match the whole-grid FFT's (cuFFT
on the GPUs tested), the small matrices of the frozen operator are rank 0's, and the noise is the same draw.
What reorders a sum: ``mass_restore="headroom"`` (a channel mean split over ranks), and ``cell_chunk`` (the
networks see fewer cells per call, and a GPU library may pick another kernel for that size)."""
from __future__ import annotations

import hashlib
import logging
import math
import time
import warnings
from contextlib import contextmanager, nullcontext
from typing import List, Optional

import torch

from aipf.solve.declare import UNDECLARED
from aipf.solve.noise import build_noise_filter, check_depth
from aipf.solve.precision import working_dtypes
from aipf.solve.projection import STATE_PROJ_ITERS, _bound, check_state_projection
from aipf.solve.trust_domain import TrustDomain, project_trust_domain
from aipf.spectral import (CHANNEL_LAST, CHANNEL_SECOND, MATRIX_LAST, exact_mode_indices, k_squared,
                           make_ops, model_ndim)

from .distributed import SlabGroup, SlabOps
from .distributed_noise import SlabNoise
from .distributed_physics import SlabPhysics, in_cell_batches
from ..imex import (_BOUND_WARN_R, BOUND, _cell_index, _check_bound_margin, _check_projection,
                   _check_refresh_every, _floored_eigh, _mean_mobility, _operators, _require_pair_kernel,
                   _scheme_ops, _stabilizer_hook, _STABILIZER_RTOL, _whitened_ratios, generalised_ratios,
                   local_hessian, pointwise_guard, stabilizer_mobility)
from ..noise import NOISE_EVAL_FRAC, check_noise_eval

__all__ = ["rollout_imex_slab", "FRAMES"]

_LOG = logging.getLogger(__name__)

#: Where the saved frames go: gathered whole on rank 0 (``"rank0"``), or each rank's own modes (``"local"``).
FRAMES = ("rank0", "local")


# -- the projection ----------------------------------------------------------------------------------------

def hermitianize_slab(rho_hat: torch.Tensor, ops: SlabOps, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """:func:`aipf.solve.hermitianize` on this rank's modes; written into ``out`` where it is given (the same
    values), which is returned."""
    N = math.prod(ops.grid)
    dc = ops.dc_local(rho_hat)
    if out is None:
        out = ops.rfft(ops.irfft(rho_hat * N)) / N
    else:
        torch.div(ops.rfft(ops.irfft(rho_hat * N)), N, out=out)
    return ops.set_dc(out, None if dc is None else dc.real)


def _restore_mass(rho_r, target_mean, lo, ops: SlabOps):
    """:func:`aipf.solve.projection.restore_mass` with the means over the whole grid."""
    cell = (Ellipsis,) + (None,) * ops.ndim
    d = target_mean - ops.mean_cells(rho_r)
    head = (rho_r - lo).clamp(min=0.0)
    head_mean = ops.mean_cells(head)
    tiny = torch.finfo(rho_r.dtype).tiny
    frac = (d.clamp(max=0.0) / head_mean.clamp(min=tiny)).clamp(min=-1.0)
    return rho_r + d.clamp(min=0.0)[cell] + frac[cell] * head


def _as_cells(rho_r, ndim):
    n = rho_r.shape[1]
    return rho_r.permute(*CHANNEL_LAST[ndim]).reshape(-1, n)


def _from_cells(flat, like, ndim):
    B, n, grid = like.shape[0], like.shape[1], like.shape[-ndim:]
    return flat.reshape(B, *grid, n).permute(*CHANNEL_SECOND[ndim])


def project_shift_slab(rho_hat, ops: SlabOps, *, state_proj, floor, domain, stats=None,
                       iters: int = STATE_PROJ_ITERS):
    """:func:`aipf.solve.projection.project_state_uniform_shift` on this rank's modes; a pass stops when every
    rank's cells are admissible."""
    floor = float(floor)
    if state_proj == "floor" and floor <= 0.0:
        return rho_hat
    ndim = ops.ndim
    N = math.prod(ops.grid)
    dc = ops.dc_local(rho_hat)
    for it in range(iters):
        rho_r = ops.irfft(rho_hat * N)
        if state_proj == "domain":
            flat = _as_cells(rho_r, ndim)
            proj = project_trust_domain(flat, domain)
            if ops.all_true(proj is flat):
                break
            if proj is not flat:
                rho_r = _from_cells(proj, rho_r, ndim)
        else:
            if ops.all_true((rho_r >= floor).all()):
                break
            rho_r = rho_r.clamp(min=floor)
        if stats is not None:
            stats["projection_passes"] = stats.get("projection_passes", 0) + 1
            if it == 0:
                stats["projection_steps"] = stats.get("projection_steps", 0) + 1
        rho_hat = ops.rfft(rho_r) / N
        ops.set_dc(rho_hat, dc)
    return rho_hat


def project_headroom_slab(rho_hat, ops: SlabOps, *, state_proj, floor=None, domain=None, lo=None,
                          stats=None, iters: int = STATE_PROJ_ITERS):
    """:func:`aipf.solve.project_state` (``"floor"`` or ``"domain"``) on this rank's modes, with the mass
    restored to the global channel means."""
    check_state_projection(state_proj, UNDECLARED if floor is None else floor, domain,
                           lo=UNDECLARED if lo is None else lo)
    if state_proj == "floor":
        lo_value = float(floor)
        if lo_value <= 0.0:
            return rho_hat
    else:
        lo_value = float(lo)
    ndim = ops.ndim
    N = math.prod(ops.grid)
    dc = ops.dc_values(rho_hat)
    target = dc.real
    for it in range(iters):
        rho_r = ops.irfft(rho_hat * N)
        lo_t = _bound(lo_value, rho_r, "lo", ndim)
        if state_proj == "domain":
            flat = _as_cells(rho_r, ndim)
            proj = project_trust_domain(flat, domain)
            inside = proj is flat
            if ops.all_true(inside and bool((rho_r >= lo_t).all())):
                break
            if not inside:
                rho_r = _from_cells(proj, rho_r, ndim)
            rho_r = rho_r.clamp(min=lo_t)
        else:
            if ops.all_true((rho_r >= lo_t).all()):
                break
            rho_r = rho_r.clamp(min=lo_t)
        if stats is not None:
            stats["projection_passes"] = stats.get("projection_passes", 0) + 1
            if it == 0:
                stats["projection_steps"] = stats.get("projection_steps", 0) + 1
        rho_r = _restore_mass(rho_r, target, lo_t, ops)
        rho_hat = ops.rfft(rho_r) / N
        ops.set_dc(rho_hat, dc)
    return rho_hat


def _project(rho_hat, ops, state_proj, state_clamp, domain, mass_restore, stats):
    if mass_restore == "shift":
        return project_shift_slab(rho_hat, ops, state_proj=state_proj, floor=state_clamp,
                                  domain=domain, stats=stats)
    if state_proj == "floor":
        return project_headroom_slab(rho_hat, ops, state_proj="floor", floor=state_clamp, stats=stats)
    return project_headroom_slab(rho_hat, ops, state_proj="domain", domain=domain,
                                 lo=float(state_clamp), stats=stats)


# -- the frozen mobility ---------------------------------------------------------------------------------

def _first_max(ops: SlabOps, values: torch.Tensor):
    """``(value, global C-order cell index, owning rank)`` of the largest of each rank's ``values`` (this rank's
    cells in C order), ties to the smallest index as ``torch.argmax``. Every rank gets the same answer."""
    plane = math.prod(ops.real_shape[1:])
    i = int(torch.argmax(values))
    v = values[i].to(torch.float64)
    if not ops.split or ops.group.size == 1:
        return float(v), i, 0
    rec = torch.stack([v, torch.tensor(float(ops.x0 * plane + i), dtype=torch.float64, device=v.device)])
    allv = torch.stack(ops.group.all_gather(rec.contiguous()))            # (P, 2)
    vals = allv[:, 0]
    best = vals.max()
    # NaN wins, as in torch.argmax; among equal values the first rank (smallest index) wins
    cand = torch.nonzero(torch.isnan(vals) if bool(torch.isnan(vals).any()) else vals == best)[0, 0]
    rank = int(cand)
    return float(allv[rank, 0]), int(allv[rank, 1]), rank


def _cells_of(M, n, ndim):
    return M.permute(*MATRIX_LAST[ndim]).reshape(-1, n, n)


def _max_norm(ops, M, n, ndim) -> torch.Tensor:
    """:func:`aipf.rollout.noise.max_norm_mobility` over every rank's cells."""
    cells = _cells_of(M, n, ndim)
    lam_max = in_cell_batches(lambda c: torch.linalg.eigvalsh(c)[:, -1], cells)
    if not ops.split or ops.group.size == 1:
        return cells[torch.argmax(lam_max)].clone()       # a copy: the per-cell array is not kept alive by it
    _, idx, rank = _first_max(ops, lam_max)
    plane = math.prod(ops.real_shape[1:])
    out = (cells[idx - ops.x0 * plane].clone() if ops.group.rank == rank
           else torch.empty((n, n), dtype=cells.dtype, device=cells.device))
    return ops.group.broadcast(out.contiguous(), rank)


def _global_count(ops, k: int) -> int:
    if not ops.split or ops.group.size == 1:
        return int(k)
    t = torch.tensor([int(k)], dtype=torch.int64, device=ops.group.device)
    return int(ops.group.all_reduce(t).item())


def _global_extreme(ops, t: torch.Tensor, largest: bool) -> float:
    v = (t.max() if largest else t.min()).to(torch.float64).reshape(1)
    if ops.split and ops.group.size > 1:
        import torch.distributed as dist
        v = v.to(ops.group.device)
        ops.group.all_reduce(v, dist.ReduceOp.MAX if largest else dist.ReduceOp.MIN)
    return float(v.item())


def _bound_slab(model, ops, M, rho_bar, T_t, n, ndim, margin):
    """``aipf.rollout.imex._bound_stabiliser`` over every rank's cells; ``M`` is this rank's ``M(rho)``.
    ``M(rho_bar)``, which whitens every rank's cells, is rank 0's."""
    M_bar = _from_rank0(ops, _mean_mobility(model, rho_bar, T_t, n, ndim))
    if not bool(torch.isfinite(M_bar).all()):
        raise ValueError(
            f"m_stab='bound': M(rho_bar), the mobility at the mean density {rho_bar.tolist()}, is "
            f"non-finite: {M_bar.tolist()}")
    cells = _cells_of(M, n, ndim)
    finite = torch.isfinite(cells).flatten(1).all(-1)
    bad = _global_count(ops, int((~finite).sum()))
    if bad:
        raise ValueError(
            f"m_stab='bound': the mobility is non-finite at {bad} of {math.prod(ops.grid)} cells (a "
            f"non-finite state, or a mobility undefined there); r cannot bound it")
    lam, lam_floored, V = _floored_eigh(M_bar)
    if not float(lam[-1]) > 0.0:
        raise ValueError(
            f"m_stab='bound': M(rho_bar) has no positive eigenvalue (largest {float(lam[-1])!r}): "
            f"{M_bar.tolist()}; no multiple of it bounds the cells' mobility")
    if float(lam[0]) < -_STABILIZER_RTOL * float(lam[-1]):
        raise ValueError(
            f"m_stab='bound': M(rho_bar) is indefinite, eigenvalue {float(lam[0])!r} < 0 beside "
            f"{float(lam[-1])!r} (relative tolerance {_STABILIZER_RTOL}): {M_bar.tolist()}. A mobility "
            f"is positive semi-definite, and flooring a negative eigenvalue would hide that it is not")
    ratios = in_cell_batches(lambda c: _whitened_ratios(lam_floored, V, c), cells)
    if _global_count(ops, int((~torch.isfinite(ratios)).sum())):
        raise ValueError(
            f"m_stab='bound': r, the cells' largest generalised eigenvalue against M(rho_bar), is "
            f"non-finite (max {_global_extreme(ops, ratios, True)!r})")
    r_raw, index, _ = _first_max(ops, ratios)
    r_used = max(r_raw, 1.0)
    floored = not torch.equal(lam_floored, lam)
    if floored:
        M_f = (V * lam_floored) @ V.T
        M_s = (margin * r_used * (0.5 * (M_f + M_f.T))).to(M_bar.dtype)
    else:
        M_s = (margin * r_used * M_bar.to(torch.float64)).to(M_bar.dtype)
    if not bool(torch.isfinite(M_s).all()):
        raise ValueError(
            f"m_stab='bound': M_s = {margin!r} * {r_used!r} * M(rho_bar) is non-finite in {M_bar.dtype}")
    cond = float(lam[-1] / lam[0]) if float(lam[0]) > 0.0 else float("inf")
    info = {"r_raw": r_raw, "r_used": r_used, "index": index, "ratios": ratios, "M_bar": M_bar,
            "cond": cond, "floored": floored}
    return M_s, cells, info


def _from_rank0(ops: SlabOps, t: torch.Tensor) -> torch.Tensor:
    """Rank 0's ``t`` on every rank: one frozen operator for all ranks, whatever each rank's GPU rounded."""
    if ops.split and ops.group.size > 1:
        t = ops.group.broadcast(t.contiguous(), 0)
    return t


def _frozen_mobility(physics: SlabPhysics, rho_hat, ops: SlabOps, T_t, rho_bar, n, ndim, m_stab, hook,
                     bound_margin, stabiliser_log, step: int, M=None) -> torch.Tensor:
    """``aipf.rollout.imex._frozen_mobility`` over every rank; ``M`` is this rank's ``M`` at the state when the
    caller has it."""
    model = physics.model
    N = math.prod(ops.grid)
    record = None
    if hook is not None:
        full = ops.gather_real(ops.irfft(rho_hat * N))
        M_s = _from_rank0(ops, stabilizer_mobility(hook, full, T_t))
        del full
        source = "hook"
    elif m_stab == "mean":
        M_s = _from_rank0(ops, _mean_mobility(model, rho_bar, T_t, n, ndim))
        source = "mean"
    else:
        if M is None:
            M = getattr(physics, "model_mobility", physics.mobility)(ops.irfft(rho_hat * N), T_t)
        if m_stab == BOUND:
            M_s, cells, info = _bound_slab(model, ops, M, rho_bar, T_t, n, ndim, bound_margin)
            M_s = _from_rank0(ops, M_s)
            source = "bound"
            if info["floored"] or info["r_used"] > _BOUND_WARN_R:
                _LOG.warning(
                    "m_stab='bound' after step %d: M(rho_bar) has condition number %r%s and r = %r; M_s "
                    "is %r times it, so the frozen operator damps strongly along its weak directions",
                    step, info["cond"], " (eigenvalues floored)" if info["floored"] else "",
                    info["r_raw"], bound_margin * info["r_used"])
            if stabiliser_log is not None:
                ratios = info["ratios"]
                rsum = ratios.sum().to(torch.float64).reshape(1)
                if ops.split and ops.group.size > 1:
                    ops.group.all_reduce(rsum)
                after = in_cell_batches(lambda c: generalised_ratios(M_s, c), cells)
                record = {"r_raw": info["r_raw"], "r_used": info["r_used"], "margin": bound_margin,
                          "cell": _cell_index(info["index"], ops.grid),
                          "ratio_min": _global_extreme(ops, ratios, False),
                          "ratio_mean": (float(ratios.mean()) if not ops.split
                                         else float(rsum.item()) / N),
                          "ratio_max": _global_extreme(ops, ratios, True),
                          "cond": info["cond"], "floored": info["floored"],
                          "ratio_after": _global_extreme(ops, after, True)}
        else:
            M_s = _max_norm(ops, M, n, ndim)
            source = "max"
    if stabiliser_log is not None:
        stabiliser_log.append({"step": int(step), "source": source, **(record or {})})
    return M_s


# -- the rollout --------------------------------------------------------------------------------------------

#: The keys of the ``fields`` entry of :func:`rollout_imex_slab`: field by keyword.
FIELD_KEYS = {"kbt_field": "kbt", "v_ext": "v"}


def _local_field(value, shape, ops: SlabOps, dtype, device, what):
    t = torch.as_tensor(value, dtype=dtype)
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{what} must have shape {tuple(shape)}, got {tuple(t.shape)}")
    return t, ops.local_real(t).to(device)


def _slab_of(t: torch.Tensor, shape, ops: SlabOps, dtype, device, what) -> torch.Tensor:
    """This rank's ``x`` slab of the whole field ``t``, cast to ``dtype`` and moved to ``device`` (only the slab
    moves)."""
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{what} must have shape {tuple(shape)}, got {tuple(t.shape)}")
    return ops.local_real(t).to(device=device, dtype=dtype)


def _slab_fields(kbt_field, v_ext, fields, ops: SlabOps, n: int, real, device):
    """``(kbt_loc, V_loc)``: this rank's slab of the per-cell kBT ``(*real_shape)`` and of the external potential
    ``(n, *real_shape)`` on ``device`` in ``real`` (``None`` where not given), from the whole fields ``kbt_field``
    and ``v_ext`` (checked here as :func:`aipf.rollout.imex.rollout_imex` checks them), or from ``fields``, whole
    fields checked before (:func:`rollout_imex_slab`)."""
    if fields is not None:
        if kbt_field is not None or v_ext is not None:
            raise ValueError("give the external fields as fields= or as kbt_field / v_ext, not both")
        kbt, V = fields.get("kbt"), fields.get("v")
        return (None if kbt is None else _slab_of(kbt, ops.grid, ops, real, device, "kbt_field"),
                None if V is None else _slab_of(V, (n, *ops.grid), ops, real, device, "v_ext"))
    kbt_loc = V_loc = None
    if kbt_field is not None:
        kbt_full, kbt_loc = _local_field(kbt_field, ops.grid, ops, real, device, "kbt_field")
        if not bool(torch.isfinite(kbt_full).all()) or float(kbt_full.min()) <= 0.0:
            raise ValueError(f"kbt_field must be finite and positive everywhere; got "
                             f"min {float(kbt_full.min())}, max {float(kbt_full.max())}")
        del kbt_full
    if v_ext is not None:
        _, V_loc = _local_field(v_ext, (n, *ops.grid), ops, real, device, "v_ext")
    return kbt_loc, V_loc


def _mean_kbt(kbt_loc: torch.Tensor, ops: SlabOps) -> float:
    """The mean of the whole per-cell kBT, summed in float64: :func:`aipf.rollout.imex.rollout_imex`'s expression
    where this rank holds every cell; over several ranks each rank's float64 sum of its slab, summed over the
    ranks, over the number of cells, so that no rank holds the whole field (the two agree at float64
    round-off)."""
    if not ops.split or ops.group.size == 1:
        return float(kbt_loc.mean(dtype=torch.float64))
    s = kbt_loc.sum(dtype=torch.float64).reshape(1).to(ops.group.device)
    ops.group.all_reduce(s)
    return float(s.item()) / math.prod(ops.grid)


def _field_print(whole, fields, key: str):
    """``(shape, float64 sum)`` of one whole field, the sum as its ``repr`` (so that a NaN compares equal to
    itself), or ``None``: from the field itself, or from the checksum the ``fields`` entry carries."""
    if fields is not None:
        t = fields.get(FIELD_KEYS[key])
        return None if t is None else (tuple(t.shape), repr(float(fields["checksum"][FIELD_KEYS[key]])))
    if whole is None:
        return None
    t = torch.as_tensor(whole)
    return tuple(t.shape), repr(float(t.sum(dtype=torch.float64)))


@torch.no_grad()
def _fingerprint(model, rho_hat0, box, T, dt, n_steps, *, generator, v_ext, kbt_field, stabiliser_log,
                 physics, grid, fields=None, **options) -> dict:
    """What decides a run's collectives (and its result), as plain values comparable across ranks."""
    params = next(model.parameters(), None)

    def plain(v):
        return repr(sorted(v.items())) if isinstance(v, dict) else repr(v)
    out = {k: plain(v) for k, v in sorted(options.items())}
    out.update({
        "n_steps": int(n_steps), "dt": float(dt), "T": float(T),
        "box": [float(b) for b in torch.as_tensor(box).reshape(-1).tolist()],
        # with grid=, each rank passes its own modes, whose shapes differ on an uneven split
        "state": ((tuple(rho_hat0.shape) if grid is None else int(rho_hat0.shape[1])), str(rho_hat0.dtype)),
        "grid": None if grid is None else [int(g) for g in grid],
        "model": (type(model).__name__, None if params is None else str(params.dtype)),
        "physics": None if physics is None else type(physics).__name__,
        # each field's shape and float64 sum, of the whole field: every rank must step with the same fields
        "v_ext": _field_print(v_ext, fields, "v_ext"), "kbt_field": _field_print(kbt_field, fields, "kbt_field"),
        "stabiliser_log": stabiliser_log is not None,
        # the generator's device and a digest of its state: every rank must draw from the same stream
        "generator": None if generator is None else (
            generator.device.type, hashlib.sha256(bytes(generator.get_state().tolist())).hexdigest()[:16]),
    })
    return out


@torch.no_grad()
def rollout_imex_slab(model, rho_hat0: torch.Tensor, box: torch.Tensor, T: float, dt: float,
                      n_steps: int, *, kB: float, m_stab=UNDECLARED, state_proj=UNDECLARED,
                      state_clamp=UNDECLARED, domain: Optional[TrustDomain] = None,
                      mass_restore=UNDECLARED, clamp_rho=UNDECLARED, noise: Optional[dict] = None,
                      save_every: int = 1, generator: Optional[torch.Generator] = None,
                      v_ext=None, kbt_field=None, fields: Optional[dict] = None, depth: Optional[float] = None,
                      bound_margin: Optional[float] = None, refresh_every: Optional[int] = None,
                      stabiliser_log: Optional[list] = None, group: Optional[SlabGroup] = None,
                      split: Optional[bool] = None, physics: Optional[SlabPhysics] = None,
                      cell_chunk: Optional[int] = None, noise_draw: str = "auto",
                      frames: str = "rank0", stats: Optional[dict] = None,
                      grid=None, device=None, graph: bool = False):
    """:func:`aipf.rollout.imex.rollout_imex` on the processes of ``group`` (default: torch.distributed's
    group, or this process alone). Every rank calls it with the same arguments.

    ``rho_hat0``: the whole initial state ``(1, n, Gx, Gy, Gzr)`` (2D ``(1, n, Gx, Gyr)``), or, with ``grid``
    (the whole real-space grid), this rank's modes of it. ``device``: where the run goes (default: the state's;
    each rank its own GPU), so a whole state can be handed over on the CPU. ``v_ext`` / ``kbt_field`` are
    whole-grid fields, checked here as :func:`~aipf.rollout.imex.rollout_imex` checks them; each rank keeps its
    slab. ``fields``, in their place: ``{"kbt": (*grid) or None, "v": (n, *grid) or None, "checksum": {"kbt":
    float, "v": float}}``, the whole fields checked before (:func:`aipf.rollout.imex._check_fields`), in the run's
    real dtype (on the CPU, say), with each given field's float64 sum, which the ranks compare instead of summing
    the fields; each rank moves only its slab to its device. The mean ``kBT`` of a per-cell kBT (the one ``kBT``
    of the frozen operator, the mobility and the local Hessian) is :func:`~aipf.rollout.imex.rollout_imex`'s on
    one rank, and over several each rank's float64 sum of its slab summed over the ranks, which agrees with it at
    float64 round-off. ``generator``: as :func:`~aipf.rollout.imex.rollout_imex`, a
    generator seeded the same on every rank; each rank draws its slab of the one-process stream
    (``noise_draw``, :class:`~.distributed_noise.SlabNoise`), and the generator ends where the one-process run
    leaves it.

    ``split``: force the decomposed transforms with one process (:class:`~.distributed.SlabOps`). ``physics``
    (required): the :class:`~.distributed_physics.SlabPhysics` to step with, or a factory ``(model, ops,
    cell_chunk=...)`` that builds one on this rank's operator set, with ``cell_chunk``. A physics with a ``prepare(rho_hat,
    boxes, T)`` method has it called once on the initial state before the first step, and its ``info`` dict
    goes to ``stats``; with noise evaluated at the start of the step, a physics with ``drift_and_noise(rho_hat,
    rho, M, boxes, T, w, amp)`` returns the drift and the noise field ``amp L w`` already transformed (a list of
    one ``(1, n, *modes)`` tensor per direction, divided by the number of cells), in place of ``drift`` and
    ``noise_field``; a physics with ``model_mobility(rho, T)`` has the frozen stabiliser (``"max"``,
    ``"bound"``) and the noise amplitude at the predicted state built from it (the step's ``M`` comes from
    ``mobility``); a physics with ``begin_step(step)`` and ``raise_failures()`` (one that keeps a failed noise
    factor on the device) has the first called at the start of each step and the second before a refresh of the
    stabiliser, at each saved frame and at the end; a physics whose ``imex_update`` is not ``None`` runs each step
    from the step's mobility on itself, ``imex_update(rho_hat, held, boxes, T, amp, dt, MH, A_inv, filt=...,
    w_scale=..., predictor=...)`` (``held`` the list ``[rho, M, w]`` of the step's real-space state, its mobility
    and raw draw or ``None``, which the physics empties, the loop keeping no other reference; ``w_scale`` a
    ``kbt_field``'s per-cell factor of the draw, ``predictor`` ``(frac dt, MH_pred, A_pred_inv, predictor_floor)`` or
    ``None``) returning the new modes before the Hermitian projection, in place of the drift, the noise and the
    update ``A_inv @ rhs``; a physics with ``operators(M_s, H_k, k2, dt, n, device, real, cplx, frac)`` builds the
    frozen operators (:func:`aipf.rollout.imex._operators`' values, stored as its update reads them). ``frames``:
    ``"rank0"`` returns the saved states ``(n_saved, n, Gx, Gy, Gzr)`` on the CPU on rank 0 and ``None`` elsewhere;
    ``"local"`` returns each rank's modes of them. ``stats``, a dict, receives the number of steps in which the
    projection acted (``projection_steps``), its passes (``projection_passes``), the noise draw used, the slab sizes and
    ``loop_seconds``, the wall time of this rank's stepping loop (synchronised with its GPU before and after;
    setup excluded, saved frames included).

    ``graph``: capture the step from the state to the Hermitian projection in a CUDA graph and replay it, where the
    run is on CUDA and the physics says its step waits on nothing on the host (a ``capturable`` attribute that is
    true); the state projection, which decides on the host after each pass whether every rank's cells are
    admissible, the noise draw, a refresh of the stabiliser and the saved frames run outside it. The first step runs
    without the graph (a warm-up, with torch's CUDA sync debug mode recording any wait on the host), the second is
    captured and replayed, the later ones replayed; a refreshed operator is copied into the one the graph reads. The
    captured step's collectives skip the failure check (:class:`~.distributed.SlabGroup` with ``checked=False``),
    which waits on the host, so a failure in the warm-up or in the capture on one rank leaves the others waiting
    until the process group's timeout. Where a rank's warm-up waited on the host or its capture failed, every rank
    steps without the graph (``stats["graph_error"]`` says why). The same kernels run either way, so the frames are
    bit for bit those without the graph. ``stats["graph"]`` records whether the steps were replayed; ``loop_seconds``
    then includes the capture."""
    if physics is None:
        raise TypeError("rollout_imex_slab needs physics=: a SlabPhysics, or a factory (model, ops, cell_chunk=...) "
                        "that builds one on each rank")
    group = group if group is not None else SlabGroup()
    if group.size > 1:
        # every rank must make the same collectives: compare what decides them before the first one
        group.same_everywhere("rollout_imex_slab", _fingerprint(
            model, rho_hat0, box, T, dt, n_steps, kB=kB, m_stab=m_stab, state_proj=state_proj,
            state_clamp=state_clamp, domain=domain, mass_restore=mass_restore, clamp_rho=clamp_rho,
            noise=noise, save_every=save_every, generator=generator, v_ext=v_ext, kbt_field=kbt_field,
            fields=fields, depth=depth, bound_margin=bound_margin, refresh_every=refresh_every,
            stabiliser_log=stabiliser_log, split=split, physics=physics, noise_draw=noise_draw,
            frames=frames, grid=grid, graph=bool(graph)))
        silent = noise is None or float(noise["kBT_noise"]) * float(noise["noise_scale"]) == 0.0
        if not silent and generator is None:
            raise ValueError(
                "a noisy run over several processes needs generator=: a torch.Generator seeded the same "
                "on every rank (each rank draws its slab of that generator's stream); without one the ranks "
                "would draw from unrelated streams")
    with group.guard():
        _require_pair_kernel(model)
        hook = _stabilizer_hook(model, m_stab)
        bound_margin = _check_bound_margin(m_stab, bound_margin, hook)
        refresh_every = _check_refresh_every(refresh_every)
        if stabiliser_log is not None and not isinstance(stabiliser_log, list):
            raise TypeError(f"stabiliser_log must be None or a list, got {type(stabiliser_log).__name__}")
        _check_projection(state_proj, state_clamp, domain, mass_restore)
        if clamp_rho is UNDECLARED:
            raise ValueError(
                "clamp_rho must be declared: the floor the pointwise mu and the "
                "mobility read the density at, or None for no guard")
        if frames not in FRAMES:
            raise ValueError(f"frames must be one of {list(FRAMES)}, got {frames!r}")
        if noise is not None:
            noise = dict(noise)
            check_noise_eval(noise["noise_eval"])
            if float(noise["kBT_noise"]) * float(noise["noise_scale"]) == 0.0:
                noise = None
        ndim = model_ndim(model)
        if ndim == 2 or depth is not None:
            depth = check_depth(depth, ndim, noise is not None)
        model.eval()
        device = rho_hat0.device if device is None else torch.device(device)
        n = int(rho_hat0.shape[1])
        real, cplx = working_dtypes(model, rho_hat0, "rollout_imex_slab")
        fp64 = real == torch.float64
        exact = exact_mode_indices(model) if fp64 else nullcontext()
        with exact, pointwise_guard(model, clamp_rho):
            # the whole grid's operator set, as the one-process scheme builds it; this rank's part of it
            if grid is None:
                full = _scheme_ops(model, rho_hat0, n, ndim, real, device)
            else:
                ops_kw = {} if real == torch.float32 else {"dtype": real}
                full = make_ops(tuple(int(g) for g in grid), n, nyquist_mask=model.ops.nyquist_mask,
                                **ops_kw).to(device)
            ops = SlabOps(full, group, split=split)
            rho_hat = (ops.local_modes(rho_hat0) if grid is None else rho_hat0).to(device).clone()
            if tuple(rho_hat.shape[-ndim:]) != ops.mode_shape:
                raise ValueError(
                    f"rho_hat0 has modes {tuple(rho_hat0.shape[-ndim:])}; this rank's are {ops.mode_shape} "
                    f"(give the whole state, or this rank's modes with grid=)")
            if fp64:
                boxes = box.to(device=device, dtype=real).unsqueeze(0)
            else:
                boxes = box.unsqueeze(0).to(device)
            rho_bar = ops.dc_values(rho_hat)[0].real.clone()
            kBT = kB * float(T)
            t_kw = {"dtype": real} if fp64 else {}
            T_t = torch.tensor([float(T)], device=device, **t_kw)
            if not isinstance(physics, SlabPhysics):
                physics = physics(model, ops, cell_chunk=cell_chunk)       # a factory, given this rank's ops
            physics.floor = None if clamp_rho is None else float(clamp_rho)
            w_scale = None
            if kbt_field is not None or v_ext is not None or fields is not None:
                if not physics.reads_pointwise_fields:
                    raise ValueError(
                        f"{type(physics).__name__} does not read a per-cell kBT or an external potential")
            kbt_loc, V = _slab_fields(kbt_field, v_ext, fields, ops, n, real, device)
            if kbt_loc is not None:
                physics.kbt_rows = kbt_loc.reshape(-1)
                if noise is not None:
                    # each cell's draw scaled at the caller's T, before kBT becomes the field's mean
                    w_scale = torch.sqrt(kbt_loc / kBT)
                kBT = _mean_kbt(kbt_loc, ops)
                T_t = torch.tensor([kBT / kB], device=device, **t_kw)
            if V is not None:
                perm = (1, 2, 3, 0) if ndim == 3 else (1, 2, 0)
                physics.v_rows = V.permute(*perm).reshape(-1, n)
                del V
            try:
                prepare = getattr(physics, "prepare", None)
                if prepare is not None:
                    # what a physics settles once per run on the initial state (every rank calls it)
                    prepare(rho_hat, boxes, T_t)
                    if stats is not None:
                        stats.update(getattr(physics, "info", {}))
                return _run(physics, ops, rho_hat, boxes, T_t, kBT, rho_bar, n, dt, n_steps, save_every,
                            m_stab, state_proj, state_clamp, domain, mass_restore, noise, generator, w_scale,
                            hook, ndim=ndim, depth=depth, real=real, cplx=cplx, bound_margin=bound_margin,
                            refresh_every=refresh_every, stabiliser_log=stabiliser_log,
                            noise_draw=noise_draw, frames=frames, stats=stats, graph=bool(graph))
            finally:
                physics.kbt_rows = physics.v_rows = physics.floor = None


@contextmanager
def _captured(ops: SlabOps, group: SlabGroup):
    """Inside the block, ``ops``' collectives (and so its physics') through ``group``, and its transforms' exchange
    buffers kept and reused (:meth:`~.distributed.SlabOps._exchange_buffer`: a captured step holds two buffers, not
    two per transform)."""
    held = ops.group
    ops.group, ops.reuse_exchange = group, True
    try:
        yield
    finally:
        ops.group, ops.reuse_exchange = held, False


@contextmanager
def _host_waits():
    """The waits on the host inside the block, as torch's CUDA sync debug mode ``"warn"`` reports them (their
    messages, in the list yielded, filled on exit); the mode is put back after. Every other warning raised in the
    block is issued again after it, as it would have been without the block."""
    from ..speedup import _set_sync_debug_mode
    mode = torch.cuda.get_sync_debug_mode()
    found: List[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _set_sync_debug_mode("warn")
        try:
            yield found
        finally:
            _set_sync_debug_mode(mode)
    for w in caught:
        if "synchroniz" in str(w.message):
            found.append(str(w.message))
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)


class _GraphSteps:
    """The loop's steps with a CUDA graph (:func:`rollout_imex_slab` ``graph``). The state is one tensor ``h``, which
    each step reads and overwrites in place, and the draw one buffer, filled before each step outside the graph. The
    first step runs as it is (a warm-up on the capture stream, with its collectives unchecked and its exchange
    buffers kept as the captured ones are, recording any wait on the host); the second is captured and replayed, the
    later ones replayed. Whether to
    capture, and whether every rank captured, is decided over the ranks (checked collectives, outside the step);
    where any rank cannot, :attr:`failed` says why and that step runs without the graph (as every later one)."""

    def __init__(self, ops: SlabOps, h: torch.Tensor, stream: Optional[SlabNoise], advance, begin_step):
        self.ops, self.h, self.stream, self.advance, self.begin_step = ops, h, stream, advance, begin_step
        group = ops.group
        # the captured step's collectives: the failure check before each one waits on the host
        self.quiet = (group if group.size == 1 or not group.checked
                      else SlabGroup(group.pg, group.device, checked=False))
        self.device = h.device
        self.side = torch.cuda.Stream(self.device)
        self.w = (None if stream is None
                  else torch.empty(stream.local_shape, dtype=stream.dtype, device=self.device))
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.waits: Optional[List[str]] = None
        self.failed: Optional[str] = None

    def _draw(self) -> Optional[torch.Tensor]:
        return self.w

    def step(self, step: int) -> torch.Tensor:
        """Step ``step``: the modes after the Hermitian projection, in ``h`` (a new tensor where :attr:`failed` is
        set)."""
        if self.stream is not None:
            self.stream.draw(out=self.w)
        h, cur = self.h, torch.cuda.current_stream(self.device)
        if self.graph is not None:
            self.graph.replay()
            return h
        if self.waits is None:
            self.side.wait_stream(cur)
            with torch.cuda.stream(self.side), _captured(self.ops, self.quiet), _host_waits() as waits:
                self.advance([h], self._draw, out=h)
            cur.wait_stream(self.side)
            self.waits = waits
            return h
        why = None
        if not self.ops.group.all_true(not self.waits):
            why = ("the step waits on the host (" + "; ".join(sorted(set(self.waits))[:3]) + ")" if self.waits
                   else "the step waits on the host on another rank")
        else:
            g = torch.cuda.CUDAGraph()
            # the graph's memory comes from a pool of its own, which cannot take blocks the default pool keeps
            # cached (the set-up's, the warm-up's): those go back to the device first
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            self.side.wait_stream(cur)
            try:
                with _captured(self.ops, self.quiet), torch.cuda.graph(g, stream=self.side,
                                                                       capture_error_mode="thread_local"):
                    self.advance([h], self._draw, out=h)
            except Exception as exc:                      # every rank learns of it below and steps without
                why = f"the capture failed: {type(exc).__name__}: {exc}"
            cur.wait_stream(self.side)
            if self.ops.group.all_true(why is None):
                self.graph = g
                g.replay()
                return h
            why = why or "the capture failed on another rank"
        self.failed = why
        self.ops._exchange_buffers.clear()                # kept for the graph only
        if self.begin_step is not None:
            self.begin_step(step)                         # the capture counted this step's noise factors
        return self.advance([h], self._draw)

    def keep(self, rho_hat: torch.Tensor) -> torch.Tensor:
        """The state after the step's state projection, in ``h`` (copied there where the projection made a new
        tensor, which it does only where a pass acted)."""
        if rho_hat is not self.h:
            self.h.copy_(rho_hat)
        return self.h


def _shared_hessian(model, rho_bar, kBT, ops: SlabOps) -> torch.Tensor:
    """:func:`aipf.rollout.imex.local_hessian` on rank 0, sent to every rank: the ``(n, n)`` matrix enters every
    rank's frozen operator, which must be one operator. (A GPU library can round its first call in a process
    differently from later ones, so ranks that computed it themselves could disagree in the last bit.)"""
    return _from_rank0(ops, local_hessian(model, rho_bar, kBT))


def _run(physics: SlabPhysics, ops: SlabOps, rho_hat, boxes, T_t, kBT, rho_bar, n, dt, n_steps,
         save_every, m_stab, state_proj, state_clamp, domain, mass_restore, noise, generator,
         w_scale=None, hook=None, *, ndim: int = 3, depth: Optional[float] = None,
         real: torch.dtype = torch.float32, cplx: torch.dtype = torch.complex64,
         bound_margin: Optional[float] = None, refresh_every: Optional[int] = None,
         stabiliser_log: Optional[list] = None, noise_draw: str = "auto", frames: str = "rank0",
         stats: Optional[dict] = None, graph: bool = False):
    model = physics.model
    device = rho_hat.device
    Hb = _shared_hessian(model, rho_bar, kBT, ops)
    N = math.prod(ops.grid)
    ks = ops.k_axes(boxes)
    kx, ky, kz = tuple(ks) + (None,) * (3 - ndim)
    kmag = torch.sqrt(k_squared(ks))[:, 0]
    k2 = (kmag * kmag).unsqueeze(-1).unsqueeze(-1)
    W_k = model.kernel.w_hat(kmag)
    del kmag
    H_k = W_k + Hb
    M_s = _frozen_mobility(physics, rho_hat, ops, T_t, rho_bar, n, ndim, m_stab, hook,
                           bound_margin, stabiliser_log, 0)

    frac = filt = amp = amp_floor = None
    stream = None
    if noise is not None:
        filt = build_noise_filter(ops, boxes, noise["noise_mode"], noise["sigma_noise"])
        dV = float(boxes[0].prod()) / N
        if ndim == 2:
            dV = dV * depth
        amp = float(noise["noise_scale"]) * math.sqrt(2.0 * float(noise["kBT_noise"]) / (dV * dt))
        frac = NOISE_EVAL_FRAC.get(noise["noise_eval"])
        if frac is not None:
            amp_floor = float(noise["predictor_floor"])
        stream = SlabNoise(ops, n, generator, device, real, draw=noise_draw)
    # a physics that stores the frozen operators as its own update reads them builds them (same values)
    operators = getattr(physics, "operators", None) or _operators
    A_inv, MH, A_pred_inv, MH_pred = operators(M_s, H_k, k2, dt, n, device, real, cplx, frac)
    if refresh_every is None:
        del W_k, H_k, k2, M_s                       # only a refresh reads them again
    if stats is not None:
        stats.update({"noise_draw": None if stream is None else stream.mode, "group_size": ops.group.size,
                      "split": ops.split, "real_shape": ops.real_shape, "mode_shape": ops.mode_shape,
                      "projection_steps": 0, "projection_passes": 0})

    def noise_div(z_hat):
        n_hat = ops.div_hat(*z_hat, *ks)
        if filt is not None:
            n_hat = n_hat * filt
        return ops.set_dc(n_hat, 0)

    def noise_hat(zeta):
        return noise_div([z / N for z in ops.rfft_many([zeta[:, :, d] for d in range(ndim)])])

    # a physics that transforms the flux and the noise field together (one transform instead of two)
    together = noise is not None and frac is None and hasattr(physics, "drift_and_noise")
    amp_mobility = getattr(physics, "model_mobility", physics.mobility)
    # a physics that keeps its failures on the device is told where a step starts and asked to raise them
    begin_step = getattr(physics, "begin_step", None)
    raise_failures = getattr(physics, "raise_failures", None)
    # a physics that runs the step from its mobility on itself (drift, noise and the update A_inv (h + dt F + MH h
    # + dt n)) in place of the drift, noise and update below
    update = getattr(physics, "imex_update", None)

    def save(state):
        if frames == "local":
            return state[0].cpu()
        whole = ops.gather_modes(state[0], dst=0)                 # the whole frame on rank 0 only
        return whole.cpu() if ops.group.rank == 0 else None

    to_last, to_second = CHANNEL_LAST[ndim], CHANNEL_SECOND[ndim]

    def advance(state: list, draw, out=None):
        """One step from the modes in ``state`` (a one-entry list it empties, so that the caller keeps no reference)
        to the Hermitian projection's, written into ``out`` where given: the mobility, the drift, the noise
        (``draw()`` the step's raw draw) and the update. With a graph, what is captured."""
        rho_hat = state.pop()
        rho_now = ops.irfft(rho_hat * N)
        M = physics.mobility(rho_now, T_t)
        if update is not None:
            # the state, its mobility and the draw handed over in a list the physics empties: the loop keeps no
            # reference to them, so each is freed once the physics is done with it
            held = [rho_now, M, None if noise is None else draw()]
            del M, rho_now
            rho_hat = update(rho_hat, held, boxes, T_t, amp, dt, MH, A_inv, filt=filt, w_scale=w_scale,
                             predictor=None if frac is None else (frac * dt, MH_pred, A_pred_inv, amp_floor))
            del held
        else:
            if together:
                w = draw()
                if w_scale is not None:
                    w = w * w_scale
                F_hat, z_hat = physics.drift_and_noise(rho_hat, rho_now, M, boxes, T_t, w, amp)
                del M, rho_now, w
                n_hat = noise_div(z_hat)
                del z_hat
            else:
                F_hat = physics.drift(rho_hat, rho_now, M, boxes, T_t)
            rh = rho_hat.permute(*to_last).unsqueeze(-1)
            Fh = F_hat.permute(*to_last).unsqueeze(-1)
            if noise is None:
                del M, rho_now
                rhs = rh + dt * Fh + MH @ rh
            elif together:
                nh = n_hat.permute(*to_last).unsqueeze(-1)
                rhs = rh + dt * Fh + MH @ rh + dt * nh
                del n_hat, nh
            else:
                w = draw()
                if w_scale is not None:
                    w = w * w_scale
                if frac is None:
                    zeta = physics.noise_field(M, w, amp)
                    del M, rho_now
                else:
                    zeta0 = physics.noise_field(M, w, amp)
                    del M, rho_now
                    n0_hat = noise_hat(zeta0)
                    del zeta0
                    star = (A_pred_inv @ (rh + (frac * dt) * Fh + MH_pred @ rh)) \
                        .squeeze(-1).permute(*to_second)
                    rho_amp = ops.irfft((star + (frac * dt) * n0_hat) * N)
                    del star, n0_hat
                    M_amp = amp_mobility(rho_amp.clamp(min=amp_floor), T_t)
                    del rho_amp
                    zeta = physics.noise_field(M_amp, w, amp)
                    del M_amp
                del w
                n_hat = noise_hat(zeta)
                del zeta
                nh = n_hat.permute(*to_last).unsqueeze(-1)
                rhs = rh + dt * Fh + MH @ rh + dt * nh
                del n_hat, nh
            del F_hat, Fh, rh
            rho_hat = (A_inv @ rhs).squeeze(-1).permute(*to_second)
            del rhs
        return hermitianize_slab(rho_hat, ops, out=out)

    # the graph (graph=True): the state kept in one tensor, which the captured step reads and overwrites, and the
    # draw in one buffer filled before each step
    if graph and device.type != "cuda":
        graph_error = "a CUDA graph needs a CUDA device"
    elif graph and not getattr(physics, "capturable", False):
        graph_error = f"{type(physics).__name__} does not say its step can be captured (capturable)"
    else:
        graph_error = None
    steps = (_GraphSteps(ops, rho_hat, stream, advance, begin_step) if graph and graph_error is None and n_steps > 1
             else None)
    if stats is not None:
        stats.update({"graph": steps is not None, "graph_error": graph_error})
    traj: List[Optional[torch.Tensor]] = [save(rho_hat)]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    try:
        for step in range(1, n_steps + 1):
            if begin_step is not None:
                begin_step(step)
            if refresh_every is not None and step > 1 and (step - 1) % refresh_every == 0:
                if raise_failures is not None:
                    raise_failures()                # a failure before this refresh is raised first
                now = ops.dc_values(rho_hat)[0].real.clone()
                if not torch.equal(now, rho_bar):
                    rho_bar = now
                    H_k = W_k + _shared_hessian(model, rho_bar, kBT, ops)
                M_s = _frozen_mobility(physics, rho_hat, ops, T_t, rho_bar, n, ndim, m_stab, hook,
                                       bound_margin, stabiliser_log, step - 1)
                fresh = operators(M_s, H_k, k2, dt, n, device, real, cplx, frac)
                if steps is not None and steps.graph is not None:
                    # the captured step reads the operators where they are: the new values go there
                    for held_op, new_op in zip((A_inv, MH, A_pred_inv, MH_pred), fresh):
                        if held_op is not None:
                            held_op.copy_(new_op)
                else:
                    A_inv, MH, A_pred_inv, MH_pred = fresh
                del fresh
            if steps is not None:
                rho_hat = steps.step(step)
                if steps.failed is not None:
                    # a rank's step waited on the host, or its capture failed: every rank steps without the graph
                    if stats is not None:
                        stats.update({"graph": False, "graph_error": steps.failed})
                    steps = None
            else:
                state = [rho_hat]
                del rho_hat
                rho_hat = advance(state, None if stream is None else stream.draw)
            rho_hat = _project(rho_hat, ops, state_proj, state_clamp, domain, mass_restore, stats)
            if steps is not None:
                rho_hat = steps.keep(rho_hat)
            if step % save_every == 0 or step == n_steps:
                if raise_failures is not None:
                    raise_failures()
                traj.append(save(rho_hat))
        if raise_failures is not None:
            raise_failures()
    finally:
        if stream is not None:
            stream.finish()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if stats is not None:
        # wall time of this rank's stepping loop, saved frames included (setup is not), as SpeedUpSPDE's
        stats["loop_seconds"] = time.perf_counter() - t0
    if frames == "rank0" and ops.group.rank != 0:
        return None
    return torch.stack(traj)
