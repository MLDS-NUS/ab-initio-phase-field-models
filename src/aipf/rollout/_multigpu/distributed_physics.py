"""The seam between the slab time loop (:mod:`.distributed_imex`) and a per-step physics on one rank's slab.

A model's ``forward`` runs its transforms on the whole grid, so it cannot run on one rank's slab. A
:class:`SlabPhysics` computes the step's three per-cell quantities from the rank's slab, with a
:class:`~.distributed.SlabOps` for every transform:

- :meth:`~SlabPhysics.mobility`: ``M(rho, T)`` at every cell of the real slab, ``(1, n, n, *real_shape)``;
- :meth:`~SlabPhysics.drift`: ``F_hat = div(M grad mu)`` on the rank's modes, from the state, its real slab
  and that ``M`` (the step computes ``M`` once and hands it to both the drift and the noise);
- :meth:`~SlabPhysics.noise_field`: ``zeta = amp L w``, ``L L^T = M + 1e-12 I``, per cell.

The class here gives the model's own mobility and pointwise ``mu`` cell by cell (under the density floor of
:func:`aipf.rollout.imex.pointwise_guard`) and the noise factor; :class:`~.speedup_slab.SpeedUpSlabPhysics`
adds SpeedUpSPDE's per-cell function and fused drift.

``cell_chunk`` (cells per call, ``None``: the whole slab at once) bounds the memory of the per-cell networks
by evaluating them on runs of whole ``x`` planes; it changes the batch the networks see, so results agree with
an unchunked evaluation at round-off, not bit for bit."""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch

from aipf.spectral import MATRIX_LAST

from .distributed import SlabOps

__all__ = ["SlabPhysics", "in_cell_batches"]

#: Matrices per call of a batched small-matrix factorisation. cuSOLVER's batched routines refuse batches of
#: several million matrices (a 240^3 grid's cells); their results do not depend on the batch size (two or
#: more matrices), so the cells are factorised in batches of this many.
LINALG_BATCH = 1 << 19


def in_cell_batches(fn: Callable, cells: torch.Tensor, *rest: torch.Tensor) -> torch.Tensor:
    """``fn(cells, *rest)`` over the leading (cell) axis in batches of :data:`LINALG_BATCH` cells, concatenated;
    a last batch of one cell joins the one before it (a batch of one takes another code path)."""
    m = cells.shape[0]
    if m <= LINALG_BATCH:
        return fn(cells, *rest)
    edges = list(range(0, m, LINALG_BATCH)) + [m]
    if edges[-1] - edges[-2] == 1:
        del edges[-2]
    return torch.cat([fn(cells[a:b], *(r[a:b] for r in rest)) for a, b in zip(edges[:-1], edges[1:])])


#: ``L_ij w_jd`` per cell, per number of spatial axes (as :func:`aipf.rollout.noise.zeta_from_w`).
_ZETA_EINSUM = {3: "xyzij,bjdxyz->bidxyz", 2: "xyij,bjdxy->bidxy"}


class SlabPhysics:
    """The per-step physics of ``model`` on ``ops``' slab. Subclasses implement :meth:`drift`; :meth:`mobility`
    calls ``model.mobility`` on runs of ``x`` planes, and :meth:`noise_field` factorises ``M`` cell by cell.

    ``kbt_rows`` (``None`` or ``(n_local,)``) and ``v_rows`` (``None`` or ``(n_local, n)``) are this rank's cells
    of a per-cell ``kBT`` and of a static external potential, C order; :meth:`pointwise_mu` applies them.
    ``floor`` is the run's ``clamp_rho``: ``model.mobility`` and ``f_local.mu_pointwise`` already read the density
    at it during a run (:func:`aipf.rollout.imex.pointwise_guard`); a subclass that computes a mobility itself
    applies it with :meth:`guard`. The rollout sets all three for the duration of a run."""

    #: Whether :meth:`pointwise_mu` (and so a per-cell kBT and an external potential) is what the drift reads.
    reads_pointwise_fields = False

    def __init__(self, model, ops: SlabOps, *, cell_chunk: Optional[int] = None):
        self.model = model
        self.ops = ops
        self.ndim = ops.ndim
        self.n = int(ops.n_species)
        self.cell_chunk = None if cell_chunk is None else max(1, int(cell_chunk))
        self.kbt_rows: Optional[torch.Tensor] = None
        self.v_rows: Optional[torch.Tensor] = None
        self.floor: Optional[float] = None

    def guard(self, rho: torch.Tensor) -> torch.Tensor:
        """``rho`` clamped at :attr:`floor` (unchanged when there is none)."""
        return rho if self.floor is None else rho.clamp(min=self.floor)

    # -- per-cell evaluation ---------------------------------------------------------------------------------

    def _plane_runs(self):
        """``(i0, i1)`` runs of whole ``x`` planes, as many as hold at most ``cell_chunk`` cells and at least one
        (a single plane can hold more than ``cell_chunk``); one run when unchunked."""
        nx = self.ops.real_shape[0]
        if self.cell_chunk is None:
            return [(0, nx)]
        plane = math.prod(self.ops.real_shape[1:])
        step = max(1, self.cell_chunk // plane)
        return [(i, min(i + step, nx)) for i in range(0, nx, step)]

    def mobility(self, rho: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """``model.mobility(rho, T)`` on the slab ``(1, n, *real_shape)``, ``(1, n, n, *real_shape)``."""
        runs = self._plane_runs()
        if len(runs) == 1:
            return self.model.mobility(rho, T)
        n = self.n
        out = torch.empty((rho.shape[0], n, n, *rho.shape[2:]), dtype=rho.dtype, device=rho.device)
        for i0, i1 in runs:
            out[:, :, :, i0:i1] = self.model.mobility(rho[:, :, i0:i1], T)
        return out

    def pointwise_mu(self, rho_flat: torch.Tensor, kBT_flat: torch.Tensor) -> torch.Tensor:
        """``f_local.mu_pointwise`` on this rank's cells ``(n_local, n)``: ``kbt_rows`` replace ``kBT_flat`` and
        ``v_rows`` are added, as :func:`aipf.rollout.imex.pointwise_fields` does on the whole grid."""
        mu_fn = self.model.f_local.mu_pointwise
        if self.kbt_rows is not None:
            kBT_flat = self.kbt_rows
        rows = rho_flat.shape[0]
        runs = self._plane_runs()
        if len(runs) == 1:
            mu = mu_fn(rho_flat, kBT_flat)
        else:
            plane = math.prod(self.ops.real_shape[1:])
            mu = None
            for i0, i1 in runs:
                r0, r1 = i0 * plane, i1 * plane
                part = mu_fn(rho_flat[r0:r1], kBT_flat[r0:r1])
                if mu is None:
                    # the memory layout the networks return (species-major for large calls on CUDA), so that
                    # the transforms of mu, which round differently for another layout, see the unchunked one
                    if part.shape[0] > 1 and part.stride(0) == 1:
                        mu = torch.empty((self.n, rows), dtype=part.dtype, device=part.device).t()
                    else:
                        mu = torch.empty((rows, self.n), dtype=part.dtype, device=part.device)
                mu[r0:r1] = part
        if self.v_rows is not None:
            mu = mu + self.v_rows
        return mu

    def noise_field(self, M: torch.Tensor, w: torch.Tensor, amp: float) -> torch.Tensor:
        """``amp L w``, ``L L^T = M + 1e-12 I`` per cell: :func:`aipf.rollout.noise.zeta_from_w` with ``M``
        given."""
        n, ndim = self.n, self.ndim
        grid = tuple(int(g) for g in M.shape[-ndim:])
        M_cells = M.permute(*MATRIX_LAST[ndim]).reshape(-1, n, n)
        eye = torch.eye(n, device=M_cells.device, dtype=M_cells.dtype)
        L_cells = in_cell_batches(lambda c: torch.linalg.cholesky(c + 1e-12 * eye), M_cells)
        L_grid = L_cells.view(*grid, n, n)
        return amp * torch.einsum(_ZETA_EINSUM[ndim], L_grid, w)

    def drift(self, rho_hat: torch.Tensor, rho: torch.Tensor, M: torch.Tensor,
              boxes: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """``F_hat`` on this rank's modes; ``rho = ops.irfft(rho_hat * N)`` and ``M = self.mobility(rho, T)``."""
        raise NotImplementedError
