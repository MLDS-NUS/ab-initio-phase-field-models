"""A many-species two-dimensional toy with a state- and gradient-dependent mobility, for the batched engine.

The functional is a square gradient written as a pair kernel, ``W(k) = K k^2`` with ``K`` a fixed symmetric
positive definite ``(n, n)`` matrix, on the local free energy ``f = h(rho) - kBT s(rho) + kBT sum_i rho_i
(ln rho_i - 1)``: ``h`` a one-hidden-layer GELU net, ``s`` a one-hidden-layer input-convex net (softplus
activations, non-negative output weights). ``mu`` is the autograd derivative of ``f``. The mobility is
``M = D^1/2 (C * g) D^1/2`` per cell: ``D = diag(d0 + d1 rho)``, ``C`` a fixed full coupling and
``g = 1 - a + a exp(-|grad rho_tot|^2 / q)`` a localiser that reads the gradient of the total density, taken
spectrally on the model's own box. ``forward`` reads ``mu`` through ``self.chemical_potential``, the
pointwise part through ``self.f_local.mu_pointwise``, and ``M`` through ``self.mobility``, so every guard of
the semi-implicit scheme reaches it."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from aipf.spectral import CHANNEL_LAST, CHANNEL_SECOND, FLUX_EINSUM, OpsCache, k_squared


def _spd(n: int, gen: torch.Generator, scale: float, ridge: float) -> torch.Tensor:
    A = torch.randn(n, n, generator=gen, dtype=torch.float64)
    return (scale * (A @ A.T) / n + ridge * torch.eye(n, dtype=torch.float64)).float()


class GradientSquareKernel(nn.Module):
    """``W(k) = K k^2``, ``K`` a fixed SPD matrix; reads no grid and no box."""

    def __init__(self, K: torch.Tensor):
        super().__init__()
        self.register_buffer("K", K)

    def w_hat(self, k: torch.Tensor, **_geometry) -> torch.Tensor:
        return (k * k)[..., None, None] * self.K.to(k.dtype)


class ConvexLocal(nn.Module):
    """``f = h(rho) - kBT s(rho) + kBT sum rho (ln rho - 1)`` on flattened states ``(P, n)``."""

    def __init__(self, n: int, hidden: int, gen: torch.Generator, rho_eps: float = 1e-6):
        super().__init__()
        self.rho_eps = float(rho_eps)
        self.h1 = nn.Linear(n, hidden)
        self.h2 = nn.Linear(hidden, 1)
        self.s1 = nn.Linear(n, hidden)
        self.s2_raw = nn.Parameter(torch.zeros(hidden))
        with torch.no_grad():
            for p in (self.h1.weight, self.h2.weight, self.s1.weight):
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(p.shape[1]))
            for p in (self.h1.bias, self.h2.bias, self.s1.bias):
                p.copy_(0.1 * torch.randn(p.shape, generator=gen))
            self.s2_raw.copy_(-2.0 + 0.5 * torch.randn(hidden, generator=gen))

    def f_pointwise(self, rho: torch.Tensor, kBT: torch.Tensor) -> torch.Tensor:
        h = self.h2(F.gelu(self.h1(rho))).squeeze(-1)
        s = (F.softplus(self.s1(rho)) * F.softplus(self.s2_raw)).sum(-1)
        rc = rho.clamp(min=self.rho_eps)
        ideal = (rc * (rc.log() - 1.0)).sum(-1)
        return h - kBT * s + kBT * ideal

    def mu_pointwise(self, rho: torch.Tensor, kBT: torch.Tensor) -> torch.Tensor:
        r = rho.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            f = self.f_pointwise(r, kBT.detach())
            return torch.autograd.grad(f.sum(), r)[0]


class GradientMobilityToy(nn.Module):
    """The four ``FreeEnergyModel`` methods, ``_cache``, ``ops``, ``kernel.w_hat`` and ``f_local`` on a 2D
    ``grid``, ``n`` species, a gradient-dependent mobility read on ``box`` ``(Lx, Ly)``."""

    def __init__(self, grid=(100, 100), n: int = 6, *, box=(100.0, 100.0), hidden: int = 64,
                 kB: float = 1.0, seed: int = 0, kappa_scale: float = 0.5, mob_scale: float = 1.0,
                 loc_a: float = 0.5, loc_q: float = 1e-3):
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        self.n_species = int(n)
        self.kB = float(kB)
        self._cache = OpsCache(tuple(grid), self.n_species, nyquist_mask=True)
        self.ops = self._cache.ops
        self.kernel = GradientSquareKernel(_spd(n, gen, kappa_scale, 0.2 * kappa_scale))
        self.f_local = ConvexLocal(n, hidden, gen)
        self.register_buffer("box", torch.tensor([float(b) for b in box]))
        self.register_buffer("d0", 0.05 * mob_scale * torch.ones(n))
        self.register_buffer("d1", mob_scale * (0.5 + torch.rand(n, generator=gen)))
        C = _spd(n, gen, 1.0, 0.3)
        dg = C.diagonal().rsqrt()
        self.register_buffer("coupling", dg[:, None] * C * dg[None, :])
        self.loc_a, self.loc_q = float(loc_a), float(loc_q)

    @property
    def ndim(self) -> int:
        return self._cache.ndim

    def _grid(self, x):
        return tuple(int(g) for g in x.shape[-self.ndim:])

    def _flat(self, rho):
        return rho.permute(*CHANNEL_LAST[self.ndim]).reshape(-1, self.n_species)

    def _kbt_flat(self, T, rho):
        B, grid = rho.shape[0], self._grid(rho)
        return (self.kB * T).to(rho.dtype).view(B, *(1,) * self.ndim).expand(B, *grid).reshape(-1)

    def bulk_free_energy_density(self, rho, T):
        f = self.f_local.f_pointwise(self._flat(rho), self._kbt_flat(T, rho))
        return f.view(rho.shape[0], 1, *self._grid(rho))

    def chemical_potential(self, rho, boxes, T):
        B, grid = rho.shape[0], self._grid(rho)
        ops = self._cache.ops_for_grid(grid, rho.device)
        mu = self.f_local.mu_pointwise(self._flat(rho), self._kbt_flat(T, rho))
        mu = mu.view(B, *grid, self.n_species).permute(*CHANNEL_SECOND[self.ndim])
        kmag = torch.sqrt(k_squared(ops.k_axes(boxes)))[:, 0]
        W = self.kernel.w_hat(kmag)
        rho_hat = ops.rfft(rho).permute(*CHANNEL_LAST[self.ndim])
        term = torch.einsum("b...ij,b...j->b...i", W.to(rho_hat.dtype), rho_hat)
        return mu + ops.irfft(term.permute(*CHANNEL_SECOND[self.ndim]))

    def _grad_sq_total(self, rho):
        """``|grad rho_tot|^2`` per cell, spectrally on the model's box, ``(B, *grid)``."""
        grid = self._grid(rho)
        ops = self._cache.ops_for_grid(grid, rho.device)
        boxes = self.box.to(rho.dtype).view(1, -1).expand(rho.shape[0], -1)
        tot = rho.sum(1, keepdim=True)
        th = ops.rfft(tot)
        gs = [ops.irfft(g)[:, 0] for g in ops.grad_hat(th, *ops.k_axes(boxes))]
        out = gs[0] * gs[0]
        for g in gs[1:]:
            out = out + g * g
        return out

    def mobility(self, rho, T):
        nd = self.ndim
        cell = (1,) * nd
        d = self.d0.to(rho.dtype).view(1, -1, *cell) + self.d1.to(rho.dtype).view(1, -1, *cell) * rho
        s = d.clamp(min=0.0).sqrt()
        g = 1.0 - self.loc_a + self.loc_a * torch.exp(-self._grad_sq_total(rho) / self.loc_q)
        C = self.coupling.to(rho.dtype).view(1, self.n_species, self.n_species, *cell)
        return s[:, :, None] * (C * g[:, None, None]) * s[:, None, :]

    def forward(self, rho_hat, boxes, T):
        ops = self._cache.ops_for(rho_hat.shape, rho_hat.device)
        N = math.prod(ops.grid)
        rho = ops.irfft(rho_hat * N)
        mu = self.chemical_potential(rho, boxes, T)
        M = self.mobility(rho, T)
        ks = ops.k_axes(boxes)
        grads = ops.grad_hat(ops.rfft(mu), *ks)
        J = [torch.einsum(FLUX_EINSUM[self.ndim], M, ops.irfft(g)) for g in grads]
        return ops.div_hat(*[ops.rfft(j) / N for j in J], *ks)


def initial_state(grid=(100, 100), n: int = 6, *, seed: int = 0, amp: float = 0.02,
                  dtype=torch.complex64) -> torch.Tensor:
    """``(1, n, Gx, Gyr)``: mean densities ``0.1 + 0.03 i`` plus a seeded perturbation of relative size ``amp``."""
    gen = torch.Generator().manual_seed(int(seed))
    bar = torch.tensor([0.1 + 0.03 * i for i in range(n)], dtype=torch.float64)
    rho = bar.view(n, 1, 1) * (1.0 + amp * torch.randn(n, *grid, generator=gen, dtype=torch.float64))
    h = torch.fft.rfftn(rho.unsqueeze(0), dim=(-2, -1)) / math.prod(grid)
    return h.to(dtype)


from aipf.rollout._multigpu.distributed_physics import SlabPhysics  # noqa: E402
from slab_reference import register_slab_physics  # noqa: E402


class GradientMobilityToySlab(SlabPhysics):
    """:class:`GradientMobilityToy` on a slab: its ``mobility`` and ``forward``, operation for operation, every
    transform the slab's (``self.ops``)."""

    reads_pointwise_fields = True

    def mobility(self, rho, T):
        model, ops, nd = self.model, self.ops, self.ndim
        rho = self.guard(rho)
        cell = (1,) * nd
        boxes = model.box.to(rho.dtype).view(1, -1).expand(rho.shape[0], -1)
        th = ops.rfft(rho.sum(1, keepdim=True))
        gs = [ops.irfft(g)[:, 0] for g in ops.grad_hat(th, *ops.k_axes(boxes))]
        sq = gs[0] * gs[0]
        for g in gs[1:]:
            sq = sq + g * g
        d = model.d0.to(rho.dtype).view(1, -1, *cell) + model.d1.to(rho.dtype).view(1, -1, *cell) * rho
        s = d.clamp(min=0.0).sqrt()
        g = 1.0 - model.loc_a + model.loc_a * torch.exp(-sq / model.loc_q)
        C = model.coupling.to(rho.dtype).view(1, model.n_species, model.n_species, *cell)
        return s[:, :, None] * (C * g[:, None, None]) * s[:, None, :]

    def drift(self, rho_hat, rho, M, boxes, T):
        model, ops, n, nd = self.model, self.ops, self.n, self.ndim
        N = math.prod(ops.grid)
        B, grid = rho.shape[0], ops.real_shape
        kbt = (model.kB * T).to(rho.dtype).view(B, *(1,) * nd).expand(B, *grid).reshape(-1)
        mu = self.pointwise_mu(rho.permute(*CHANNEL_LAST[nd]).reshape(-1, n), kbt)
        mu = mu.view(B, *grid, n).permute(*CHANNEL_SECOND[nd])
        W = model.kernel.w_hat(torch.sqrt(k_squared(ops.k_axes(boxes)))[:, 0])
        rh = ops.rfft(rho).permute(*CHANNEL_LAST[nd])
        term = torch.einsum("b...ij,b...j->b...i", W.to(rh.dtype), rh)
        mu = mu + ops.irfft(term.permute(*CHANNEL_SECOND[nd]))
        ks = ops.k_axes(boxes)
        grads = ops.grad_hat(ops.rfft(mu), *ks)
        J = [torch.einsum(FLUX_EINSUM[nd], M, gr) for gr in ops.irfft_many(grads)]
        return ops.div_hat(*[j / N for j in ops.rfft_many(J)], *ks)


register_slab_physics(GradientMobilityToy, GradientMobilityToySlab)
