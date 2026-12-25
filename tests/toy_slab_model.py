"""A model this package does not define, run on a slab: six species on a two-dimensional grid.

The functional is a square gradient written as a pair kernel, ``W(k) = K |k|^2`` (``K`` a fixed symmetric
positive definite 6 x 6 matrix), on a polynomial local free energy
``f = sum_i [a rho_i^2 / 2 + b rho_i^4 / 4 + kBT rho_i^2 / 2]`` that is unstable at the mean density, so the
field separates. The mobility reads the gradient of the total density:
``M = D^1/2 (I + c loc C) D^1/2``, ``D = diag(rho_i + d0)``, ``loc = 1 / (1 + |grad rho_tot|^2 / g0)``,
``C`` a fixed positive semi-definite coupling; the gradient is spectral, in the model's own box ``box``.

:class:`SixSpecies2D` is the whole-grid model :func:`aipf.rollout.imex.rollout_imex` runs: its ``forward`` and
``mobility`` use its own operator set. :class:`SixSpecies2DSlab` is the same physics on a slab, written with the
:class:`~aipf.rollout._multigpu.distributed.SlabOps` it is handed; importing this module registers it for the class."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from aipf.rollout._multigpu.distributed_physics import SlabPhysics
from aipf.spectral import CHANNEL_LAST, CHANNEL_SECOND, FLUX_EINSUM, OpsCache, k_squared
from slab_reference import register_slab_physics

N_SPECIES = 6


class KappaKernel(nn.Module):
    """``W(k) = K |k|^2``; reads no grid and no box."""

    def __init__(self, K: torch.Tensor):
        super().__init__()
        self.register_buffer("K", K)

    def w_hat(self, k: torch.Tensor, **_geometry) -> torch.Tensor:
        return (k * k)[..., None, None] * self.K.to(k.dtype)


class QuarticLocal(nn.Module):
    """``f = sum_i a rho_i^2 / 2 + b rho_i^4 / 4 + kBT rho_i^2 / 2`` on flattened cells ``(P, n)``."""

    def __init__(self, a: float, b: float):
        super().__init__()
        self.register_buffer("a", torch.tensor(float(a)))
        self.register_buffer("b", torch.tensor(float(b)))

    def f_pointwise(self, rho: torch.Tensor, kBT: torch.Tensor) -> torch.Tensor:
        return (0.5 * self.a * rho ** 2 + 0.25 * self.b * rho ** 4).sum(-1) \
            + 0.5 * kBT * (rho ** 2).sum(-1)

    def mu_pointwise(self, rho: torch.Tensor, kBT: torch.Tensor) -> torch.Tensor:
        return self.a * rho + self.b * rho ** 3 + kBT.unsqueeze(-1) * rho


def gradient_mobility(model, rho: torch.Tensor, ops) -> torch.Tensor:
    """``M`` ``(B, n, n, Gx, Gy)`` on whatever grid ``ops`` transforms (the whole grid, or a slab)."""
    n = model.n_species
    tot = rho.sum(dim=1, keepdim=True)
    ks = ops.k_axes(model.box.view(1, 2).to(rho.dtype))
    g = [ops.irfft(x) for x in ops.grad_hat(ops.rfft(tot), *ks)]
    loc = 1.0 / (1.0 + (g[0] * g[0] + g[1] * g[1]) / model.g0)                 # (B, 1, Gx, Gy)
    d = (rho.clamp(min=0.0) + model.d0).sqrt()                                    # (B, n, Gx, Gy)
    eye = torch.eye(n, dtype=rho.dtype, device=rho.device)[None, :, :, None, None]
    inner = eye + model.c * loc[:, None] * model.C.to(rho.dtype)[None, :, :, None, None]
    return d[:, :, None] * inner * d[:, None, :]


class SixSpecies2D(nn.Module):
    """The whole-grid model: ``_cache``, ``ops``, ``kernel.w_hat``, ``f_local`` and the protocol methods."""

    def __init__(self, grid=(10, 9), box=(10.0, 9.0), *, seed: int = 0, nyquist_mask: bool = True):
        super().__init__()
        n = N_SPECIES
        self.n_species, self.kB = n, 1.0
        self._cache = OpsCache(tuple(grid), n, nyquist_mask=nyquist_mask)
        self.ops = self._cache.ops
        g = torch.Generator().manual_seed(seed)
        A = 0.3 * torch.randn(n, n, generator=g)
        self.kernel = KappaKernel(A @ A.T + 0.5 * torch.eye(n))
        self.f_local = QuarticLocal(a=-1.0, b=4.0)
        Bc = torch.randn(n, n, generator=g)
        self.register_buffer("C", Bc @ Bc.T / n)
        self.register_buffer("box", torch.tensor([float(b) for b in box]))
        self.c, self.g0, self.d0 = 0.5, 0.05, 0.05

    def _flat(self, rho):
        return rho.permute(*CHANNEL_LAST[2]).reshape(-1, self.n_species)

    def _kbt_flat(self, T, rho):
        B, grid = rho.shape[0], tuple(rho.shape[-2:])
        return (self.kB * T).to(rho.dtype).view(B, 1, 1).expand(B, *grid).reshape(-1)

    def bulk_free_energy_density(self, rho, T):
        f = self.f_local.f_pointwise(self._flat(rho), self._kbt_flat(T, rho))
        return f.view(rho.shape[0], 1, *rho.shape[-2:])

    def chemical_potential(self, rho, boxes, T):
        B, grid, n = rho.shape[0], tuple(rho.shape[-2:]), self.n_species
        ops = self._cache.ops_for_grid(grid, rho.device)
        mu = self.f_local.mu_pointwise(self._flat(rho), self._kbt_flat(T, rho))
        mu = mu.view(B, *grid, n).permute(*CHANNEL_SECOND[2])
        W = self.kernel.w_hat(torch.sqrt(k_squared(ops.k_axes(boxes)))[:, 0])
        rho_hat = ops.rfft(rho).permute(*CHANNEL_LAST[2])
        term = torch.einsum("b...ij,b...j->b...i", W.to(rho_hat.dtype), rho_hat)
        return mu + ops.irfft(term.permute(*CHANNEL_SECOND[2]))

    def mobility(self, rho, T):
        return gradient_mobility(self, rho, self._cache.ops_for_grid(tuple(rho.shape[-2:]), rho.device))

    def forward(self, rho_hat, boxes, T):
        ops = self._cache.ops_for(rho_hat.shape, rho_hat.device)
        N = math.prod(ops.grid)
        rho = ops.irfft(rho_hat * N)
        mu = self.chemical_potential(rho, boxes, T)
        M = self.mobility(rho, T)
        ks = ops.k_axes(boxes)
        grads = ops.grad_hat(ops.rfft(mu), *ks)
        J = [torch.einsum(FLUX_EINSUM[2], M, ops.irfft(gr)) for gr in grads]
        return ops.div_hat(*[ops.rfft(j) / N for j in J], *ks)


class SixSpecies2DSlab(SlabPhysics):
    """:class:`SixSpecies2D` on a slab: the same operations, every transform the slab's."""

    reads_pointwise_fields = True

    def mobility(self, rho, T):
        return gradient_mobility(self.model, self.guard(rho), self.ops)

    def drift(self, rho_hat, rho, M, boxes, T):
        model, ops, n = self.model, self.ops, self.n
        N = math.prod(ops.grid)
        B, grid = rho.shape[0], ops.real_shape
        kbt = (model.kB * T).to(rho.dtype).view(B, 1, 1).expand(B, *grid).reshape(-1)
        mu = self.pointwise_mu(rho.permute(*CHANNEL_LAST[2]).reshape(-1, n), kbt)
        mu = mu.view(B, *grid, n).permute(*CHANNEL_SECOND[2])
        W = model.kernel.w_hat(torch.sqrt(k_squared(ops.k_axes(boxes)))[:, 0])
        rh = ops.rfft(rho).permute(*CHANNEL_LAST[2])
        term = torch.einsum("b...ij,b...j->b...i", W.to(rh.dtype), rh)
        mu = mu + ops.irfft(term.permute(*CHANNEL_SECOND[2]))
        ks = ops.k_axes(boxes)
        grads = ops.grad_hat(ops.rfft(mu), *ks)
        J = [torch.einsum(FLUX_EINSUM[2], M, gr) for gr in ops.irfft_many(grads)]
        return ops.div_hat(*[j / N for j in ops.rfft_many(J)], *ks)


register_slab_physics(SixSpecies2D, SixSpecies2DSlab)
