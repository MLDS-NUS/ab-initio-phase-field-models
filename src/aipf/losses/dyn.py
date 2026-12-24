"""L_dyn: the weak-form drift residual, single or paired."""
from __future__ import annotations

import torch


def dyn_per_sample(residual: torch.Tensor, k2: torch.Tensor, mult: torch.Tensor,
                   band: torch.Tensor, *, alpha: float, eps: float = 1e-12) -> torch.Tensor:
    """``sum(band * mult * (alpha*r2 + (1-alpha)*r2/(k2+eps))) / n_band`` per sample, ``(B,)``."""
    r2 = residual.abs().pow(2) if residual.is_complex() else residual.pow(2)
    r2 = r2 * mult
    per_mode = alpha * r2 + (1.0 - alpha) * r2 / (k2 + eps)
    per_mode = per_mode * band
    reduce_dims = tuple(range(1, per_mode.dim()))
    band_dims = tuple(range(1, band.dim()))
    n_band = band.to(per_mode.dtype).sum(dim=band_dims).clamp(min=1)
    return per_mode.sum(dim=reduce_dims) / n_band


def _batch_mean(per_sample: torch.Tensor, sample_weight: torch.Tensor | None,
                weight_eps: float) -> torch.Tensor:
    """The plain batch mean, or ``sum(w q) / (sum(w) + weight_eps)`` with weights ``w``."""
    if sample_weight is None:
        return per_sample.mean()
    w = sample_weight.to(per_sample.dtype)
    return (w * per_sample).sum() / (w.sum() + weight_eps)


def l_dyn(residual: torch.Tensor, k2: torch.Tensor, mult: torch.Tensor,
          band: torch.Tensor, *, alpha: float, eps: float = 1e-12,
          weight_eps: float = 1e-12,
          sample_weight: torch.Tensor | None = None) -> torch.Tensor:
    """``sum(band * mult * (alpha*r2 + (1-alpha)*r2/(k2+eps))) / n_band``, then a (weighted) batch mean.

    ``residual`` is ``(B, n_species, *grid)`` in k-space; ``alpha`` is required. ``eps`` floors ``k2`` only,
    ``weight_eps`` floors ``sum(sample_weight)``."""
    return _batch_mean(dyn_per_sample(residual, k2, mult, band, alpha=alpha, eps=eps),
                       sample_weight, weight_eps)


def l_dyn_pair(residual_a: torch.Tensor, residual_b: torch.Tensor, k2: torch.Tensor,
               mult: torch.Tensor, band: torch.Tensor, *, alpha: float, eps: float = 1e-12,
               weight_eps: float = 1e-12,
               sample_weight: torch.Tensor | None = None) -> torch.Tensor:
    """The paired form: the two block residuals' per-sample values averaged, then the batch mean.

    ``residual_a``, ``residual_b`` are each shaped as :func:`l_dyn`'s ``residual``."""
    per_sample = (dyn_per_sample(residual_a, k2, mult, band, alpha=alpha, eps=eps)
                  + dyn_per_sample(residual_b, k2, mult, band, alpha=alpha, eps=eps))
    return _batch_mean(0.5 * per_sample, sample_weight, weight_eps)
