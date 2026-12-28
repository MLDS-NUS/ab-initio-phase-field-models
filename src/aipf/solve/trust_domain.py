"""The trust domain's predicate and projection, for any number of species: core owns the geometry, never the numbers.
``rho_i >= 0``, ``sum_i rho_i / inner_i >= 1``, ``sum_i rho_i / outer_i <= 1``, plus an optional ``T_range``.
The experiment declares the :class:`~aipf.system.TrustDomain`; there is no default."""
from __future__ import annotations

from typing import Optional

import torch

from aipf.system import TrustDomain


def in_domain(rho: torch.Tensor, domain: Optional[TrustDomain],
              T: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Boolean mask ``rho.shape[:-1]``: is each ``(..., n_species)`` row inside ``domain``.
    ``domain=None`` raises. ``T`` is required exactly when ``domain.T_range`` is set."""
    if domain is None:
        raise ValueError(
            "in_domain requires a declared TrustDomain: core carries no "
            "default trapezoid corners. A system's "
            "trust domain belongs in that system's own experiment module, "
            "e.g. experiments/<name>/system.py, not in aipf.solve.")
    if rho.shape[-1] != domain.n_species:
        raise ValueError(
            f"rho has {rho.shape[-1]} channels but domain declares "
            f"{domain.n_species} (inner={domain.inner!r})")
    inner = torch.as_tensor(domain.inner, dtype=rho.dtype, device=rho.device)
    outer = torch.as_tensor(domain.outer, dtype=rho.dtype, device=rho.device)

    nonneg = (rho >= 0.0).all(dim=-1)
    inside_inner_edge = (rho / inner).sum(dim=-1) >= 1.0
    inside_outer_edge = (rho / outer).sum(dim=-1) <= 1.0
    mask = nonneg & inside_inner_edge & inside_outer_edge

    if domain.T_range is not None:
        if T is None:
            raise ValueError(
                f"domain declares T_range={domain.T_range!r} but no T was "
                f"given: this domain's density trapezoid is not the whole "
                f"predicate")
        lo, hi = domain.T_range
        T_t = torch.as_tensor(T, dtype=rho.dtype, device=rho.device)
        mask = mask & (T_t >= lo) & (T_t <= hi)
    return mask


def nearest_in_domain(p: torch.Tensor, inner: torch.Tensor, outer: torch.Tensor) -> torch.Tensor:
    """The Euclidean projection of every row of ``p`` ``(..., n)`` onto the domain with the intercepts ``inner``
    and ``outer`` ``(n,)`` (tensors of ``p``'s dtype and device), exact up to round-off for any ``n``.

    As ``inner < outer`` in every channel, the two planes do not meet in ``rho >= 0``, so at most one of them holds
    the projection: where ``max(p, 0)`` satisfies both inequalities it is the projection; elsewhere, with ``c`` the
    intercepts of the plane it fails, ``rho = max(p + s / c, 0)`` with the number ``s`` that gives
    ``sum_i rho_i / c_i = 1``. That sum grows with ``s``, and species ``i`` leaves zero at ``s = -t_i``,
    ``t_i = p_i c_i``: so ``rho_i > 0`` exactly where the sum at ``s = -t_i`` is below one. The other species are set
    to zero, and with ``s`` solved from those that are positive, ``w_j = 1 / c_j^2`` for them and zero for the rest,
    ``rho_i = (1 - sum_j (t_j - t_i) w_j) / (c_i sum_j w_j)``. In these differences a row lands on the plane at
    round-off however far ``p`` is from it and however uneven the intercepts are, which ``p + s / c`` does not.

    A fixed sequence of elementwise operations and sums over the species, ``n^2`` numbers per row: no sort, no
    iteration and no wait on the host, so that a CUDA graph can capture it. A row with a NaN keeps one."""
    q = p.clamp(min=0.0)
    low = (q / inner).sum(dim=-1, keepdim=True) < 1.0                        # as in_domain evaluates them
    high = (q / outer).sum(dim=-1, keepdim=True) > 1.0
    del q
    c = torch.where(low, inner, outer)
    t, w = p * c, c ** -2
    # t_j - t_i is built twice, so that one array of n^2 numbers per row is held at a time
    zero = (t.unsqueeze(-2) - t.unsqueeze(-1)).clamp_(min=0.0).mul_(w.unsqueeze(-2)).sum(dim=-1) >= 1.0
    w = w.masked_fill(zero, 0.0)
    num = 1.0 - (t.unsqueeze(-2) - t.unsqueeze(-1)).mul_(w.unsqueeze(-2)).sum(dim=-1)
    rho = (num / (c * w.sum(dim=-1, keepdim=True))).masked_fill(zero, 0.0)
    return torch.where(low | high, rho, p).clamp_(min=0.0)


def project_trust_domain(rho: torch.Tensor, domain: TrustDomain) -> torch.Tensor:
    """Euclidean projection of out-of-domain ``(..., n_species)`` rows onto the domain's boundary, exact for any
    number of species: the nearest of the trapezoid's four edges for two, :func:`nearest_in_domain` otherwise.
    Rows inside keep their values, and ``rho`` itself is returned where every row is inside."""
    mask = in_domain(rho, domain)
    if bool(mask.all()):
        return rho
    n = domain.n_species
    flat = rho.reshape(-1, n)
    outside = ~mask.reshape(-1)
    out = flat.clone()
    p = flat[outside]
    if n == 2:
        out[outside] = _nearest_edge_point(p, domain)
    else:
        kw = dict(dtype=rho.dtype, device=rho.device)
        out[outside] = nearest_in_domain(p, torch.as_tensor(domain.inner, **kw), torch.as_tensor(domain.outer, **kw))
    return out.reshape(rho.shape)


def _nearest_edge_point(p: torch.Tensor, domain: TrustDomain) -> torch.Tensor:
    """Two species: the nearest point to every row of ``p`` ``(N, 2)`` on the trapezoid's four edges."""
    inner_h, inner_k = domain.inner
    outer_h, outer_k = domain.outer
    verts = torch.tensor(
        [(inner_h, 0.0), (outer_h, 0.0), (0.0, outer_k), (0.0, inner_k)],
        dtype=p.dtype, device=p.device)
    a = verts
    b = verts.roll(-1, dims=0)
    best_d = None
    best_q = None
    for i in range(4):
        ai, bi = a[i], b[i]
        ab = bi - ai
        t = ((p - ai) @ ab / (ab @ ab)).clamp(0.0, 1.0)
        q = ai + t.unsqueeze(-1) * ab
        d = ((p - q) ** 2).sum(-1)
        if best_d is None:
            best_d, best_q = d, q
        else:
            better = d < best_d
            best_d = torch.where(better, d, best_d)
            best_q = torch.where(better.unsqueeze(-1), q, best_q)
    return best_q
