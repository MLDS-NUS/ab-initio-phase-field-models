"""The Euclidean projection onto the trust domain ``rho >= 0``, ``sum rho / inner >= 1``, ``sum rho / outer <= 1``
for any number of species: :func:`aipf.solve.trust_domain.project_trust_domain` and the function it calls for other
than two species, :func:`~aipf.solve.trust_domain.nearest_in_domain`, which the fast solver calls too.

The reference (:func:`_by_enumeration`) tries every face of the domain in float64: every set of species held at zero,
with neither plane, the inner one or the outer one active. The projection onto a convex polyhedron is the projection
onto the plane of the face it lies on, so it is the nearest of the candidates that lie in the domain. Rows: around the
domain, far outside it, with negative entries, with a species absent (exactly zero), and on the domain's corners."""
from __future__ import annotations

import itertools

import pytest
import torch

from aipf.solve import trust_domain
from aipf.solve.trust_domain import in_domain, nearest_in_domain, project_trust_domain
from aipf.system import TrustDomain

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
DTYPES = [torch.float32, torch.float64]

DOMAINS = {"one": TrustDomain(inner=(0.2,), outer=(0.8,)),
           "two": TrustDomain(inner=(0.424, 0.252), outer=(1.036, 0.628)),
           "three_equal": TrustDomain(inner=(0.053,) * 3, outer=(0.098,) * 3),
           "three": TrustDomain(inner=(0.05, 0.06, 0.04), outer=(0.09, 0.11, 0.10)),
           "three_wide": TrustDomain(inner=(0.5, 0.02, 0.1), outer=(0.6, 3.0, 0.11)),
           "four": TrustDomain(inner=(0.05, 0.06, 0.04, 0.07), outer=(0.09, 0.11, 0.10, 0.12))}
MORE_THAN_TWO = [name for name, d in DOMAINS.items() if d.n_species > 2]


def _rows(domain, n_rows=400, seed=0):
    """Float64 rows ``(N, n)`` in units of the outer intercepts: around the domain, ten times farther out, with one
    species exactly zero (every species in turn), all zero, and the domain's corners."""
    g = torch.Generator().manual_seed(seed)
    n = domain.n_species
    inner, outer = (torch.tensor(v, dtype=torch.float64) for v in (domain.inner, domain.outer))
    near = (torch.randn(n_rows, n, dtype=torch.float64, generator=g) + 0.5) * outer * 2.0 / n
    absent = near[:60 * n].clone()
    absent[torch.arange(len(absent)), torch.arange(len(absent)) % n] = 0.0
    return torch.cat([near, 10.0 * near[:100], absent, torch.zeros(1, n, dtype=torch.float64),
                      torch.diag(inner), torch.diag(outer)])


def _by_enumeration(p, domain, tol=1e-12):
    """The projection of every float64 row of ``p``, by trying every face of the domain."""
    n = domain.n_species
    a, b = (1.0 / torch.tensor(v, dtype=torch.float64) for v in (domain.inner, domain.outer))
    best = torch.full_like(p, float("nan"))
    best_d = torch.full(p.shape[:1], float("inf"), dtype=torch.float64)
    for free in itertools.product((False, True), repeat=n):
        free = torch.tensor(free)
        for v in (None, a, b):
            r = torch.where(free, p, 0.0)
            if v is not None:
                if not bool(free.any()):
                    continue
                on = torch.where(free, v, 0.0)
                r = r + ((1.0 - r @ on) / (on @ on)).unsqueeze(-1) * on
            inside = (r >= -tol).all(-1) & (r @ a >= 1.0 - tol) & (r @ b <= 1.0 + tol)
            d = torch.where(inside, ((r - p) ** 2).sum(-1), float("inf"))
            best = torch.where((d < best_d).unsqueeze(-1), r, best)
            best_d = torch.minimum(d, best_d)
    assert bool(torch.isfinite(best).all())
    return best


def _tol(p, dtype):
    """Round-off of a projection of ``p``: a few ulps of each row's largest entry, or of the domain's scale 1. For two
    species the square root of it: they take the nearest of four edges by comparing squared distances, and near a
    corner two edges' distances agree to round-off where their points still differ by its square root."""
    eps = 16 * torch.finfo(dtype).eps
    return (eps ** 0.5 if p.shape[-1] == 2 else eps) * p.abs().amax(-1, keepdim=True).clamp(min=1.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(DOMAINS))
def test_the_projection_is_the_nearest_point_of_the_domain(name, device, dtype):
    domain = DOMAINS[name]
    p = _rows(domain).to(dtype)                      # the reference projects the rounded rows
    ref = _by_enumeration(p.double(), domain)
    got = project_trust_domain(p.to(device), domain)
    assert got.dtype == dtype and got.device.type == device and got.shape == p.shape
    got = got.cpu().double()
    assert bool(((got - ref).abs() <= _tol(p.double(), dtype)).all()), float((got - ref).abs().max())
    # the rows reach every part of the domain's boundary: both planes, with and without a species at zero, the
    # species' axes, and points inside it
    inner, outer = (torch.tensor(v, dtype=torch.float64) for v in (domain.inner, domain.outer))
    low, high = ((ref / v).sum(-1) - 1.0 for v in (inner, outer))
    for plane in (low, high):
        zeros = (ref == 0.0).sum(-1)[plane.abs() < 1e-9]
        assert set(zeros.tolist()) == set(range(domain.n_species)), zeros.unique()
    assert bool(in_domain(p.double(), domain).any())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", MORE_THAN_TWO)
def test_the_projected_rows_satisfy_the_constraints_and_stay_where_they_are(name, device, dtype):
    domain = DOMAINS[name]
    p = _rows(domain, seed=1).to(device, dtype)
    r = project_trust_domain(p, domain)
    tol = _tol(p, dtype)
    inner, outer = (torch.tensor(v, dtype=dtype, device=device) for v in (domain.inner, domain.outer))
    assert bool((r >= 0.0).all())
    slack = tol.squeeze(-1) * domain.n_species / min(domain.inner)
    assert bool(((r / inner).sum(-1) >= 1.0 - slack).all()) and bool(((r / outer).sum(-1) <= 1.0 + slack).all())
    assert bool(((project_trust_domain(r, domain) - r).abs() <= tol).all())
    inside = in_domain(p, domain)
    assert 0 < int(inside.sum()) < len(p)
    assert torch.equal(r[inside], p[inside])                                       # bit for bit


def _off_the_plane(r, p, domain):
    """How far each projected row ``r`` is from the plane that ``max(p, 0)`` fails: ``|sum r / c - 1|`` in float64, with
    the intercepts ``c`` as ``r``'s dtype holds them."""
    inner, outer = (torch.tensor(v, dtype=p.dtype, device=p.device) for v in (domain.inner, domain.outer))
    low = (p.clamp(min=0.0) / inner).sum(-1, keepdim=True) < 1.0
    return ((r.double() / torch.where(low, inner, outer).double()).sum(-1) - 1.0).abs()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("small", [0, 1, 2])
def test_a_species_at_zero_stays_there_beside_much_larger_intercepts(small, device, dtype):
    """Cells a few ulps below the inner plane without the species whose intercepts are 100 times smaller: it leaves
    zero within round-off of where the plane is reached, and one ulp of density in it counts 100 times on the plane."""
    inner = torch.tensor([0.47, 0.53, 0.41], dtype=torch.float64)
    inner[small] /= 100.0
    domain = TrustDomain(inner=inner.tolist(), outer=(2.0 * inner).tolist())
    eps = torch.finfo(dtype).eps
    g = torch.Generator().manual_seed(4)
    x = torch.rand(20000, 1, dtype=torch.float64, generator=g)
    ulps = torch.randint(1, 5, (20000, 1), generator=g).double()
    others = [i for i in range(3) if i != small]
    p = torch.zeros(20000, 3, dtype=torch.float64)
    p[:, others] = inner[others] * torch.cat([x, 1.0 - x], 1) * (1.0 - ulps * eps)
    p = p.to(device, dtype)
    p = p[~in_domain(p, domain)]
    assert len(p) > 5000 and bool((p[:, small] == 0.0).all())
    assert float(_off_the_plane(project_trust_domain(p, domain), p, domain).max()) <= 16 * eps


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", MORE_THAN_TWO)
def test_rows_far_outside_land_on_the_plane(name, device, dtype):
    """However far a row is, its projection is on the plane at round-off (where on the plane, it can only know to the
    round-off of the row itself)."""
    domain = DOMAINS[name]
    for size in (1.0, 1e3, 1e6):
        p = (size * _rows(domain, seed=6)[:500] / max(domain.outer)).to(device, dtype)
        p = p[~in_domain(p.clamp(min=0.0), domain)]                            # else max(p, 0) is the projection
        assert len(p) > 200
        assert float(_off_the_plane(project_trust_domain(p, domain), p, domain).max()) <= 16 * torch.finfo(dtype).eps


@pytest.mark.parametrize("name", list(DOMAINS))
def test_a_field_inside_the_domain_is_returned_itself(name):
    """The rollouts' projections read "every cell is admissible" from the identity of the returned tensor."""
    domain = DOMAINS[name]
    p = _rows(domain)
    p = p[in_domain(p, domain)]
    assert len(p) > 0 and project_trust_domain(p, domain) is p


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_shape_of_the_rows_is_kept_and_does_not_matter(dtype):
    domain = DOMAINS["three"]
    p = _rows(domain)[:360].to(dtype)
    flat = project_trust_domain(p, domain)
    assert torch.equal(project_trust_domain(p.view(4, 9, 10, 3), domain), flat.view(4, 9, 10, 3))
    # every row at once, those inside too, as the fast solver calls it
    inner, outer = (torch.tensor(v, dtype=dtype) for v in (domain.inner, domain.outer))
    whole = nearest_in_domain(p.view(4, 90, 3), inner, outer).view(-1, 3)
    assert bool(((whole - flat).abs() <= _tol(p, dtype)).all())


def test_two_species_keep_the_edge_projection(monkeypatch):
    """Two species project onto the trapezoid's edges, which the published rollouts ran, not through the general
    function, though the two agree at round-off."""
    domain = DOMAINS["two"]
    p = _rows(domain)
    inner, outer = (torch.tensor(v, dtype=torch.float64) for v in (domain.inner, domain.outer))
    general = nearest_in_domain(p, inner, outer)

    def refuse(*args):
        raise AssertionError("two species went through nearest_in_domain")
    monkeypatch.setattr(trust_domain, "nearest_in_domain", refuse)
    assert bool(((project_trust_domain(p, domain) - general).abs() <= _tol(p, torch.float64)).all())


def test_a_row_with_a_nan_keeps_it():
    domain = DOMAINS["three"]
    p = torch.tensor([[0.2, float("nan"), -0.1], [0.2, 0.0, 0.0]], dtype=torch.float64)
    r = project_trust_domain(p, domain)
    assert bool(r[0].isnan().any()) and torch.allclose(r[1], torch.tensor([0.09, 0.0, 0.0], dtype=torch.float64))


@cuda
def test_cuda_the_projection_waits_on_nothing_and_replays_in_a_graph():
    domain = DOMAINS["three"]
    inner, outer = (torch.tensor(v, device="cuda") for v in (domain.inner, domain.outer))
    a, b = (_rows(domain, seed=s).float().cuda() for s in (2, 3))
    p = a.clone()
    before = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        ref = [nearest_in_domain(x, inner, outer) for x in (a, b)]
    finally:
        torch.cuda.set_sync_debug_mode(before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = nearest_in_domain(p, inner, outer)
    for x, want in zip((a, b), ref):
        p.copy_(x)
        graph.replay()
        assert torch.equal(out, want)
