"""``aipf.pipeline.structure_factor``: the constrained fit of ``S_cc(0)``, its error and ``gamma``.

Synthetic curves throughout. Two species are held to ``scipy.optimize.curve_fit`` on the Ornstein-Zernike
form, more species to matrices known in advance and to the symmetries the fit must have.
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest
from scipy.optimize import curve_fit

from aipf.pipeline import structure_factor
from aipf.pipeline.structure_factor import (
    ShellStructureFactor,
    concentration_structure_factor,
    fit_concentration_zero,
)

_K_MIN = 0.12


def _shells(count: int) -> tuple[np.ndarray, np.ndarray]:
    """``(k, n_modes)`` of the first shells of a cubic box, the modes counted from their integer labels."""
    axis = np.arange(-8, 9)
    squares = np.sum(np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3) ** 2, axis=1)
    numbers = np.bincount(squares)[1:64]
    present = np.flatnonzero(numbers)[:count]
    return _K_MIN * np.sqrt(present + 1.0), numbers[present]


def _positive(rng, m: int, low: float, high: float) -> np.ndarray:
    """A random symmetric matrix with eigenvalues between ``low`` and ``high``."""
    q, _ = np.linalg.qr(rng.normal(size=(m, m)))
    return (q * rng.uniform(low, high, size=m)) @ q.T


def _root(matrix) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(values)) @ vectors.T


def _model(k, A, L) -> np.ndarray:
    return np.linalg.inv(A + k[:, None, None] ** 2 * L)


def _sampled(rng, S, n_modes, frames: int = 20) -> np.ndarray:
    """Covariances measured on ``frames * n_modes`` Gaussian draws, so symmetric, positive and noisy."""
    out = []
    for matrix, number in zip(S, n_modes):
        draws = np.linalg.cholesky(matrix) @ rng.normal(size=(len(matrix), frames * int(number)))
        out.append(draws @ draws.T / draws.shape[1])
    return np.array(out)


def _curve(seed: int):
    """One noisy two-species curve: ``(k, S, n_modes)`` with 5 % noise per shell."""
    rng = np.random.default_rng(seed)
    k, n_modes = _shells(15)
    clean = rng.uniform(0.1, 2.0) / (1.0 + rng.uniform(1.0, 30.0) * k ** 2)
    return k, clean * (1.0 + 0.05 * rng.normal(size=k.size)), n_modes


def _ornstein_zernike(k, S, sigma):
    return curve_fit(lambda k, a, b: a / (1.0 + b * k ** 2), k, S, p0=(S[0], 1.0), sigma=sigma,
                     bounds=(0.0, np.inf), ftol=1e-14, xtol=1e-14, gtol=1e-14)


def _fit(k, S, n_modes, *, ideal=((0.21,),), k_max: float = 10.0):
    S = np.asarray(S)
    return fit_concentration_zero(k, S[:, None, None] if S.ndim == 1 else S, n_modes, ideal=np.array(ideal),
                                  k_max=k_max)


def _assert_failed(fit, m: int, n_shells: int) -> None:
    assert not fit.converged
    assert fit.reason
    assert fit.n_shells == n_shells
    for name, shape in (("S_cc0", (m, m)), ("A", (m, m)), ("L", (m, m)), ("sigma", (m, m)), ("gamma", (m,))):
        assert getattr(fit, name).shape == shape
        assert np.all(np.isnan(getattr(fit, name)))


# ---------------------------------------------------------------------------
# two species: the Ornstein-Zernike curve
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_two_species_is_the_ornstein_zernike_fit(seed):
    k, S, n_modes = _curve(seed)
    (a, b), covariance = _ornstein_zernike(k, S, 1.0 / n_modes)
    fit = _fit(k, S, n_modes)
    assert fit.converged and fit.reason == "" and fit.n_shells == 15
    np.testing.assert_allclose(fit.S_cc0, [[a]], rtol=1e-6)
    np.testing.assert_allclose(fit.sigma, [[math.sqrt(covariance[0, 0])]], rtol=1e-3)
    np.testing.assert_allclose(fit.L / fit.A, [[b]], rtol=1e-5)
    np.testing.assert_allclose(fit.gamma, [0.21 / a], rtol=1e-6)


def test_the_weight_is_the_mode_number_not_its_root():
    k, S, n_modes = _curve(0)
    S[4] *= 1.5
    (by_number, _), _ = _ornstein_zernike(k, S, 1.0 / n_modes)
    (by_root, _), _ = _ornstein_zernike(k, S, 1.0 / np.sqrt(n_modes))
    measured = _fit(k, S, n_modes).S_cc0[0, 0]
    assert measured == pytest.approx(by_number, rel=1e-6)
    assert abs(measured / by_root - 1.0) > 1e-3


# ---------------------------------------------------------------------------
# any number of species
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m, rank", [(2, 2), (3, 3), (2, 1), (3, 1)])
def test_known_matrices_are_recovered(m, rank):
    rng = np.random.default_rng(10 * m + rank)
    k, n_modes = _shells(15)
    ideal = _positive(rng, m, 0.05, 0.3)
    A = _positive(rng, m, 1.0, 20.0)
    factor = rng.normal(size=(m, rank))
    L = 10.0 * factor @ factor.T
    fit = _fit(k, _model(k, A, L), n_modes, ideal=ideal)
    assert fit.converged
    np.testing.assert_allclose(fit.A, A, rtol=1e-6)
    np.testing.assert_allclose(fit.L, L, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(fit.S_cc0, np.linalg.inv(A), rtol=1e-6)
    np.testing.assert_allclose(fit.gamma, np.linalg.eigvalsh(_root(ideal) @ A @ _root(ideal)), rtol=1e-6)


@pytest.mark.parametrize("counts", [(500, 300, 200), (400, 300, 200, 100)])
def test_gamma_does_not_depend_on_the_order_of_the_species(counts):
    rng = np.random.default_rng(len(counts))
    n = len(counts)
    k, n_modes = _shells(12)
    clean = _model(k, _positive(rng, n, 5.0, 60.0), _positive(rng, n, 10.0, 200.0))
    S = _sampled(rng, clean, n_modes)
    gammas = []
    for order in itertools.permutations(range(n)):
        order = list(order)
        sf = ShellStructureFactor(k=k, S=S[:, order][:, :, order], n_modes=n_modes, volume=1.0e4)
        S_cc, ideal = concentration_structure_factor(sf, np.array(counts)[order])
        fit = fit_concentration_zero(k, S_cc, n_modes, ideal=ideal, k_max=10.0)
        assert fit.converged
        gammas.append(fit.gamma)
    assert np.all(np.diff(gammas[0]) > 0.0)
    np.testing.assert_allclose(gammas, np.broadcast_to(gammas[0], np.shape(gammas)), rtol=1e-6)


@pytest.mark.parametrize("m", [2, 3])
def test_sigma_is_the_linear_error_of_every_element(m):
    rng = np.random.default_rng(20 + m)
    k, n_modes = _shells(12)
    ideal = _positive(rng, m, 0.05, 0.3)
    S = _sampled(rng, _model(k, _positive(rng, m, 5.0, 30.0), _positive(rng, m, 20.0, 100.0)), n_modes)
    fit = _fit(k, S, n_modes, ideal=ideal)
    assert fit.converged
    rows, cols = np.tril_indices(m)
    whiten = np.linalg.inv(_root(ideal))

    def matrices(elements):
        out = np.zeros((2, m, m))
        out[:, rows, cols] = out[:, cols, rows] = elements.reshape(2, -1)
        return out

    def residual(elements):
        return (n_modes[:, None, None] * (whiten @ (S - _model(k, *matrices(elements))) @ whiten)).ravel()

    def limit(elements):
        return np.linalg.inv(matrices(elements)[0]).ravel()

    best = np.concatenate([fit.A[rows, cols], fit.L[rows, cols]])
    steps = 1e-4 * np.eye(best.size)
    by_residual, by_limit = (np.array([(f(best + h) - f(best - h)) / 2e-4 for h in steps]).T for f in (residual, limit))
    chi2 = np.sum(residual(best) ** 2) / (k.size * rows.size - best.size)
    covariance = by_limit @ (chi2 * np.linalg.inv(by_residual.T @ by_residual)) @ by_limit.T
    np.testing.assert_allclose(fit.sigma, np.sqrt(np.diag(covariance)).reshape(m, m), rtol=1e-6)


def test_an_absent_species_gives_the_two_species_fit():
    rng = np.random.default_rng(7)
    k, n_modes = _shells(12)
    S = _sampled(rng, _model(k, _positive(rng, 2, 5.0, 60.0), _positive(rng, 2, 10.0, 200.0)), n_modes)
    wide = np.zeros((k.size, 3, 3))
    wide[np.ix_(range(k.size), (0, 2), (0, 2))] = S
    fits = []
    for block, counts in ((S, (600, 400)), (wide, (600, 0, 400))):
        sf = ShellStructureFactor(k=k, S=block, n_modes=n_modes, volume=1.0e4)
        S_cc, ideal = concentration_structure_factor(sf, counts)
        fits.append(fit_concentration_zero(k, S_cc, n_modes, ideal=ideal, k_max=10.0))
    two, three = fits
    assert two.converged and three.converged
    for name in ("S_cc0", "gamma", "sigma"):
        np.testing.assert_allclose(getattr(three, name), getattr(two, name), rtol=1e-8)


# ---------------------------------------------------------------------------
# what the solver is given: the cost of the definition, its gradient, and the curvature rows
# ---------------------------------------------------------------------------
def _problem(m: int):
    """A least-squares problem far from its minimum, with a parameter vector whose D has a zero column."""
    rng = np.random.default_rng(40 + m)
    k, n_modes = _shells(5)
    W = _sampled(rng, _model(k, _positive(rng, m, 0.3, 2.0), _positive(rng, m, 0.5, 3.0)), n_modes)
    problem = structure_factor._FactoredLeastSquares(k, W, n_modes)
    C = np.linalg.cholesky(_positive(rng, m, 0.5, 1.5))
    D = np.linalg.cholesky(_positive(rng, m, 0.5, 1.5))
    D[:, -1] = 0.0
    lower = np.tril_indices(m)

    def cost(parameters):
        C, D = np.zeros((m, m)), np.zeros((m, m))
        C[lower], D[lower] = np.split(parameters, 2)
        misfit = n_modes[:, None, None] * (W - _model(k, C @ C.T, D @ D.T))
        return 0.5 * np.sum(misfit ** 2)

    return problem, cost, np.concatenate([C[lower], D[lower]])


@pytest.mark.parametrize("m", [1, 2, 3])
def test_the_curvature_rows_leave_the_cost_and_its_gradient(m):
    problem, cost, x = _problem(m)
    n_data = problem.misfit(x).size
    residual, jacobian = problem.residual(x), problem.jacobian(x)
    assert residual.shape == (n_data + x.size,) and jacobian.shape == (n_data + x.size, x.size)
    assert np.any(jacobian[n_data:] != 0.0)
    assert 0.5 * residual @ residual == pytest.approx(cost(x), rel=1e-12)
    np.testing.assert_array_equal(jacobian.T @ residual, jacobian[:n_data].T @ residual[:n_data])
    steps = 1e-6 * np.eye(x.size)
    numeric = np.array([(cost(x + h) - cost(x - h)) / 2e-6 for h in steps])
    np.testing.assert_allclose(jacobian.T @ residual, numeric, rtol=0.0, atol=1e-6 * np.abs(numeric).max())


@pytest.mark.parametrize("m", [1, 2, 3])
def test_the_curvature_rows_are_the_second_derivative_the_jacobian_lacks(m):
    problem, cost, x = _problem(m)
    n_data = problem.misfit(x).size
    jacobian = problem.jacobian(x)
    data, extra = jacobian[:n_data], jacobian[n_data:]
    step = 1e-4
    steps = step * np.eye(x.size)
    hessian = np.array([[(cost(x + a + b) - cost(x + a - b) - cost(x - a + b) + cost(x - a - b)) / (4 * step ** 2)
                         for b in steps] for a in steps])
    missing = problem.second_order(x)
    np.testing.assert_allclose(data.T @ data + missing, hessian, rtol=0.0, atol=1e-5 * np.abs(hessian).max())
    # The rows carry its positive part: what is left over is negative and orthogonal to it.
    left = missing - extra.T @ extra
    tolerance = 1e-10 * np.abs(missing).max()
    assert np.linalg.eigvalsh(left).max() <= tolerance
    np.testing.assert_allclose(extra @ left, 0.0, atol=tolerance * np.abs(extra).max())


# ---------------------------------------------------------------------------
# the edges of the constraints
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 2, 3])
def test_a_diverging_run_has_a_tiny_gamma(m):
    k, n_modes = _shells(15)
    turn, _ = np.linalg.qr(np.random.default_rng(m).normal(size=(m, m)))
    along = np.full((k.size, m), 0.2)
    along[:, 0] = 1e-3 * k ** -4
    S = np.einsum("ai,si,bi->sab", turn, along, turn)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = _fit(k, S, n_modes, ideal=0.21 * np.eye(m))
    assert fit.converged
    assert 0.0 <= fit.gamma[0] < 1e-3
    assert np.all(np.isfinite(fit.S_cc0))
    assert np.all(np.isfinite(fit.sigma))


def test_a_flat_curve_has_no_length():
    k, n_modes = _shells(15)
    fit = _fit(k, np.full(k.size, 0.17), n_modes)
    assert fit.converged
    assert 0.0 <= fit.L[0, 0] <= 1e-6
    assert fit.S_cc0[0, 0] == pytest.approx(0.17, abs=1e-6)


def test_a_curve_that_rises_from_zero_wavenumber_is_outside_the_form():
    """The known limit of the form: ``L`` cannot be negative, so ``S_cc(0)`` of a rising curve comes out too high."""
    k, n_modes = _shells(15)
    true = 0.07
    fit = _fit(k, true + 0.2 * k ** 2, n_modes)
    assert fit.converged
    assert 0.0 <= fit.L[0, 0] < 1e-6
    assert fit.S_cc0[0, 0] > 1.05 * true


def test_the_limit_is_strict():
    k, S, n_modes = _curve(1)
    limit = float(k[6])
    S_outlier = S.copy()
    S_outlier[6:] *= 50.0
    fit = _fit(k, S_outlier, n_modes, k_max=limit)
    inside = _fit(k[:6], S[:6], n_modes[:6])
    assert fit.n_shells == 6
    np.testing.assert_array_equal(fit.S_cc0, inside.S_cc0)


# ---------------------------------------------------------------------------
# a fit that cannot be made, and input that is refused
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 2])
def test_too_few_shells_say_so(m):
    k, n_modes = _shells(6)
    S = np.broadcast_to(np.eye(m), (6, m, m))
    fit = _fit(k, S, n_modes, ideal=np.eye(m), k_max=float(k[2]))
    _assert_failed(fit, m, 2)
    assert fit.reason.startswith("2 shells ")
    arrays = [fit.S_cc0, fit.A, fit.L, fit.sigma, fit.gamma]
    assert not any(np.shares_memory(one, other) for one, other in itertools.combinations(arrays, 2))


def test_a_solver_that_stops_early_says_so(monkeypatch):
    solve = structure_factor.least_squares

    def stopped(*args, **kwargs):
        result = solve(*args, **kwargs)
        result.status = 0
        return result

    k, S, n_modes = _curve(2)
    gamma = _fit(k, S, n_modes).gamma[0]
    monkeypatch.setattr(structure_factor, "least_squares", stopped)
    fit = _fit(k, S, n_modes)
    _assert_failed(fit, 1, 15)
    assert f"smallest gamma {gamma:.3g}" in fit.reason


def test_a_slow_fit_of_a_mixed_state_is_finished():
    """A curve that takes over a thousand evaluations, more than the solver allows if it is not told."""
    rng = np.random.default_rng(4544)
    k, n_modes = _shells(4)
    S = _sampled(rng, _model(k, _positive(rng, 2, 0.2, 3.0), _positive(rng, 2, 1.0, 30.0)), n_modes)
    fit = _fit(k, S, n_modes, ideal=np.eye(2))
    assert fit.converged, fit.reason
    np.testing.assert_allclose(fit.gamma, [0.439573, 2.752553], rtol=1e-5)


def test_a_curve_without_a_start_says_so():
    k, n_modes = _shells(6)
    fit = _fit(k, np.zeros((6, 2, 2)), n_modes, ideal=np.eye(2))
    _assert_failed(fit, 2, 6)
    assert "start" in fit.reason


def test_bad_input_is_refused():
    k, S, n_modes = _curve(3)
    S = S[:, None, None]
    good = dict(k=k, S_cc=S, n_modes=n_modes, ideal=np.array([[0.21]]), k_max=10.0)

    def refused(match, **changed):
        call = {**good, **changed}
        with pytest.raises(ValueError, match=match):
            fit_concentration_zero(call["k"], call["S_cc"], call["n_modes"], ideal=call["ideal"],
                                   k_max=call["k_max"])

    holed = S.copy()
    holed[5] = np.nan
    refused("^S_cc ", S_cc=holed)
    refused("^n_modes", n_modes=np.where(np.arange(k.size) == 3, 0, n_modes))
    refused("^n_modes", n_modes=np.where(np.arange(k.size) == 3, np.nan, n_modes))
    refused("^ideal", ideal=np.array([[0.0]]))
    refused("^ideal", ideal=np.array([[np.nan]]))
    refused("^ideal", ideal=np.array([[-0.21]]))
    refused("^ideal", ideal=np.eye(2))
    refused("^n_modes", n_modes=n_modes[:-1])
    refused("^S_cc ", S_cc=S[:-1])
    refused("^S_cc ", S_cc=S[:, 0, 0])
    refused("^k_max=", k_max=np.nan)
    refused("^k_max=", k_max=np.inf)
    refused("^k=", k=np.where(np.arange(k.size) == 3, np.nan, k))
    refused("^k=", k=k[::-1])

    lopsided = np.broadcast_to(np.array([[1.0, 0.3], [0.1, 1.0]]), (k.size, 2, 2))
    refused("symmetric", S_cc=lopsided, ideal=np.eye(2))
    refused("symmetric", S_cc=np.broadcast_to(np.eye(2), (k.size, 2, 2)), ideal=np.array([[1.0, 0.3], [0.1, 1.0]]))
    refused("^S_cc .*negative eigenvalue", S_cc=np.where(np.arange(k.size)[:, None, None] == 5, -1e-12, S))
    # A hole at or above the limit is never read.
    assert _fit(k, holed, n_modes, k_max=float(k[5])).n_shells == 5


@pytest.mark.parametrize("m", [1, 2, 3])
def test_a_negative_structure_factor_is_refused(m):
    k, n_modes = _shells(8)
    turn, _ = np.linalg.qr(np.random.default_rng(m).normal(size=(m, m)))

    def curve(share: float) -> np.ndarray:
        """Shells 5 and 7 have the lowest eigenvalue ``-share`` times the largest one."""
        values = np.full((k.size, m), 0.2)
        values[[5, 7], 0] = -0.2 * share
        S = np.einsum("ai,si,bi->sab", turn, values, turn)
        return 0.5 * (S + S.transpose(0, 2, 1))

    for share in (1.0, 1e-5):
        with pytest.raises(ValueError, match=f"S_cc has a negative eigenvalue at k={k[5]:.6g}: "):
            _fit(k, curve(share), n_modes, ideal=0.21 * np.eye(m))
    if m > 1:                                                   # one mode has no larger eigenvalue to be small against
        assert _fit(k, curve(1e-7), n_modes, ideal=0.21 * np.eye(m)).n_shells == 8
    assert _fit(k, curve(1.0), n_modes, ideal=0.21 * np.eye(m), k_max=float(k[5])).n_shells == 5
