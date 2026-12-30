"""``aipf.pipeline.structure_factor``: the two fits of ``S_cc(0)``, its error and ``gamma``.

Synthetic curves throughout. Two species are held to ``scipy.optimize.curve_fit`` on the same form (order 1 is
Ornstein-Zernike), more species to matrices known in advance and to the symmetries the fit must have.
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


def _model(k, A, L, Q=0.0) -> np.ndarray:
    k2 = k[:, None, None] ** 2
    return np.linalg.inv(A + k2 * L + k2 ** 2 * Q)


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


def _fit(k, S, n_modes, *, ideal=((0.21,),), k_max: float = 10.0, order: int = 1):
    S = np.asarray(S)
    return fit_concentration_zero(k, S[:, None, None] if S.ndim == 1 else S, n_modes, ideal=np.array(ideal),
                                  k_max=k_max, order=order)


def _free_matrices(rng, m: int, k):
    """A positive, L and Q of either sign, with an inverse that stays clearly positive up to the last shell."""
    top = k[-1] ** 2
    while True:
        A = _positive(rng, m, 1.0, 20.0)
        L, Q = (_positive(rng, m, -1.0, 1.0) * scale for scale in (20.0 / top, 20.0 / top ** 2))
        grid = np.linspace(0.0, k[-1], 100)[:, None, None] ** 2
        if np.linalg.eigvalsh(A + grid * L + grid ** 2 * Q).min() > 0.5:
            return A, L, Q


def _misfit(fit, k, S, n_modes, ideal) -> float:
    whiten = np.linalg.inv(_root(np.array(ideal)))
    return float(np.sum((n_modes[:, None, None] * (whiten @ (S - _model(k, fit.A, fit.L, fit.Q)) @ whiten)) ** 2))


def _assert_failed(fit, m: int, n_shells: int) -> None:
    assert not fit.converged
    assert fit.reason
    assert fit.n_shells == n_shells
    for name, shape in (*((name, (m, m)) for name in ("S_cc0", "A", "L", "Q", "sigma")), ("gamma", (m,))):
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


@pytest.mark.parametrize("structure_order", [1, 2])
@pytest.mark.parametrize("counts", [(500, 300, 200), (400, 300, 200, 100)])
def test_gamma_does_not_depend_on_the_order_of_the_species(counts, structure_order):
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
        fit = fit_concentration_zero(k, S_cc, n_modes, ideal=ideal, k_max=10.0, order=structure_order)
        assert fit.converged
        gammas.append(fit.gamma)
    assert np.all(np.diff(gammas[0]) > 0.0)
    np.testing.assert_allclose(gammas, np.broadcast_to(gammas[0], np.shape(gammas)), rtol=1e-6)


@pytest.mark.parametrize("m, order", [(2, 1), (3, 1), (2, 2), (3, 2)])
def test_sigma_is_the_linear_error_of_every_element(m, order):
    rng = np.random.default_rng(20 + m)
    k, n_modes = _shells(12)
    ideal = _positive(rng, m, 0.05, 0.3)
    S = _sampled(rng, _model(k, _positive(rng, m, 5.0, 30.0), _positive(rng, m, 20.0, 100.0)), n_modes)
    fit = _fit(k, S, n_modes, ideal=ideal, order=order)
    assert fit.converged
    rows, cols = np.tril_indices(m)
    whiten = np.linalg.inv(_root(ideal))

    def matrices(elements):
        out = np.zeros((order + 1, m, m))
        out[:, rows, cols] = out[:, cols, rows] = elements.reshape(order + 1, -1)
        return out

    def residual(elements):
        return (n_modes[:, None, None] * (whiten @ (S - _model(k, *matrices(elements))) @ whiten)).ravel()

    def limit(elements):
        return np.linalg.inv(matrices(elements)[0]).ravel()

    best = np.concatenate([matrix[rows, cols] for matrix in (fit.A, fit.L, fit.Q)[:order + 1]])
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
        fits.append(fit_concentration_zero(k, S_cc, n_modes, ideal=ideal, k_max=10.0, order=1))
    two, three = fits
    assert two.converged and three.converged
    for name in ("S_cc0", "gamma", "sigma"):
        np.testing.assert_allclose(getattr(three, name), getattr(two, name), rtol=1e-8)


# ---------------------------------------------------------------------------
# order 2: a k^4 term, L and Q of either sign
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_order_two_of_two_species_is_the_scipy_fit(seed):
    k, S, n_modes = _curve(seed)
    start = np.polyfit(k ** 2, 1.0 / S, 2, w=n_modes * S ** 2)[::-1]
    (a, b, c), covariance = curve_fit(lambda k, a, b, c: 1.0 / (a + b * k ** 2 + c * k ** 4), k, S, p0=start,
                                      sigma=1.0 / n_modes, ftol=1e-14, xtol=1e-14, gtol=1e-14, maxfev=20000)
    assert a > 0.0
    fit = _fit(k, S, n_modes, order=2)
    assert fit.converged and fit.reason == "" and fit.n_shells == 15
    np.testing.assert_allclose([fit.A, fit.L, fit.Q], [[[a]], [[b]], [[c]]], rtol=1e-4)
    np.testing.assert_allclose(fit.S_cc0, [[1.0 / a]], rtol=1e-5)
    np.testing.assert_allclose(fit.sigma, [[math.sqrt(covariance[0, 0]) / a ** 2]], rtol=1e-3)
    np.testing.assert_allclose(fit.gamma, [0.21 * a], rtol=1e-5)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("m", [1, 2, 3])
def test_order_two_recovers_known_matrices_of_either_sign(m, seed):
    rng = np.random.default_rng(100 * m + seed)
    k, n_modes = _shells(15)
    ideal = _positive(rng, m, 0.05, 0.3)
    A, L, Q = _free_matrices(rng, m, k)
    fit = _fit(k, _model(k, A, L, Q), n_modes, ideal=ideal, order=2)
    assert fit.converged and fit.positive
    for measured, true in ((fit.A, A), (fit.L, L), (fit.Q, Q), (fit.S_cc0, np.linalg.inv(A))):
        np.testing.assert_allclose(measured, true, rtol=0.0, atol=1e-6 * np.abs(true).max())
    np.testing.assert_allclose(fit.gamma, np.linalg.eigvalsh(_root(ideal) @ A @ _root(ideal)), rtol=1e-6)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_order_two_never_fits_worse_than_order_one(m):
    rng = np.random.default_rng(60 + m)
    k, n_modes = _shells(9)
    ideal = _positive(rng, m, 0.05, 0.3)
    for _ in range(10):
        S = _sampled(rng, _model(k, _positive(rng, m, 1.0, 30.0), _positive(rng, m, 0.0, 100.0)), n_modes)
        one, two = (_fit(k, S, n_modes, ideal=ideal, order=order) for order in (1, 2))
        assert one.converged and two.converged and not one.Q.any() and one.positive
        assert _misfit(two, k, S, n_modes, ideal) <= _misfit(one, k, S, n_modes, ideal) * (1.0 + 1e-9)


def test_order_two_is_held_at_the_shells_and_can_start_from_order_one():
    """A very noisy curve. No straight line of its inverse is positive definite at every shell, so only the solution
    of order 1 is a start; and a solver that is not held at the shells ends beyond infinity at one of them."""
    rng = np.random.default_rng(69)
    k, n_modes = _shells(5)
    S = _sampled(rng, _model(k, _positive(rng, 2, 0.2, 3.0), _positive(rng, 2, 1.0, 30.0)), n_modes, frames=2)
    fit = _fit(k, S, n_modes, ideal=np.eye(2), order=2)
    assert fit.converged and fit.reason == ""
    assert np.linalg.eigvalsh(np.linalg.inv(_model(k, fit.A, fit.L, fit.Q))).min() > 0.0
    np.testing.assert_allclose(fit.gamma[0], 2.177, rtol=1e-3)


def test_order_two_follows_a_curve_that_rises_from_zero_wavenumber():
    k, n_modes = _shells(15)
    A, L, Q = 1.0 / 0.07, -20.0, 30.0
    S = 1.0 / (A + L * k ** 2 + Q * k ** 4)
    assert S[4] > 1.05 * S[0]
    fit = _fit(k, S, n_modes, order=2)
    np.testing.assert_allclose([fit.S_cc0[0, 0], fit.L[0, 0], fit.Q[0, 0]], [0.07, L, Q], rtol=1e-5)
    assert _fit(k, S, n_modes, order=1).S_cc0[0, 0] > 1.05 * 0.07


@pytest.mark.parametrize("m", [1, 2, 3])
def test_an_infinite_limit_is_a_result_of_order_two(m):
    k, n_modes = _shells(15)
    turn, _ = np.linalg.qr(np.random.default_rng(m).normal(size=(m, m)))
    A = turn @ np.diag([-0.1, 5.0, 8.0][:m]) @ turn.T
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = _fit(k, _model(k, A, 40.0 * np.eye(m), 10.0 * np.eye(m)), n_modes, ideal=0.21 * np.eye(m), order=2)
    assert fit.converged and not fit.positive and "infinite" in fit.reason
    assert np.isnan(fit.S_cc0).all() and np.isnan(fit.sigma).all() and not np.shares_memory(fit.S_cc0, fit.sigma)
    assert fit.gamma[0] == 0.0
    np.testing.assert_allclose(fit.gamma[1:], [0.21 * 5.0, 0.21 * 8.0][:m - 1], rtol=1e-6)
    np.testing.assert_allclose(fit.A, A, rtol=0.0, atol=1e-5)


def test_a_small_gamma_beside_a_large_one_is_measured_in_order_two():
    k, n_modes = _shells(15)
    for large, resolved in ((1e6, True), (1e16, False)):
        A = np.diag([0.4, large])
        fit = _fit(k, _model(k, A, 10.0 * np.eye(2), np.zeros((2, 2))), n_modes, ideal=np.eye(2), order=2)
        if resolved:
            np.testing.assert_allclose(fit.gamma, [0.4, large], rtol=1e-5)
        else:
            _assert_failed(fit, 2, 15)
            assert "singular" in fit.reason


@pytest.mark.parametrize("m", [2, 3])
def test_a_curve_at_the_spinodal_is_infinite_whatever_its_rounding(m):
    k, n_modes = _shells(15)
    for seed in range(10):
        turn, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(m, m)))
        A = turn @ np.diag([0.0, 1.0, 2.0][:m]) @ turn.T
        fit = _fit(k, _model(k, A, 5.0 * np.eye(m)), n_modes, ideal=np.eye(m), order=2)
        assert fit.converged and "infinite" in fit.reason and fit.gamma[0] == 0.0


def test_a_curve_singular_to_round_off_is_a_failed_fit_in_order_two():
    k, n_modes = _shells(10)
    for seed in range(40):
        turn, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(2, 2)))
        S = np.einsum("ai,si,bi->sab", turn, np.outer(1.0 / (1.0 + k ** 2), [1.0, 1e-16]), turn)
        assert not _fit(k, 0.5 * (S + S.transpose(0, 2, 1)), n_modes, ideal=np.eye(2), order=2).converged


def test_order_two_needs_five_shells():
    k, S, n_modes = _curve(4)
    assert _fit(k, S, n_modes, k_max=float(k[5]), order=2).converged
    fit = _fit(k, S, n_modes, k_max=float(k[4]), order=2)
    _assert_failed(fit, 1, 4)
    assert fit.reason.startswith("4 shells ") and "order 2" in fit.reason


def test_a_curve_that_is_singular_at_a_shell_has_no_start_in_order_two():
    k, n_modes = _shells(6)
    _assert_failed(_fit(k, np.zeros((6, 2, 2)), n_modes, ideal=np.eye(2), order=2), 2, 6)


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
    arrays = [fit.S_cc0, fit.A, fit.L, fit.Q, fit.sigma, fit.gamma]
    assert not any(np.shares_memory(one, other) for one, other in itertools.combinations(arrays, 2))


@pytest.mark.parametrize("order", [1, 2])
def test_a_solver_that_stops_early_says_so(monkeypatch, order):
    solve = structure_factor.least_squares

    def stopped(*args, **kwargs):
        result = solve(*args, **kwargs)
        result.status = 0
        return result

    k, S, n_modes = _curve(2)
    gamma = _fit(k, S, n_modes, order=order).gamma[0]
    monkeypatch.setattr(structure_factor, "least_squares", stopped)
    fit = _fit(k, S, n_modes, order=order)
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
    good = dict(k=k, S_cc=S, n_modes=n_modes, ideal=np.array([[0.21]]), k_max=10.0, order=1)

    def refused(match, **changed):
        call = {**good, **changed}
        with pytest.raises(ValueError, match=match):
            fit_concentration_zero(call["k"], call["S_cc"], call["n_modes"], ideal=call["ideal"],
                                   k_max=call["k_max"], order=call["order"])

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
    for order in (0, 3, 2.0, True, None):
        refused("^order=", order=order)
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
