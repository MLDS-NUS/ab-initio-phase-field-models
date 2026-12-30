"""Measured structure factors: the thermodynamic anchor of a mixture, by one fixed procedure.

    S_ab(k) = < Re rho_a(k) rho_b(k)* > / V            over the frames of the window and the modes of a shell
    S_cc(k) = Z S(k) Z^T / rho_tot                     ideal mixture: S_id = Z diag(x) Z^T, x (1 - x) for two species
    S_cc(k) = [A + k^2 L]^-1             order 1       fitted in S over the shells 0 < k < k_max,
    S_cc(k) = [A + k^2 L + k^4 Q]^-1     order 2       S_cc(0) = A^-1
    gamma   = eigenvalues of S_id^(1/2) S_cc(0)^-1 S_id^(1/2), ascending; 1 for an ideal mixture, 0 at a spinodal

``Z`` holds the concentration weights (:func:`aipf.pipeline.anchors.concentration_weights`). The fit
minimises the squares of ``n_s R (S_cc - model) R`` over all matrix elements, ``R = S_id^(-1/2)`` and ``n_s`` the
modes of the shell, so gamma does not depend on the order of the species. The runs of one state are pooled with
equal weight before the fit.

Order 1 has A positive definite and L positive semi-definite, so its curve can only fall with k. ``S_cc(k)`` must be
largest at ``k = 0`` and fall below ``k_max``. A mixture that prefers unlike neighbours can have an S_cc(k) that rises
from ``k = 0``. The fit then ends at ``L = 0`` with a flat average: S_cc(0) is too high, gamma too low, and nothing
fails. So L at zero together with a rising curve means that S_cc(0) is not measured. L at zero alone does not: an
ideal mixture has a flat curve, and about half of its noisy fits end there. Look at S_cc(k) of a new system first.

Order 2 has L and Q symmetric with either sign, so its curve can also rise from ``k = 0``, and L at zero says nothing
about the fit. Its misfit is never above that of order 1. The fitted inverse is held positive definite at the shells,
and A is left free. If the best A has an eigenvalue at or below zero, S_cc(0) is infinite and ``gamma_1 = 0``: a
result, not a failed fit. A warning says if the fitted inverse is not positive definite between ``k = 0`` and the
last shell.

A run is mixed if ``gamma_1 >= mixed_min``, unstable if ``gamma_1 <= unstable_max``, else unsure. A state is
mixed (unstable) if at least the fraction ``agreement`` of its runs is and none is the opposite, else unsure.
A run whose fit failed is unsure, and is listed. The two anchor tables have one row per state, and the rows of
mixed states anchor a training: with all their runs, since choosing runs by their gamma would bias S_cc(0).
Every number of the procedure is declared in one :class:`AnchorProcedure`; none has a default.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.optimize import least_squares

from .anchors import concentration_weights, ideal_concentration_matrix
from .extract_modes import reference_box, wavevectors

_LOG = logging.getLogger(__name__)

#: The classes of a run and of a state, by falling ``gamma_1``.
STATE_CLASSES = ("mixed", "unsure", "unstable")

#: Relative width in ``|k|`` within which modes are one shell: round-off, not a bin.
SHELL_RTOL = 1e-6

#: Largest relative spread of one shell's wavenumber over the runs pooled together (their boxes differ a little).
POOL_K_RTOL = 0.01

#: Round-off allowed in what a measured matrix must be: its asymmetry and its excess over the bound of its diagonal,
#: relative to ``sqrt(C_aa C_bb)``, and a negative diagonal or eigenvalue, relative to the largest of the matrix.
_ROUND_OFF_RTOL = 1e-6

#: Smallest eigenvalue a straight-line start may have, relative to the largest eigenvalue of ``S_cc(k)^-1``.
_START_FLOOR = 1e-3

#: Evaluations allowed per start. An ordinary fit takes tens and a rare one thousands, of mixed states too, so the
#: solver's own limit (100 per parameter) would refuse good fits. This one only ends a solver that is stuck.
_MAX_EVALUATIONS = 20000

#: The orders of the fitted form (module docstring), each with the number of shells it needs at least.
_FEWEST_SHELLS = {1: 3, 2: 5}

#: A shell whose smallest eigenvalue is below this fraction of its largest is singular to round-off. Its inverse, from
#: which order 2 starts, is then noise.
_SINGULAR_RTOL = 1e-14

#: Wavenumbers at which the fitted ``S_cc(k)^-1`` is tested for being positive definite between the shells.
_POSITIVE_GRID = 400


def _check_order(name: str, order) -> None:
    if isinstance(order, bool) or not isinstance(order, Integral) or order not in _FEWEST_SHELLS:
        raise ValueError(f"{name}={order!r} is not an order of the fitted S_cc(k)^-1: 1 (up to k^2) or 2 (up to k^4)")


@dataclass(frozen=True, kw_only=True)
class AnchorProcedure:
    """Every number of the anchor measurement, each declared by the caller.

    ``structure_order``: the highest power of ``k^2`` in the fitted ``S_cc(k)^-1``, 1 or 2 (module docstring).
    ``structure_k_max``: the fit of ``S_cc(0)`` reads the shells ``0 < k < structure_k_max``.
    ``mixed_min``, ``unstable_max``, ``agreement``: the bounds on ``gamma_1`` and the fraction of a state's
    runs that must agree (module docstring). ``window_start``: the fraction of a run dropped from its start.
    ``lags`` (frames, strictly increasing), ``min_lag`` (time), ``extrapolation_k_max``: the settings of
    :func:`aipf.pipeline.anchors.run_mobility`. That function also needs ``band``, which is passed to it separately:
    ``M_zero_wavenumber``, the mobility of the tables, does not use it. Wavenumbers are in the reciprocal of the
    box's unit.
    """

    structure_order: int
    structure_k_max: float
    mixed_min: float
    unstable_max: float
    agreement: float
    window_start: float
    lags: tuple[int, ...]
    min_lag: float
    extrapolation_k_max: float

    def __post_init__(self) -> None:
        _check_order("structure_order", self.structure_order)
        for name in ("structure_k_max", "mixed_min", "unstable_max", "agreement", "window_start",
                     "min_lag", "extrapolation_k_max"):
            value = getattr(self, name)
            if not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name}={value!r} is not a finite number")
        for name in ("structure_k_max", "extrapolation_k_max"):
            if not getattr(self, name) > 0.0:
                raise ValueError(
                    f"{name}={getattr(self, name)!r} is not positive: no shell lies below it")
        for name in ("unstable_max", "min_lag"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name}={getattr(self, name)!r} is negative")
        if not self.mixed_min > self.unstable_max:
            raise ValueError(
                f"mixed_min={self.mixed_min!r} is not above unstable_max={self.unstable_max!r}: a run "
                f"could be mixed and unstable at once")
        if not 0.0 < self.agreement <= 1.0:
            raise ValueError(f"agreement={self.agreement!r} is not a fraction in (0, 1]")
        if not 0.0 <= self.window_start < 1.0:
            raise ValueError(f"window_start={self.window_start!r} is not a fraction in [0, 1)")
        if not isinstance(self.lags, Iterable):
            raise ValueError(f"lags={self.lags!r} is not a sequence of frame offsets")
        lags = tuple(self.lags)
        if any(isinstance(lag, bool) or not isinstance(lag, Integral) or lag < 1 for lag in lags):
            raise ValueError(f"lags={lags!r} are not all whole frame offsets of at least one")
        if any(later <= lag for lag, later in zip(lags, lags[1:])):
            raise ValueError(
                f"lags={lags!r} are not strictly increasing: give each lag once, from the shortest to the longest")
        if len(lags) < 3:
            raise ValueError(f"lags={lags!r} has fewer than the three points a line with a residual needs")
        object.__setattr__(self, "lags", tuple(int(lag) for lag in lags))

    def window(self, n_frames: int) -> slice:
        """The frames measured, ``floor(window_start * n_frames)`` to the end of the run."""
        if not isinstance(n_frames, Integral) or n_frames < 1:
            raise ValueError(f"n_frames={n_frames!r} is not a whole number of at least one frame")
        # The relative 1e-12 lifts a product that round-off left just below a whole number (0.29 * 100).
        start = math.floor(self.window_start * n_frames * (1.0 + 1e-12))
        if start >= n_frames:
            raise ValueError(f"window_start={self.window_start!r} leaves none of the {n_frames} frames")
        return slice(start, int(n_frames))

    def mobility(self) -> dict:
        """The keywords of :func:`aipf.pipeline.anchors.run_mobility` that this procedure declares."""
        return {"lags": self.lags, "min_lag": self.min_lag, "extrapolation_k_max": self.extrapolation_k_max}


@dataclass(frozen=True)
class ShellStructureFactor:
    """``S_ab(k)`` of one run or of pooled runs: ``k`` ``(s,)`` ascending, ``S`` ``(s, n, n)``, ``n_modes``
    ``(s,)`` the modes of each shell in one run, ``volume`` the one ``S`` is divided by."""

    k: np.ndarray
    S: np.ndarray
    n_modes: np.ndarray
    volume: float


def mode_covariance(amplitudes) -> np.ndarray:
    """``(n_modes, n, n)`` float64 mean over the frames of ``Re rho_a rho_b*``; no mean is subtracted.

    ``amplitudes`` ``(n_frames, n_channels, n_modes)`` are the raw sums over atoms.
    """
    rho = np.asarray(amplitudes)
    if rho.ndim != 3 or rho.shape[0] < 1:
        raise ValueError(
            f"amplitudes has shape {tuple(rho.shape)}, which is not (n_frames, n_channels, n_modes) with at "
            f"least one frame")
    r = np.ascontiguousarray(np.moveaxis(rho, 1, 2), dtype=np.complex128)
    return np.einsum("fma,fmb->mab", r, r.conj()).real / rho.shape[0]


def shell_structure_factor(covariance, box_lengths, nvec, *, reference_rule) -> ShellStructureFactor:
    """``S_ab(k) = mean over the shell of Re C_ab(k) / V`` with ``C = <rho_a rho_b*>`` per mode.

    ``covariance`` ``(n_modes, n, n)``, real (:func:`mode_covariance`) or complex Hermitian; ``box_lengths``
    ``(n_frames, 3)``; ``nvec`` ``(n_modes, 3)`` integer labels. ``V`` and ``k = 2 pi n / L`` are of the box
    ``reference_rule`` names (:func:`aipf.pipeline.extract_modes.reference_box`), which must be the rule the
    labels were chosen under. A shell is the modes of equal ``|k|`` up to :data:`SHELL_RTOL`; the uniform mode
    is dropped. Labels that are not whole numbers are refused, and so is a matrix that is no covariance: a negative
    diagonal, or ``|C_ab| > sqrt(C_aa C_bb)``.
    """
    c = np.asarray(covariance)
    if c.ndim != 3 or c.shape[1] != c.shape[2]:
        raise ValueError(f"covariance has shape {tuple(c.shape)}, which is not (n_modes, n, n)")
    lengths = reference_box(box_lengths, rule=reference_rule)
    if not np.all(np.isfinite(lengths)):
        raise ValueError(f"the reference box {lengths.tolist()} has an edge that is not finite")
    k = np.linalg.norm(wavevectors(nvec, lengths), axis=1)
    if k.shape[0] != c.shape[0]:
        raise ValueError(f"{k.shape[0]} labels against a covariance of {c.shape[0]} modes")
    labels = np.asarray(nvec, dtype=np.float64)
    whole = np.all(np.isfinite(labels) & (labels == np.rint(labels)), axis=1)
    if not whole.all():
        mode = int(np.argmin(whole))
        raise ValueError(f"nvec holds {labels[mode].tolist()} at mode {mode}, which is not a label of three whole "
                         f"numbers")
    if not np.all(np.isfinite(c)):
        raise ValueError(f"covariance is not finite at mode {int(np.argwhere(~np.isfinite(c))[0, 0])}")
    modulus = np.abs(c)
    c = c.real.astype(np.float64)
    diagonal = np.diagonal(c, axis1=1, axis2=2)
    negative = diagonal < -_ROUND_OFF_RTOL * np.abs(diagonal).max(axis=1, keepdims=True)
    if negative.any():
        mode, a = (int(index) for index in np.argwhere(negative)[0])
        raise ValueError(f"covariance has the negative diagonal {diagonal[mode, a]:.6g} for channel {a} at mode {mode}")
    size = np.sqrt(np.abs(diagonal))
    bound = size[:, :, None] * size[:, None, :]
    skew = np.abs(c - c.transpose(0, 2, 1)) > _ROUND_OFF_RTOL * bound
    if skew.any():
        mode = int(np.argwhere(skew)[0, 0])
        raise ValueError(f"covariance has a real part that is not symmetric at mode {mode}: {c[mode].tolist()}")
    above = modulus > (1.0 + _ROUND_OFF_RTOL) * bound
    if above.any():
        mode, a, b = (int(index) for index in np.argwhere(above)[0])
        raise ValueError(f"covariance has |C_ab|={modulus[mode, a, b]:.6g} for channels {a} and {b} at mode {mode}, "
                         f"above sqrt(C_aa C_bb)={bound[mode, a, b]:.6g}: no amplitudes have this covariance")

    order = np.argsort(k, kind="stable")
    order = order[k[order] > 0.0]
    if order.size == 0:
        raise ValueError("nvec holds only the uniform mode: there is no shell to average")
    k, c = k[order], c[order]
    starts = [0]
    while (end := int(np.searchsorted(k, k[starts[-1]] * (1.0 + SHELL_RTOL), side="right"))) < k.size:
        starts.append(end)
    n_modes = np.diff([*starts, k.size])
    volume = float(np.prod(lengths))
    return ShellStructureFactor(
        k=np.add.reduceat(k, starts) / n_modes,
        S=np.add.reduceat(c, starts, axis=0) / n_modes[:, None, None] / volume,
        n_modes=n_modes, volume=volume)


def pool_structure_factors(runs) -> ShellStructureFactor:
    """The equal-weight mean of ``S`` and ``k`` over runs of one state, on the leading shells all of them have.

    ``n_modes`` stays that of one run, which every run must share; a shell's wavenumbers must agree to
    :data:`POOL_K_RTOL`. ``volume = 1 / mean(1 / V_r)``, so that ``N / volume`` is the mean density.
    """
    runs = list(runs)
    if not runs:
        raise ValueError("runs is empty: there is nothing to pool")
    if len(runs) == 1:
        return runs[0]
    channels = [run.S.shape[1] for run in runs]
    if len(set(channels)) != 1:
        raise ValueError(f"the runs have different numbers of channels: {channels}")
    shared = min(run.k.shape[0] for run in runs)
    n_modes = np.array([run.n_modes[:shared] for run in runs])
    if np.any(n_modes != n_modes[0]):
        shell = int(np.argwhere(n_modes != n_modes[0])[:, 1].min())
        raise ValueError(f"shell {shell} has different n_modes in the runs: {n_modes[:, shell].tolist()}")
    k = np.array([run.k[:shared] for run in runs])
    apart = np.ptp(k, axis=0) > POOL_K_RTOL * k.mean(axis=0)
    if apart.any():
        shell = int(np.argmax(apart))
        raise ValueError(
            f"shell {shell} has wavenumbers {k[:, shell].tolist()} in the runs, further apart than the "
            f"relative {POOL_K_RTOL:g} of one state")
    return ShellStructureFactor(
        k=k.mean(axis=0), S=np.mean([run.S[:shared] for run in runs], axis=0), n_modes=n_modes[0],
        volume=1.0 / float(np.mean([1.0 / run.volume for run in runs])))


def concentration_structure_factor(sf: ShellStructureFactor, counts) -> tuple[np.ndarray, np.ndarray]:
    """``(S_cc, S_id)``: ``S_cc = Z S Z^T / rho_tot`` ``(s, m, m)`` and its ideal-mixture value ``(m, m)``.

    ``counts`` ``(n,)`` are the atom numbers, ``x = counts / sum``, ``rho_tot = sum(counts) / sf.volume``, and
    ``m`` is one less than the species present. Two channels give ``Z = (x_1, -x_0)`` and ``S_id = x (1 - x)``.
    A channel without atoms must have a structure factor of zero.
    """
    numbers = np.asarray(counts, dtype=np.float64)
    if numbers.shape != (sf.S.shape[1],):
        raise ValueError(
            f"counts has shape {tuple(numbers.shape)} against {sf.S.shape[1]} channels in the structure factor")
    if not np.all(np.isfinite(numbers)) or np.any(numbers < 0.0):
        raise ValueError(f"counts={numbers.tolist()} are not finite non-negative atom numbers")
    if np.count_nonzero(numbers) < 2:
        raise ValueError(f"counts={numbers.tolist()} has fewer than two species: there is no concentration block")
    for channel in np.flatnonzero(numbers == 0.0):
        if np.any(sf.S[:, channel] != 0.0):
            raise ValueError(f"counts={numbers.tolist()} has no atom in channel {channel}, whose structure factor is "
                             f"not zero: these are not the counts of its channels")
    total = float(numbers.sum())
    x = numbers / total
    z = np.atleast_2d(concentration_weights(x))
    ideal = np.array([[x[0] * x[1]]]) if x.size == 2 else ideal_concentration_matrix(x)
    return z @ sf.S @ z.T / (total / sf.volume), ideal


@dataclass(frozen=True)
class ConcentrationFit:
    """``S_cc(k) = [A + k^2 L + k^4 Q]^-1`` fitted to one curve: ``S_cc0 = A^-1``, ``gamma`` ``(m,)`` ascending.

    ``Q`` is zero in a fit of order 1. ``n_shells`` is the number of shells fitted. ``reason`` says why there is no
    ``S_cc0``, and is empty if there is one. There are two such cases. The fit failed: ``converged`` is False and every
    array is NaN. Or, in order 2 only, it converged on an A that is not positive definite, so ``S_cc(0)`` is infinite:
    ``S_cc0`` and ``sigma`` are NaN, and ``gamma`` has zeros for the eigenvalues that are not positive.

    ``positive`` is whether the fitted ``S_cc(k)^-1`` is positive definite from ``k = 0`` to the last shell fitted,
    tested on a fine grid of wavenumbers. If not, the fitted ``S_cc(k)`` passes through infinity on the way.

    ``sigma`` is the standard error of each element of ``S_cc0`` that a weighted least-squares fit reports. It
    assumes that the noise of a shell goes as ``1 / n_s``, with one factor for all shells taken from the misfit.
    A sampled covariance has noise of about ``S_cc(k) / sqrt(n_s)`` instead, largest where S_cc rises. So
    ``sigma`` is below the scatter between independent runs, most near the instability: about half of it or
    less at ``gamma = 0.03``. It measures the fit and is not a weight for a training.
    """

    S_cc0: np.ndarray
    A: np.ndarray
    L: np.ndarray
    Q: np.ndarray
    sigma: np.ndarray
    gamma: np.ndarray
    n_shells: int
    converged: bool
    positive: bool
    reason: str


class _LeastSquares:
    """The least-squares problem ``W(k) = [A + k^2 L + ...]^-1`` with ``order + 1`` symmetric matrices.

    The misfit is the lower triangle of ``n_s (W - model)`` with the off-diagonals times ``sqrt(2)``: its squares sum
    over all matrix elements. A subclass says how the parameters of the solver give the matrices.
    """

    order: int

    def __init__(self, k, W, n_modes) -> None:
        self.W = W
        self.n_modes = n_modes
        #: What multiplies A, L, ... in the model, shell by shell: ``(order + 1, s)``.
        self.powers = np.stack([k ** (2 * power) for power in range(self.order + 1)])
        self.rows, self.cols = np.tril_indices(W.shape[1])
        self.q = self.rows.size
        self.weight = n_modes[:, None] * np.where(self.rows == self.cols, 1.0, math.sqrt(2.0))
        #: ``unit[e]`` has a one at element ``e`` of the lower triangle; ``basis[e]`` is the symmetric matrix of it.
        self.unit = np.zeros((self.q, *W.shape[1:]))
        self.unit[np.arange(self.q), self.rows, self.cols] = 1.0
        self.basis = np.maximum(self.unit, self.unit.transpose(0, 2, 1))

    def matrices(self, parameters) -> np.ndarray:
        """``(order + 1, m, m)``: A, L and, in order 2, Q."""
        raise NotImplementedError

    def model(self, parameters) -> np.ndarray:
        try:
            return np.linalg.inv(np.einsum("gs,gab->sab", self.powers, self.matrices(parameters)))
        except np.linalg.LinAlgError:
            return np.full_like(self.W, np.inf)  # the solver shortens a step that is not finite

    def misfit(self, parameters) -> np.ndarray:
        """The residual of the data, ``N = s m (m + 1) / 2`` long."""
        return (self.weight * (self.W - self.model(parameters))[:, self.rows, self.cols]).ravel()

    def matrix_jacobian(self, parameters) -> np.ndarray:
        """``(N, (order + 1) q)``: the derivative of the misfit by the lower triangles of the matrices themselves."""
        model = self.model(parameters)[:, None]
        by_element = (model @ self.basis @ model)[:, :, self.rows, self.cols]
        out = np.einsum("gs,sen,sn->snge", self.powers, by_element, self.weight)
        return out.reshape(-1, len(self.powers) * self.q)

    def residual(self, parameters) -> np.ndarray:
        return self.misfit(parameters)

    def jacobian(self, parameters) -> np.ndarray:
        return self.matrix_jacobian(parameters)

    def starts(self) -> list[np.ndarray]:
        raise NotImplementedError

    def solve(self):
        """The ``scipy`` result of the lowest cost over the starts; ``None`` without a start."""
        with np.errstate(all="ignore"):  # a trial step may overflow, and is then refused
            results = [least_squares(self.residual, start, jac=self.jacobian, method="trf", x_scale="jac",
                                     ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=_MAX_EVALUATIONS)
                       for start in self.starts()]
        return min(results, key=lambda result: result.cost, default=None)


class _FactoredLeastSquares(_LeastSquares):
    """Order 1, in a form an unconstrained solver can take.

    ``A = C C^T`` and ``L = D D^T`` with C and D lower triangular, so both are positive semi-definite whatever
    the ``p = m (m + 1)`` parameters, the lower triangle of C and then of D.

    A Gauss-Newton solver takes ``J^T J`` for the second derivative of the cost and drops
    ``sum_i r_i Hessian(r_i)``. That fails at the edge of the constraints, where an unstable run ends: if an
    eigenvalue of A or L is zero, a column of C or D is zero, and so is the derivative of the product by that
    column. J then says that the column costs nothing, the steps overshoot, and the solver stalls. The dropped
    term is what holds the column at zero. :meth:`jacobian` therefore appends ``p`` rows ``B`` with ``B^T B`` its
    positive part, and :meth:`residual` appends ``p`` zeros. The zeros leave the cost and its gradient
    ``J^T r`` exactly as they were, so the minimum is the same and only the path to it is shorter.
    """

    order = 1

    def parameters(self, A, L) -> np.ndarray:
        """The parameters of two positive definite matrices; ``LinAlgError`` if one is not."""
        return np.linalg.cholesky(np.stack([A, L]))[:, self.rows, self.cols].ravel()

    def factors(self, parameters) -> np.ndarray:
        """``(2, m, m)``: C and D."""
        out = np.zeros((2, *self.W.shape[1:]))
        out[:, self.rows, self.cols] = parameters.reshape(2, self.q)
        return out

    def matrices(self, parameters) -> np.ndarray:
        factors = self.factors(parameters)
        return factors @ factors.transpose(0, 2, 1)

    def chain(self, parameters) -> np.ndarray:
        """``(p, p)``: the derivative of the lower triangles of A and L by the parameters, ``dC C^T + C dC^T``."""
        out = np.zeros((2, self.q, 2, self.q))
        for g, factor in enumerate(self.factors(parameters)):
            half = self.unit @ factor.T
            out[g, :, g, :] = (half + half.transpose(0, 2, 1))[:, self.rows, self.cols].T
        return out.reshape(2 * self.q, 2 * self.q)

    def second_order(self, parameters) -> np.ndarray:
        """``(p, p)``: ``sum_i r_i Hessian(r_i)``, from the curvature of the inverse and of the two products."""
        model = self.model(parameters)
        # The cost changes by tr(slope_s dX) with the matrix X = A + k^2 L of shell s.
        slope = self.n_modes[:, None, None] ** 2 * (model @ (self.W - model) @ model)
        pair = np.einsum("seab,sfba->sef", slope[:, None] @ self.basis, model[:, None] @ self.basis)
        inverse = -np.einsum("gs,hs,sef->gehf", self.powers, self.powers, pair + pair.transpose(0, 2, 1))
        chain = self.chain(parameters)
        out = (chain.T @ inverse.reshape(chain.shape) @ chain).reshape(2, self.q, 2, self.q)
        for g, by_matrix in enumerate(np.einsum("gs,sab->gab", self.powers, slope)):
            out[g, :, g, :] += 2.0 * np.einsum("eab,fab->ef", by_matrix @ self.unit, self.unit)
        return out.reshape(chain.shape)

    def residual(self, parameters) -> np.ndarray:
        """The misfit and ``p`` zeros."""
        return np.concatenate([self.misfit(parameters), np.zeros(2 * self.q)])

    def jacobian(self, parameters) -> np.ndarray:
        """The derivative of the misfit by the parameters, and the ``p`` rows of the class docstring."""
        values, vectors = np.linalg.eigh(self.second_order(parameters))
        return np.concatenate([self.matrix_jacobian(parameters) @ self.chain(parameters),
                               np.sqrt(np.maximum(values, 0.0))[:, None] * vectors.T])

    def starts(self) -> list[np.ndarray]:
        """The lowest shell with ``L = 1/4``, and the straight line of ``W^-1`` in ``k^2``; a failed one is left out."""
        m = self.W.shape[1]
        out = []
        try:
            out.append(self.parameters(np.linalg.inv(self.W[0]), 0.25 * np.eye(m)))
        except np.linalg.LinAlgError:
            pass
        try:
            inverse = np.linalg.inv(self.W)
            floor = _START_FLOOR * np.linalg.eigvalsh(inverse).max()
            slope, intercept = np.polyfit(self.powers[1], inverse.reshape(-1, m * m), 1).reshape(2, m, m)
            out.append(self.parameters(_raise_eigenvalues(intercept, floor),
                                       _raise_eigenvalues(slope, floor / self.powers[1, -1])))
        except np.linalg.LinAlgError:
            pass
        return out


class _FreeLeastSquares(_LeastSquares):
    """Order 2. The parameters are the lower triangles of A, L and Q themselves, of either sign.

    The model is held positive definite at the shells, and A is not held at all: if the data put the best A beyond the
    edge, S_cc(0) is infinite, and the caller must see that. ``first`` is ``(2, m, m)``, the matrices of the order 1
    solution, or ``None``.
    """

    order = 2

    def __init__(self, k, W, n_modes, first) -> None:
        super().__init__(k, W, n_modes)
        self.first = first

    def matrices(self, parameters) -> np.ndarray:
        return np.einsum("ge,eab->gab", parameters.reshape(3, self.q), self.basis)

    def model(self, parameters) -> np.ndarray:
        inverse = np.einsum("gs,gab->sab", self.powers, self.matrices(parameters))
        try:
            if np.all(np.isfinite(inverse)) and np.linalg.eigvalsh(inverse)[:, 0].min() > 0.0:
                return np.linalg.inv(inverse)
        except np.linalg.LinAlgError:
            pass
        return np.full_like(self.W, np.inf)  # the solver shortens a step that is not finite

    def starts(self) -> list[np.ndarray]:
        """The solution of order 1 with ``Q = 0``, which bounds the misfit by that of order 1, and ``W^-1`` as a
        polynomial in ``k^2`` by linear least squares, a shell weighted with ``n_s |W|^2`` (the weight of the fit
        itself, to first order) or with its root. A start that is not positive definite at every shell is left out."""
        out = []
        if self.first is not None:
            out.append(np.concatenate([self.first[:, self.rows, self.cols].ravel(), np.zeros(self.q)]))
        try:
            inverse = np.linalg.inv(self.W)[:, self.rows, self.cols]
            size = self.n_modes * np.linalg.norm(self.W, axis=(1, 2)) ** 2
            for weight in (np.sqrt(size)[:, None], size[:, None]):
                out.append(np.linalg.lstsq(weight * self.powers.T, weight * inverse, rcond=None)[0].ravel())
        except np.linalg.LinAlgError:
            pass
        return [start for start in out if np.all(np.isfinite(self.model(start)))]


def _raise_eigenvalues(matrix, floor: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.maximum(values, floor)) @ vectors.T


def _symmetric(matrices) -> bool:
    size = np.sqrt(np.abs(np.diagonal(matrices, axis1=-2, axis2=-1)))
    bound = _ROUND_OFF_RTOL * size[..., :, None] * size[..., None, :]
    return bool(np.all(np.abs(matrices - np.swapaxes(matrices, -1, -2)) <= bound))


def _has_negative_eigenvalue(matrices) -> np.ndarray:
    """``(...,)`` bool for symmetric ``(..., m, m)``: the smallest eigenvalue is below zero by more than round-off."""
    values = np.linalg.eigvalsh(matrices)
    return values[..., 0] < -_ROUND_OFF_RTOL * np.abs(values).max(axis=-1)


def fit_concentration_zero(k, S_cc, n_modes, *, ideal, k_max, order) -> ConcentrationFit:
    """``S_cc(0)`` of one curve by the fit of the module docstring of this ``order``, over the shells ``0 < k < k_max``.

    ``k`` ``(s,)`` ascending, ``S_cc`` ``(s, m, m)`` and ``n_modes`` ``(s,)`` per shell, ``ideal`` ``(m, m)`` the
    ``S_id`` of :func:`concentration_structure_factor`. An ``S_cc`` with a negative eigenvalue at a shell that is
    fitted is refused. The errors are propagated linearly from the fitted matrices (:class:`ConcentrationFit` says
    what they assume). Order 1 needs at least three shells and order 2 five; a fit that fails is returned with
    ``converged`` False.
    """
    _check_order("order", order)
    k, S, number, ideal = (np.asarray(value, dtype=np.float64) for value in (k, S_cc, n_modes, ideal))
    if not isinstance(k_max, Real) or not math.isfinite(k_max) or not k_max > 0.0:
        raise ValueError(f"k_max={k_max!r} is not a finite positive wavenumber")
    if k.ndim != 1 or not np.all(np.isfinite(k)) or np.any(k < 0.0) or np.any(np.diff(k) <= 0.0):
        raise ValueError(f"k={k.tolist()} is not a list of finite wavenumbers in strictly ascending order")
    if S.ndim != 3 or S.shape[0] != k.size or S.shape[1] != S.shape[2]:
        raise ValueError(f"S_cc has shape {S.shape}, which is not (s, m, m) with the {k.size} shells of k")
    if number.shape != k.shape:
        raise ValueError(f"n_modes has shape {number.shape} against {k.size} shells")
    if not np.all(np.isfinite(number) & (number > 0.0)):
        raise ValueError(f"n_modes={number.tolist()} are not all positive mode numbers")
    m = S.shape[1]
    if ideal.shape != (m, m):
        raise ValueError(f"ideal has shape {ideal.shape} against the {(m, m)} of S_cc")
    if not np.all(np.isfinite(ideal)) or not _symmetric(ideal):
        raise ValueError(f"ideal={ideal.tolist()} is not a finite symmetric matrix")
    values, vectors = np.linalg.eigh(ideal)
    if not values[0] > m * np.finfo(np.float64).eps * values[-1]:
        raise ValueError(f"ideal={ideal.tolist()} is not positive definite: its eigenvalues are {values.tolist()}")
    used = (k > 0.0) & (k < k_max)
    k, S, number = k[used], S[used], number[used]
    if not np.all(np.isfinite(S)):
        shell = int(np.argwhere(~np.isfinite(S))[0, 0])
        raise ValueError(f"S_cc is not finite at k={k[shell]:.6g}: {S[shell].tolist()}")
    if not _symmetric(S):
        shell = next(index for index, matrix in enumerate(S) if not _symmetric(matrix))
        raise ValueError(f"S_cc is not symmetric at k={k[shell]:.6g}: {S[shell].tolist()}")
    negative = _has_negative_eigenvalue(S)
    if negative.any():
        shell = int(np.argmax(negative))
        raise ValueError(f"S_cc has a negative eigenvalue at k={k[shell]:.6g}: {S[shell].tolist()}")

    def failed(reason: str) -> ConcentrationFit:
        S_cc0, A, L, Q, sigma = (np.full((m, m), np.nan) for _ in range(5))
        return ConcentrationFit(S_cc0=S_cc0, A=A, L=L, Q=Q, sigma=sigma, gamma=np.full(m, np.nan), n_shells=k.size,
                                converged=False, positive=False, reason=reason)

    fewest = _FEWEST_SHELLS[order]
    if k.size < fewest:
        return failed(f"{k.size} shells lie below k_max={k_max:.6g}, fewer than the {fewest} that a fit of "
                      f"order {order} needs")
    root = (vectors * np.sqrt(values)) @ vectors.T
    whiten = (vectors / np.sqrt(values)) @ vectors.T
    whitened = whiten @ S @ whiten
    if order == 2:
        spectrum = np.linalg.eigvalsh(whitened)
        singular = ~(spectrum[:, 0] > _SINGULAR_RTOL * spectrum[:, -1])
        if singular.any():
            return failed(f"no start could be built: S_cc is singular at k={k[np.argmax(singular)]:.6g}")
    problem = _FactoredLeastSquares(k, whitened, number)
    solution = problem.solve()
    if order == 2:
        problem = _FreeLeastSquares(k, problem.W, number, None if solution is None else problem.matrices(solution.x))
        solution = problem.solve()
    if solution is None:
        return failed("no start could be built: S_cc is singular, or not positive definite, at a shell")
    if order == 1:
        C, D = problem.factors(solution.x)
        A, L, Q = whiten @ C @ C.T @ whiten, whiten @ D @ D.T @ whiten, np.zeros((m, m))
        gamma = np.linalg.svd(C, compute_uv=False)[::-1] ** 2  # the eigenvalues of C C^T, never negative
        positive = True
    else:
        matrices = problem.matrices(solution.x)
        A, L, Q = whiten @ matrices @ whiten
        gamma = np.linalg.eigvalsh(matrices[0])
        grid = np.linspace(0.0, k[-1], _POSITIVE_GRID) ** (2 * np.arange(3)[:, None])
        positive = bool(np.linalg.eigvalsh(np.einsum("gs,gab->sab", grid, matrices))[:, 0].min() > 0.0)
    if solution.status <= 0:
        return failed(f"the solver stopped before it converged, at the smallest gamma {gamma[0]:.3g}, "
                      f"status {solution.status}: {solution.message}")
    if order == 1 and not gamma[0] > 0.0:
        return failed("A is singular at the minimum: S_cc(0) is infinite")
    if order == 2:
        edge = m * np.finfo(np.float64).eps * np.abs(gamma).max()  # below it a gamma is zero to round-off
        if not gamma[0] > edge:
            S_cc0, sigma = np.full((m, m), np.nan), np.full((m, m), np.nan)
            return ConcentrationFit(
                S_cc0=S_cc0, A=A, L=L, Q=Q, sigma=sigma, gamma=np.where(gamma > edge, gamma, 0.0),
                n_shells=k.size, converged=True, positive=False,
                reason=f"S_cc(0) is infinite: the best A has the eigenvalue {gamma[0]:.3g} in units of gamma")
        C = np.linalg.cholesky(matrices[0])
    with np.errstate(all="ignore"):
        half = np.linalg.solve(C, root)
        S_cc0 = half.T @ half
        # d S_cc0 = -side dA side^T for a change of the whitened A, whose covariance is chi2 (J^T J)^-1.
        side = np.linalg.solve(C.T, half).T
        by_element = side @ problem.basis @ side.T
        jacobian = problem.matrix_jacobian(solution.x)
        length = np.linalg.norm(jacobian, axis=0)
        try:
            spread = np.linalg.inv(np.linalg.qr(jacobian / length, mode="r")) / length[:, None]
        except np.linalg.LinAlgError:
            return failed("the shells do not determine the matrices: the errors of the fit are infinite")
        chi2 = 2.0 * solution.cost / (jacobian.shape[0] - jacobian.shape[1])
        sigma = np.sqrt(chi2 * np.sum(np.einsum("eab,ep->abp", by_element, spread[:problem.q]) ** 2, axis=2))
    if not all(np.all(np.isfinite(array)) for array in (S_cc0, A, L, Q, sigma, gamma)):
        return failed(f"S_cc(0) or its error is not finite: the smallest gamma is {gamma[0]:.3g}")
    return ConcentrationFit(S_cc0=S_cc0, A=A, L=L, Q=Q, sigma=sigma, gamma=gamma, n_shells=k.size, converged=True,
                            positive=positive, reason="")


def run_class(gamma_1: float, procedure: AnchorProcedure) -> str:
    """The class of one run by its smallest gamma, both limits included; NaN, a failed fit, is ``"unsure"``."""
    if gamma_1 >= procedure.mixed_min:
        return "mixed"
    if gamma_1 <= procedure.unstable_max:
        return "unstable"
    return "unsure"


def state_class(classes, procedure: AnchorProcedure) -> str:
    """The class of a state from the classes of all its runs (module docstring)."""
    classes = tuple(classes)
    if not classes:
        raise ValueError("classes is empty: a state without a run has no class")
    for name in classes:
        if name not in STATE_CLASSES:
            raise ValueError(f"class {name!r} is not one of {STATE_CLASSES}")
    for name, opposite in (("mixed", "unstable"), ("unstable", "mixed")):
        if classes.count(name) / len(classes) >= procedure.agreement and opposite not in classes:
            return name
    return "unsure"


@dataclass(frozen=True)
class StateAnchor:
    """One state (composition, temperature, pressure), measured on all of its ``R`` runs of ``n`` channels.

    ``counts`` ``(n,)`` the atom numbers and ``densities`` ``(n,)`` their mean density over the runs;
    ``structure`` the pooled ``S_ab(k)`` and ``fit`` its one fit; ``M_zero_wavenumber`` ``(n, n)`` the mean
    mobility. ``run_gamma`` ``(R,)`` is the smallest gamma of each run's own fit, which decides ``run_classes``
    and so ``state``. ``failed_runs`` holds the index and the reason of every run whose own fit failed: its
    ``run_gamma`` is NaN and its class ``"unsure"``.
    """

    temperature: float
    counts: np.ndarray
    densities: np.ndarray
    structure: ShellStructureFactor
    fit: ConcentrationFit
    run_gamma: np.ndarray
    run_classes: tuple[str, ...]
    failed_runs: tuple[tuple[int, str], ...]
    state: str
    M_zero_wavenumber: np.ndarray

    @property
    def eligible(self) -> bool:
        """Whether the state may anchor a training: it is mixed."""
        return self.state == "mixed"


def state_anchor(runs, mobilities, *, counts, temperature: float, procedure: AnchorProcedure) -> StateAnchor:
    """Measure one state from its runs: each is fitted for its class, their mean once for ``S_cc(0)``.

    ``runs`` are the :class:`ShellStructureFactor` of the runs, with every stored shell; ``mobilities`` are
    their ``(n, n)`` :attr:`aipf.pipeline.anchors.RunMobility.M_zero_wavenumber` in the same order; ``counts``
    ``(n,)`` are the atom numbers. Every run enters both means with equal weight, whatever its class. A mean
    mobility with a negative eigenvalue on the species present is kept, and a warning says so.
    """
    if not isinstance(temperature, Real) or not math.isfinite(temperature) or not temperature > 0.0:
        raise ValueError(f"temperature={temperature!r} is not a finite positive temperature")
    runs = list(runs)
    mobilities = [np.asarray(mobility, dtype=np.float64) for mobility in mobilities]
    if len(mobilities) != len(runs):
        raise ValueError(f"{len(mobilities)} mobilities against {len(runs)} runs: every run gives one of each")
    pooled = pool_structure_factors(runs)

    def fitted(sf: ShellStructureFactor) -> ConcentrationFit:
        S_cc, ideal = concentration_structure_factor(sf, counts)
        return fit_concentration_zero(sf.k, S_cc, sf.n_modes, ideal=ideal, k_max=procedure.structure_k_max,
                                      order=procedure.structure_order)

    fits = [fitted(run) for run in runs]
    mean_fit = fitted(pooled)
    numbers = np.array(counts, dtype=np.float64)
    present = np.ix_(numbers > 0.0, numbers > 0.0)
    for index, mobility in enumerate(mobilities):
        if mobility.shape != (numbers.size, numbers.size):
            raise ValueError(f"mobility {index} has shape {mobility.shape} against {numbers.size} channels")
        if not np.all(np.isfinite(mobility[present])):
            raise ValueError(f"mobility {index} is not finite on the species present: {mobility.tolist()}")

    failed = tuple((index, fit.reason) for index, fit in enumerate(fits) if not fit.converged)
    if failed:
        _LOG.warning("the S_cc(0) fit failed for %d of %d runs at T=%g with atom numbers %s; they count as unsure. "
                     "The first, run %d: %s", len(failed), len(runs), temperature, numbers.tolist(), *failed[0])
    # A failed fit and an infinite S_cc(0) are not positive either, but each has its own class and its own report.
    crossing = [f"run {index}" for index, fit in enumerate(fits) if not fit.reason and not fit.positive]
    if not mean_fit.reason and not mean_fit.positive:
        crossing.append("the mean of the runs")
    if crossing:
        _LOG.warning("the fitted S_cc(k)^-1 is not positive definite between the shells at T=%g with atom numbers %s, "
                     "in the fit of %s: the fitted S_cc(k) is infinite there. Look at S_cc(k)",
                     temperature, numbers.tolist(), ", ".join(crossing))
    mean_mobility = np.mean(mobilities, axis=0)
    symmetric = 0.5 * (mean_mobility + mean_mobility.T)[present]
    if _has_negative_eigenvalue(symmetric):
        _LOG.warning("the mean mobility at T=%g with atom numbers %s is not positive semi-definite on the species "
                     "present, smallest eigenvalue %.6g; the row keeps it",
                     temperature, numbers.tolist(), np.linalg.eigvalsh(symmetric)[0])
    gamma = np.array([fit.gamma[0] for fit in fits])
    classes = tuple(run_class(value, procedure) for value in gamma)
    return StateAnchor(
        temperature=float(temperature), counts=numbers, densities=numbers / pooled.volume, structure=pooled,
        fit=mean_fit, run_gamma=gamma, run_classes=classes, failed_runs=failed,
        state=state_class(classes, procedure), M_zero_wavenumber=mean_mobility)


def _species_names(species) -> tuple[str, ...]:
    names = species if isinstance(species, str) else tuple(species)
    if (isinstance(names, str) or not all(isinstance(name, str) and name for name in names)
            or len(names) < 2 or len(set(names)) != len(names)):
        raise ValueError(f"species={names!r} is not a sequence of two or more different names, one per channel")
    return names


def _padded(arrays: Sequence[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    """``(rows, *shape)`` float64: each array in the leading corner of its row, NaN elsewhere."""
    out = np.full((len(arrays), *shape), np.nan)
    for row, array in zip(out, arrays):
        row[tuple(slice(size) for size in array.shape)] = array
    return out


def anchor_tables(states, species) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(m_table, s_table)``: the arrays of the mobility and the structure table, one row per state, in order.

    One pair of tables holds the states of one pressure, which no column names: the training keys its files by
    pressure. Save each with ``np.savez(path, **table)``; :func:`anchor_columns` declares them to
    :meth:`aipf.train.anchors.AnchorTables.load`. :func:`aipf.pipeline.anchors.anchor_table` is another table:
    of the mobility alone, one row per run, with the amplitudes of a kernel shape.

    ``species`` names the channels in order. States of every class have a row, and the flags ``single_phase``
    and ``anchor_eligible`` are true for the mixed ones. The tables keep every pooled shell, NaN beyond a row's
    last one. ``Scc0``, ``Scc0_sigma``, ``Scc0_L`` and ``Scc0_Q`` are ``(rows,)`` for two species and
    ``(rows, n - 1, n - 1)`` beyond, NaN outside the block of a row's species and everywhere if the pooled fit
    failed: such a row, if mixed, still anchors the mobility and the shells. If that fit found an infinite S_cc(0),
    ``Scc0`` and ``Scc0_sigma`` alone are NaN and ``gamma`` starts with 0. ``Scc0_L`` and ``Scc0_Q`` are the fitted L
    and Q. In order 1 Q is zero, and an L at zero with a rising ``S_cc(k)`` says that ``Scc0`` is not measured
    (module docstring). ``Scc0_positive`` is :attr:`ConcentrationFit.positive` of the pooled fit; if it is false and
    ``Scc0`` is a number, the row still anchors, so look at its curve.
    """
    names = _species_names(species)
    states = list(states)
    if not states:
        raise ValueError("states is empty: there is no row to write")
    n = len(names)
    for row, state in enumerate(states):
        if state.counts.size != n:
            raise ValueError(f"state {row} has {state.counts.size} channels against species={names!r}")
        if state.fit.reason:
            _LOG.warning("row %d (%s, T=%g) has no S_cc(0) from its pooled fit: %s",
                         row, state.state, state.temperature, state.fit.reason)
    counts = np.array([state.counts for state in states])
    fractions = counts / counts.sum(axis=1, keepdims=True)
    densities = np.array([state.densities for state in states])
    eligible = np.array([state.eligible for state in states])
    shared = {
        "T_K": np.array([state.temperature for state in states]),
        **{f"x_{name}": fractions[:, channel] for channel, name in enumerate(names)},
        **{f"rho_{name}": densities[:, channel] for channel, name in enumerate(names)},
        "active": counts > 0.0,
        "state_class": np.array([state.state for state in states]),
        "n_runs": np.array([len(state.run_classes) for state in states]),
        "n_failed_fits": np.array([len(state.failed_runs) for state in states]),
    }
    m_table = {**shared, "single_phase": eligible,
               "M_k0": np.array([state.M_zero_wavenumber for state in states])}
    shells = max(state.structure.k.size for state in states)
    fitted = {column: _padded([getattr(state.fit, name) for state in states], (n - 1, n - 1))
              for column, name in (("Scc0", "S_cc0"), ("Scc0_sigma", "sigma"), ("Scc0_L", "L"), ("Scc0_Q", "Q"))}
    s_table = {
        **shared, "anchor_eligible": eligible,
        "k_shells": _padded([state.structure.k for state in states], (shells,)),
        "S_k": _padded([state.structure.S for state in states], (shells, n, n)),
        "n_modes": _padded([state.structure.n_modes for state in states], (shells,)),
        **{column: values[:, 0, 0] if n == 2 else values for column, values in fitted.items()},
        "gamma": _padded([state.fit.gamma for state in states], (n - 1,)),
        "Scc0_n_shells": np.array([state.fit.n_shells for state in states]),
        "Scc0_converged": np.array([state.fit.converged for state in states]),
        "Scc0_positive": np.array([state.fit.positive for state in states]),
    }
    return m_table, s_table


def anchor_columns(species, *, x_channel: int | None = None) -> dict:
    """The ``columns`` block with which :meth:`aipf.train.anchors.AnchorTables.load` reads both tables.

    ``x_channel`` is the system's own ``table_keys["x_channel"]``, 0 or 1, and required for two species: the
    loader takes the one ``composition`` column for the fraction of that channel. Beyond two species
    ``composition`` is one fraction per channel, with the ``active`` mask, and ``x_channel`` is refused.
    ``bulk_sigma`` is ``None``: ``Scc0_sigma`` measures the fit and is not a weight (:class:`ConcentrationFit`).
    """
    names = _species_names(species)
    if len(names) > 2 and x_channel is not None:
        raise ValueError(f"x_channel={x_channel!r} is given with {len(names)} species, whose composition is one "
                         f"fraction per channel: it would have no effect")
    if len(names) == 2 and (isinstance(x_channel, bool) or not isinstance(x_channel, Integral)
                            or x_channel not in (0, 1)):
        raise ValueError(f"x_channel={x_channel!r} is not 0 or 1: for two species it is the system's "
                         f"table_keys['x_channel'], the channel whose fraction the composition column holds")
    fractions = tuple(f"x_{name}" for name in names)
    columns = {
        "phase": {"mobility": "single_phase", "structure": "anchor_eligible"},
        "temperature": "T_K",
        "densities": tuple(f"rho_{name}" for name in names),
        "composition": fractions[x_channel] if len(names) == 2 else fractions,
        "mobility": "M_k0",
        "shells": "k_shells",
        "structure": "S_k",
        "bulk_target": "Scc0",
        "bulk_sigma": None,
        "bulk_ok": None,
    }
    return columns if len(names) == 2 else {**columns, "active": "active"}
