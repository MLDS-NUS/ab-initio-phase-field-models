"""Measured structure factors: the thermodynamic anchor of a mixture, by one fixed procedure.

    S_ab(k) = < Re rho_a(k) rho_b(k)* > / V            over the frames of the window and the modes of a shell
    S_cc(k) = Z S(k) Z^T / rho_tot                     ideal mixture: S_id = Z diag(x) Z^T, x (1 - x) for two species
    S_cc(k) = [A + k^2 L]^-1,   S_cc(0) = A^-1         fitted in S over the shells 0 < k < k_max
    gamma   = eigenvalues of S_id^(1/2) S_cc(0)^-1 S_id^(1/2), ascending; 1 for an ideal mixture, 0 at a spinodal

``Z`` holds the concentration weights (:func:`aipf.pipeline.anchors.concentration_weights`). The fit has A
positive definite and L positive semi-definite, and minimises the squares of ``n_s R (S_cc - model) R`` over
all matrix elements, ``R = S_id^(-1/2)`` and ``n_s`` the modes of the shell, so gamma does not depend on the
order of the species. The runs of one state are pooled with equal weight before the fit.

A run is mixed if ``gamma_1 >= mixed_min``, unstable if ``gamma_1 <= unstable_max``, else unsure. A state is
mixed (unstable) if at least the fraction ``agreement`` of its runs is and none is the opposite, else unsure.
Every number of the procedure is declared in one :class:`AnchorProcedure`; none has a default.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .anchors import concentration_weights, ideal_concentration_matrix
from .extract_modes import reference_box, wavevectors

#: Relative width in ``|k|`` within which modes are one shell: round-off, not a bin.
SHELL_RTOL = 1e-6

#: Largest relative spread of one shell's wavenumber over the runs pooled together (their boxes differ a little).
POOL_K_RTOL = 0.01

#: Largest asymmetry of a covariance's real part, relative to ``sqrt(C_aa C_bb)``.
_SYMMETRY_RTOL = 1e-6


@dataclass(frozen=True, kw_only=True)
class AnchorProcedure:
    """Every number of the anchor measurement, each declared by the caller.

    ``structure_k_max``: the fit of ``S_cc(0)`` reads the shells ``0 < k < structure_k_max``.
    ``mixed_min``, ``unstable_max``, ``agreement``: the bounds on ``gamma_1`` and the fraction of a state's
    runs that must agree (module docstring). ``window_start``: the fraction of a run dropped from its start.
    ``lags`` (frames, strictly increasing), ``min_lag`` (time), ``extrapolation_k_max``: the settings of
    :func:`aipf.pipeline.anchors.run_mobility`. Wavenumbers are in the reciprocal of the box's unit.
    """

    structure_k_max: float
    mixed_min: float
    unstable_max: float
    agreement: float
    window_start: float
    lags: tuple[int, ...]
    min_lag: float
    extrapolation_k_max: float

    def __post_init__(self) -> None:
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
                f"lags={lags!r} are not strictly increasing: the lag intercept is fitted from the trace maximum "
                f"to the end of the list")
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
    is dropped.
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
    if not np.all(np.isfinite(c)):
        raise ValueError(f"covariance is not finite at mode {int(np.argwhere(~np.isfinite(c))[0, 0])}")
    c = c.real.astype(np.float64)
    size = np.sqrt(np.abs(np.diagonal(c, axis1=1, axis2=2)))
    skew = np.abs(c - c.transpose(0, 2, 1)) > _SYMMETRY_RTOL * size[:, :, None] * size[:, None, :]
    if skew.any():
        mode = int(np.argwhere(skew)[0, 0])
        raise ValueError(f"covariance has a real part that is not symmetric at mode {mode}: {c[mode].tolist()}")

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
    """
    numbers = np.asarray(counts, dtype=np.float64)
    if numbers.shape != (sf.S.shape[1],):
        raise ValueError(
            f"counts has shape {tuple(numbers.shape)} against {sf.S.shape[1]} channels in the structure factor")
    if not np.all(np.isfinite(numbers)) or np.any(numbers < 0.0):
        raise ValueError(f"counts={numbers.tolist()} are not finite non-negative atom numbers")
    if np.count_nonzero(numbers) < 2:
        raise ValueError(f"counts={numbers.tolist()} has fewer than two species: there is no concentration block")
    total = float(numbers.sum())
    x = numbers / total
    z = np.atleast_2d(concentration_weights(x))
    ideal = np.array([[x[0] * x[1]]]) if x.size == 2 else ideal_concentration_matrix(x)
    return z @ sf.S @ z.T / (total / sf.volume), ideal
