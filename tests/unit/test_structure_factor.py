"""``aipf.pipeline.structure_factor``: the settings, ``S_ab(k)`` per shell, pooling, the concentration block.

Synthetic amplitudes throughout. The averages are held to explicit loops over frames, modes and channels,
and the shells to the integers ``|n|^2`` of a cubic box, never to the module's own helpers.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from aipf.pipeline.anchors import run_mobility
from aipf.pipeline.structure_factor import (
    POOL_K_RTOL,
    SHELL_RTOL,
    AnchorProcedure,
    ShellStructureFactor,
    concentration_structure_factor,
    mode_covariance,
    pool_structure_factors,
    shell_structure_factor,
)

_SETTINGS = dict(structure_order=1, structure_k_max=0.6, mixed_min=0.2, unstable_max=0.05, agreement=0.75,
                 window_start=0.5, lags=(1, 2, 4), min_lag=0.1, extrapolation_k_max=0.8)


def _procedure(**changed) -> AnchorProcedure:
    return AnchorProcedure(**{**_SETTINGS, **changed})


def _cube(reach: int) -> np.ndarray:
    """Every integer triple with ``|n_i| <= reach``, the uniform one included."""
    axis = np.arange(-reach, reach + 1)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)


def _amplitudes(n_frames: int, n_channels: int, n_modes: int, seed: int) -> np.ndarray:
    """Correlated complex amplitudes whose mean over the frames is far from zero."""
    rng = np.random.default_rng(seed)
    shape = (n_frames, n_channels, n_modes)
    noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    mixed = np.einsum("ab,fbm->fam", rng.normal(size=(n_channels, n_channels)), noise)
    return mixed + rng.normal(size=shape[1:]) + 1j * rng.normal(size=shape[1:])


def _covariance(n_modes: int, n_channels: int, seed: int) -> np.ndarray:
    root = np.random.default_rng(seed).normal(size=(n_modes, n_channels, n_channels + 2))
    return root @ root.transpose(0, 2, 1)


def _run(n_shells: int = 5, n_channels: int = 2, volume: float = 1000.0, seed: int = 0,
         k_scale: float = 1.0) -> ShellStructureFactor:
    return ShellStructureFactor(
        k=k_scale * 0.6 * np.sqrt(np.arange(1, n_shells + 1)),
        S=_covariance(n_shells, n_channels, seed),
        n_modes=np.array([6, 12, 8, 6, 24, 24])[:n_shells],
        volume=volume)


# ---------------------------------------------------------------------------
# the settings
# ---------------------------------------------------------------------------
def test_every_setting_is_required():
    _procedure()
    with pytest.raises(TypeError):
        AnchorProcedure()
    for name in _SETTINGS:
        with pytest.raises(TypeError, match=name):
            AnchorProcedure(**{key: value for key, value in _SETTINGS.items() if key != name})


@pytest.mark.parametrize("name, value", [
    ("structure_order", 0),
    ("structure_order", 3),
    ("structure_order", 2.0),
    ("structure_order", True),
    ("structure_order", None),
    ("structure_k_max", 0.0),
    ("structure_k_max", -0.6),
    ("structure_k_max", math.nan),
    ("structure_k_max", math.inf),
    ("structure_k_max", "0.6"),
    ("mixed_min", 0.05),
    ("mixed_min", 0.01),
    ("mixed_min", math.nan),
    ("unstable_max", -0.01),
    ("unstable_max", math.nan),
    ("agreement", 0.0),
    ("agreement", 1.2),
    ("agreement", math.nan),
    ("window_start", -0.1),
    ("window_start", 1.0),
    ("window_start", math.nan),
    ("lags", (1, 2)),
    ("lags", (1, 2, 2)),
    ("lags", (4, 2, 1)),
    ("lags", (1, 4, 2)),
    ("lags", (0, 1, 2)),
    ("lags", (1, 2, 4.0)),
    ("lags", (True, 2, 4)),
    ("lags", 3),
    ("min_lag", -0.1),
    ("min_lag", math.nan),
    ("extrapolation_k_max", 0.0),
    ("extrapolation_k_max", -1.0),
    ("extrapolation_k_max", math.inf),
])
def test_a_setting_out_of_range_is_refused(name, value):
    with pytest.raises(ValueError, match=name):
        _procedure(**{name: value})


def test_the_ends_of_the_ranges_are_accepted():
    procedure = _procedure(unstable_max=0.0, agreement=1.0, window_start=0.0, min_lag=0.0,
                           lags=list(np.array([1, 2, 4])))
    assert procedure.lags == (1, 2, 4)
    assert all(type(lag) is int for lag in procedure.lags)


def test_the_window_is_the_end_of_the_run():
    half = _procedure(window_start=0.5)
    assert half.window(10) == slice(5, 10)
    assert half.window(11) == slice(5, 11)
    assert 0.29 * 100 < 29                                      # the round-off the floor must survive
    assert _procedure(window_start=0.29).window(100) == slice(29, 100)
    assert _procedure(window_start=0.0).window(7) == slice(0, 7)
    assert half.window(1) == slice(0, 1)
    with pytest.raises(ValueError, match="window_start"):
        _procedure(window_start=np.nextafter(1.0, 0.0)).window(10)
    for n_frames in (0, -3, 10.0):
        with pytest.raises(ValueError, match="n_frames"):
            half.window(n_frames)


def test_the_mobility_settings_are_run_mobilitys_keywords():
    settings = _procedure().mobility()
    assert settings == {"lags": (1, 2, 4), "min_lag": 0.1, "extrapolation_k_max": 0.8}
    assert set(settings) <= set(inspect.signature(run_mobility).parameters)


# ---------------------------------------------------------------------------
# the shells and their averages
# ---------------------------------------------------------------------------
def test_shells_are_the_modes_of_equal_wavenumber():
    labels = _cube(2)
    covariance = _covariance(len(labels), 2, seed=1)
    box = np.full((3, 3), 10.0)
    sf = shell_structure_factor(covariance, box, labels, reference_rule="time_mean")
    squares = np.array([1, 2, 3, 4, 5, 6, 8, 9, 12])
    assert np.allclose(sf.k, 2 * np.pi * np.sqrt(squares) / 10.0, rtol=1e-13, atol=0)
    assert sf.n_modes.tolist() == [6, 12, 8, 6, 24, 24, 12, 24, 8]
    assert np.issubdtype(sf.n_modes.dtype, np.integer)
    assert sf.n_modes.sum() == len(labels) - 1                  # the uniform mode is dropped
    assert sf.volume == pytest.approx(1000.0, rel=1e-14)
    n2 = (labels ** 2).sum(1)
    for shell, square in enumerate(squares):
        expected = covariance[n2 == square].mean(0) / 1000.0
        assert np.allclose(sf.S[shell], expected, rtol=1e-13, atol=0)

    order = np.random.default_rng(2).permutation(len(labels))
    shuffled = shell_structure_factor(covariance[order], box, labels[order], reference_rule="time_mean")
    assert np.array_equal(shuffled.n_modes, sf.n_modes)
    assert np.allclose(shuffled.k, sf.k, rtol=1e-13, atol=0)
    assert np.allclose(shuffled.S, sf.S, rtol=1e-12, atol=0)

    kept = n2 > 0
    without = shell_structure_factor(covariance[kept], box, labels[kept], reference_rule="time_mean")
    assert np.array_equal(without.S, sf.S)


def test_unequal_edges_split_a_shell():
    labels = _cube(1)
    labels = labels[(labels ** 2).sum(1) <= 1]
    covariance = _covariance(len(labels), 2, seed=3)
    sf = shell_structure_factor(covariance, [[10.0, 10.0, 11.0]], labels, reference_rule="first_frame")
    assert sf.n_modes.tolist() == [2, 4]
    assert np.allclose(sf.k, [2 * np.pi / 11.0, 2 * np.pi / 10.0], rtol=1e-13, atol=0)
    along_z = labels[:, 2] != 0
    assert np.allclose(sf.S[0], covariance[along_z].mean(0) / 1100.0, rtol=1e-13, atol=0)

    # Edges equal to within the round-off tolerance leave the shell whole.
    nearly = [[10.0, 10.0, 10.0 * (1 + 0.1 * SHELL_RTOL)]]
    whole = shell_structure_factor(covariance, nearly, labels, reference_rule="first_frame")
    assert whole.n_modes.tolist() == [6]


def test_the_average_is_over_modes_and_divided_by_the_volume():
    labels = np.array([[1, 0, 0], [0, -1, 0], [1, 1, 0], [0, 0, 0], [0, 0, 1], [-1, 0, 1]])
    shells = [[0, 1, 4], [2, 5]]
    rho = _amplitudes(4, 3, len(labels), seed=4)
    box = np.array([[9.9] * 3, [10.0] * 3, [10.1] * 3, [10.4] * 3])
    volume = 10.1 ** 3
    sf = shell_structure_factor(mode_covariance(rho), box, labels, reference_rule="time_mean")
    expected = np.zeros((2, 3, 3))
    for s, modes in enumerate(shells):
        for a in range(3):
            for b in range(3):
                for frame in range(4):
                    for mode in modes:
                        expected[s, a, b] += (rho[frame, a, mode] * rho[frame, b, mode].conjugate()).real
        expected[s] /= 4 * len(modes) * volume
    assert np.allclose(sf.S, expected, rtol=1e-13, atol=0)
    assert sf.volume == pytest.approx(volume, rel=1e-14)
    fluctuation = rho - rho.mean(0)
    assert not np.allclose(mode_covariance(rho), mode_covariance(fluctuation), rtol=0.05)


def test_amplitudes_and_their_covariance_agree():
    labels = _cube(1)
    rho = _amplitudes(6, 3, len(labels), seed=5)
    hermitian = np.einsum("fam,fbm->mab", rho, rho.conj()) / 6
    assert np.abs(hermitian.imag).max() > 0.1
    real = mode_covariance(rho)
    assert real.dtype == np.float64 and real.shape == (27, 3, 3)
    box = [[10.0, 11.0, 12.0]]
    from_amplitudes = shell_structure_factor(real, box, labels, reference_rule="first_frame")
    from_hermitian = shell_structure_factor(hermitian, box, labels, reference_rule="first_frame")
    assert from_hermitian.S.dtype == np.float64
    assert np.allclose(from_hermitian.S, from_amplitudes.S, rtol=1e-13, atol=0)


def test_bad_input_is_refused():
    labels = _cube(1)
    good = _covariance(len(labels), 2, seed=6)

    def measure(covariance, nvec=labels, box=((10.0, 10.0, 10.0),)):
        return shell_structure_factor(covariance, box, nvec, reference_rule="first_frame")

    measure(good)
    for shape in ((27, 2), (27, 2, 3), (27,)):
        with pytest.raises(ValueError, match="covariance"):
            measure(np.ones(shape))
    with pytest.raises(ValueError, match="27 modes"):
        measure(good, nvec=labels[:-1])
    for bad in (np.nan, np.inf):
        broken = good.copy()
        broken[3, 0, 1] = bad
        with pytest.raises(ValueError, match="finite"):
            measure(broken)
    skew = good.copy()
    skew[3, 0, 1] += 1e-4 * np.sqrt(skew[3, 0, 0] * skew[3, 1, 1])
    with pytest.raises(ValueError, match="symmetric"):
        measure(skew)
    with pytest.raises(ValueError, match="uniform"):
        measure(good[:1], nvec=np.zeros((1, 3), int))
    with pytest.raises(ValueError, match="box"):
        measure(good, box=((10.0, 10.0, np.inf),))

    for amplitudes in (np.ones((4, 2)), np.ones((0, 2, 5))):
        with pytest.raises(ValueError, match="amplitudes"):
            mode_covariance(amplitudes)


@pytest.mark.parametrize("change", [
    lambda labels: np.where(np.arange(27)[:, None] == 3, np.nan, labels),
    lambda labels: np.where(np.arange(27)[:, None] == 3, np.inf, labels),
    lambda labels: labels + 0.5 * np.isin(np.arange(27), (3, 5))[:, None],
    lambda labels: np.where(np.arange(27)[:, None] < 3, 0.0, 2 * np.pi * labels / 10.0),
], ids=["nan", "inf", "half", "wavevectors"])
def test_labels_that_are_not_whole_numbers_are_refused(change):
    labels = _cube(1)
    good = _covariance(len(labels), 2, seed=6)
    whole = shell_structure_factor(good, [[10.0] * 3], labels, reference_rule="first_frame")
    floats = shell_structure_factor(good, [[10.0] * 3], labels.astype(np.float64), reference_rule="first_frame")
    assert np.array_equal(floats.S, whole.S)
    with pytest.raises(ValueError, match="nvec .*mode 3"):
        shell_structure_factor(good, [[10.0] * 3], change(labels), reference_rule="first_frame")


def _measured(covariance) -> ShellStructureFactor:
    return shell_structure_factor(covariance, [[10.0] * 3], _cube(1), reference_rule="first_frame")


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_a_covariance_with_a_negative_diagonal_is_refused(imaginary):
    good = _covariance(27, 3, seed=6) * (1.0 + 0.0j if imaginary else 1.0)
    good[3, 1] = good[3, :, 1] = 0.0
    for share, refused in ((1e-7, False), (1e-5, True), (1.0, True)):
        covariance = good.copy()
        for mode in (3, 5) if refused else (3,):
            covariance[mode, 1, 1] = -share * good[mode].diagonal().real.max()
        if refused:
            with pytest.raises(ValueError, match="negative .*channel 1 .*mode 3"):
                _measured(covariance)
        else:
            _measured(covariance)


@pytest.mark.parametrize("phase", [1.0, -1.0, 1j])
def test_a_covariance_above_the_bound_of_its_diagonal_is_refused(phase):
    good = _covariance(27, 3, seed=6) * (1.0 + 0.0j if phase == 1j else 1.0)
    for excess, refused in ((1e-7, False), (1e-5, True), (1.0, True)):
        covariance = good.copy()
        for mode in (3, 5) if refused else (3,):
            value = phase * (1.0 + excess) * math.sqrt(good[mode, 0, 0].real * good[mode, 2, 2].real)
            covariance[mode, 0, 2], covariance[mode, 2, 0] = value, np.conj(value)
        if refused:
            with pytest.raises(ValueError, match="channels 0 and 2 .*mode 3"):
                _measured(covariance)
        else:
            _measured(covariance)


def test_one_frame_and_an_absent_channel_are_covariances():
    rho = _amplitudes(1, 3, 27, seed=13)
    rho[:, 1] = 0.0
    for covariance in (mode_covariance(rho), np.einsum("fam,fbm->mab", rho, rho.conj())):
        size = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2).real)
        assert np.allclose(np.abs(np.einsum("am,bm->mab", rho[0], rho[0].conj())), size[:, :, None] * size[:, None])
        sf = _measured(covariance)
        assert np.all(sf.S[:, 1] == 0.0) and np.all(sf.S[:, 0, 0] > 0.0)


# ---------------------------------------------------------------------------
# pooling
# ---------------------------------------------------------------------------
def test_runs_are_pooled_with_equal_weight():
    first = _run(volume=1000.0, seed=7)
    second = _run(volume=1003.0, seed=8, k_scale=0.999)
    pooled = pool_structure_factors([first, second])
    assert np.allclose(pooled.S, (first.S + second.S) / 2, rtol=1e-14, atol=0)
    assert np.allclose(pooled.k, (first.k + second.k) / 2, rtol=1e-14, atol=0)
    assert np.array_equal(pooled.n_modes, first.n_modes)
    assert pooled.volume == pytest.approx(2 / (1 / 1000.0 + 1 / 1003.0), rel=1e-14)

    shorter = _run(n_shells=4, volume=1003.0, seed=8)
    pooled = pool_structure_factors([first, shorter])
    assert pooled.k.shape == (4,) and pooled.S.shape == (4, 2, 2) and pooled.n_modes.shape == (4,)
    assert np.allclose(pooled.S, (first.S[:4] + shorter.S) / 2, rtol=1e-14, atol=0)

    for volume in (1000.0, 49.0):                               # 1 / (1 / 49.0) is not 49.0
        alone = _run(volume=volume, seed=9)
        pooled = pool_structure_factors([alone])
        assert np.array_equal(pooled.k, alone.k) and np.array_equal(pooled.S, alone.S)
        assert np.array_equal(pooled.n_modes, alone.n_modes) and pooled.volume == volume


def test_runs_with_different_shells_are_refused():
    run = _run()
    other_modes = ShellStructureFactor(k=run.k, S=run.S, n_modes=np.array([6, 12, 8, 7, 24]),
                                       volume=run.volume)
    with pytest.raises(ValueError, match="n_modes"):
        pool_structure_factors([run, other_modes])
    pool_structure_factors([run, _run(k_scale=1 + 0.9 * POOL_K_RTOL)])
    with pytest.raises(ValueError, match="wavenumber"):
        pool_structure_factors([run, _run(k_scale=1 + 1.2 * POOL_K_RTOL)])
    with pytest.raises(ValueError, match="channels"):
        pool_structure_factors([run, _run(n_channels=3)])
    with pytest.raises(ValueError, match="runs"):
        pool_structure_factors([])


# ---------------------------------------------------------------------------
# the concentration block
# ---------------------------------------------------------------------------
def test_two_and_three_channels_give_the_concentration_block():
    pair = _run(volume=900.0, seed=10)
    s_cc, s_id = concentration_structure_factor(pair, (30, 70))
    z = np.array([[0.7, -0.3]])
    assert s_cc.shape == (5, 1, 1) and s_id.shape == (1, 1)
    assert s_id[0, 0] == pytest.approx(0.3 * 0.7, rel=1e-14)
    for shell in range(5):
        assert np.allclose(s_cc[shell], z @ pair.S[shell] @ z.T / (100 / 900.0), rtol=1e-13, atol=0)

    triple = _run(n_channels=3, volume=900.0, seed=11)
    s_cc, s_id = concentration_structure_factor(triple, (20, 30, 50))
    z = np.array([[0.8, -0.2, -0.2], [-0.3, 0.7, -0.3]])
    assert s_cc.shape == (5, 2, 2)
    assert np.allclose(s_id, [[0.16, -0.06], [-0.06, 0.21]], rtol=1e-13, atol=0)
    for shell in range(5):
        assert np.allclose(s_cc[shell], z @ triple.S[shell] @ z.T / (100 / 900.0), rtol=1e-12, atol=0)


@pytest.mark.parametrize("absent", [0, 1, 2])
def test_an_absent_channel_leaves_the_two_channel_result(absent):
    pair = _run(volume=900.0, seed=12)
    present = [c for c in range(3) if c != absent]
    padded = np.zeros((5, 3, 3))
    padded[np.ix_(range(5), present, present)] = pair.S
    counts = np.zeros(3)
    counts[present] = 30, 70
    triple = ShellStructureFactor(k=pair.k, S=padded, n_modes=pair.n_modes, volume=pair.volume)
    s_cc, s_id = concentration_structure_factor(triple, counts)
    expected_cc, expected_id = concentration_structure_factor(pair, (30, 70))
    assert np.allclose(s_cc, expected_cc, rtol=1e-13, atol=0)
    assert np.allclose(s_id, expected_id, rtol=1e-13, atol=0)


@pytest.mark.parametrize("n_channels, counts", [
    (2, (100, 0)),
    (3, (0, 100, 0)),
    (1, (100,)),
    (2, (0, 0)),
    (2, (-1, 101)),
    (3, (50, math.nan, 50)),
    (2, (50, math.inf)),
    (2, (20, 30, 50)),
    (3, (30, 70)),
    (2, 100),
])
def test_counts_without_a_concentration_block_are_refused(n_channels, counts):
    with pytest.raises(ValueError, match="counts"):
        concentration_structure_factor(_run(n_channels=n_channels), counts)


@pytest.mark.parametrize("counts, channel", [((50, 0, 50), 1), ((0, 50, 50), 0), ((0, 0, 100, 100), 0)])
def test_a_zero_count_for_a_channel_with_a_signal_is_refused(counts, channel):
    run = _run(n_channels=len(counts))
    with pytest.raises(ValueError, match=f"counts=.*channel {channel}"):
        concentration_structure_factor(run, counts)
    faint = np.where(np.arange(len(counts)) == channel, 1e-9, 0.0)
    S = np.where(np.outer(counts, counts) > 0, run.S, 0.0) + np.diag(faint) * (np.arange(5) == 4)[:, None, None]
    with pytest.raises(ValueError, match=f"counts=.*channel {channel}"):
        concentration_structure_factor(ShellStructureFactor(k=run.k, S=S, n_modes=run.n_modes, volume=run.volume),
                                       counts)
