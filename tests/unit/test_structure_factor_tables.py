"""``aipf.pipeline.structure_factor``: the class of a run and of a state, and the two anchor tables.

Synthetic structure factors with a ``gamma`` set in advance. The tables are held to what
``aipf.train.anchors.AnchorTables.load`` makes of them, for two species and for three.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from aipf import pipeline
from aipf.paths import Paths
from aipf.pipeline import structure_factor
from aipf.pipeline.structure_factor import (
    STATE_CLASSES,
    AnchorProcedure,
    ShellStructureFactor,
    anchor_columns,
    anchor_tables,
    concentration_structure_factor,
    fit_concentration_zero,
    pool_structure_factors,
    run_class,
    state_anchor,
    state_class,
)
from aipf.system import AnchorRules, System
from aipf.train.anchors import AnchorTables

_KB = 0.5
_K_FIT_STAT = 1.0
_N_MODES = np.array([6, 12, 8, 6, 24, 24, 12, 30, 24, 24])


def _procedure(**changed) -> AnchorProcedure:
    settings = dict(structure_order=1, structure_k_max=0.5, mixed_min=0.15, unstable_max=0.05, agreement=0.8,
                    window_start=0.5, lags=(1, 2, 3), min_lag=0.0, extrapolation_k_max=1.0)
    return AnchorProcedure(**{**settings, **changed})


def _run(counts, gamma: float, *, n_shells: int = 8, volume: float = 1000.0,
         stiffness: float = 20.0, quartic: float = 0.0) -> ShellStructureFactor:
    """``S_ab(k)`` whose concentration block is ``[gamma S_id^-1 + k^2 L + k^4 Q]^-1``, so every gamma is ``gamma``.

    The columns ``e_i - e_last`` over the independent species are dual to the concentration weights, and the
    fractions themselves are orthogonal to them: they carry the fluctuation of the total number.
    """
    x = np.asarray(counts, dtype=np.float64) / np.sum(counts)
    present = np.flatnonzero(x)
    m = present.size - 1
    independent = x[present[:-1]]
    ideal = np.diag(independent) - np.outer(independent, independent)
    k = 0.2 * np.sqrt(np.arange(1.0, n_shells + 1.0))
    k2 = k[:, None, None] ** 2
    block = np.linalg.inv(gamma * np.linalg.inv(ideal) + (stiffness * k2 + quartic * k2 ** 2) * (np.eye(m) + 0.2))
    dual = np.zeros((x.size, m))
    dual[present[:-1], np.arange(m)] = 1.0
    dual[present[-1]] = -1.0
    S = np.sum(counts) / volume * (dual @ block @ dual.T + 0.1 * np.outer(x, x))
    return ShellStructureFactor(k=k, S=S, n_modes=_N_MODES[:n_shells], volume=volume)


#: A curve whose inverse is ``0.2 (n^2 - 7 n + 12.05)`` at ``k^2 = 0.04 n`` for the atom numbers (300, 200): positive
#: at every shell, that is at every whole n, and negative at n = 3.5.
_CROSSING = dict(gamma=0.24 * 0.2 * 12.05, stiffness=-1.4 / 0.048, quartic=0.2 / 0.00192)


def _mobility(counts, seed: int = 0) -> np.ndarray:
    """A symmetric positive mobility, zero on an absent species."""
    root = np.random.default_rng(seed).normal(size=(len(counts), len(counts) + 1))
    present = np.asarray(counts) > 0
    return root @ root.T * np.outer(present, present)


def _state(counts, gammas, *, temperature: float = 1000.0, procedure=None, **run):
    return state_anchor([_run(counts, gamma, **run) for gamma in gammas],
                        [_mobility(counts, seed) for seed in range(len(gammas))],
                        counts=counts, temperature=temperature, procedure=procedure or _procedure())


def _fit(sf, counts):
    S_cc, ideal = concentration_structure_factor(sf, counts)
    return fit_concentration_zero(sf.k, S_cc, sf.n_modes, ideal=ideal, k_max=_procedure().structure_k_max, order=1)


def _fail_on(monkeypatch, sf, counts) -> None:
    """Let the fit of the curve of ``sf`` fail as a real one does, with too few shells; every other fit is real."""
    curve, _ = concentration_structure_factor(sf, counts)

    def fit(k, S_cc, n_modes, *, ideal, k_max, order):
        return fit_concentration_zero(k, S_cc, n_modes, ideal=ideal, order=order,
                                      k_max=1e-3 if np.array_equal(S_cc, curve) else k_max)

    monkeypatch.setattr(structure_factor, "fit_concentration_zero", fit)


def test_the_package_exports_every_public_name_of_the_module():
    public = {name for name, value in vars(structure_factor).items() if not name.startswith("_")
              and (name.isupper() or getattr(value, "__module__", None) == structure_factor.__name__)}
    assert {"STATE_CLASSES", "SHELL_RTOL", "StateAnchor", "anchor_tables"} <= public
    for name in public:
        assert getattr(pipeline, name) is getattr(structure_factor, name)


# ---------------------------------------------------------------------------
# the classes
# ---------------------------------------------------------------------------
def test_the_limits_belong_to_their_classes():
    procedure = _procedure(mixed_min=0.15, unstable_max=0.05)
    for gamma, expected in ((1.0, "mixed"), (0.15, "mixed"), (np.nextafter(0.15, 0.0), "unsure"),
                            (np.nextafter(0.05, 1.0), "unsure"), (0.05, "unstable"), (0.0, "unstable"),
                            (math.nan, "unsure")):
        assert run_class(gamma, procedure) == expected, gamma
    assert STATE_CLASSES == ("mixed", "unsure", "unstable")


@pytest.mark.parametrize("mixed, unsure, unstable, agreement, expected", [
    (1, 0, 0, 0.8, "mixed"),
    (0, 0, 1, 0.8, "unstable"),
    (0, 1, 0, 0.8, "unsure"),
    (1, 0, 1, 0.8, "unsure"),
    (1, 0, 1, 0.5, "unsure"),
    (12, 3, 0, 0.8, "mixed"),
    (11, 4, 0, 0.8, "unsure"),
    (14, 0, 1, 0.8, "unsure"),
    (0, 3, 12, 0.8, "unstable"),
    (0, 4, 11, 0.8, "unsure"),
    (1, 0, 14, 0.8, "unsure"),
    (14, 11, 0, 0.56, "mixed"),
])
def test_the_class_of_a_state(mixed, unsure, unstable, agreement, expected):
    classes = ["mixed"] * mixed + ["unsure"] * unsure + ["unstable"] * unstable
    procedure = _procedure(agreement=agreement)
    assert state_class(classes, procedure) == expected
    assert state_class(tuple(reversed(classes)), procedure) == expected


@pytest.mark.parametrize("classes, message", [((), "empty"), (("mixed", "stable"), "stable"), ("mixed", "'m'")])
def test_a_state_without_known_classes_is_refused(classes, message):
    with pytest.raises(ValueError, match=message):
        state_class(classes, _procedure())


# ---------------------------------------------------------------------------
# one state
# ---------------------------------------------------------------------------
def test_a_state_is_fitted_once_on_the_mean_of_all_its_runs():
    counts, gammas = (300, 200), (0.6, 0.3, 0.2, 0.4, 0.1)
    runs = [_run(counts, gamma, volume=1000.0 + 5.0 * index) for index, gamma in enumerate(gammas)]
    mobilities = [_mobility(counts, seed) for seed in range(5)]
    state = state_anchor(iter(runs), iter(mobilities), counts=counts, temperature=1200.0, procedure=_procedure())

    np.testing.assert_allclose(state.run_gamma, gammas, rtol=1e-6)
    assert state.run_classes == ("mixed",) * 4 + ("unsure",)
    assert state.state == "mixed" and state.eligible
    assert state.failed_runs == ()
    assert state.temperature == 1200.0

    pooled = pool_structure_factors(runs)
    np.testing.assert_array_equal(state.structure.S, pooled.S)
    np.testing.assert_array_equal(state.counts, counts)
    np.testing.assert_allclose(state.densities, np.mean([np.array(counts) / run.volume for run in runs], axis=0),
                               rtol=1e-14)
    np.testing.assert_array_equal(state.fit.S_cc0, _fit(pooled, counts).S_cc0)
    mean_of_fits = np.mean([_fit(run, counts).S_cc0 for run in runs])
    without_unsure = _fit(pool_structure_factors(runs[:4]), counts).S_cc0[0, 0]
    for other in (mean_of_fits, without_unsure):
        assert abs(state.fit.S_cc0[0, 0] / other - 1.0) > 0.01
    np.testing.assert_allclose(state.M_zero_wavenumber, sum(mobilities) / 5, rtol=1e-14)


def test_a_state_that_is_not_mixed_is_not_eligible():
    for gammas, expected in (((0.02, 0.03), "unstable"), ((0.1, 0.1), "unsure"), ((0.3, 0.02), "unsure")):
        state = _state((300, 200), gammas)
        assert state.state == expected and not state.eligible


def test_a_run_whose_fit_failed_is_listed(monkeypatch, caplog):
    counts = (300, 200)
    _fail_on(monkeypatch, _run(counts, 0.4), counts)
    with caplog.at_level(logging.WARNING):
        state = _state(counts, (0.3, 0.3, 0.4, 0.3, 0.3, 0.3), temperature=1350.0)
    assert state.run_classes == ("mixed", "mixed", "unsure", "mixed", "mixed", "mixed")
    np.testing.assert_array_equal(np.isnan(state.run_gamma), np.arange(6) == 2)
    (index, reason), = state.failed_runs
    assert index == 2 and reason.startswith("0 shells ")
    assert state.eligible and state.fit.converged
    message, = [record.getMessage() for record in caplog.records]
    assert "1 of 6 runs" in message and "1350" in message and reason in message
    for table in anchor_tables([state], ("A", "B")):
        np.testing.assert_array_equal(table["n_failed_fits"], [1])
        np.testing.assert_array_equal(table["n_runs"], [6])


def test_runs_that_all_failed_make_a_state_unsure():
    state = _state((300, 200), (0.3, 0.3), n_shells=2)
    assert state.state == "unsure"
    assert [index for index, _ in state.failed_runs] == [0, 1]
    assert not state.fit.converged


def _anchor(mobilities, *, temperature=1000.0):
    """Two mixed runs of a state without species 1, with the given mobilities."""
    counts = (300, 0, 200)
    return state_anchor([_run(counts, 0.3), _run(counts, 0.4)], mobilities, counts=counts, temperature=temperature,
                        procedure=_procedure())


_GOOD = _mobility((300, 0, 200))


def _with_nan(*index) -> np.ndarray:
    out = _GOOD.copy()
    out[index] = math.nan
    return out


@pytest.mark.parametrize("count", [0, 1, 3])
def test_unequal_numbers_of_runs_and_mobilities_are_refused(count):
    with pytest.raises(ValueError, match=f"{count} mobilities against 2 runs"):
        _anchor([_GOOD] * count)


def test_a_mobility_of_another_shape_is_refused():
    with pytest.raises(ValueError, match=r"mobility 1 has shape \(2, 2\)"):
        _anchor([_GOOD, np.eye(2)])


def test_a_mobility_that_is_not_finite_on_the_species_present_is_refused():
    with pytest.raises(ValueError, match="mobility 1 is not finite"):
        _anchor([_GOOD, _with_nan(0, 2)])


def test_a_mobility_may_be_missing_on_an_absent_species():
    measured = _anchor([_GOOD, _with_nan(1)]).M_zero_wavenumber
    np.testing.assert_allclose(measured[np.ix_([0, 2], [0, 2])], _GOOD[np.ix_([0, 2], [0, 2])], rtol=1e-14)


def test_a_mean_mobility_with_a_negative_eigenvalue_is_reported(caplog):
    """Eigenvalues -1 and 3 on the species present; the absent one is not read. The row stays as measured."""
    indefinite = np.array([[1.0, math.nan, 2.0], [math.nan] * 3, [2.0, math.nan, 1.0]])
    with caplog.at_level(logging.WARNING):
        state = _anchor([indefinite, indefinite], temperature=1350.0)
    message, = [record.getMessage() for record in caplog.records]
    assert "mobility" in message and "T=1350" in message and "smallest eigenvalue -1;" in message
    assert state.eligible
    m_table, _ = anchor_tables([state], ("A", "B", "C"))
    np.testing.assert_array_equal(m_table["single_phase"], [True])
    np.testing.assert_array_equal(m_table["M_k0"], [indefinite])


def test_only_the_mean_mobility_is_judged_and_only_beyond_round_off(caplog):
    present = np.array([1.0, 0.0, 1.0])
    indefinite = np.array([[1.0, 0.0, 2.0], [0.0] * 3, [2.0, 0.0, 1.0]])
    singular = np.outer(present, present)
    with caplog.at_level(logging.WARNING):
        _anchor([indefinite, 5.0 * np.diag(present)])
        _anchor([singular, singular])
        _anchor([singular - 1e-7 * np.diag(present)] * 2)
        assert not caplog.records
        _anchor([singular - 1e-5 * np.diag(present)] * 2)
    assert len(caplog.records) == 1


@pytest.mark.parametrize("temperature", [0.0, -1.0, math.nan, math.inf, "1000"])
def test_a_temperature_that_is_not_positive_and_finite_is_refused(temperature):
    with pytest.raises(ValueError, match="temperature"):
        _anchor([_GOOD, _GOOD], temperature=temperature)


def test_a_state_without_runs_is_refused():
    with pytest.raises(ValueError, match="empty"):
        state_anchor([], [], counts=(300, 200), temperature=1000.0, procedure=_procedure())


# ---------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------
def _load(root, states, species, *, x_channel=None) -> AnchorTables:
    """The tables of ``states``, saved and read back as a training does, with one equation-of-state row."""
    m_table, s_table = anchor_tables(states, species)
    np.savez(root / "m_table.npz", **m_table)
    np.savez(root / "s_table.npz", **s_table)
    fractions = [f"x_{name}" for name in species]
    row = [str(1.0 / len(species))] * len(species)
    (root / "eos.csv").write_text(",".join(fractions + ["T", "n", "status"]) + "\n"
                                  + ",".join(row + ["1000.0", "0.5", "ok"]) + "\n")
    two = len(species) == 2
    system = System(
        name="demo", n_species=len(species), species=tuple(species), masses={name: 1.0 for name in species},
        atom_types={name: index + 1 for index, name in enumerate(species)},
        table_keys={"rho": tuple(f"rho_{name}" for name in species), "x": fractions[x_channel or 0],
                    **({"x_channel": x_channel} if two else {})},
        paths=Paths(system="demo", raw_default=str(root)), anchor_rules=AnchorRules({}),
        constants={"kB": _KB}, defaults={"k_fit_stat": _K_FIT_STAT})
    return AnchorTables.load(
        system, key="pressure", m_table={0.0: str(root / "m_table.npz")},
        s_table={0.0: str(root / "s_table.npz")}, eos_csvs={0.0: str(root / "eos.csv")}, pressure_unit=1.0,
        columns=anchor_columns(species, x_channel=x_channel),
        eos_columns={**({"x_column": fractions[x_channel]} if two else {"x_columns": tuple(fractions)}),
                     "T_column": "T", "n_columns": ("n",), "status_column": "status", "status_ok": "ok"},
        row_weight=None, pressure_floor=None, w0={"route": "evaluator"})


def _close(measured, expected) -> None:
    np.testing.assert_allclose(measured.numpy(), expected, rtol=3e-6, atol=1e-7)


def _assert_shells(loaded, row: int, state) -> None:
    """A loaded row holds ``k_B T S^-1`` of every shell of the state up to the training's own limit."""
    k = state.structure.k
    used = np.flatnonzero(k <= _K_FIT_STAT)
    assert used.size > np.count_nonzero(k < _procedure().structure_k_max)      # more than the fit has read
    np.testing.assert_array_equal(loaded.shell_mask[row].numpy(), np.arange(loaded.shell_mask.shape[1]) < used.size)
    _close(loaded.shell_k[row, :used.size], k[used])
    present = np.flatnonzero(state.counts)
    target = np.tile(np.eye(state.counts.size), (used.size, 1, 1))
    for shell in used:
        block = np.linalg.inv(state.structure.S[shell][np.ix_(present, present)])
        target[shell][np.ix_(present, present)] = _KB * state.temperature * block
    _close(loaded.shell_target[row, :used.size], target)


def test_the_two_tables_carry_the_same_flag():
    states = [_state((300, 200), gammas) for gammas in ((0.3,), (0.02,), (0.1,), (0.3, 0.4), (0.3, 0.02))]
    m_table, s_table = anchor_tables(states, ("A", "B"))
    assert m_table["single_phase"].dtype == s_table["anchor_eligible"].dtype == np.bool_
    np.testing.assert_array_equal(m_table["single_phase"], [True, False, False, True, False])
    np.testing.assert_array_equal(s_table["anchor_eligible"], m_table["single_phase"])
    for table in (m_table, s_table):
        assert table["state_class"].tolist() == ["mixed", "unstable", "unsure", "mixed", "unsure"]
        np.testing.assert_array_equal(table["n_runs"], [1, 1, 1, 2, 2])
        np.testing.assert_array_equal(table["n_failed_fits"], [0] * 5)


@pytest.mark.parametrize("counts, species", [((300, 200), ("A", "B")), ((200, 100, 200), ("A", "B", "C"))])
def test_the_structure_table_holds_the_slope_of_the_fit(counts, species):
    states = [_state(counts, (0.4,), stiffness=stiffness) for stiffness in (20.0, 35.0)]
    _, s_table = anchor_tables(states, species)
    m = len(counts) - 1
    expected = [stiffness * (np.eye(m) + 0.2) for stiffness in (20.0, 35.0)]
    np.testing.assert_allclose(s_table["Scc0_L"], np.reshape(expected, s_table["Scc0"].shape), rtol=1e-5)
    np.testing.assert_array_equal(s_table["Scc0_L"], np.reshape([state.fit.L for state in states],
                                                                s_table["Scc0"].shape))


@pytest.mark.parametrize("x_channel", [0, 1])
def test_two_species_tables_load(tmp_path, x_channel):
    states = [_state((300, 200), (0.3, 0.5), temperature=1000.0, n_shells=10),
              _state((250, 250), (0.02,), temperature=700.0),
              _state((100, 400), (0.7,), temperature=1500.0, volume=900.0)]
    loaded = _load(tmp_path, states, ("A", "B"), x_channel=x_channel)
    kept = [states[0], states[2]]
    assert loaded.rows() == {"anchor_M": 2, "anchor_S": 2, "anchor_bulk": 2, "anchor_P": 1}
    for rho in (loaded.mobility_rho, loaded.shell_rho, loaded.bulk_rho):
        _close(rho, [[0.3, 0.2], [100 / 900, 400 / 900]])
    for T in (loaded.mobility_T, loaded.shell_T, loaded.bulk_T):
        _close(T, [1000.0, 1500.0])
    _close(loaded.mobility_target, [state.M_zero_wavenumber for state in kept])
    for row, state in enumerate(kept):
        _assert_shells(loaded, row, state)
    _close(loaded.bulk_target, [state.fit.S_cc0[0, 0] for state in kept])
    _close(loaded.bulk_target[1:], [0.2 * 0.8 / 0.7])
    _close(loaded.bulk_zvec, [[0.4, -0.6], [0.8, -0.2]])          # (x_1, -x_0), whichever channel the column labels


def _assert_vector_rows(loaded, kept) -> None:
    """The loaded rows of three or more species are the states ``kept``, each on its present species."""
    n = kept[0].counts.size
    assert loaded.rows() == {"anchor_M": len(kept), "anchor_S": len(kept), "anchor_bulk": len(kept), "anchor_P": 1}
    for active in (loaded.mobility_active, loaded.shell_active, loaded.bulk_active):
        np.testing.assert_array_equal(active.numpy(), [state.counts > 0 for state in kept])
    for rho in (loaded.mobility_rho, loaded.shell_rho, loaded.bulk_rho):
        _close(rho, [state.counts / 1000.0 for state in kept])
    for T in (loaded.mobility_T, loaded.shell_T, loaded.bulk_T):
        _close(T, [state.temperature for state in kept])
    _close(loaded.mobility_target, [state.M_zero_wavenumber for state in kept])
    for row, state in enumerate(kept):
        _assert_shells(loaded, row, state)
        x = state.counts / state.counts.sum()
        independent = np.flatnonzero(x)[:-1]
        m = independent.size
        np.testing.assert_array_equal(loaded.bulk_zmask[row].numpy(), np.arange(n - 1) < m)
        weights = np.zeros((n, n - 1))
        weights[:, :m] = np.eye(n)[:, independent] - np.outer(x > 0, x[independent])
        _close(loaded.bulk_zvec[row], weights)
        target = np.eye(n - 1)
        target[:m, :m] = state.fit.S_cc0
        _close(loaded.bulk_target[row], target)


@pytest.mark.parametrize("absent", [0, 1, 2])
def test_three_species_tables_load(tmp_path, absent):
    states = [_state((200, 100, 200), (0.3, 0.4), temperature=1000.0, n_shells=7),
              _state((200, 200, 100), (0.02,), temperature=700.0, n_shells=9),
              _state(tuple(np.insert([150, 350], absent, 0)), (0.5, 0.6), temperature=1500.0, n_shells=10)]
    _, s_table = anchor_tables(states, ("A", "B", "C"))
    np.testing.assert_array_equal(np.isfinite(s_table["k_shells"]).sum(axis=1), [7, 9, 10])
    for name in ("S_k", "n_modes"):
        padded = np.isnan(s_table[name].reshape(3, 10, -1)).all(axis=2)
        np.testing.assert_array_equal(padded, np.isnan(s_table["k_shells"]))
    for name in ("Scc0", "Scc0_sigma", "Scc0_L", "Scc0_Q"):
        np.testing.assert_array_equal(np.isfinite(s_table[name][2]), [[True, False], [False, False]])
    np.testing.assert_array_equal(np.isfinite(s_table["gamma"]), [[True, True], [True, True], [True, False]])
    np.testing.assert_array_equal(s_table["active"], [[True] * 3, [True] * 3, np.arange(3) != absent])
    _assert_vector_rows(_load(tmp_path, states, ("A", "B", "C")), [states[0], states[2]])


def test_four_species_tables_load(tmp_path):
    states = [_state((100, 150, 200, 50), (0.3, 0.4), temperature=1000.0, n_shells=7),
              _state((100, 0, 250, 150), (0.5,), temperature=1500.0, n_shells=10),
              _state((0, 200, 0, 300), (0.6,), temperature=1200.0)]
    _assert_vector_rows(_load(tmp_path, states, ("A", "B", "C", "D")), states)


@pytest.mark.parametrize("counts, species", [((300, 200), ("A", "B")), ((200, 100, 200), ("A", "B", "C"))])
def test_a_failed_pooled_fit_keeps_the_row_and_says_so(monkeypatch, caplog, tmp_path, counts, species):
    good = _state(counts, (0.4,), temperature=1500.0)
    _fail_on(monkeypatch, pool_structure_factors([_run(counts, 0.3), _run(counts, 0.5)]), counts)
    failed = _state(counts, (0.3, 0.5), temperature=1350.0)
    assert failed.eligible and failed.failed_runs == () and not failed.fit.converged
    with caplog.at_level(logging.WARNING):
        _, s_table = anchor_tables([good, failed], species)
    message, = [record.getMessage() for record in caplog.records]
    assert "row 1" in message and "1350" in message and failed.fit.reason in message
    for name in ("Scc0", "Scc0_sigma", "Scc0_L", "Scc0_Q", "gamma"):
        assert np.isfinite(s_table[name][0]).all() and np.isnan(s_table[name][1]).all()
    np.testing.assert_array_equal(s_table["Scc0_converged"], [True, False])
    np.testing.assert_array_equal(s_table["Scc0_positive"], [True, False])
    np.testing.assert_array_equal(s_table["Scc0_n_shells"], [good.fit.n_shells, 0])
    np.testing.assert_array_equal(s_table["anchor_eligible"], [True, True])

    loaded = _load(tmp_path, [good, failed], species, x_channel=1 if len(species) == 2 else None)
    assert loaded.rows() == {"anchor_M": 2, "anchor_S": 2, "anchor_bulk": 1, "anchor_P": 1}
    _close(loaded.mobility_target[1], failed.M_zero_wavenumber)
    _assert_shells(loaded, 1, failed)
    _close(loaded.bulk_T, [1500.0])


@pytest.mark.parametrize("counts, species", [((300, 200), ("A", "B")), ((200, 100, 200), ("A", "B", "C"))])
def test_order_two_fills_both_slopes_of_the_structure_table(counts, species):
    procedure = _procedure(structure_order=2)
    states = [_state(counts, (0.4,), procedure=procedure, stiffness=stiffness, quartic=quartic)
              for stiffness, quartic in ((20.0, -15.0), (-2.0, 30.0))]
    _, s_table = anchor_tables(states, species)
    m = len(counts) - 1
    for column, values in (("Scc0_L", (20.0, -2.0)), ("Scc0_Q", (-15.0, 30.0))):
        expected = np.reshape([value * (np.eye(m) + 0.2) for value in values], s_table["Scc0"].shape)
        np.testing.assert_allclose(s_table[column], expected, rtol=1e-5)
    np.testing.assert_allclose(s_table["gamma"], 0.4, rtol=1e-6)


@pytest.mark.parametrize("counts, species", [((300, 200), ("A", "B")), ((200, 100, 200), ("A", "B", "C"))])
def test_a_run_with_an_infinite_limit_is_unstable_and_has_not_failed(caplog, counts, species):
    with caplog.at_level(logging.WARNING):
        state = _state(counts, (-0.05, -0.02), procedure=_procedure(structure_order=2))
    assert caplog.records == []
    assert state.run_classes == ("unstable", "unstable") and state.state == "unstable" and state.failed_runs == ()
    np.testing.assert_array_equal(state.run_gamma, [0.0, 0.0])
    with caplog.at_level(logging.WARNING):
        _, s_table = anchor_tables([state], species)
    message, = [record.getMessage() for record in caplog.records]
    assert "row 0" in message and "infinite" in message
    assert np.isnan(s_table["Scc0"]).all() and np.isnan(s_table["Scc0_sigma"]).all()
    assert np.isfinite(s_table["Scc0_L"]).all() and np.isfinite(s_table["Scc0_Q"]).all()
    assert s_table["gamma"][0, 0] == 0.0 and s_table["Scc0_converged"].all() and not s_table["n_failed_fits"].any()


def test_a_mixed_state_whose_mean_has_an_infinite_limit_does_not_anchor_the_bulk(monkeypatch, tmp_path):
    counts, procedure = (300, 200), _procedure(structure_order=2)
    good = _state(counts, (0.4,), temperature=1500.0, procedure=procedure)
    mean, _ = concentration_structure_factor(pool_structure_factors([_run(counts, 0.3), _run(counts, 0.5)]), counts)
    beyond, _ = concentration_structure_factor(_run(counts, -0.05), counts)
    monkeypatch.setattr(structure_factor, "fit_concentration_zero", lambda k, S_cc, n_modes, **settings: (
        fit_concentration_zero(k, beyond if np.array_equal(S_cc, mean) else S_cc, n_modes, **settings)))
    state = _state(counts, (0.3, 0.5), temperature=1350.0, procedure=procedure)
    assert state.eligible and state.fit.converged and np.isnan(state.fit.S_cc0).all()
    assert _load(tmp_path, [good, state], ("A", "B"), x_channel=1).rows() == {
        "anchor_M": 2, "anchor_S": 2, "anchor_bulk": 1, "anchor_P": 1}


@pytest.mark.parametrize("run, mean, named", [
    ("crossing", "good", "in the fit of run 0:"),
    ("good", "crossing", "in the fit of the mean of the runs:"),
    ("crossing", "crossing", "in the fit of run 0, the mean of the runs:"),
    ("crossing", "infinite", "in the fit of run 0:"),
    ("infinite", "infinite", None),
    ("good", "good", None),
])
def test_a_fit_that_crosses_infinity_between_the_shells_is_reported(monkeypatch, caplog, run, mean, named):
    counts = (300, 200)
    curves = {name: concentration_structure_factor(sf, counts)[0] for name, sf in (
        ("good", _run(counts, 0.4)), ("infinite", _run(counts, -0.05)), ("crossing", _run(counts, **_CROSSING)))}
    pieces = iter((run, mean))                                             # the run is fitted first, then the mean
    monkeypatch.setattr(structure_factor, "fit_concentration_zero", lambda k, S_cc, n_modes, **settings: (
        fit_concentration_zero(k, curves[next(pieces)], n_modes, **settings)))
    with caplog.at_level(logging.WARNING):
        state = _state(counts, (0.4,), temperature=1350.0, procedure=_procedure(structure_order=2))
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == (named is not None)
    if named:
        assert "not positive definite between the shells at T=1350 " in messages[0] and named in messages[0]
    assert state.fit.converged and state.fit.positive == (mean == "good")
    if mean == "crossing":
        assert state.fit.gamma[0] == pytest.approx(_CROSSING["gamma"], rel=1e-5)
    _, s_table = anchor_tables([state], ("A", "B"))
    np.testing.assert_array_equal(s_table["Scc0_positive"], [mean == "good"])


@pytest.mark.parametrize("n, x_channel", [(2, 0), (2, 1), (3, None), (4, None)])
def test_the_columns_name_what_the_tables_hold(n, x_channel):
    species = ("A", "B", "C", "D")[:n]
    counts = (100, 150, 200, 50)[:n]
    m_table, s_table = anchor_tables([_state(counts, (0.3,)), _state(counts, (0.4,))], species)
    columns = anchor_columns(species, x_channel=x_channel)
    assert columns["phase"] == {"mobility": "single_phase", "structure": "anchor_eligible"}
    assert columns["bulk_sigma"] is None and columns["bulk_ok"] is None
    assert ("active" in columns) == (n > 2)
    assert columns["composition"] == (f"x_{species[x_channel]}" if n == 2 else tuple(f"x_{name}" for name in species))
    composition = [columns["composition"]] if n == 2 else columns["composition"]
    both = [columns["temperature"], *columns["densities"], *composition] + (["active"] if n > 2 else [])
    assert set(both) | {columns["phase"]["mobility"], columns["mobility"]} <= set(m_table)
    assert (set(both) | {columns["phase"]["structure"], columns["shells"], columns["structure"],
                         columns["bulk_target"]}) <= set(s_table)

    shared = {"T_K", "active", "state_class", "n_runs", "n_failed_fits",
              *(f"{kind}_{name}" for kind in ("x", "rho") for name in species)}
    assert set(m_table) == shared | {"single_phase", "M_k0"}
    assert set(s_table) == shared | {"anchor_eligible", "k_shells", "S_k", "n_modes", "Scc0", "Scc0_sigma", "Scc0_L",
                                     "Scc0_Q", "gamma", "Scc0_n_shells", "Scc0_converged", "Scc0_positive"}
    block = (2,) if n == 2 else (2, n - 1, n - 1)
    assert m_table["M_k0"].shape == (2, n, n) and s_table["S_k"].shape == (2, 8, n, n)
    assert s_table["Scc0"].shape == s_table["Scc0_sigma"].shape == s_table["Scc0_L"].shape == block
    assert s_table["Scc0_Q"].shape == block and not s_table["Scc0_Q"].any()                   # a fit of order 1
    assert s_table["gamma"].shape == (2, n - 1) and s_table["active"].shape == (2, n)
    assert s_table["n_modes"].dtype == np.float64
    np.testing.assert_allclose([s_table[f"x_{name}"][0] for name in species], np.array(counts) / sum(counts))


@pytest.mark.parametrize("x_channel", [None, 2, -1, True, False, 1.0, "1"])
def test_two_species_need_the_channel_their_composition_labels(x_channel):
    with pytest.raises(ValueError, match=f"x_channel={x_channel!r}"):
        anchor_columns(("A", "B"), x_channel=x_channel)


@pytest.mark.parametrize("x_channel", [0, 1, 2])
def test_three_species_take_no_composition_channel(x_channel):
    with pytest.raises(ValueError, match=f"x_channel={x_channel}"):
        anchor_columns(("A", "B", "C"), x_channel=x_channel)


@pytest.mark.parametrize("species, message", [(("A", "A"), "'A', 'A'"), (("A", ""), "''"), (("A",), "'A'"),
                                              ((), r"\(\)"), ("AB", "'AB'"), (("A", 2), "2")])
def test_species_that_name_no_columns_are_refused(species, message):
    with pytest.raises(ValueError, match=f"species=.*{message}"):
        anchor_columns(species)
    with pytest.raises(ValueError, match=f"species=.*{message}"):
        anchor_tables([_state((300, 200), (0.3,))], species)


def test_states_that_do_not_fit_the_species_are_refused():
    with pytest.raises(ValueError, match="state 1 has 3 channels"):
        anchor_tables([_state((300, 200), (0.3,)), _state((200, 100, 200), (0.3,))], ("A", "B"))
    with pytest.raises(ValueError, match="empty"):
        anchor_tables([], ("A", "B"))
