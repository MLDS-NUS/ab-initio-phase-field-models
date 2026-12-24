"""The L_P temperature gate: equation-of-state rows above T_min(P) only."""
import numpy as np
import pytest

from aipf.paths import tracked_eos
from aipf.system import load
from aipf.train.anchors import (EOS_COLUMNS, EOS_VECTOR_COLUMNS, _columns,
                                _eos_rows)

#: Rows each HHe pressure keeps with the gate on, and all of them with it off.
HHE_KEPT = {800.0: 44, 200.0: 66, 400.0: 55, 600.0: 44}
HHE_ALL = 484


def _hhe_rows(*t_min_of):
    """``{P: (rho, T, target)}`` from the tracked HHe tables; ``t_min_of`` is at most one
    ``P -> t_min`` function, and without it ``_eos_rows`` is called without a ``t_min``."""
    system = load("hhe")
    tables = system.defaults["training"]["tables"]
    col = _columns(tables["eos_columns"], EOS_COLUMNS, "the declared manifold columns")
    x_channel = int(system.table_keys["x_channel"])
    return {float(P): _eos_rows(tracked_eos("hhe") / rel, col, P, tables["pressure_unit"],
                                x_channel, *(f(P) for f in t_min_of))
            for P, rel in tables["eos_csvs"].items()}


def test_hhe_gate_keeps_209_of_484_rows():
    floors = load("hhe").anchor_rules.T_min_by_pressure
    on = _hhe_rows(lambda P: float(floors[int(P)]))
    off = _hhe_rows()
    assert {P: int(r[1].shape[0]) for P, r in on.items()} == HHE_KEPT
    assert sum(int(r[1].shape[0]) for r in off.values()) == HHE_ALL
    for P, (rho, T, target) in on.items():
        assert bool((T > floors[int(P)]).all())
        assert rho.shape[0] == target.shape[0] == T.shape[0]


def test_gate_off_leaves_rows_bitwise_unchanged():
    none, plain = _hhe_rows(lambda P: None), _hhe_rows()
    for P, rows in plain.items():
        for a, b in zip(none[P], rows):
            assert np.array_equal(a.numpy(), b.numpy())


def test_the_gate_applies_to_the_vector_form(tmp_path):
    path = tmp_path / "manifold.csv"
    path.write_text("x_a,x_b,x_c,T,n,state\n"
                    "0.2,0.3,0.5,1000,0.5,fine\n"
                    "0.2,0.3,0.5,2000,0.6,fine\n"
                    "0.2,0.3,0.5,3000,0.7,fine\n")
    col = _columns({"x_columns": ("x_a", "x_b", "x_c"), "T_column": "T",
                    "n_columns": ("n",), "status_column": "state", "status_ok": "fine"},
                   EOS_VECTOR_COLUMNS, "the declared manifold columns")
    rho, T, target = _eos_rows(path, col, 100.0, 0.5, None, 2000.0)
    assert T.tolist() == [3000.0]
    assert rho.shape == (1, 3) and target.tolist() == [50.0]
    with pytest.raises(ValueError, match="above T_min=3000"):
        _eos_rows(path, col, 100.0, 0.5, None, 3000.0)
