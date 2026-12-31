"""The stabiliser's options, ``keep_modes`` and ``on_failure`` in :class:`aipf.rollout.speedup.SpeedUpSPDE`.

The options are :func:`aipf.rollout.imex.rollout_imex`'s, which is the reference: a batch of one row on
``rhs="model"`` gives its bits, and every row of a batch with masks, steps and boxes of its own agrees with it at
round-off. ``on_failure="stop_row"``: a row that fails stops alone, the others keep their bits, and
``info["failures"]`` says where and why. The model is the six-species toy of
``tests/toy_gradient_mobility_model.py`` with a concave term, so that ``Hess f_loc`` has negative eigenvalues."""
from __future__ import annotations

import logging
import math

import pytest
import torch

from aipf.rollout import imex, speedup
from aipf.rollout.imex import rollout_imex
from aipf.rollout.speedup import SpeedUpSPDE, rollout_speedup
from test_rollout_imex_diff import CUDA
from test_rollout_speedup import GRID2, _err, _hhe, _one_thread, _shared_hessian  # noqa: F401  (two autouse fixtures)
from toy_gradient_mobility_model import GradientMobilityToy, initial_state

#: largest error (:func:`_err`) of a correct row; the smallest effect an option has here is above 1e-3
TOL = {False: 2e-4, True: 1e-10}
FLOOR = 0.02
ABSENT = 4
KW = dict(kB=1.0, m_stab="bound", bound_margin=1.1, refresh_every=1, state_proj="floor", state_clamp=FLOOR,
          mass_restore="headroom", clamp_rho=1e-6, noise=None, depth=1.0)
OPTIONS = {"psd_local": dict(stabiliser_hessian="psd_local"),
           "psd_total": dict(stabiliser_hessian="psd_total"),
           "present": dict(bound_present=True),
           "factor": dict(bound_present=True, bound_block_factor=True),
           "modes": dict(keep_modes=True),
           "all": dict(stabiliser_hessian="psd_total", bound_present=True, bound_block_factor=True, keep_modes=True)}


def _model(fp64=True, device="cpu"):
    model = GradientMobilityToy(grid=GRID2, n=6, box=tuple(float(g) for g in GRID2), hidden=16)
    convex = model.f_local.f_pointwise
    model.f_local.f_pointwise = lambda rho, kBT: convex(rho, kBT) - 4.0 * (rho ** 2).sum(-1)
    return model.to(torch.float64 if fp64 else torch.float32).to(device).eval()


def _row(seed, fp64=True, device="cpu", absent=ABSENT):
    """A noisy six-species state, one species of tiny mean gathered in a few cells."""
    N = math.prod(GRID2)
    rho = torch.fft.irfftn(initial_state(GRID2, 6, seed=seed, amp=0.3, dtype=torch.complex128) * N, s=GRID2,
                           dim=(-2, -1))
    if absent is not None:
        rho[:, absent] = 0.0305
        rho[:, absent, seed % GRID2[0], 3] += 0.01 * N
    h = torch.fft.rfftn(rho, dim=(-2, -1)) / N
    return h.to(torch.complex128 if fp64 else torch.complex64).to(device)


def _keep(device="cpu"):
    keep = torch.zeros(GRID2[0], GRID2[1] // 2 + 1, dtype=torch.bool, device=device)
    keep[:4, :4] = keep[-3:, :4] = True
    return keep


def _present(absent=ABSENT):
    return torch.tensor([i != absent for i in range(6)])


def _options(name, present=None):
    kw = dict(OPTIONS[name])
    if "bound_present" in kw:
        kw["bound_present"] = _present() if present is None else present
    if "keep_modes" in kw:
        kw["keep_modes"] = _keep()
    return kw


BOX = torch.tensor([float(g) for g in GRID2], dtype=torch.float64)


# ---------------------------------------------------------------------------
# the options against rollout_imex
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("name", list(OPTIONS))
def test_a_batch_of_one_is_rollout_imex(name, fp64, device):
    model, h = _model(fp64, device), _row(1, fp64, device)
    args, kw = (0.5, 0.02, 7), {**KW, **_options(name)}
    want = rollout_imex(model, h, BOX, *args, save_every=3, **kw)
    plain = rollout_imex(model, h, BOX, *args, save_every=3, **KW)
    assert _err(want, plain) > 10 * TOL[False]                          # the option acts
    for rhs in ("model", "fused"):
        for bound_eig in ("exact", "batched"):
            info = {}
            got = rollout_speedup(model, h, BOX, *args, save_every=3, rhs=rhs, bound_eig=bound_eig, info=info, **kw)
            assert info["graph"] is (device == "cuda") and info["bound_eig"] == bound_eig
            if rhs == "model" and (device == "cpu" or bound_eig == "exact"):
                assert torch.equal(got, want), (rhs, bound_eig)
            else:
                assert _err(got, want) < TOL[fp64], (rhs, bound_eig)


@pytest.mark.parametrize("name", list(OPTIONS))
@pytest.mark.parametrize("m_stab", ["mean", "max"])
def test_without_the_bound_and_without_a_refresh(name, m_stab):
    model, h, kw = _model(), _row(1), _options(name)
    if "bound_present" in kw:
        kw.update(m_stab="bound", refresh_every=None)
    else:
        kw.update(m_stab=m_stab, bound_margin=None, refresh_every=2)
    want = rollout_imex(model, h, BOX, 0.5, 0.02, 5, **{**KW, **kw})
    assert torch.equal(rollout_speedup(model, h, BOX, 0.5, 0.02, 5, rhs="model", **{**KW, **kw}), want)


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("rhs", ["model", "fused"])
@pytest.mark.parametrize("bound_eig", ["exact", "batched"])
def test_rows_with_masks_steps_and_boxes_of_their_own(bound_eig, rhs, fp64, device):
    model = _model(fp64, device)
    absent, dts, Ts = [4, None, 2, 4], [0.02, 0.01, 0.03, 0.02], [0.5, 0.6, 0.5, 0.4]
    rows = [_row(b, fp64, device, absent[b]) for b in range(4)]
    boxes = [BOX, 1.1 * BOX, BOX * torch.tensor([0.9, 1.2]), BOX]
    present = torch.stack([_present(a) for a in absent])
    kw = {**KW, **_options("all", present)}
    eng = SpeedUpSPDE(model, rhs=rhs, bound_eig=bound_eig, **kw)
    out = eng.run(torch.cat(rows), torch.stack(boxes), Ts, dts, 6, save_every=2)
    info = eng.info
    assert info["failures"] is None
    for b in range(4):
        log = []
        want = rollout_imex(model, rows[b], boxes[b], Ts[b], dts[b], 6, save_every=2, stabiliser_log=log,
                            **{**kw, "bound_present": present[b]})
        assert _err(out[:, b], want) < TOL[fp64], b
        rel = 1e-9 if fp64 else 1e-4
        assert info["n_clipped"][b] == log[-1]["n_clipped"] > 0
        assert info["min_eig"][b] == pytest.approx(log[-1]["min_eig"], rel=rel)
        assert info["r_present_max"][b] == pytest.approx(max(e["r_present"] for e in log), rel=rel)
        assert info["r_block_max"][b] == pytest.approx(max(e["r_block"] for e in log), rel=rel)
        assert (max(e["r_used"] / e["r_present"] for e in log) > 1.5) is (absent[b] is not None)
    assert info["r_block_max"][1] == 1.0 and max(info["r_block_max"]) > 1.01


def test_the_largest_ratios_include_the_setup():
    model, log, info = _model(), [], {}
    kw = {**KW, **_options("factor"), "refresh_every": None}
    rollout_imex(model, _row(1), BOX, 0.5, 0.02, 2, stabiliser_log=log, **kw)
    rollout_speedup(model, _row(1), BOX, 0.5, 0.02, 2, info=info, rhs="model", **kw)
    assert info["r_present_max"] == [log[0]["r_present"]] and info["r_block_max"] == [log[0]["r_block"]]
    assert log[0]["r_block"] > 1.01


def test_a_mask_of_every_species_or_mode_changes_no_bit_and_the_records_are_none_without_an_option():
    model, h, info = _model(), torch.cat([_row(0), _row(1)]), {}
    want = rollout_speedup(model, h, BOX, 0.5, 0.02, 4, info=info, **KW)
    assert all(info[k] is None for k in ("n_clipped", "min_eig", "r_present_max", "r_block_max", "failures"))
    for factor in (False, True):
        got = rollout_speedup(model, h, BOX, 0.5, 0.02, 4, bound_present=torch.ones(6, dtype=torch.bool), info=info,
                              bound_block_factor=factor, keep_modes=torch.ones_like(_keep()), **KW)
        assert torch.equal(got, want)
        assert info["r_block_max"] == ([1.0, 1.0] if factor else None) and min(info["r_present_max"]) > 1.0


def _shift_mean(monkeypatch, shift, row=0):
    """After every step the mean density of the first species moves by ``shift`` (in ``row`` of an engine's batch)."""
    single, batch = imex.hermitianize, SpeedUpSPDE._hermitianize

    def moved(h, ops):
        h = single(h, ops).clone()
        h[0, 0, 0, 0] += shift
        return h

    def moved_batch(self, h):
        h = batch(self, h).clone()
        h[row, 0, 0, 0] += shift
        return h

    monkeypatch.setattr(imex, "hermitianize", moved)
    monkeypatch.setattr(SpeedUpSPDE, "_hermitianize", moved_batch)


def test_the_correction_follows_a_mean_density_that_moves(monkeypatch):
    model, h, info, log = _model(), _row(1), {}, []
    _shift_mean(monkeypatch, 1e-3)
    kw = {**KW, **_options("all")}
    want = rollout_imex(model, h, BOX, 0.5, 0.02, 5, stabiliser_log=log, **kw)
    got = rollout_speedup(model, h, BOX, 0.5, 0.02, 5, rhs="model", bound_eig="exact", info=info, **kw)
    assert torch.equal(got, want)
    assert log[0]["min_eig"] != log[-1]["min_eig"] == info["min_eig"][0]


# ---------------------------------------------------------------------------
# on_failure="stop_row"
# ---------------------------------------------------------------------------

STEPS = 12
RUN = (BOX, 0.5, [0.01, 0.03, 0.01], STEPS)
FAIL = 7                                                        # the step that _limit makes row 1 fail


def _batch(fp64=True, device="cpu"):
    """Three states; the first species of row 1 has a wave along the first axis, which grows."""
    h = torch.cat([_row(b, fp64, device) for b in range(3)])
    h[1, 0, 1, 0] += 0.02
    h[1, 0, -1, 0] += 0.02
    return h


def _limit(monkeypatch, model, healthy, step=FAIL, value=float("nan")):
    """From ``step`` on the mobility of row 1 is ``value`` times itself: where that wave is higher than it was before
    ``step`` in the run ``healthy``. The other rows never get there."""
    wave = 2.0 * healthy[:, :, 0, 1, 0].real
    limit = 0.5 * float(wave[step - 1, 1] + wave[step - 2, 1])
    assert float(wave[:step - 1, 1].max()) < limit < float(wave[step - 1, 1]) and float(wave[:, [0, 2]].max()) < limit
    mobility = type(model).mobility
    x = torch.cos(2.0 * math.pi * torch.arange(GRID2[0]) / GRID2[0]).to(next(model.parameters()))

    def limited(rho, T):
        M = mobility(model, rho, T)
        if rho.shape[-2] != GRID2[0]:                                     # the mean density, one cell
            return M
        bad = 2.0 * (rho[:, 0].mean(-1) * x).mean(-1) > limit
        return torch.where(bad.view(-1, 1, 1, 1, 1), value * M, M)

    monkeypatch.setattr(model, "mobility", limited, raising=False)


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("rhs", ["model", "fused"])
@pytest.mark.parametrize("name, how, kind", [("all", dict(bound_eig="batched"), "cells_nonfinite"),
                                             ("all", dict(bound_eig="exact"), "refused"),
                                             ("psd_total", dict(refresh_every=None), "state_nonfinite"),
                                             ("modes", dict(m_stab="max", bound_margin=None), "refused"),
                                             ("modes", dict(m_stab="mean", bound_margin=None), "state_nonfinite")])
def test_a_failed_row_stops_alone(name, how, kind, rhs, device, monkeypatch):
    model, h = _model(device=device), _batch(device=device)
    kw = {**KW, **_options(name), **how, "rhs": rhs}
    healthy = rollout_speedup(model, h, *RUN, **kw)
    _limit(monkeypatch, model, healthy)
    info = {}
    got = rollout_speedup(model, h, *RUN, on_failure="stop_row", info=info, **kw)
    assert info["failures"][0] is info["failures"][2] is None
    one = info["failures"][1]
    if device == "cuda" and how.get("m_stab") == "max":
        kind = one["kind"]                                         # CUDA's solver may return NaN where the CPU's raises
    assert (one["step"], one["kind"]) == (FAIL, kind) and f"row 1, step {FAIL}]" in one["message"]
    assert torch.equal(got[:, [0, 2]], healthy[:, [0, 2]])                 # the other rows, bit for bit
    assert torch.equal(got[:FAIL, 1], healthy[:FAIL, 1])             # the row itself until it fails
    assert bool(torch.isnan(got[FAIL:, 1].real).all()) and bool(torch.isnan(got[FAIL:, 1].imag).all())
    for key in ("r_present_max", "r_block_max"):
        assert info[key] is None or all(math.isfinite(v) for v in info[key])
    if how.get("refresh_every", 1) is None or how.get("m_stab") == "mean" or kind == "state_nonfinite":
        return                                                            # nothing raises there: the frames are NaN
    with pytest.raises((ValueError, torch.linalg.LinAlgError)) as error:
        rollout_speedup(model, h, *RUN, **kw)
    if kind == "cells_nonfinite":
        assert str(error.value) == one["message"]
    elif how.get("bound_eig") == "exact":
        assert one["message"].startswith(str(error.value))


def test_a_blow_up_on_the_last_step_is_seen(monkeypatch):
    model, h, info = _model(), _batch(), {}
    kw = {**KW, **_options("modes"), "m_stab": "mean", "bound_margin": None, "refresh_every": None, "rhs": "model"}
    healthy = rollout_speedup(model, h, *RUN, **kw)
    _limit(monkeypatch, model, healthy, step=STEPS)
    got = rollout_speedup(model, h, *RUN, save_every=5, on_failure="stop_row", info=info, **kw)
    assert info["failures"][1]["step"] == STEPS and info["failures"][1]["kind"] == "state_nonfinite"
    assert got.shape[0] == 4 and bool(torch.isnan(got[-1, 1].real).all()) and bool(torch.isfinite(got[:-1].abs()).all())
    assert torch.equal(got[-1, [0, 2]], healthy[-1, [0, 2]])


def test_a_failed_noise_factor_stops_its_row(monkeypatch):
    """A mobility that turns negative has no Cholesky factor, while the state of that step can still be finite."""
    model, h = _model(), _batch()
    noise = {"kBT_noise": 0.5, "noise_scale": 0.02, "noise_mode": "none", "sigma_noise": None, "noise_eval": "ito",
             "predictor_floor": 1e-4}
    kw = {**KW, "m_stab": "mean", "bound_margin": None, "refresh_every": None, "noise": noise}

    def run(info=None, **more):
        gens = [torch.Generator().manual_seed(s) for s in range(3)]
        return rollout_speedup(model, h, *RUN, generator=gens, info=info, **kw, **more)

    for rhs in ("model", "fused"):
        monkeypatch.undo()
        healthy = run(rhs=rhs)
        _limit(monkeypatch, model, healthy, value=-1.0)
        info = {}
        got = run(info, rhs=rhs, on_failure="stop_row")
        assert (info["failures"][1]["step"], info["failures"][1]["kind"]) == (FAIL, "chol")
        assert torch.equal(got[:, [0, 2]], healthy[:, [0, 2]])
        assert bool(torch.isnan(got[FAIL:, 1].real).all()) and torch.equal(got[:FAIL, 1], healthy[:FAIL, 1])
        with pytest.raises(torch.linalg.LinAlgError) as error:
            run(rhs=rhs)
        assert str(error.value) == info["failures"][1]["message"]


@pytest.mark.parametrize("exit_", [True, False])
def test_a_density_that_overflows_in_the_projection_stops_its_row(exit_, monkeypatch):
    """A finite float32 spectrum whose density overflows: only the projection makes the state non-finite."""
    monkeypatch.setattr(speedup, "_FORCE_PROJECTION_EXIT", exit_)
    model, h, info = _model(False), _batch(False), {}
    kw = {**KW, "m_stab": "mean", "bound_margin": None, "refresh_every": None, "rhs": "model"}
    healthy = rollout_speedup(model, h, BOX, 0.5, 0.01, 3, **kw)
    step = SpeedUpSPDE._step

    def huge(self, refresh):
        out = step(self, refresh).clone()
        out[1, 0, 1, 1] = torch.where(self.step_t == 3, 3e37, out[1, 0, 1, 1])
        return out

    monkeypatch.setattr(SpeedUpSPDE, "_step", huge)
    got = rollout_speedup(model, h, BOX, 0.5, 0.01, 3, on_failure="stop_row", info=info, **kw)
    assert (info["failures"][1]["step"], info["failures"][1]["kind"]) == (3, "state_nonfinite")
    assert bool(torch.isnan(got[3, 1].real).all()) and torch.equal(got[:, [0, 2]], healthy[:, [0, 2]])


def test_a_stopped_row_is_admissible_and_out_of_the_warning(monkeypatch, caplog):
    """The rows left run as if the stopped one were not there: the projection's rest is skipped where they pass, and
    the warning about ``r`` reads only them."""
    model, h = _model(), torch.cat([_row(b, absent=None) for b in range(3)])
    kw = {**KW, "state_clamp": 1e-9, "rhs": "model"}
    step = SpeedUpSPDE._step

    def lost(self, refresh):                                              # row 1 fails at step 2, far below the floor
        out = step(self, refresh).clone()
        out[1] = torch.where(self.step_t == 2, float("nan"), out[1])
        out[1, 0, 0, 1] = torch.where(self.step_t == 1, 5.0, out[1, 0, 0, 1])
        return out

    monkeypatch.setattr(SpeedUpSPDE, "_step", lost)
    monkeypatch.setattr(SpeedUpSPDE, "_project_rest", lambda self, h, test: test.clear() or h)   # row 1 stays below
    info = {}
    monkeypatch.setattr(imex, "_BOUND_WARN_R", 0.0)
    with caplog.at_level(logging.WARNING, logger="aipf.rollout.speedup"):
        out = rollout_speedup(model, h, *RUN, on_failure="stop_row", info=info, **kw)
    assert info["failures"][1]["step"] == 2 and bool(torch.isfinite(out[:, [0, 2]].abs()).all())
    assert info["projection_steps"] == 1
    alone = []
    for b in (0, 2):
        log = []
        rollout_imex(model, h[b:b + 1], BOX, 0.5, 0.01, STEPS, stabiliser_log=log, **{**KW, "state_clamp": 0.0})
        alone.append(max(e["r_used"] for e in log[1:]))
    text = [r.getMessage() for r in caplog.records if "r reached" in r.getMessage()]
    assert len(text) == 1 and float(text[0].split("r reached ")[1].split(";")[0]) == pytest.approx(max(alone), rel=1e-9)


def test_what_is_no_result_of_a_row_raises_in_both_modes(monkeypatch):
    model, h = _model(), _batch()
    solve = speedup.largest_eigenvalue
    for mode in ("raise", "stop_row"):
        for bad in (1, 2, 3):                                             # r, the present species' ratio, the factor
            calls = []

            def unconverged(C, method):
                calls.append(1)
                lam, res = solve(C, method)
                return lam, res + float(len(calls) == bad)

            with monkeypatch.context() as m:
                m.setattr(speedup, "largest_eigenvalue", unconverged)
                with pytest.raises(RuntimeError, match=r"off-diagonal.*step 2\]"):
                    rollout_speedup(model, h, *RUN, bound_eig="batched", on_failure=mode, **KW, **_options("factor"))
        with monkeypatch.context() as m:                                  # a finite mobility and no eigenvalues
            fails = iter([False] * 4 + [True] * 9)
            real = imex.max_norm_mobility

            def stuck(*args):
                if next(fails):
                    raise torch.linalg.LinAlgError("failed to converge")
                return real(*args)

            m.setattr(imex, "max_norm_mobility", stuck)
            with pytest.raises(torch.linalg.LinAlgError, match="converge"):
                rollout_speedup(model, h, *RUN, on_failure=mode, **{**KW, "m_stab": "max", "bound_margin": None})
        with monkeypatch.context() as m:
            _shift_mean(m, 1e-3, row=1)
            with pytest.raises(NotImplementedError, match=r"k = 0 mode moved.*row 1, step 2"):
                rollout_speedup(model, h, *RUN, bound_eig="batched", on_failure=mode, **KW)
            info = {}
            out = rollout_speedup(model, h, *RUN, bound_eig="exact", on_failure=mode, info=info, **KW)
            assert bool(torch.isfinite(out.abs()).all()) and info["failures"] == {"raise": None}.get(mode, [None] * 3)
        with monkeypatch.context() as m:
            mobility = type(model).mobility
            m.setattr(model, "mobility", lambda rho, T: float("nan") * mobility(model, rho, T), raising=False)
            with pytest.raises(ValueError, match="non-finite"):
                rollout_speedup(model, h, *RUN, on_failure=mode, **KW)


UNIT = torch.eye(6, dtype=torch.float64)
HOOKS = {"eigenvalue": -UNIT, "non-finite": float("nan") * UNIT, "non-symmetric": UNIT + torch.ones(6, 6).triu(1)}
NO_SOURCE = {k: v for k, v in KW.items() if k not in ("m_stab", "bound_margin")}


@pytest.mark.parametrize("what", list(HOOKS))
def test_a_refused_hook_stops_its_row(what, monkeypatch):
    model, h, calls, info = _model(), _batch(), [], {}

    def hook(rho, T):
        calls.append(1)
        return HOOKS[what] if len(calls) == 3 + 1 + 1 else torch.eye(6, dtype=rho.dtype)      # row 1's first refresh

    monkeypatch.setattr(model, "stabilizer_mobility", hook, raising=False)
    out = rollout_speedup(model, h, *RUN, on_failure="stop_row", info=info, **NO_SOURCE)
    assert (info["failures"][1]["kind"], info["failures"][1]["step"]) == ("refused", 2)
    assert what in info["failures"][1]["message"] and info["failures"][::2] == [None, None]
    assert bool(torch.isfinite(out[:, [0, 2]].abs()).all())
    assert len(calls) == 3 * STEPS - (STEPS - 2)                                          # a stopped row is skipped


@pytest.mark.parametrize("source, factor", [("hook", float("nan")), ("bound", 5e307), ("bound", 6e307), ("bound", 1e308)])
def test_a_solve_on_the_host_that_meets_a_non_finite_matrix_stops_its_row(source, factor, monkeypatch):
    """On the CPU ``eigvalsh`` raises for such a matrix: in a hook that takes eigenvalues of the cells, and in the exact
    bound where finite cells overflow against ``M(rho_bar)``, in the product or only where it is made symmetric."""
    model, h, info = _model(), _batch(), {}
    kw = {**KW, **_options("modes"), "bound_eig": "exact"}
    if source == "hook":
        kw = {**NO_SOURCE, **_options("modes")}
        monkeypatch.setattr(model, "stabilizer_mobility",
                            lambda rho, T: imex.max_norm_mobility(model, rho, T, 2), raising=False)
    healthy = rollout_speedup(model, h, *RUN, **kw)
    _limit(monkeypatch, model, healthy, value=factor)
    got = rollout_speedup(model, h, *RUN, on_failure="stop_row", info=info, **kw)
    assert (info["failures"][1]["kind"], info["failures"][1]["step"]) == ("refused", FAIL)
    assert "non-finite" in info["failures"][1]["message"]
    assert torch.equal(got[:, [0, 2]], healthy[:, [0, 2]])


def test_a_singular_operator_stops_its_row(monkeypatch):
    model, h, info = _model(), _batch(), {}
    operators, calls = imex._operators, []

    def singular(*args):
        calls.append(1)
        if len(calls) == 3 + 1 + 1:
            raise torch.linalg.LinAlgError("singular")
        return operators(*args)

    monkeypatch.setattr(imex, "_operators", singular)
    rollout_speedup(model, h, *RUN, on_failure="stop_row", bound_eig="exact", info=info, **KW)
    assert (info["failures"][1]["kind"], info["failures"][1]["step"]) == ("inv_singular", 2)


def test_a_refused_row_fails_no_later_check_of_that_step(monkeypatch):
    """With noise the Cholesky factor of a NaN mobility fails too on the CPU, and comes first in the checks' order."""
    model, h, info = _model(), _batch(), {}
    noise = {"kBT_noise": 0.5, "noise_scale": 0.02, "noise_mode": "none", "sigma_noise": None, "noise_eval": "ito",
             "predictor_floor": 1e-4}
    kw = {**KW, "bound_eig": "exact", "noise": noise}

    def run(**more):
        gens = [torch.Generator().manual_seed(s) for s in range(3)]
        return rollout_speedup(model, h, *RUN, generator=gens, **kw, **more)

    healthy = run()
    _limit(monkeypatch, model, healthy)
    run(on_failure="stop_row", info=info)
    assert (info["failures"][1]["kind"], info["failures"][1]["step"]) == ("refused", FAIL)


def _lose(monkeypatch, row, at):
    """The state of ``row`` is NaN after step ``at``."""
    step = SpeedUpSPDE._step

    def lost(self, refresh):
        out = step(self, refresh).clone()
        out[row] = torch.where(self.step_t == at, float("nan"), out[row])
        return out

    monkeypatch.setattr(SpeedUpSPDE, "_step", lost)


def test_an_engine_that_runs_again_remembers_no_failure(monkeypatch):
    model, h = _model(), _batch()
    eng = SpeedUpSPDE(model, on_failure="stop_row", bound_eig="exact", **KW, **_options("modes"))
    first = eng.run(h, *RUN)
    with monkeypatch.context() as m:
        _limit(m, model, first)
        eng.run(h, *RUN)
        assert eng.info["failures"][1]["kind"] == "refused"
    assert torch.equal(eng.run(h, *RUN), first) and eng.info["failures"] == [None] * 3
    _lose(monkeypatch, 1, 3)
    eng.run(h, *RUN)
    assert eng.info["failures"][1]["message"] == "the state after the step is non-finite [SpeedUpSPDE: row 1, step 3]"


def test_the_ratios_of_a_stopped_row_are_those_of_its_own_freezes(monkeypatch):
    """Row 1 stops at step 6 and keeps the state after step 5; the refresh before step 7 is not one of its freezes."""
    model, h, info, logs = _model(), _batch(), {}, {}
    kw = {**KW, **_options("factor")}
    for every in (1, 3):
        logs[every] = []
        rollout_imex(model, h[1:2], BOX, 0.5, 0.03, 6, stabiliser_log=logs[every], **{**kw, "refresh_every": every})
    own = max(e["r_present"] for e in logs[3])
    later = logs[1][5]["r_present"]                                                       # of the state after step 5
    assert [e["step"] for e in logs[3]] == [0, 3] and later > own + 1e-3
    _lose(monkeypatch, 1, 6)
    rollout_speedup(model, h, *RUN, on_failure="stop_row", info=info, bound_eig="batched", **{**kw, "refresh_every": 3})
    assert info["failures"][1]["step"] == 6 and info["r_present_max"][1] == pytest.approx(own, rel=1e-9)


def test_the_warning_names_an_absent_species_only_where_there_is_one(monkeypatch, caplog):
    monkeypatch.setattr(imex, "_BOUND_WARN_R", 0.0)
    for present, said in [(_present(), True), (torch.ones(6, dtype=torch.bool), False), (None, False)]:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="aipf.rollout.speedup"):
            rollout_speedup(_model(), _row(1), BOX, 0.5, 0.01, 2, bound_present=present, **KW)
        text = [r.getMessage() for r in caplog.records if "r reached" in r.getMessage()]
        assert len(text) == 1 and ("absent species" in text[0]) is said


# ---------------------------------------------------------------------------
# the captured graph
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("rhs", ["model", "fused"])
@pytest.mark.parametrize("step", [2, FAIL])
def test_cuda_the_step_with_every_option_waits_for_nothing_and_is_captured(step, rhs, fp64, monkeypatch):
    """``graph=True`` runs one step of each kind in torch's sync debug mode "error" before it captures them. A row that
    fails at step 2 fails in the steps before the capture too, which must leave no trace."""
    model, h = _model(fp64, "cuda"), _batch(fp64, "cuda")
    kw = {**KW, **_options("all"), "rhs": rhs, "bound_eig": "batched", "on_failure": "stop_row"}
    seen, guard = [], speedup._host_syncs_raise
    monkeypatch.setattr(speedup, "_host_syncs_raise", lambda: seen.append(1) or guard())
    runs = {}
    healthy = rollout_speedup(model, h, *RUN, graph=True, **kw)
    assert len(seen) == 2
    _limit(monkeypatch, model, healthy, step)
    for graph in (True, False):
        info = {}
        runs[graph] = rollout_speedup(model, h, *RUN, graph=graph, info=info, **kw), info["failures"], \
            info["r_present_max"]
        assert info["graph"] is graph and info["failures"][1]["kind"] == "cells_nonfinite"
        assert info["failures"][1]["step"] == step and bool(torch.isfinite(runs[graph][0][:step].abs()).all())
    assert torch.equal(torch.view_as_real(runs[True][0]).nan_to_num(9.0),
                       torch.view_as_real(runs[False][0]).nan_to_num(9.0))
    assert runs[True][1:] == runs[False][1:]
    assert torch.equal(runs[True][0][:, [0, 2]], healthy[:, [0, 2]])


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw, error, message", [
    (dict(stabiliser_hessian="psd"), ValueError, "stabiliser_hessian"),
    (dict(bound_present=[True] * 6), TypeError, "bound_present must be a bool tensor"),
    (dict(bound_present=torch.ones(6)), TypeError, "bound_present must be a bool tensor"),
    (dict(bound_present=_present(), m_stab="mean", bound_margin=None), ValueError, "m_stab='bound' only"),
    (dict(bound_block_factor=True), ValueError, "bound_present is None"),
    (dict(bound_present=_present(), bound_block_factor=1), TypeError, "bound_block_factor"),
    (dict(keep_modes=torch.ones(12, 6)), TypeError, "keep_modes must be a bool tensor"),
    (dict(on_failure="stop"), ValueError, "on_failure"),
    (dict(on_failure="stop_row", n_gpus=2), NotImplementedError, "on_failure: on one GPU only"),
    (dict(keep_modes=_keep(), bound_present=_present(), n_gpus=2), NotImplementedError, "bound_present, keep_modes"),
])
def test_what_the_constructor_refuses(kw, error, message):
    with pytest.raises(error, match=message):
        SpeedUpSPDE(_model(), **{**KW, **kw})


@pytest.mark.parametrize("kw, message", [
    (dict(bound_present=_present()[:5]), "bound_present must be"),
    (dict(bound_present=_present().expand(3, 6)), "bound_present must be"),
    (dict(bound_present=torch.stack([_present(), torch.zeros(6, dtype=torch.bool)])), "at least one row"),
    (dict(keep_modes=torch.ones(12, 5, dtype=torch.bool)), "half spectrum's shape"),
    (dict(keep_modes=_keep().logical_not()), "k = 0"),
])
def test_what_a_run_refuses_for_its_state(kw, message):
    eng = SpeedUpSPDE(_model(), **{**KW, **kw})
    with pytest.raises(ValueError, match=message):
        eng.run(torch.cat([_row(0), _row(1)]), BOX, 0.5, 0.01, 1)


def test_a_kernel_with_a_negative_eigenvalue_needs_psd_total():
    model = _model()
    model.kernel.K.mul_(-1.0)
    kw = {**KW, "rhs": "model"}
    with pytest.raises(ValueError, match="psd_total"):
        rollout_speedup(model, _row(0), BOX, 0.5, 1e-4, 1, stabiliser_hessian="psd_local", **kw)
    rollout_speedup(model, _row(0), BOX, 0.5, 1e-4, 1, stabiliser_hessian="psd_total", **kw)


@pytest.mark.parametrize("name, value", [("stabiliser_hessian", "psd_total"),
                                         ("bound_present", torch.tensor([True, False])),
                                         ("keep_modes", torch.ones(6, 6, 4, dtype=torch.bool)),
                                         ("on_failure", "stop_row"), (None, None)])
def test_a_chunked_box_refuses_the_options_and_has_none_in_its_info(name, value):
    model, rows, box, T, kw, _ = _hhe()
    kw = {**kw, "noise": None, "m_stab": "bound", "cell_chunk": 72}
    info = {}
    if name is None:
        rollout_speedup(model, rows[0], box, T, 1e-3, 1, info=info, **kw)
        assert info["cell_chunk"] == 72 and all(info[key] is None for key in speedup.ROW_INFO)
        return
    with pytest.raises(NotImplementedError, match=f"^{name}: not for a box split"):
        rollout_speedup(model, rows[0], box, T, 1e-3, 1, **{**kw, name: value})
