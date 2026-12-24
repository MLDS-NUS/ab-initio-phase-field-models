"""The paired weak-form drift estimator."""
import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from aipf.losses.dyn import dyn_per_sample
from aipf.train.config import TrainConfig
from aipf.train.datamodule import (LoaderSettings, ModeDataModule, RunWeighting, SourceSpec,
                                   SplitSettings)
from aipf.train.dataset import (ESTIMATORS, ArchiveKeys, ModeWindowDataset, WindowSettings,
                                pair_coefficient, pair_nodes, read_mode_runs, scatter_modes,
                                weak_target)
from aipf.train.lit_module import LitModule

from toy_ndim_model import NdimToyModel

#: The grid the synthetic modes (every ``|n_i| <= 1``) are scattered onto.
GRID = (4, 4, 4)

#: The key spelling of the archive these tests write; nothing in the package knows these names.
KEYS = ArchiveKeys(file_name="modes.npz", amplitudes="rho_k", amplitudes_channel_axis=2,
                   labels="nvec", box="box", temperature="T_K", frame_interval="dt_frame_ps",
                   composition=(), composition_fallback=None, quality_file=None,
                   quality_key=None)


def _labels() -> np.ndarray:
    axes = [np.arange(-1, 2)] * 3
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.int16)


def _runs(root, *, n_runs: int = 1, n_frames: int = 30, n_channels: int = 3):
    """Synthetic ``modes.npz`` runs (random amplitudes, a breathing box), written and read back."""
    labels = _labels()
    for i in range(n_runs):
        directory = root / f"run_{i:02d}"
        directory.mkdir(parents=True)
        rng = np.random.default_rng(i)
        shape = (n_frames, labels.shape[0], n_channels)
        amp = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
        box = 9.0 + 0.01 * rng.standard_normal((n_frames, 3))
        np.savez(directory / "modes.npz", rho_k=amp, nvec=labels, box=box,
                 T_K=1000.0 + 100.0 * i, dt_frame_ps=0.02)
    return read_mode_runs(root, "run_*", keys=KEYS)


def _settings(**overrides) -> WindowSettings:
    kwargs = dict(estimator="pair", half_width=4, n_states=2, stride=3, grid=GRID,
                  savgol_window=None, savgol_poly=None)
    kwargs.update(overrides)
    return WindowSettings(**kwargs)


# ---------------------------------------------------------------------------
# the stencil: nodes and the coefficient c
# ---------------------------------------------------------------------------

def test_pair_nodes_are_block_midpoints():
    assert tuple(pair_nodes(25, 5)) == (2, 7, 12, 17, 22)
    assert tuple(pair_nodes(1, 1)) == (0,)
    with pytest.raises(ValueError):
        pair_nodes(4, 5)


@pytest.mark.parametrize("w,nodes,c", [
    (25, (2, 7, 12, 17, 22), 1.977848),
    (25, (12,), 1.598465),
    (25, tuple(range(25)), 1.996805),
    (2, (0, 1), 1.6),
])
def test_pair_coefficient_reference_values(w, nodes, c):
    assert pair_coefficient(nodes, w) == pytest.approx(c, abs=1e-6)


def test_pair_coefficient_is_one_on_raw_frames():
    assert pair_coefficient((0,), 1) == pytest.approx(1.0, abs=1e-12)


def _c_at_rate(nodes, w, rate):
    """The unbiased coefficient at a finite per-frame rate, (R D - A) / B, written out independently."""
    n = 4 * w
    frames = np.arange(n)
    C = np.exp(rate * np.abs(np.subtract.outer(frames, frames)))
    eye, c = np.eye(n), 2 * w - 1

    def Y(t):
        return (eye[t + 1:t + w + 1].mean(0) - eye[t - w + 1:t + 1].mean(0)) / w

    y = Y(c)
    v = y - 0.5 * (Y(c - w) + Y(c + w))
    nodes = np.asarray(nodes)
    ma, mb = eye[c - w + 1 + nodes].mean(0), eye[c + 1 + nodes].mean(0)
    A = ma @ C @ y + mb @ C @ y
    B = ma @ C @ v - mb @ C @ v
    D = ma @ C @ ma + mb @ C @ mb
    return (rate * D - A) / B


def test_pair_coefficient_is_the_slow_relaxation_limit():
    for w, nodes in ((25, (2, 7, 12, 17, 22)), (10, (1, 3, 5, 7, 9)), (1, (0,))):
        assert pair_coefficient(nodes, w) == pytest.approx(
            _c_at_rate(nodes, w, -1e-7 / w), rel=1e-5)


# ---------------------------------------------------------------------------
# WindowSettings under "pair"
# ---------------------------------------------------------------------------

def test_registry_has_pair():
    assert ESTIMATORS == ("weak", "weak_mid", "savgol", "pair")


def test_pair_centres_stay_on_the_weak_lattice():
    settings = WindowSettings(estimator="pair", half_width=25, n_states=5, stride=10, grid=GRID,
                              savgol_window=None, savgol_poly=None)
    centres = settings.centres(200)
    assert centres == range(54, 150, 10)
    assert all(c - 49 >= 0 and c + 50 <= 199 for c in centres)
    # exactly the weak centres whose four blocks lie inside the run
    weak = WindowSettings(estimator="weak", half_width=25, n_states=5, stride=10, grid=GRID,
                          savgol_window=None, savgol_poly=None).centres(200)
    assert list(centres) == [c for c in weak if c - 49 >= 0 and c + 50 <= 199]
    assert settings.window_bounds(54) == (5, 105)


@pytest.mark.parametrize("estimator", ["weak", "weak_mid", "savgol"])
def test_window_settings_refuses_pair_c_off_pair(estimator):
    taps = dict(savgol_window=5, savgol_poly=2) if estimator == "savgol" else {}
    with pytest.raises(ValueError, match="pair_c"):
        _settings(estimator=estimator, pair_c=1.5, **taps)
    assert _settings(estimator=estimator, **taps).pair_c is None


def test_window_settings_refuses_more_nodes_than_frames():
    with pytest.raises(ValueError, match="n_states"):
        _settings(half_width=4, n_states=5)
    assert _settings(half_width=4, n_states=4).n_states == 4
    with pytest.raises(ValueError, match="savgol_window"):
        _settings(savgol_window=5, savgol_poly=2)
    with pytest.raises(ValueError, match="pair_c"):
        _settings(pair_c=float("nan"))


# ---------------------------------------------------------------------------
# the items
# ---------------------------------------------------------------------------

def test_pair_item_matches_the_definitions(tmp_path):
    (run,) = _runs(tmp_path)
    w, n = 4, 2
    dataset = ModeWindowDataset([run], _settings(half_width=w, n_states=n, stride=3))
    assert dataset.samples == [(0, c) for c in (9, 12, 15, 18, 21)]
    index = 2
    _, c = dataset.samples[index]
    item = dataset[index]

    X, dt = run.amplitudes, run.frame_interval
    box = run.boxes[c - w + 1:c + w + 1].mean(axis=0)
    volume = float(box.prod())
    y = weak_target(X, c, w, dt)
    v = y - 0.5 * (weak_target(X, c - w, w, dt) + weak_target(X, c + w, w, dt))
    r = pair_nodes(w, n)
    assert r.tolist() == [1, 3]
    frames = np.concatenate([c - w + 1 + r, c + 1 + r])
    assert frames.tolist() == [c - 2, c, c + 2, c + 4]

    assert set(item) == {"target_hat", "correction_hat", "rho_hat_states", "lam", "pair_c",
                         "boxes", "T", "sample_weight", "run_index"}
    assert torch.equal(item["boxes"], torch.tensor(box, dtype=torch.float32))
    assert np.array_equal(item["target_hat"].numpy(), scatter_modes(y, run.labels, volume, GRID))
    assert np.array_equal(item["correction_hat"].numpy(),
                          scatter_modes(v, run.labels, volume, GRID))
    assert np.array_equal(item["rho_hat_states"].numpy(),
                          scatter_modes(X[frames], run.labels, volume, GRID))
    assert item["rho_hat_states"].shape == (2 * n, 3, 4, 4, 3)
    assert torch.equal(item["lam"], torch.full((n,), 1.0 / n))
    assert item["pair_c"].shape == () and item["pair_c"].dtype == torch.float32
    assert item["pair_c"].item() == pytest.approx(
        pair_coefficient(pair_nodes(4, 2), 4), rel=1e-6)

    declared = ModeWindowDataset([run], _settings(half_width=w, n_states=n, stride=3,
                                                  pair_c=1.5))
    again = declared[index]
    assert again["pair_c"].item() == 1.5
    for key in ("target_hat", "correction_hat", "rho_hat_states", "lam", "boxes"):
        assert torch.equal(again[key], item[key])


def test_pair_item_on_raw_frames(tmp_path):
    (run,) = _runs(tmp_path)
    dataset = ModeWindowDataset([run], _settings(half_width=1, n_states=1, stride=1))
    assert dataset.samples[0] == (0, 1) and dataset.samples[-1] == (0, run.n_frames - 3)
    _, c = dataset.samples[4]
    item = dataset[4]
    X, dt = run.amplitudes, run.frame_interval
    box = run.boxes[c:c + 2].mean(axis=0)
    volume = float(box.prod())
    assert torch.equal(item["boxes"], torch.tensor(box, dtype=torch.float32))
    np.testing.assert_allclose(item["target_hat"].numpy(),
                               scatter_modes((X[c + 1] - X[c]) / dt, run.labels, volume, GRID),
                               rtol=1e-6, atol=1e-9)
    increment = (X[c + 1] - X[c] - 0.5 * ((X[c] - X[c - 1]) + (X[c + 2] - X[c + 1]))) / dt
    np.testing.assert_allclose(item["correction_hat"].numpy(),
                               scatter_modes(increment, run.labels, volume, GRID),
                               rtol=1e-5, atol=1e-7)
    assert np.array_equal(item["rho_hat_states"].numpy(),
                          scatter_modes(X[[c, c + 1]], run.labels, volume, GRID))
    assert item["pair_c"].item() == pytest.approx(1.0, abs=1e-7)


def test_a_declared_pair_c_reaches_every_source_dataset(tmp_path):
    _runs(tmp_path / "tree", n_runs=2)
    dm = ModeDataModule(
        sources=(SourceSpec(name="src", root=str(tmp_path / "tree"), pattern="run_*",
                            grid=GRID, loss_weight=1.0, exclude_tags=()),),
        keys=KEYS, window=_settings(grid=(8, 8, 8), pair_c=1.5),
        split=SplitSettings(mode="random", val_labels=(), val_fraction=0.5, seed=0),
        weighting=RunWeighting(mode="uniform", sigma=None, k_max=None, eps=None,
                               probe_every=None),
        loader=LoaderSettings(batch_size=2, num_workers=0, pin_memory=False, drop_last=False,
                              order="shuffled"))
    dm.setup()
    (source,) = dm.sources
    assert source.window.grid == GRID and source.window.pair_c == 1.5
    for dataset in (source.train_dataset, source.val_dataset):
        assert dataset.pair_c == 1.5 and dataset[0]["pair_c"].item() == 1.5


def _module(root, window: WindowSettings) -> ModeDataModule:
    return ModeDataModule(
        sources=(SourceSpec(name="src", root=str(root), pattern="run_*", grid=GRID,
                            loss_weight=1.0, exclude_tags=()),),
        keys=KEYS, window=window,
        split=SplitSettings(mode="random", val_labels=(), val_fraction=0.5, seed=0),
        weighting=RunWeighting(mode="uniform", sigma=None, k_max=None, eps=None,
                               probe_every=None),
        loader=LoaderSettings(batch_size=2, num_workers=0, pin_memory=False, drop_last=False,
                              order="shuffled"))


@pytest.mark.parametrize("estimator, n_frames, span, shortest", [
    # w = 4, stride 3: pair reads [c-7, c+8] and its first centre is 9, so 18 frames hold one
    # window; 12 frames hold weak windows but no pair window
    ("pair", 12, 16, 18),
    ("weak", 6, 8, 8),
])
def test_a_source_too_short_for_one_window_is_refused_by_name(tmp_path, estimator, n_frames,
                                                              span, shortest):
    _runs(tmp_path / "tree", n_runs=2, n_frames=n_frames)
    window = _settings(estimator=estimator, n_states=2 if estimator == "pair" else 3)
    assert len(window.centres(shortest)) == 1 and len(window.centres(shortest - 1)) == 0
    with pytest.raises(RuntimeError) as refused:
        _module(tmp_path / "tree", window).setup()
    message = str(refused.value)
    for part in ("source 'src'", f"estimator={estimator!r}", f"reads {span} frames",
                 f"from {shortest} frames on", f"has {n_frames} frames"):
        assert part in message, (part, message)


def test_setup_logs_the_pair_coefficient_once_per_source(tmp_path, caplog):
    _runs(tmp_path / "tree", n_runs=2)
    caplog.set_level("INFO")
    _module(tmp_path / "tree", _settings(grid=GRID)).setup()
    lines = [r.getMessage() for r in caplog.records if "paired correction" in r.getMessage()]
    assert lines == [f"source src: paired correction coefficient c = "
                     f"{pair_coefficient(pair_nodes(4, 2), 4):.6g} (the stencil's own)"]
    caplog.clear()
    _module(tmp_path / "tree", _settings(estimator="weak", n_states=3)).setup()
    assert not [r for r in caplog.records if "paired correction" in r.getMessage()]


# ---------------------------------------------------------------------------
# the loss
# ---------------------------------------------------------------------------

def _lit(**config) -> LitModule:
    model = NdimToyModel(GRID, 3, nyquist_mask=True, kappa=0.5, kB=1.0)
    return LitModule(model, model._cache,
                     TrainConfig(**{**dict(sigma=1.0, k_max=2.0, alpha_loss=0.3,
                                           h_inv_eps=1e-6), **config}))


def _batch(dataset, n_items: int = 4):
    batch = default_collate([dataset[i] for i in range(n_items)])
    batch["sample_weight"] = torch.tensor([0.5, 1.5, 1.0, 2.0])[:n_items]
    return batch


def test_pair_loss_reduces_to_the_weak_loss(tmp_path):
    """Zero correction and the same states in both blocks: both residuals are the weak one."""
    (run,) = _runs(tmp_path)
    weak = _batch(ModeWindowDataset([run], _settings(estimator="weak", n_states=3)))
    B = weak["target_hat"].shape[0]
    lit = _lit()
    with torch.no_grad():
        expected = lit.drift_loss(weak["rho_hat_states"], weak["lam"], weak["target_hat"],
                                  weak["boxes"], weak["T"], sample_weight=weak["sample_weight"])
        paired = lit.pair_drift_loss(
            torch.cat([weak["rho_hat_states"], weak["rho_hat_states"]], dim=1), weak["lam"],
            weak["target_hat"], torch.zeros_like(weak["target_hat"]), torch.full((B,), 1.7),
            weak["boxes"], weak["T"], sample_weight=weak["sample_weight"])
    assert expected.item() > 0
    torch.testing.assert_close(paired, expected, rtol=1e-6, atol=0.0)
    with pytest.raises(ValueError, match="two blocks"):
        lit.pair_drift_loss(weak["rho_hat_states"], weak["lam"], weak["target_hat"],
                            torch.zeros_like(weak["target_hat"]), torch.full((B,), 1.7),
                            weak["boxes"], weak["T"])


def test_pair_loss_is_the_mean_of_the_two_ends(tmp_path):
    (run,) = _runs(tmp_path)
    batch = _batch(ModeWindowDataset([run], _settings()))
    lit = _lit()
    config, ops = lit.config, lit.model.ops
    with torch.no_grad():
        loss = lit.pair_drift_loss(batch["rho_hat_states"], batch["lam"], batch["target_hat"],
                                   batch["correction_hat"], batch["pair_c"], batch["boxes"],
                                   batch["T"], sample_weight=batch["sample_weight"])
        boxes, T = batch["boxes"], batch["T"]
        B, n_s = batch["rho_hat_states"].shape[:2]
        n = n_s // 2
        filt = ops.sigma_filter(boxes, config.sigma)
        states = batch["rho_hat_states"] * filt.unsqueeze(1)
        pred = lit.model(states.reshape(B * n_s, *states.shape[2:]),
                         boxes.repeat_interleave(n_s, dim=0), T.repeat_interleave(n_s, dim=0))
        pred = pred.reshape(B, 2, n, *pred.shape[1:])
        nu = batch["lam"].view(B, 1, n, 1, 1, 1, 1)
        F = (nu * pred).sum(dim=2)
        F_a, F_b = F[:, 0], F[:, 1]                       # block a: the first n states
        y = batch["target_hat"] * filt
        cv = batch["pair_c"].view(B, 1, 1, 1, 1) * (batch["correction_hat"] * filt)
        r_a = y + cv - F_a
        r_b = y - cv - F_b
        k2, band = ops.k2(boxes), ops.band_mask(boxes, config.k_max)
        q_a = dyn_per_sample(r_a, k2, ops.MULT, band, alpha=config.alpha_loss,
                             eps=config.h_inv_eps)
        q_b = dyn_per_sample(r_b, k2, ops.MULT, band, alpha=config.alpha_loss,
                             eps=config.h_inv_eps)
        w = batch["sample_weight"]
        expected = (w * (0.5 * (q_a + q_b))).sum() / (w.sum() + 1e-12)
        # the ends swapped give another value: the sign of the correction is pinned
        swapped = dyn_per_sample(y - cv - F_a, k2, ops.MULT, band, alpha=config.alpha_loss,
                                 eps=config.h_inv_eps)
    assert torch.equal(loss, expected)
    assert not torch.allclose(q_a, swapped)


def test_compute_losses_reports_pair_as_L_dyn(tmp_path):
    (run,) = _runs(tmp_path)
    batch = _batch(ModeWindowDataset([run], _settings()))
    lit = _lit(lambda_dyn=2.0)
    total, parts = lit.compute_losses({"drift": batch})
    assert set(parts) == {"L_dyn"}
    direct = lit.pair_drift_loss(batch["rho_hat_states"], batch["lam"], batch["target_hat"],
                                 batch["correction_hat"], batch["pair_c"], batch["boxes"],
                                 batch["T"], sample_weight=batch["sample_weight"])
    assert torch.equal(parts["L_dyn"], direct)
    assert torch.equal(total, 2.0 * parts["L_dyn"])
    total.backward()
    grads = [p.grad for p in lit.model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
