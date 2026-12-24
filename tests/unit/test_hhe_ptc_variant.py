"""The HHe ``ptc`` variant: the published model's settings, trained with the paired estimator and the
temperature gate on the pressure anchor rows.

The variant replaces two top-level entries of the published ``defaults``, ``estimator`` and
``training``; inside the training block it changes ``lambda_dyn``, adds ``pair_c`` and adds
``pressure_T_gate`` to the tables. Every other value is the published model's, and the published
model itself is unchanged.
"""
import pytest

from aipf.system import load

import declared_roots

#: The published HHe checkpoint's digest.
PUBLISHED_MD5 = "ab44d9883f2a3dd27e43cd1c783907a9"

#: The variant's checkpoint digest.
PTC_MD5 = "f6f267bf8462f422ffcdde4538f84b5c"

#: The three values the variant sets.
LAMBDA_DYN = 1.015
PAIR_C = 200 / 101


def _ptc():
    return load("hhe").variant("ptc")


def test_the_variant_is_declared_and_trains_with_the_paired_estimator():
    system = _ptc()
    assert system.variant_name == "ptc"
    assert system.defaults["estimator"] == "pair"


def test_the_training_block_sets_three_values_and_keeps_every_other():
    published = load("hhe").defaults["training"]
    ptc = _ptc().defaults["training"]
    assert ptc["lambda_dyn"] == LAMBDA_DYN
    assert ptc["pair_c"] == PAIR_C
    assert ptc["tables"]["pressure_T_gate"] is True
    assert set(ptc) == set(published) | {"pair_c"}
    for key in published:
        if key not in ("lambda_dyn", "tables"):
            assert ptc[key] == published[key], key
    assert set(ptc["tables"]) == set(published["tables"]) | {"pressure_T_gate"}
    for key in published["tables"]:
        assert ptc["tables"][key] == published["tables"][key], key


def test_every_other_default_and_declaration_is_the_published_one():
    published, ptc = load("hhe"), _ptc()
    assert set(ptc.defaults) == set(published.defaults)
    for key in published.defaults:
        if key not in ("estimator", "training"):
            assert ptc.defaults[key] == published.defaults[key], key
    assert ptc.functional == published.functional
    assert ptc.mobility == published.mobility
    assert ptc.anchor_rules == published.anchor_rules
    assert ptc.trust_domain == published.trust_domain
    assert ptc.defaults["training"]["penalty_seed"] == 2
    assert ptc.checkpoint is not None and ptc.checkpoint.md5 == PTC_MD5


def test_the_published_model_is_unchanged():
    system = load("hhe")
    assert set(system.variants) == {"ptc"}
    assert system.variant_name is None
    assert system.defaults["estimator"] == "weak"
    assert "pair_c" not in system.defaults["training"]
    assert "pressure_T_gate" not in system.defaults["training"]["tables"]
    assert system.defaults["training"]["lambda_dyn"] == 1.0
    assert system.checkpoint.md5 == PUBLISHED_MD5


def test_the_window_resolves_to_the_paired_estimator():
    from aipf.train.fit import _window_from_system

    window = _window_from_system(_ptc())
    assert window.estimator == "pair"
    assert (window.half_width, window.n_states, window.stride) == (25, 5, 10)
    assert window.pair_c == PAIR_C
    published = _window_from_system(load("hhe"))
    assert published.estimator == "weak" and published.pair_c is None


def test_the_tracked_files_saved_configuration_agrees_with_the_declaration():
    """The checkpoint's ``hyper_parameters``: the weak drift term off, the paired one at the declared
    weight, the pressure rows gated at the declared floors, and every key the published file saves
    at the published value."""
    declared_roots.published_or_skip("hhe", "ptc")
    torch = pytest.importorskip("torch")
    system = _ptc()
    saved = torch.load(system.verify_checkpoint(), map_location="cpu", weights_only=True)
    published = torch.load(load("hhe").verify_checkpoint(), map_location="cpu",
                           weights_only=True)
    assert list(saved) == list(published)
    hparams = saved["hyper_parameters"]
    assert saved["config"] == hparams
    assert hparams["lambda_drift"] == 0.0
    assert hparams["lambda_pair"] == system.defaults["training"]["lambda_dyn"]
    assert hparams["press_tc_cut"] is system.defaults["training"]["tables"]["pressure_T_gate"]
    assert hparams["anchor_T_min_K"] == dict(system.anchor_rules.T_min_by_pressure)
    for key, value in published["hyper_parameters"].items():
        assert hparams[key] == value, key
