"""HHe's training defaults and its two variants.

The default trains with the paired estimator and the temperature gate on the pressure anchor rows; its
checkpoint, model and every other default are the published model's. ``paper`` replaces the two
training entries of ``defaults``, ``estimator`` and ``training``, with the published model's own and
declares no checkpoint. ``ptc`` trains with the default settings and carries the checkpoint trained
with them. Inside the training block the default differs from ``paper`` in ``lambda_dyn``, ``pair_c``
and the tables' ``pressure_T_gate`` only.
"""
import pytest

from aipf.system import load

import declared_roots

#: The published HHe checkpoint's digest.
PUBLISHED_MD5 = "ab44d9883f2a3dd27e43cd1c783907a9"

#: The ptc checkpoint's digest.
PTC_MD5 = "f6f267bf8462f422ffcdde4538f84b5c"

#: The three values the default training block sets.
LAMBDA_DYN = 1.015
PAIR_C = 200 / 101


def _ptc():
    return load("hhe").variant("ptc")


def _paper():
    return load("hhe").variant("paper")


def test_the_two_variants_are_declared():
    assert set(load("hhe").variants) == {"ptc", "paper"}
    assert _ptc().variant_name == "ptc" and _paper().variant_name == "paper"


def test_the_default_trains_with_the_paired_estimator():
    system = load("hhe")
    assert system.variant_name is None
    assert system.defaults["estimator"] == "pair"


def test_the_default_training_block_sets_three_values_and_keeps_every_other_of_the_papers():
    paper = _paper().defaults["training"]
    default = load("hhe").defaults["training"]
    assert default["lambda_dyn"] == LAMBDA_DYN
    assert default["pair_c"] == PAIR_C
    assert default["tables"]["pressure_T_gate"] is True
    assert set(default) == set(paper) | {"pair_c"}
    for key in paper:
        if key not in ("lambda_dyn", "tables"):
            assert default[key] == paper[key], key
    assert set(default["tables"]) == set(paper["tables"]) | {"pressure_T_gate"}
    for key in paper["tables"]:
        assert default["tables"][key] == paper["tables"][key], key


def test_paper_trains_as_the_published_model_did_and_declares_no_checkpoint():
    paper = _paper()
    assert paper.defaults["estimator"] == "weak"
    training = paper.defaults["training"]
    assert "pair_c" not in training
    assert "pressure_T_gate" not in training["tables"]
    assert training["lambda_dyn"] == 1.0
    assert paper.checkpoint is None


def test_ptc_trains_with_the_default_settings():
    system, ptc = load("hhe"), _ptc()
    assert ptc.defaults["estimator"] == system.defaults["estimator"]
    assert ptc.defaults["training"] == system.defaults["training"]
    assert ptc.defaults["training"]["penalty_seed"] == 2


@pytest.mark.parametrize("variant", ("ptc", "paper"))
def test_every_other_default_and_declaration_is_the_published_one(variant):
    published, other = load("hhe"), load("hhe").variant(variant)
    assert set(other.defaults) == set(published.defaults)
    for key in published.defaults:
        if key not in ("estimator", "training"):
            assert other.defaults[key] == published.defaults[key], key
    assert other.functional == published.functional
    assert other.mobility == published.mobility
    assert other.anchor_rules == published.anchor_rules
    assert other.trust_domain == published.trust_domain


def test_the_checkpoints():
    assert load("hhe").checkpoint.md5 == PUBLISHED_MD5
    assert _ptc().checkpoint is not None and _ptc().checkpoint.md5 == PTC_MD5


def test_paper_has_no_checkpoint_and_says_so_by_name():
    with pytest.raises(ValueError, match="variant 'paper' of system 'hhe' declares no checkpoint"):
        _paper().resolve_checkpoint()


def test_paper_refuses_to_start_from_the_published_weights(monkeypatch, tmp_path, capsys):
    from aipf.cli.main import main

    monkeypatch.setenv("AIPF_DATA", str(tmp_path))
    code = main(["train", "--system", "hhe", "--variant", "paper", "--run", "r", "--seed", "0",
                 "--epochs", "1", "--source", "sample", "--resume-optimizer", "no",
                 "--anchors", "declared", "--device", "cpu", "--init-from-published"])
    assert code == 2
    assert "variant 'paper' of system 'hhe' declares no checkpoint" in capsys.readouterr().err
    assert not (tmp_path / "hhe" / "ckpt" / "r").exists()


def test_the_window_resolves_to_the_paired_estimator_except_under_paper():
    from aipf.train.fit import _window_from_system

    for system in (load("hhe"), _ptc()):
        window = _window_from_system(system)
        assert window.estimator == "pair"
        assert (window.half_width, window.n_states, window.stride) == (25, 5, 10)
        assert window.pair_c == PAIR_C
    paper = _window_from_system(_paper())
    assert paper.estimator == "weak" and paper.pair_c is None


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
