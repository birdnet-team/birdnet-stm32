"""Tests for cutting a converted model down to part of its classes."""

import sys

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for conversion tests")

from birdnet_edge.cli import select_classes
from birdnet_edge.conversion.quantize import convert_to_tflite
from birdnet_edge.conversion.select_classes import select_outputs
from birdnet_edge.models.runners import TFLiteRunner
from birdnet_edge.training.config import ModelConfig


@pytest.fixture(params=[None, [5.0, 9.0, 20.0, 7.0, 6.0]], ids=["one step", "step per class"])
def model_path(tmp_path, request):
    x = inputs = tf.keras.Input((8, 8, 1))
    x = tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Conv2D(4, 3, activation="relu")(x))
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(5, bias_initializer="random_normal")(x))
    path = tmp_path / "model.tflite"
    convert_to_tflite(model, lambda: [[v] for v in _inputs()], str(path), class_logit_max=request.param)
    return path


def _inputs():
    return [np.random.default_rng(i).normal(size=(1, 8, 8, 1)).astype(np.float32) for i in range(16)]


def test_kept_scores_stay_identical(model_path, tmp_path):
    small = tmp_path / "small.tflite"
    small.write_bytes(select_outputs(model_path.read_bytes(), [4, 1, 2]))
    assert small.stat().st_size < model_path.stat().st_size
    full, cut = TFLiteRunner(str(model_path)), TFLiteRunner(str(small))
    for x in _inputs():
        np.testing.assert_array_equal(cut.predict(x), full.predict(x)[:, [4, 1, 2]])


@pytest.mark.parametrize("keep", [[], [1, 1], [5], [-1]])
def test_invalid_selections_are_refused(model_path, keep):
    with pytest.raises(ValueError, match="distinct indices"):
        select_outputs(model_path.read_bytes(), keep)


def test_labels_that_repeat_their_name_are_always_kept():
    kept = ["Engine_Engine", "Cicada barbara_Cicada barbara", "power_tools", "Canis familiaris_Dog"]
    assert all(select_classes._keys(n) & select_classes.ALWAYS_KEPT or select_classes._one_name(n) for n in kept)
    for name in ("Parus major_Great Tit", "northern_cardinal", "wren", "Cicada barbara"):
        assert not select_classes._keys(name) & select_classes.ALWAYS_KEPT and not select_classes._one_name(name)


NAMES = [
    "Parus major_Great Tit",
    "Engine_Engine",
    "northern_cardinal",
    "Homo sapiens_Human",
    "Turdus merula_Eurasian Blackbird",
]


def _geomodel(tmp_path):
    """A stand-in: the first species scores high in the north, the second in the south; the third is unknown to the model."""
    inputs = tf.keras.Input((3,), batch_size=1)
    dense = tf.keras.layers.Dense(3, activation="sigmoid")
    model = tf.keras.Model(inputs, dense(inputs))
    dense.set_weights([np.array([[0.1, -0.1, 0], [0, 0, 0], [0, 0, 0]]), np.array([0.0, 0.0, 5.0])])
    path = tmp_path / "geo_FP32.tflite"
    path.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    (tmp_path / "geo_Labels.txt").write_text(
        "1\tCardinalis cardinalis\tNorthern Cardinal\n2\tTurdus merula\tEurasian Blackbird\n3\tCorvus corax\tRaven\n"
    )
    return str(path)


def _run(model_path, tmp_path, monkeypatch, *options, config=None):
    ModelConfig(num_classes=5, class_names=NAMES, output_activation="logit", **(config or {})).save(
        tmp_path / "config.json"
    )
    out = tmp_path / "out" / "small.tflite"
    argv = ["select-classes", "--model_path", str(model_path), "--model_config", str(tmp_path / "config.json")]
    monkeypatch.setattr(sys, "argv", [*argv, "--output_path", str(out), *options])
    select_classes.main()
    kept = ModelConfig.load(out.with_name("small_model_config.json")).class_names
    assert out.with_name("small_labels.txt").read_text().splitlines() == kept
    assert TFLiteRunner(str(out)).predict(_inputs()[0]).shape == (1, len(kept))
    return kept


def test_a_species_list_takes_any_name_and_keeps_the_sounds(model_path, tmp_path, monkeypatch):
    species = tmp_path / "list.txt"
    species.write_text("Great Tit\nturdus merula\n")
    kept = _run(model_path, tmp_path, monkeypatch, "--species_list", str(species))
    assert kept == [NAMES[0], NAMES[1], NAMES[3], NAMES[4]]
    species.write_text("Dodo\n")
    with pytest.raises(SystemExit, match="not in the model"):
        _run(model_path, tmp_path, monkeypatch, "--species_list", str(species))


def test_the_geomodel_picks_the_species_of_a_place(model_path, tmp_path, monkeypatch):
    options = ["--geomodel", _geomodel(tmp_path), "--num_species", "1", "--weeks", "1", "2"]
    assert NAMES[2] in _run(model_path, tmp_path, monkeypatch, *options, "--location", "45", "0")
    south = _run(model_path, tmp_path, monkeypatch, *options, "--location", "-45", "0")
    assert south == [NAMES[1], NAMES[3], NAMES[4]]


def test_the_geomodel_fills_a_list_up(model_path, tmp_path, monkeypatch):
    species = tmp_path / "list.txt"
    species.write_text("Great Tit\n")
    options = ["--species_list", str(species), "--geomodel", _geomodel(tmp_path), "--location", "45", "0"]
    assert _run(model_path, tmp_path, monkeypatch, *options, "--num_species", "2") == NAMES[:4]


def test_the_config_marks_the_non_bird_classes(model_path, tmp_path, monkeypatch):
    """The mark decides, whatever the label looks like, and the values per class are cut with the classes."""
    species = tmp_path / "list.txt"
    species.write_text("Great Tit\n")
    marks = {"class_is_bird": [True, True, True, False, False], "class_logit_max": [5.0, 9.0, 20.0, 7.0, 6.0]}
    kept = _run(model_path, tmp_path, monkeypatch, "--species_list", str(species), config=marks)
    assert kept == [NAMES[0], NAMES[3], NAMES[4]]
    cut = ModelConfig.load(tmp_path / "out" / "small_model_config.json")
    assert cut.class_is_bird == [True, False, False] and cut.class_logit_max == [5.0, 7.0, 6.0]


def test_missing_options_are_refused(model_path, tmp_path, monkeypatch):
    for options in (
        [],
        ["--geomodel", "g.tflite"],
        ["--geomodel", "g.tflite", "--location", "1", "1", "--weeks", "49"],
    ):
        with pytest.raises(SystemExit):
            _run(model_path, tmp_path, monkeypatch, *options)
