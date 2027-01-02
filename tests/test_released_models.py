"""The released 2.x models give the scores that release 2.6 of the code gives.

Two small models saved by release 2.6 (``tests/fixtures/make_ds_cnn_models.py``) have the designs that this version only
runs: the DS-CNN backbone, and the hybrid input. The released models themselves are tested where their bundles are: in
the folder ``BIRDNET_BUNDLES``, or in ``release/``. ``tests/fixtures/scores_2_6.json`` has every 40th output that
release 2.6 gives for the test signal, and ``reference/vectors`` every output of the INT8 files.
"""

import json
import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

tf = pytest.importorskip("tensorflow", reason="TensorFlow required to run the .keras files")

from birdnet_edge.audio.hybrid import hybrid_input
from birdnet_edge.cli import convert, equalize, finetune_head, select_classes
from birdnet_edge.detection import Detector, find_model, read_audio
from birdnet_edge.evaluation.metrics import make_chunks_for_file
from birdnet_edge.models.runners import load_keras_model, load_model_runner
from birdnet_edge.training.config import ModelConfig

ROOT = Path(__file__).resolve().parent.parent
SIGNAL = ROOT / "reference" / "vectors" / "test_signal.wav"
SMALL = ROOT / "tests" / "fixtures" / "ds_cnn"
BUNDLES = Path(os.environ.get("BIRDNET_BUNDLES", ROOT / "release"))
VECTORS = sorted((ROOT / "reference" / "vectors").glob("BirdNET_Tiny_N6_GLOBAL_*.json"))
SCORES = ROOT / "tests" / "fixtures" / "scores_2_6.json"


def _inputs(config: ModelConfig) -> np.ndarray:
    return np.stack(make_chunks_for_file(str(SIGNAL), config.to_dict(), config.chunk_duration / 2))


# ------------------------------------------------------------------------------------- the released models


@pytest.fixture(params=VECTORS, ids=lambda path: path.stem.removeprefix("BirdNET_Tiny_N6_GLOBAL_"))
def released(request):
    folder = BUNDLES / request.param.stem
    if not folder.is_dir():
        pytest.skip(f"{folder.name} is not in the bundle folder")
    return folder, json.loads(request.param.read_text())


def test_detect_gives_the_recorded_scores_of_a_release(released):
    folder, vectors = released
    detector = Detector(find_model(folder, precision="int8"))
    windows = list(detector.windows(read_audio(SIGNAL, detector.sample_rate)))
    assert [start for start, _ in windows] == [w["start_sample"] for w in vectors["windows"]]
    # The recorded outputs have five decimals. Those of the hybrid model come from a Fourier transform in float64, which
    # moves some of them by one step of the INT8 output.
    allowed = 0.12 if detector.hybrid else 1.1e-5
    for (_, window), want in zip(windows, vectors["windows"], strict=True):
        np.testing.assert_allclose(detector._run(window)[0][0], want["model_output"], rtol=0, atol=allowed)


@pytest.mark.parametrize(("file", "allowed"), [("INT8.tflite", 6e-5), ("FP32.keras", 2e-4)])
def test_a_release_scores_as_with_release_2_6(released, file, allowed):
    folder, _ = released
    inputs = _inputs(ModelConfig.load(folder / f"{folder.name}_model_config.json"))
    runner = load_model_runner(str(folder / f"{folder.name}_{file}"))
    scores = np.concatenate([runner.predict(x[None]) for x in inputs])
    np.testing.assert_allclose(scores[:, ::40], json.loads(SCORES.read_text())[folder.name][file], rtol=0, atol=allowed)


# ----------------------------------------------------------------------------------------- the small models


@pytest.mark.parametrize("name", ["raw", "hybrid"])
def test_a_ds_cnn_checkpoint_runs_and_is_saved_again(name, tmp_path):
    config = ModelConfig.load(SMALL / f"{name}_model_config.json")
    assert (config.backbone, config.audio_frontend) == ("dscnn", name)
    model, want = load_keras_model(str(SMALL / f"{name}.keras")), json.loads((SMALL / "scores.json").read_text())[name]
    np.testing.assert_allclose(model(_inputs(config), training=False), want, rtol=0, atol=2e-6)
    model.save(tmp_path / "again.keras")
    config.save(tmp_path / "again_model_config.json")
    assert ModelConfig.load(tmp_path / "again_model_config.json") == config
    again = load_model_runner(str(tmp_path / "again.keras"))
    np.testing.assert_allclose(again.predict(_inputs(config)), want, rtol=0, atol=2e-6)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """8 recordings per class in ``train``; returns a function that runs ``convert`` on a small model."""
    rng = np.random.default_rng(0)
    signal, rate = sf.read(str(SIGNAL), dtype="float32")
    for name in "abc":
        (tmp_path / "train" / name).mkdir(parents=True)
        for i in range(8):
            noise = 0.01 * rng.standard_normal(60000)
            start = rng.integers(0, len(signal) - 60000)
            sf.write(tmp_path / "train" / name / f"{name}{i}.wav", 0.5 * signal[start : start + 60000] + noise, rate)
    monkeypatch.chdir(tmp_path)

    def run(name, *options):
        argv = ["convert", "--checkpoint_path", str(SMALL / f"{name}.keras"), "--output_path", "m_INT8.tflite"]
        argv += ["--data_path_train", "train", "--num_samples", "8", "--validate_samples", "6", *options]
        monkeypatch.setattr("sys.argv", argv)
        convert.main()

    return run


@pytest.mark.parametrize("name", ["raw", "hybrid"])
def test_a_ds_cnn_model_converts(name, workspace, tmp_path, monkeypatch):
    """INT8 with its two halves, FP16, ONNX, fewer classes: `detect` gives the scores of the checkpoint."""
    onnx = all(find_spec(module) for module in ("onnx", "tf2onnx", "onnxruntime"))
    workspace(name, "--split_head", "--export_fp16", *(["--export_onnx"] if onnx else []))
    want = np.array(json.loads((SMALL / "scores.json").read_text())[name])
    config = json.loads((tmp_path / "m_INT8_model_config.json").read_text())
    assert config.get("audio_frontend", "raw") == name

    def scores(file):
        detector = Detector(find_model(model=file), seconds=2.5)
        return np.stack([s for _, s in detector.score(read_audio(SIGNAL, 24000))])

    assert np.abs(scores("m_FP16.tflite") - want).max() < 0.01
    int8 = scores("m_INT8.tflite")
    assert np.abs(int8 - want).max() < 0.1
    halves = load_model_runner("m_INT8_backbone.tflite", "m_INT8_classifier.tflite", config=config)
    assert np.abs(halves.predict(_inputs(ModelConfig.load("m_INT8_model_config.json"))) - want).max() < 0.1
    if onnx:
        import onnxruntime

        session = onnxruntime.InferenceSession("m_FP32.onnx", providers=["CPUExecutionProvider"])
        logits = session.run(None, {"input": _inputs(ModelConfig.load("m_INT8_model_config.json"))})[0]
        np.testing.assert_allclose(1 / (1 + np.exp(-logits)), want, rtol=0, atol=1e-4)

    Path("species.txt").write_text("c\na\n")
    argv = ["select-classes", "--model_path", "m_INT8.tflite", "--model_config", "m_INT8_model_config.json"]
    monkeypatch.setattr("sys.argv", [*argv, "--output_path", "few.tflite", "--species_list", "species.txt"])
    select_classes.main()
    np.testing.assert_array_equal(scores("few.tflite"), int8[:, [0, 2]])


# ------------------------------------------------------------------------- what hybrid models do not have


@pytest.mark.parametrize("option", [("--chunk_duration", "3"), ("--sample_rate", "48000")])
def test_a_hybrid_model_has_one_length_and_one_rate(option, workspace, tmp_path):
    with pytest.raises(SystemExit, match="do not apply to a hybrid model"):
        workspace("hybrid", *option)
    assert not list(tmp_path.glob("*.tflite"))


def test_a_hybrid_model_takes_its_own_length_in_detect(workspace):
    workspace("hybrid")
    with pytest.raises(ValueError, match="takes 2.5 s of audio, not 3 s"):
        Detector(find_model(model="m_INT8.tflite"), seconds=3)
    config = json.loads(Path("m_INT8_model_config.json").read_text())
    Path("m_INT8_model_config.json").write_text(json.dumps({**config, "spec_width": 256}))
    with pytest.raises(ValueError, match="does not take the spectrogram"):
        Detector(find_model(model="m_INT8.tflite"))


@pytest.mark.parametrize("command", [equalize, finetune_head])
def test_a_hybrid_model_is_not_trained(command, monkeypatch, tmp_path):
    argv = ["x", "--checkpoint_path", str(SMALL / "hybrid.keras"), "--output_path", str(tmp_path / "o.keras")]
    argv += ["--data_path_train", str(tmp_path)]
    if command is finetune_head:
        argv += ["--data_path_val", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="does not take hybrid models"):
        command.main()
    assert not list(tmp_path.iterdir())


def test_the_input_of_the_recorded_hybrid_vectors():
    """The spectrograms of 2.0 Hybrid, as release 2.6 recorded them."""
    vectors = json.loads((ROOT / "reference" / "vectors" / "BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid.json").read_text())
    audio = read_audio(SIGNAL, 24000)
    for window in vectors["windows"]:
        want, start = window["model_input"], window["start_sample"]
        got = hybrid_input(audio[start : start + 60000], vectors["config"]["spec_width"])
        assert list(got.shape) == want["shape"]
        assert got.sum(dtype=np.float64) == pytest.approx(want["sum"], rel=2e-4)
        np.testing.assert_allclose(got.ravel()[: len(want["head"])], want["head"], rtol=0, atol=1e-5)
