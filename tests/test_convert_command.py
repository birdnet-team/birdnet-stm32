"""The ``convert`` command: what it calibrates on, its gate, and the files it writes."""

import json

import numpy as np
import pytest
import soundfile as sf

tf = pytest.importorskip("tensorflow", reason="TensorFlow required to convert")

from test_input_lengths import SR, audio, model_at

from birdnet_edge.cli import convert
from birdnet_edge.conversion.quantize import representative_data_gen
from birdnet_edge.conversion.validate import MIN_COSINE_MEAN, MIN_COSINE_P05, gate_failures, parity_metrics
from birdnet_edge.models.runners import TFLiteRunner, load_keras_model
from birdnet_edge.training.config import ModelConfig

CLASSES = ["b", "c", "a"]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """``m.keras`` with its config and 8 recordings per class; the working directory is there too."""
    tf.keras.utils.set_random_seed(0)
    model_at().save(tmp_path / "m.keras")
    ModelConfig(
        sample_rate=SR, num_mels=32, spec_width=128, embeddings_size=32, num_classes=3, class_names=CLASSES
    ).save(tmp_path / "m_model_config.json")
    for k, name in enumerate(CLASSES):
        (tmp_path / "train" / name).mkdir(parents=True)
        for i, x in enumerate(audio(2.5, 8, seed=k)):
            sf.write(tmp_path / "train" / name / f"{name}{i}.wav", 0.5 * x, SR)
    monkeypatch.chdir(tmp_path)

    def run(*options):
        argv = ["convert", "--checkpoint_path", "m.keras", "--num_samples", "8", "--validate_samples", "6", *options]
        monkeypatch.setattr("sys.argv", argv)
        convert.main()

    return tmp_path, run


def test_the_files_of_a_conversion(workspace):
    """Without --output_path, beside the checkpoint, which stays as it is."""
    path, run = workspace
    before, had = (path / "m.keras").read_bytes(), {p.name for p in path.iterdir()}
    run("--data_path_train", "train")
    assert (path / "m.keras").read_bytes() == before
    new = {p.name for p in path.iterdir()} - had
    ending = ("labels.txt", "model_config.json", "validation_data.npz")
    assert new == {"m_INT8_2.5s.tflite", "m_FP32.keras", *(f"m_INT8_2.5s_{e}" for e in ending)}
    assert (path / "m_INT8_2.5s_labels.txt").read_text().split() == CLASSES
    assert json.loads((path / "m_INT8_2.5s_model_config.json").read_text())["class_names"] == CLASSES
    x = audio(2.5, 2, seed=9)
    logits = load_keras_model("m_FP32.keras")(x, training=False).numpy()
    np.testing.assert_allclose(1 / (1 + np.exp(-logits)), load_keras_model("m.keras")(x, training=False), atol=1e-5)
    int8 = TFLiteRunner("m_INT8_2.5s.tflite").predict(x)
    assert np.abs(1 / (1 + np.exp(-int8)) - 1 / (1 + np.exp(-logits))).max() < 0.1


def test_a_failed_gate_leaves_the_checkpoint_and_no_model(workspace):
    path, run = workspace
    before = (path / "m.keras").read_bytes()
    config = (path / "m_model_config.json").read_bytes()
    with pytest.raises(SystemExit, match="would write over"):
        run("--data_path_train", "train", "--output_path", "m.tflite")
    (path / "m.keras").rename(path / "m_FP32.keras")
    with pytest.raises(SystemExit, match="would write over m_FP32.keras"):
        run("--data_path_train", "train", "--checkpoint_path", "m_FP32.keras")
    (path / "m_FP32.keras").rename(path / "m.keras")
    assert (path / "m_model_config.json").read_bytes() == config
    with pytest.raises(RuntimeError, match="quality check failed: mean cosine"):
        run("--data_path_train", "train", "--output_path", "q.tflite", "--min_cosine_sim", "1.1")
    assert (path / "m.keras").read_bytes() == before
    assert not list(path.glob("*.tflite")) and not list(path.glob("*FP32*"))


def test_calibration_audio_must_exist_or_be_random_on_purpose(workspace, monkeypatch):
    path, run = workspace
    with pytest.raises(SystemExit, match="no such folder: trian"):
        run("--data_path_train", "trian")
    with pytest.raises(SystemExit, match="--random_calibration"):
        run()
    seen = []

    def stop(_model, data, *_, **__):
        seen.extend(item[0] for item in data())
        raise KeyboardInterrupt

    monkeypatch.setattr(convert, "convert_to_tflite", stop)
    with pytest.raises(KeyboardInterrupt):
        run("--random_calibration", "--output_path", "new/folder/m.tflite")
    np.testing.assert_allclose([np.abs(x).max() for x in seen], 1.0, atol=1e-5)
    assert seen[0].shape == (1, int(2.5 * SR), 1)


def test_calibration_windows_are_peak_normalized(tmp_path):
    """Each on its own, although a louder sound lies elsewhere in the recording."""
    x = 0.1 * np.sin(np.arange(12 * SR) / 5)
    x[:100] = 1.0
    sf.write(tmp_path / "x.wav", x, SR)
    config = {"sample_rate": SR, "chunk_duration": 2.5}
    ((window,),) = representative_data_gen([str(tmp_path / "x.wav")], config, num_samples=1)
    assert np.abs(window).max() == pytest.approx(1.0, abs=1e-4)


class TestGate:
    """On logits as a model with many classes gives them: far below 0 but for the species that call."""

    @staticmethod
    def check(candidate, logits=True):
        rng = np.random.default_rng(0)
        reference = -9 + 1.5 * rng.standard_normal((64, 1000)) + 0.8 * rng.standard_normal(1000)
        reference[np.arange(64), rng.integers(0, 1000, 64)] = rng.uniform(-1, 4, 64)
        outputs = iter(np.asarray(candidate(reference)))
        rows = iter(reference)
        metrics = parity_metrics(
            lambda _: next(rows), lambda _: next(outputs), lambda: ([np.zeros(1)] for _ in reference), logits=logits
        )
        return gate_failures(metrics, MIN_COSINE_MEAN, MIN_COSINE_P05), metrics

    def test_a_good_conversion_passes(self):
        step = 0.15
        failures, metrics = self.check(lambda z: np.clip(np.round(z / step) * step, -14, None))
        assert not failures and metrics["probability_cosine_mean"] > 0.95

    @pytest.mark.parametrize(
        "fault",
        [
            lambda z: np.repeat(z.mean(axis=0, keepdims=True), len(z), axis=0),
            lambda z: np.roll(z, 1, axis=0),
            lambda z: np.roll(z, 1, axis=1),
            lambda z: np.full_like(z, np.nan),
        ],
        ids=["constant", "another recording", "shifted classes", "nan"],
    )
    def test_a_broken_model_fails_both_limits(self, fault):
        failures, metrics = self.check(fault)
        assert len(failures) == 2
        assert not metrics["cosine_mean"] < 0.95  # the similarity of the logits does not notice it
