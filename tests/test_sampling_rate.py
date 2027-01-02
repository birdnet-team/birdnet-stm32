"""A model on input of another sampling rate: the filters, the exports and the ``convert`` command."""

import json
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import expit

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for conversion tests")

from test_convert_command import workspace  # noqa: F401 - a fixture
from test_input_length_exports import assert_same_scores, by_stretch, outputs
from test_input_lengths import SR, audio, model_at

from birdnet_edge.audio.io import fast_resample
from birdnet_edge.cli import convert
from birdnet_edge.conversion import sampling_rate
from birdnet_edge.conversion.input_length import any_length_model, convert_any_length, fixed_length_model
from birdnet_edge.conversion.pwl_split import split_pwl
from birdnet_edge.conversion.quantize import convert_to_tflite
from birdnet_edge.conversion.sampling_rate import SAMPLING_RATES, at_sampling_rate, convert_sampling_rates
from birdnet_edge.conversion.select_classes import select_outputs
from birdnet_edge.conversion.split import split_model
from birdnet_edge.detection import input_samples
from birdnet_edge.models.any_length import MapGeometry
from birdnet_edge.models.runners import SignatureRunner, TFLiteRunner, load_keras_model

RATE = 24000
OTHER_RATES = [rate for rate in SAMPLING_RATES if rate != RATE]


@pytest.fixture(scope="module")
def model():
    """A model with logits at 24 kHz whose filters are not those of the seed: a gain per band and changed taps."""
    tf.keras.utils.set_random_seed(0)
    m = model_at(spec_width=448, rate=RATE)
    m.layers[-1].activation = tf.keras.activations.linear
    frontend, rng = m.get_layer("audio_frontend"), np.random.default_rng(0)
    frontend.set_full_filterbank(*(k * rng.normal(1, 0.1, k.shape) for k in frontend.full_filterbank()))
    frontend.scale_filterbank_bands(rng.uniform(0.3, 1.5, frontend.mel_bins))
    return m


@pytest.fixture(scope="module")
def fp16(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("fp16") / "m_FP16.tflite"
    path.write_bytes(convert_sampling_rates(model))
    return path


def pair(seconds, rate, n=2, seed=0):
    """Audio at ``rate`` and the same resampled to 24 kHz."""
    x = audio(seconds, n, seed, rate)
    resampled = np.stack([fast_resample(row[:, 0], rate, RATE)[: int(RATE * seconds)] for row in x])
    return x, resampled[..., None]


class TestKerasModel:
    def test_the_trained_rate_is_the_model_itself(self, model):
        assert at_sampling_rate(model, RATE) is model

    @pytest.mark.parametrize("rate", [*OTHER_RATES, 8000, 96000])
    def test_equals_the_model_on_resampled_audio(self, model, rate):
        x, resampled = pair(2.5, rate)
        got = at_sampling_rate(model, rate)(x, training=False).numpy()
        np.testing.assert_allclose(got, model(resampled, training=False), atol=2e-3)
        assert np.ptp(got, axis=0).max() > 0.1

    @pytest.mark.parametrize("rate", OTHER_RATES)
    def test_a_model_with_another_hop(self, rate):
        """464 samples, which is 426.3 at 22,050 Hz: the frames repeat after 10."""
        m = model_at(spec_width=128, rate=RATE)
        assert m.get_layer("audio_frontend").geom.hop == 464
        x, resampled = pair(2.5, rate)
        other = at_sampling_rate(m, rate)
        np.testing.assert_allclose(other(x, training=False), m(resampled, training=False), atol=2e-3)

    @pytest.mark.parametrize("rate", OTHER_RATES)
    def test_the_spectrogram_stays_in_time_over_10_s(self, model, rate):
        x, resampled = pair(10, rate, 1)
        frontend = at_sampling_rate(model, rate).get_layer("audio_frontend")
        want = model.get_layer("audio_frontend")(resampled).numpy()
        assert want.shape[2] == 1856
        np.testing.assert_allclose(frontend(x).numpy(), want, atol=1e-3 * want.max())
        for frame in (1, 7, 1855):  # the start of a frame, to the sample
            assert frontend.group_start(frame, 1) == int(frame * Fraction(128 * rate, RATE))

    def test_other_lengths(self, model):
        other = at_sampling_rate(model, 44100)
        for seconds in (3, 5):
            x, resampled = pair(seconds, 44100, 1)
            want = by_stretch(model, resampled)
            np.testing.assert_allclose(by_stretch(other, x), want, atol=2e-3)
            fixed = fixed_length_model(other, seconds)
            np.testing.assert_allclose(fixed(x, training=False)[0], want.max(axis=0), atol=2e-3)
        starts = [MapGeometry.of(m).stretch_starts(n) for m, n in ((other, 10 * 44100), (model, 10 * RATE))]
        np.testing.assert_allclose(*starts, atol=1e-9)

    def test_filters_of_a_running_training(self):
        tf.keras.utils.set_random_seed(1)
        m = model_at(spec_width=448, rate=RATE, learned_filterbank=True)
        frontend = m.get_layer("audio_frontend")
        frontend.learn_filterbank()
        frontend.spread_gaps.assign(np.random.default_rng(0).normal(0, 0.1, frontend.mel_bins + 1))
        x, resampled = pair(2.5, 32000)
        other = at_sampling_rate(m, 32000)
        np.testing.assert_allclose(other(x, training=False), m(resampled, training=False), atol=2e-3)
        assert not other.get_layer("audio_frontend").learned_filterbank

    def test_saves_and_loads(self, model, tmp_path):
        other = at_sampling_rate(model, 22050)
        other.save(tmp_path / "m.keras")
        x = audio(2.5, 2, rate=22050)
        loaded = load_keras_model(str(tmp_path / "m.keras"))
        np.testing.assert_array_equal(loaded(x, training=False), other(x, training=False))
        with pytest.raises(ValueError, match="start from the trained one"):
            at_sampling_rate(other, 48000)

    def test_a_rate_without_matching_frames_is_refused(self, model):
        with pytest.raises(ValueError, match="no equivalent at 23999 Hz"):
            at_sampling_rate(model, 23999)


def band_levels(model, rate, x):
    """Largest filterbank output per band, of the low exposure."""
    frontend = at_sampling_rate(model, rate).get_layer("audio_frontend")
    folds, frames, _ = frontend.layout(x.shape[1])
    total = sum(part.numpy() for part in frontend.partial_filterbanks(x, folds, frames))
    m = frontend.mel_bins
    # Without the first and last frames, where the tone starts and ends.
    level = np.abs(total[0, 0, 8:-24])
    return np.maximum(level[:, :m], level[:, 2 * m : 3 * m]).max(axis=0)


@pytest.fixture(scope="module")
def plain():
    """A model with the filters it is built with."""
    return model_at(spec_width=448, rate=RATE)


def tone(hz, rate):
    return 0.5 * np.sin(2 * np.pi * hz * np.arange(int(2.5 * rate)) / rate).astype(np.float32)[None, :, None]


@pytest.mark.parametrize("rate", [8000, 16000])
def test_bands_above_half_the_rate_are_silent(plain, rate):
    centers = plain.get_layer("audio_frontend").band_spread().centers
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, (1, int(2.5 * rate), 1)).astype(np.float32)
    level = band_levels(plain, rate, noise)
    assert level[centers < 0.4 * rate].min() > 0.5
    assert level[centers > 0.65 * rate].max() < 0.05


@pytest.mark.parametrize(
    ("rate", "hz"), [(32000, 15000), (44100, 15000), (44100, 21000), (48000, 14000), (48000, 23000)]
)
def test_sound_above_12_khz_is_discarded(plain, rate, hz):
    assert band_levels(plain, rate, tone(5000, rate)).max() > 1
    assert band_levels(plain, rate, tone(hz, rate)).max() < 0.01


class TestFP16:
    def test_a_plain_call_is_the_file_of_the_trained_rate(self, model, fp16, tmp_path):
        (tmp_path / "one.tflite").write_bytes(convert_any_length(model))
        for seconds in (2.5, 7.77):
            x = audio(seconds, 1, rate=RATE)
            for got, want in zip(outputs(fp16, x), outputs(tmp_path / "one.tflite", x), strict=True):
                np.testing.assert_array_equal(got, want)
        assert input_samples(fp16) is None
        names = tf.lite.Interpreter(str(fp16)).get_signature_list()
        assert set(names) == {f"sample_rate_{rate}" for rate in SAMPLING_RATES}
        assert names["sample_rate_48000"] == {
            "inputs": ["audio"],
            "outputs": ["scores", "stretch_scores", "stretch_starts"],
        }

    def test_the_rates_share_the_weights_behind_the_filters(self, model, fp16):
        one = len(convert_any_length(model))
        filters = sum(w.size * 2 for r in OTHER_RATES for w in _filters(at_sampling_rate(model, r)))
        assert fp16.stat().st_size < one + filters + len(OTHER_RATES) * 80_000  # and a graph per rate

    @pytest.mark.parametrize("rate", SAMPLING_RATES)
    @pytest.mark.parametrize("seconds", [1.25, 2.5, 6.4])
    def test_every_signature_agrees_with_the_model(self, model, fp16, rate, seconds):
        x = audio(seconds, 1, seed=3, rate=rate)
        other = at_sampling_rate(model, rate)
        run = tf.lite.Interpreter(str(fp16)).get_signature_runner(f"sample_rate_{rate}")
        out = run(audio=0.2 * x)
        np.testing.assert_allclose(expit(out["stretch_scores"]), expit(by_stretch(other, x)), rtol=0, atol=0.03)
        np.testing.assert_array_equal(out["scores"], out["stretch_scores"].max(axis=0, keepdims=True))
        want = MapGeometry.of(other).stretch_starts(x.shape[1])
        np.testing.assert_allclose(out["stretch_starts"] / rate, want, atol=1.01 / rate)

    def test_kept_classes_stay_identical_at_every_rate(self, fp16, tmp_path):
        small = tmp_path / "small.tflite"
        small.write_bytes(select_outputs(fp16.read_bytes(), [2, 0]))
        for rate in SAMPLING_RATES:
            x = audio(2.5, 2, rate=rate)
            full, cut = (SignatureRunner(str(path), rate).predict(x) for path in (fp16, small))
            np.testing.assert_array_equal(cut, full[:, [2, 0]])


def _filters(model):
    return [conv.get_weights()[0] for conv in model.get_layer("audio_frontend").fb]


def test_int8_whole_and_split(model, tmp_path):
    other = at_sampling_rate(model, 44100)
    samples = [[x[None]] for x in audio(2.5, 24, seed=5, rate=44100)]
    x = audio(2.5, 6, seed=6, rate=44100)
    want = other(x, training=False).numpy()
    convert_to_tflite(split_pwl(other), lambda: samples, str(tmp_path / "m.tflite"))
    got = TFLiteRunner(str(tmp_path / "m.tflite")).predict(x)
    assert np.abs(expit(got) - expit(want)).mean() < 0.08
    backbone, _ = split_model(other)
    embedding = backbone(x, training=False).numpy()
    convert_to_tflite(split_pwl(backbone), lambda: samples, str(tmp_path / "b.tflite"))
    got = TFLiteRunner(str(tmp_path / "b.tflite")).predict(x)
    assert np.corrcoef(got.ravel(), embedding.ravel())[0, 1] > 0.85


def test_onnx(model, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("tf2onnx")
    other = at_sampling_rate(model, 22050)
    signature = [tf.TensorSpec((None, None, 1), tf.float32, name="input")]
    any_length_model(other).export(str(tmp_path / "m.onnx"), format="onnx", input_signature=signature, verbose=False)
    session = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    for seconds in (2.5, 5):
        x = audio(seconds, rate=22050)
        want = np.stack([by_stretch(other, row[None]).max(axis=0) for row in x])
        np.testing.assert_allclose(session.run(None, {"input": 0.2 * x})[0], want, atol=1e-3)


class TestCommand:
    def test_one_rate_for_every_file(self, workspace, capsys):  # noqa: F811
        path, run = workspace
        before = {p.name for p in path.iterdir()}
        options = ("--sample_rate", "44000", "--chunk_duration", "3", "--export_fp16", "--report_json", "r.json")
        run("--data_path_train", "train", *options)
        made = {p.name for p in path.iterdir()} - before
        int8, fp16 = "m_INT8_3s_44kHz", "m_FP16_44kHz"
        sidecars = {f"{name}_{s}" for name in (int8, fp16) for s in ("model_config.json", "labels.txt")}
        assert made == {f"{int8}.tflite", f"{fp16}.tflite", f"{int8}_validation_data.npz", "r.json", *sidecars}
        for name, seconds in ((int8, 3), (fp16, 2.5)):
            config = json.loads((path / f"{name}_model_config.json").read_text())
            assert (config["sample_rate"], config["chunk_duration"]) == (44000, seconds)
        assert input_samples(f"{int8}.tflite") == 132_000
        assert not tf.lite.Interpreter(f"{fp16}.tflite").get_signature_list()
        assert json.loads((path / "r.json").read_text())["sample_rate"] == 44000
        assert "WARNING: the INT8 model takes 132,000 samples. The STM32N6 takes fewer" in capsys.readouterr().out
        other = at_sampling_rate(load_keras_model("m.keras"), 44000)
        x = audio(2.5, 2, rate=44000)
        assert_same_scores(TFLiteRunner(f"{fp16}.tflite").predict(x), _logit(other(x, training=False)), 0.03)

    def test_without_it_the_names_stay_and_the_fp16_file_has_every_rate(self, workspace, monkeypatch, capsys):  # noqa: F811
        path, run = workspace
        for module in (sampling_rate, convert):
            monkeypatch.setattr(module, "SAMPLING_RATES", (SR, 2 * SR))
        run("--data_path_train", "train", "--export_fp16", "--report_json", "r.json")
        assert {p.name for p in path.glob("*.tflite")} == {"m_INT8_2.5s.tflite", "m_FP16.tflite"}
        assert "WARNING" not in capsys.readouterr().out
        assert set(tf.lite.Interpreter("m_FP16.tflite").get_signature_list()) == {
            "sample_rate_8000",
            "sample_rate_16000",
        }
        report = json.loads((path / "r.json").read_text())["fp16"]
        assert set(report["parity"]) == {"1.25", "2.5", "3", "5", "6.4", "10"}
        assert {rate: set(v) for rate, v in report["parity_at_other_rates"].items()} == {"16000": {"2.5", "3", "10"}}

    def test_a_rate_that_does_not_fit_is_refused(self, workspace):  # noqa: F811
        with pytest.raises(SystemExit, match="--sample_rate 44101: .*no equivalent"):
            workspace[1]("--data_path_train", "train", "--sample_rate", "44101")


def _logit(p):
    p = np.asarray(p, np.float64)
    return np.log(p / (1 - p))
