"""``train --learned_filterbank``: the training of the filters, and every step after it."""

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for model tests")

from test_builder import tiny_model
from test_filter_spread import model, move, noise, taps
from test_train_command import MODEL, SR, write_data

from birdnet_edge.cli import convert, detect, finetune_head, select_classes, train
from birdnet_edge.conversion.equalize import equalize_frontend, normalize_exposure_bank
from birdnet_edge.conversion.pwl_split import split_pwl
from birdnet_edge.models.any_length import any_length_network
from birdnet_edge.models.frontend import AudioFrontendLayer
from birdnet_edge.models.runners import TFLiteRunner, load_keras_model
from birdnet_edge.training.config import ModelConfig
from birdnet_edge.training.filterbank_report import FilterbankReport
from birdnet_edge.training.input_lengths import InputLengthModel
from birdnet_edge.training.qat import build_qat_model, calibrate_activation_ranges
from birdnet_edge.training.trainer import train_model

# --- training -------------------------------------------------------------------------------------------------------


def frontend_model():
    """The frontend with a head on it: XLA compiles it in seconds."""
    tf.keras.utils.set_random_seed(0)
    inputs = tf.keras.Input((int(2.5 * SR), 1))
    x = AudioFrontendLayer(32, 128, SR, 2.5, learned_filterbank=True)(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(tf.keras.layers.Conv2D(8, 3, padding="same")(x))
    x = tf.keras.layers.Dropout(0.0, name="dropout")(x)
    outputs = tf.keras.layers.Dense(3, activation="sigmoid", name="pred", dtype="float32")(x)
    return tf.keras.Model(inputs, outputs)


@pytest.fixture
def mixed_precision():
    previous = tf.keras.mixed_precision.global_policy()
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    yield
    tf.keras.mixed_precision.set_global_policy(previous)


def fit(m, path, *, loss=None, wrapper=None, x=None, rows=4, **kwargs):
    x = noise(4) if x is None else x
    y = np.eye(3, dtype=np.float32)[np.arange(rows) % 3]
    data = tf.data.Dataset.from_tensors((x, y)).repeat()
    val = tf.data.Dataset.from_tensors((noise(4), np.eye(3, dtype=np.float32)[np.arange(4) % 3])).repeat()
    options = dict(epochs=1, steps_per_epoch=3, learning_rate=0.01, warmup_epochs=0, loss_fn=loss)
    prepare = lambda k: k.get_layer("audio_frontend").learn_filterbank()  # noqa: E731
    train_model(
        m, data, val, checkpoint_path=str(path), training_wrapper=wrapper, prepare_model=prepare, **options | kwargs
    )


def test_weight_decay_does_not_pull_the_bands_back(tmp_path, mixed_precision):
    m = frontend_model()
    layer = m.get_layer("audio_frontend")
    layer.learn_filterbank()
    move(layer)
    start, stem = [v.numpy() for v in layer.spread_weights], m.get_layer("pred").kernel.numpy()
    fit(m, tmp_path / "m.keras", loss=lambda y, p: 0.0 * tf.reduce_sum(p), optimizer="adamw", weight_decay=1.0)
    for a, b in zip(layer.spread_weights, start, strict=True):
        np.testing.assert_array_equal(a, b)
    assert np.abs(m.get_layer("pred").kernel.numpy()).sum() < 0.99 * np.abs(stem).sum()


@pytest.mark.parametrize("optimizer", ["adam", "adamw", "sgd"])
def test_a_long_run_moves_the_bands_in_smaller_steps(tmp_path, mixed_precision, monkeypatch, optimizer):
    """A run of four times the steps of the reference halves the step of the spread and of nothing else."""
    from birdnet_edge.models import filter_spread

    assert filter_spread.rate_factor(7_000_000) == pytest.approx(0.09156, rel=1e-3)
    assert filter_spread.rate_factor(58_680) == filter_spread.rate_factor(100) == 1.0

    def one_step(reference):
        monkeypatch.setattr(filter_spread, "STEP_RUN", reference)
        m = frontend_model()
        before = [v.numpy() for v in m.trainable_variables]
        fit(
            m,
            tmp_path / f"{reference}.keras",
            steps_per_epoch=1,
            epochs=4,
            extra_callbacks=[Stop()],
            optimizer=optimizer,
        )
        spread = {id(v) for v in m.get_layer("audio_frontend").spread_parameters}
        rest = [v.numpy() for v in m.trainable_variables if id(v) not in spread]
        assert len(rest) == len(before)
        return [v.numpy() for v in m.get_layer("audio_frontend").spread_parameters], rest

    class Stop(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            self.model.stop_training = True

    (full, rest), (half, same) = one_step(4), one_step(1)
    for a, b in zip(full, half, strict=True):
        assert np.any(a)
        np.testing.assert_allclose(b, a / 2, rtol=1e-3, atol=1e-7)
    for a, b in zip(rest, same, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("seconds", [1.5, 5])
def test_it_trains_in_mixed_precision_with_xla_at_other_lengths(tmp_path, mixed_precision, seconds):
    m = frontend_model()
    x = noise(4, seconds)
    rows = any_length_network(m)(x)[0].shape[0]

    def wrapper(k):
        return InputLengthModel(k, any_length_network(k))

    fit(m, tmp_path / "m.keras", wrapper=wrapper, x=x, rows=rows, jit_compile=True)
    layer = m.get_layer("audio_frontend")
    centers = layer.band_spread().centers
    assert all(np.any(v.numpy()) for v in layer.spread_parameters)
    assert np.isfinite(centers).all() and (np.diff(centers) > 0).all()
    # Validation and a clone in float32 see the filters of the last step.
    y = m(noise(), training=False).numpy()
    np.testing.assert_allclose(load_keras_model(str(tmp_path / "m_last.keras"))(noise(), training=False), y, atol=5e-3)


def test_the_report_counts_the_bands_of_every_epoch(tmp_path, capsys):
    path, m = tmp_path / "f.json", model()
    layer = m.get_layer("audio_frontend")
    layer.learn_filterbank()
    report = FilterbankReport(str(path))
    report.set_model(m)
    report.on_epoch_end(0)
    line = capsys.readouterr().out
    assert "0-500 Hz: 6, 500-1000 Hz: 10, 1000-2000 Hz: 14," in line and "moved by 0.00 bands (median)" in line
    assert "0 at their narrowest; smallest distance 50.1 Hz" in line and "largest parameter 0.00" in line
    assert "WARNING" not in line
    layer.spread_gaps.assign(np.repeat([-0.1, 0.1], [33, 32]))  # the lower bands move closer together
    report.on_epoch_end(1)
    resumed = FilterbankReport(str(path), start=1)
    resumed.set_model(m)
    resumed.on_epoch_end(1)
    saved = json.loads(path.read_text())
    assert [e["epoch"] for e in saved["epochs"]] == [1, 2]
    assert saved["epochs"][0]["centers_hz"] == saved["mel"]["centers_hz"]
    assert saved["epochs"][1]["median_movement"] > 1 and len(saved["epochs"][1]["bandwidths_hz"]) == 64
    assert sum(saved["epochs"][1]["bands_per_range"].values()) == 64
    assert saved["epochs"][1]["bands_per_range"]["0-500"] > saved["epochs"][0]["bands_per_range"]["0-500"]
    assert saved["epochs"][1]["largest_parameter"] == 0.1 and "WARNING" not in capsys.readouterr().out

    layer.spread_gaps.assign(np.where(np.arange(65) == 20, -1.0, 0.0))  # two bands meet
    layer.spread_widths.assign(np.where(np.arange(64) < 10, -2.0, 0.0))
    report.on_epoch_end(2)
    assert "less than 5 Hz apart" in capsys.readouterr().out
    last = json.loads(path.read_text())["epochs"][-1]
    assert last["narrowest_bands"] == 10 and last["smallest_distance_hz"] < 5 and last["largest_parameter"] == 2.0


# --- the commands ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A run of ``train --learned_filterbank`` that was stopped after its first epoch and resumed."""
    path = tmp_path_factory.mktemp("learned")
    write_data(path / "train", 8)
    write_data(path / "val", 2, seed=5, classes=("a", "b", "c"))
    data = ["--data_path_train", path / "train", "--data_path_val", path / "val"]

    def command(module, *options):
        with pytest.MonkeyPatch.context() as patch:
            for name in ("TF_DETERMINISTIC_OPS", "PYTHONHASHSEED"):
                patch.setenv(name, "0")
            patch.setattr("sys.argv", ["command", *map(str, options)])
            module.main()

    def run(checkpoint, *options):
        command(train, *data, "--checkpoint_path", checkpoint, *MODEL, "--num_workers", 0, *options)

    options = ["--learning_rate", 0.02, "--warmup_epochs", 0, "--input_lengths", "1.5:0.3,2.5:0.4,3:0.3"]
    options += ["--epochs", 3, "--resume", "--optimizer", "adamw", "--weight_decay", 0.01, "--validation_3s"]

    def stop(callback, epoch, logs=None):
        if epoch == 1:
            raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train.HostMemoryGuard, "on_epoch_begin", stop, raising=False)
        run(path / "m.keras", "--learned_filterbank", *options)
    first = load_keras_model(str(path / "m_last.keras")).get_layer("audio_frontend").band_spread()
    with pytest.raises(SystemExit, match="started with --learned_filterbank"):
        run(path / "m.keras", *options)
    run(path / "m.keras", "--learned_filterbank", *options)
    return SimpleNamespace(path=path, data=data, command=command, run=run, first=first)


def recordings(trained, seconds=2.5):
    import soundfile as sf

    files = sorted((trained.path / "val").glob("*/*.wav"))
    x = np.stack([sf.read(f, dtype="float32")[0][: int(seconds * SR)] for f in files])[:, :, None]
    return x / (np.abs(x).max(axis=1, keepdims=True) + 1e-6)


def test_a_resumed_run_goes_on_with_the_spread(trained):
    path = trained.path
    report = json.loads((path / "m_filterbank.json").read_text())
    assert [e["epoch"] for e in report["epochs"]] == [1, 2, 3]
    np.testing.assert_allclose(report["epochs"][0]["centers_hz"], trained.first.centers, atol=0.06)
    last = load_keras_model(str(path / "m_last.keras")).get_layer("audio_frontend")
    np.testing.assert_allclose(report["epochs"][2]["centers_hz"], last.band_spread().centers, atol=0.06)
    assert report["epochs"][0]["median_movement"] > 0.2 and report["epochs"][2]["median_movement"] < 10
    with np.load(path / "m_last_optimizer.npz") as z:  # the moments of both parameters, and all steps so far
        assert sum(z[k].shape == (65,) for k in z.files) == 2
        assert 3 * 8 in [int(z[k]) for k in z.files if k != "epoch" and z[k].shape == ()]
    assert ModelConfig.load(path / "m_model_config.json").learned_filterbank


def test_the_trained_model_converts_like_any_other(trained):
    """Two-exposure split, INT8, FP16 and ONNX of a model whose bands moved."""
    path, checkpoint = trained.path, trained.path / "m_last.keras"
    m, x = load_keras_model(str(checkpoint)), recordings(trained)
    scores = m(x, training=False).numpy()
    np.testing.assert_allclose(split_pwl(m)(x, training=False), scores, atol=1e-5)

    options = ["--data_path_train", path / "train", "--num_samples", 16, "--validate_samples", 8]
    options += ["--model_config", path / "m_model_config.json", "--output_path", path / "out" / "q_INT8_2.5s.tflite"]
    onnx = all(importlib.util.find_spec(name) for name in ("tf2onnx", "onnx", "onnxruntime"))  # an optional extra
    options += ["--export_fp16", *(["--export_onnx"] if onnx else [])]
    trained.command(convert, "--checkpoint_path", checkpoint, *options)
    int8 = 1 / (1 + np.exp(-TFLiteRunner(str(path / "out" / "q_INT8_2.5s.tflite")).predict(x)))
    assert np.abs(int8 - scores).max() < 0.1
    fp16 = TFLiteRunner(str(next((path / "out").glob("*FP16.tflite")))).predict(x)
    fp16 = 1 / (1 + np.exp(-fp16)) if fp16.min() < 0 or fp16.max() > 1 else fp16
    np.testing.assert_allclose(fp16, scores, atol=5e-3)
    if onnx:
        assert next((path / "out").glob("*FP32.onnx"))  # convert compares it with the Keras model at six lengths
    assert json.loads((path / "out" / "q_INT8_2.5s_model_config.json").read_text())["learned_filterbank"]

    cut = path / "out" / "cut.tflite"
    (path / "keep.txt").write_text("c\na\n")
    trained.command(
        select_classes,
        "--model_path",
        path / "out" / "q_INT8_2.5s.tflite",
        "--model_config",
        path / "out" / "q_INT8_2.5s_model_config.json",
        "--species_list",
        path / "keep.txt",
        "--output_path",
        cut,
    )
    assert TFLiteRunner(str(cut)).predict(x).shape == (len(x), 2)
    trained.command(detect, path / "val" / "a", "--model_path", cut, "--save_csv", path / "d.csv")
    assert (path / "d.csv").is_file()


def test_equalize_and_the_head_refit_keep_the_filters(trained):
    path, checkpoint = trained.path, trained.path / "m_last.keras"
    source, x = load_keras_model(str(checkpoint)), recordings(trained)
    config = ["--model_config", path / "m_model_config.json"]
    equalized = load_keras_model(str(checkpoint))
    equalize_frontend(equalized, [v[None] for v in x], [v[None] for v in noise(4)])
    equalized.save(path / "eq.keras")
    trained.command(
        finetune_head,
        "--checkpoint_path",
        checkpoint,
        *config,
        *trained.data,
        "--output_path",
        path / "head.keras",
        "--epochs",
        2,
        "--num_workers",
        0,
    )
    for name in ("eq", "head"):
        layer = load_keras_model(str(path / f"{name}.keras")).get_layer("audio_frontend")
        for a, b in zip(taps(layer), taps(source.get_layer("audio_frontend")), strict=True):
            np.testing.assert_array_equal(a, b)
        layer.learn_filterbank()  # the spread still describes them
    assert ModelConfig.load(path / "head_model_config.json").learned_filterbank
    np.testing.assert_allclose(
        load_keras_model(str(path / "eq.keras"))(x, training=False), source(x, training=False), atol=1e-3
    )


def test_qat_keeps_the_filters_fixed(trained):
    m, x = load_keras_model(str(trained.path / "m_last.keras")), recordings(trained)
    qat = build_qat_model(m, calibrate_activation_ranges(m, [[x]], max_samples=6))
    names = [v.path for v in qat.trainable_variables]
    assert not any("spread_" in name or "_fb_" in name for name in names) and any("band_smooth" in n for n in names)
    assert np.abs(qat(x, training=False).numpy() - m(x, training=False).numpy()).max() < 0.1
    data = [*trained.data, "--checkpoint_path", trained.path / "m_last.keras", "--num_workers", 0, "--batch_size", 4]
    options = ["--model_config", trained.path / "m_model_config.json", "--qat_calibration_samples", 8, "--epochs", 1]
    trained.command(train, *data, *options, "--qat", "--learning_rate", 0.001)
    after = load_keras_model(str(trained.path / "m_last_qat.keras")).get_layer("audio_frontend")
    for a, b in zip(taps(after), taps(m.get_layer("audio_frontend")), strict=True):
        np.testing.assert_array_equal(a, b)
    for mode in ("--qat", "--linear_probe"):
        with pytest.raises(SystemExit):
            trained.run(trained.path / "m.keras", mode, "--learned_filterbank")


def test_new_runs_from_a_checkpoint(trained, tmp_path):
    """From fixed filters the spread starts at them; learned filters stay as they are without the option."""
    built = []
    options = ["--epochs", 3, "--input_lengths", "2.5:1"]

    def from_checkpoint(checkpoint, name, *more):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(train, "train_model", lambda model, *_, **__: built.append(model))
            trained.run(tmp_path / f"{name}.keras", "--init_checkpoint", checkpoint, *options, *more)
        return built[-1], ModelConfig.load(tmp_path / f"{name}_model_config.json").learned_filterbank

    x = recordings(trained)
    fixed = tiny_model(
        num_mels=64, spec_width=128, sample_rate=SR, chunk_duration=2.5, b0_blocks=((1, 3, 1, 8, 1), (2, 3, 1, 16, 2))
    )
    normalize_exposure_bank(fixed, [x[:1]])
    fixed.save(tmp_path / "fixed.keras")
    want = fixed(x, training=False)
    m, learned = from_checkpoint(tmp_path / "fixed.keras", "a", "--learned_filterbank")
    np.testing.assert_allclose(m(x, training=False), want, atol=1e-5)
    assert learned and all(v.trainable for v in m.get_layer("audio_frontend").spread_parameters)
    m, learned = from_checkpoint(tmp_path / "fixed.keras", "b")
    np.testing.assert_array_equal(m(x, training=False), want)
    assert not learned

    source = load_keras_model(str(trained.path / "m_last.keras"))
    for name, more in (("c", []), ("d", ["--learned_filterbank"])):
        m, learned = from_checkpoint(trained.path / "m_last.keras", name, *more)
        layer = m.get_layer("audio_frontend")
        np.testing.assert_allclose(m(x, training=False), source(x, training=False), atol=1e-5)
        np.testing.assert_array_equal(layer.spread_gaps, source.get_layer("audio_frontend").spread_gaps)
        assert learned and [v.trainable for v in layer.spread_parameters] == [bool(more)] * 2
