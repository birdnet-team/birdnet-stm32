"""One trained model as several files: INT8 at a chosen length, and FP16 and ONNX for any length."""

import json

import numpy as np
import pytest
from scipy.special import expit

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for conversion tests")

from test_convert_command import workspace  # noqa: F401 - a fixture
from test_input_lengths import SR, assert_varied, audio, model_at

from birdnet_edge.conversion.input_length import OUTPUTS, any_length_model, convert_any_length, fixed_length_model
from birdnet_edge.conversion.pwl_split import split_pwl
from birdnet_edge.conversion.quantize import convert_to_tflite
from birdnet_edge.conversion.select_classes import select_outputs
from birdnet_edge.conversion.split import split_model
from birdnet_edge.deploy.stedgeai import check_input_length
from birdnet_edge.detection import input_samples
from birdnet_edge.models.any_length import MapGeometry, any_length_network
from birdnet_edge.models.runners import ChainedTFLiteRunner, TFLiteRunner, load_keras_model
from birdnet_edge.training.config import ModelConfig

LENGTHS = (1.25, 2.5, 3, 5, 6.4, 7.77, 10)


@pytest.fixture(scope="module")
def model():
    """A model with logits."""
    tf.keras.utils.set_random_seed(0)
    m = model_at()
    m.layers[-1].activation = tf.keras.activations.linear
    return m


@pytest.fixture(scope="module")
def fp16(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("fp16") / "m_FP16.tflite"
    path.write_bytes(convert_any_length(model))
    return path


@pytest.fixture(scope="module", params=[3, 5], ids=["3 s", "5 s"])
def int8(model, request, tmp_path_factory):
    """INT8 models for 3 s and 5 s with one output step per class, their Keras model and their length."""
    seconds = request.param
    fixed = fixed_length_model(model, seconds)
    path = tmp_path_factory.mktemp("int8") / f"m_INT8_{seconds}s.tflite"
    samples = [[x[None]] for x in audio(seconds, 24, seed=5)]
    top = np.max([fixed(s[0], training=False)[0] for s in samples], axis=0) * [1, 1.5, 2]
    convert_to_tflite(split_pwl(fixed), lambda: samples, str(path), class_logit_max=top)
    return path, fixed, seconds


def outputs(path, x):
    """All outputs of a TFLite file for one input."""
    interpreter = tf.lite.Interpreter(str(path))
    index = interpreter.get_input_details()[0]["index"]
    interpreter.resize_tensor_input(index, x.shape)
    interpreter.allocate_tensors()
    interpreter.set_tensor(index, x)
    interpreter.invoke()
    return [interpreter.get_tensor(d["index"]) for d in interpreter.get_output_details()]


def assert_same_scores(got, want, difference):
    """The logits agree as probabilities."""
    assert_varied(want)
    np.testing.assert_allclose(expit(got), expit(want), rtol=0, atol=difference)


def by_stretch(model, x):
    """``[stretches, classes]`` of the network that training uses."""
    return np.asarray(any_length_network(model)(x, training=False)[0])


class TestFixedLength:
    @pytest.mark.parametrize("seconds", LENGTHS)
    def test_equals_the_network_of_the_training(self, model, seconds):
        x = audio(seconds)
        want = np.stack([by_stretch(model, row[None]).max(axis=0) for row in x])
        fixed = fixed_length_model(model, seconds)
        got = np.concatenate([fixed(row[None], training=False) for row in x])
        assert_varied(want)
        np.testing.assert_allclose(got, want, atol=2e-5)
        assert (fixed is model) == (seconds == 2.5)

    def test_the_layers_are_copies(self, model):
        before = [w.numpy().copy() for w in model.weights]
        fixed = fixed_length_model(model, 3)
        fixed.set_weights([np.zeros_like(w) for w in fixed.get_weights()])
        for a, b in zip(before, model.weights, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_too_short(self, model):
        with pytest.raises(ValueError, match="too short"):
            fixed_length_model(model, 0.2)


class TestAnyLengthFile:
    @pytest.mark.parametrize("seconds", LENGTHS)
    def test_scores_stretches_and_their_starts(self, model, fp16, seconds):
        x = audio(seconds, 1, seed=3)
        scores, stretches, starts = outputs(fp16, 0.2 * x)  # the file normalizes the volume
        want = by_stretch(model, x)
        np.testing.assert_allclose(expit(stretches), expit(want), rtol=0, atol=0.03)  # FP16 weights are rounded
        np.testing.assert_array_equal(scores, stretches.max(axis=0, keepdims=True))
        np.testing.assert_allclose(starts / SR, MapGeometry.of(model).stretch_starts(x.shape[1]), atol=1 / SR)

    def test_the_outputs_have_names_and_the_input_no_length(self, fp16):
        interpreter = tf.lite.Interpreter(str(fp16))
        assert tuple(d["name"] for d in interpreter.get_output_details()) == OUTPUTS
        assert interpreter.get_input_details()[0]["shape_signature"].tolist() == [1, -1, 1]
        assert input_samples(fp16) is None

    def test_the_runner_takes_batches_one_by_one(self, model, fp16):
        x = audio(2.5, 3)
        assert_same_scores(TFLiteRunner(str(fp16)).predict(x), model(x, training=False), 0.03)

    def test_kept_classes_stay_identical(self, fp16, tmp_path):
        small = tmp_path / "small.tflite"
        small.write_bytes(select_outputs(fp16.read_bytes(), [2, 0]))
        assert small.stat().st_size < fp16.stat().st_size
        for seconds in (2.5, 10):
            x = audio(seconds, 1)
            full, cut = outputs(fp16, x), outputs(small, x)
            np.testing.assert_array_equal(cut[0], full[0][:, [2, 0]])
            np.testing.assert_array_equal(cut[1], full[1][:, [2, 0]])
            np.testing.assert_array_equal(cut[2], full[2])


def test_onnx_takes_any_length_and_batches(model, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("tf2onnx")
    signature = [tf.TensorSpec((None, None, 1), tf.float32, name="input")]
    any_length_model(model).export(str(tmp_path / "m.onnx"), format="onnx", input_signature=signature, verbose=False)
    session = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    for seconds in LENGTHS:
        x = audio(seconds)
        want = np.stack([by_stretch(model, row[None]).max(axis=0) for row in x])
        np.testing.assert_allclose(session.run(None, {"input": 0.2 * x})[0], want, atol=1e-3)


class TestInt8:
    def test_agrees_with_the_float_model(self, int8):
        path, fixed, seconds = int8
        runner = TFLiteRunner(str(path))
        x = audio(seconds, 8, seed=6)
        got = np.concatenate([runner.predict(row[None]) for row in x])
        want = np.concatenate([fixed(row[None], training=False) for row in x])
        assert_varied(want)
        assert np.abs(expit(got) - expit(want)).mean() < 0.08

    def test_kept_classes_stay_identical(self, int8, tmp_path):
        path, _, seconds = int8
        small = tmp_path / "small.tflite"
        small.write_bytes(select_outputs(path.read_bytes(), [2, 0]))
        for row in audio(seconds, 3):
            np.testing.assert_array_equal(outputs(small, row[None])[0], outputs(path, row[None])[0][:, [2, 0]])

    def test_the_split_halves_chain_and_can_be_cut(self, int8, tmp_path):
        _, fixed, seconds = int8
        backbone, head = split_model(fixed)
        samples = [[x[None]] for x in audio(seconds, 16, seed=5)]
        convert_to_tflite(split_pwl(backbone), lambda: samples, str(tmp_path / "b.tflite"))
        embeddings = TFLiteRunner(str(tmp_path / "b.tflite"))
        convert_to_tflite(head, lambda: [[embeddings.predict(s[0])] for s in samples], str(tmp_path / "c.tflite"))
        chain = ChainedTFLiteRunner(str(tmp_path / "b.tflite"), str(tmp_path / "c.tflite"))
        (tmp_path / "cut.tflite").write_bytes(select_outputs((tmp_path / "c.tflite").read_bytes(), [1]))
        cut = ChainedTFLiteRunner(str(tmp_path / "b.tflite"), str(tmp_path / "cut.tflite"))
        for row in audio(seconds, 4, seed=6):
            got = chain.predict(row[None])
            assert np.abs(expit(got) - expit(fixed(row[None], training=False))).mean() < 0.15
            np.testing.assert_array_equal(cut.predict(row[None]), got[:, [1]])


class TestCommand:
    def test_the_files_of_a_release(self, workspace, capsys):  # noqa: F811
        path, run = workspace
        config = json.loads((path / "m_model_config.json").read_text())
        ModelConfig.from_dict({**config, "class_logit_max": [6.0, 9.0, 20.0]}).save(path / "m_model_config.json")
        before = {p.name for p in path.iterdir()}
        run("--data_path_train", "train", "--chunk_duration", "5", "--export_fp16", "--report_json", "r.json")
        made = {p.name for p in path.iterdir()} - before
        sidecars = {f"m_{t}_{s}" for t in ("INT8_5s", "FP16") for s in ("model_config.json", "labels.txt")}
        assert made == {"m_INT8_5s.tflite", "m_FP16.tflite", "m_INT8_5s_validation_data.npz", "r.json", *sidecars}
        int8, fp16 = (json.loads((path / f"m_{t}_model_config.json").read_text()) for t in ("INT8_5s", "FP16"))
        assert (int8["chunk_duration"], fp16["chunk_duration"]) == (5, 2.5)
        assert int8["output_activation"] == fp16["output_activation"] == "logit"
        assert int8["class_logit_max"] == fp16["class_logit_max"] == [6.0, 9.0, 20.0]
        assert input_samples("m_INT8_5s.tflite") == 5 * SR
        report = json.loads((path / "r.json").read_text())
        assert report["chunk_duration"] == 5 and report["output_step_per_class"]
        assert set(report["fp16"]["parity"]) == {"1.25", "2.5", "3", "5", "6.4", "10"}

    def test_one_output_step_has_no_float_multiplication(self, workspace):  # noqa: F811
        path, run = workspace
        config = json.loads((path / "m_model_config.json").read_text())
        ModelConfig.from_dict({**config, "class_logit_max": [6.0, 9.0, 20.0]}).save(path / "m_model_config.json")
        last = {}
        for name, options in (("each", []), ("one", ["--single_output_step"])):
            run("--data_path_train", "train", "--output_path", f"{name}.tflite", *options)
            interpreter = tf.lite.Interpreter(
                f"{name}.tflite", experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF
            )
            last[name] = interpreter._get_ops_details()[-1]["op_name"]
        assert last == {"each": "MUL", "one": "DEQUANTIZE"}

    def test_the_keras_model_of_a_bundle_converts_at_another_length(self, workspace):  # noqa: F811
        path, run = workspace
        config = json.loads((path / "m_model_config.json").read_text())
        ModelConfig.from_dict({**config, "class_logit_max": [6.0, 9.0, 20.0]}).save(path / "m_model_config.json")
        run("--data_path_train", "train")
        (path / "m_INT8_2.5s_model_config.json").rename(path / "bundle_model_config.json")
        (path / "m_FP32.keras").rename(path / "bundle_FP32.keras")
        before = (path / "bundle_FP32.keras").read_bytes()
        run("--data_path_train", "train", "--checkpoint_path", "bundle_FP32.keras", "--chunk_duration", "3")
        assert input_samples("bundle_INT8_3s.tflite") == 3 * SR
        run("--data_path_train", "train", "--checkpoint_path", "bundle_FP32.keras")
        assert (path / "bundle_INT8_2.5s.tflite").read_bytes() == (path / "m_INT8_2.5s.tflite").read_bytes()
        assert (path / "bundle_FP32.keras").read_bytes() == before
        with pytest.raises(SystemExit, match="emits logits"):
            run(
                "--data_path_train", "train", "--checkpoint_path", "bundle_FP32.keras", "--output_activation", "sigmoid"
            )

    def test_probabilities_stay_probabilities(self, workspace):  # noqa: F811
        path, run = workspace
        run("--data_path_train", "train", "--chunk_duration", "5", "--export_fp16", "--output_activation", "sigmoid")
        x = audio(5, 1, seed=2)
        want = by_stretch(load_keras_model("m.keras"), x).max(axis=0)
        for name in ("m_INT8_5s.tflite", "m_FP16.tflite"):
            np.testing.assert_allclose(outputs(path / name, x)[0][0], want, atol=0.1)

    def test_a_backbone_of_another_length_is_refused(self, workspace):  # noqa: F811
        _, run = workspace
        run("--data_path_train", "train", "--split_head", "--chunk_duration", "3")
        head = ("--data_path_train", "train", "--output_path", "h.tflite")
        with pytest.raises(SystemExit, match="takes 24000 samples, not 20000"):
            run(*head, "--backbone_path", "m_INT8_3s_backbone.tflite")
        run(*head, "--backbone_path", "m_INT8_3s_backbone.tflite", "--chunk_duration", "3")

    def test_a_length_that_is_too_short_is_refused(self, workspace):  # noqa: F811
        with pytest.raises(SystemExit, match="--chunk_duration 0.2: .*too short"):
            workspace[1]("--data_path_train", "train", "--chunk_duration", "0.2")


def _model_of(samples, path):
    inputs = tf.keras.Input(batch_shape=(1, samples, 1))
    model = tf.keras.Model(inputs, tf.keras.layers.GlobalMaxPooling1D()(inputs))
    path.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    return str(path)


def test_the_stm32n6_refuses_long_inputs(tmp_path, fp16):
    check_input_length(_model_of(65_535, tmp_path / "short.tflite"))
    with pytest.raises(SystemExit, match=r"long.tflite takes 65,536 samples.*--chunk_duration 2.5"):
        check_input_length(_model_of(65_536, tmp_path / "long.tflite"))
    with pytest.raises(SystemExit, match="takes any input length"):
        check_input_length(str(fp16))
