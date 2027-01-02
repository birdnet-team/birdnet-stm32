"""Tests for the converted model's output step per class."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for conversion tests")

from birdnet_edge.conversion.quantize import convert_to_tflite
from birdnet_edge.models.runners import TFLiteRunner


def _model(activation=None, bias_value=0.5):
    x = inputs = tf.keras.Input((8, 8, 1))
    x = tf.keras.layers.Conv2D(4, 3, activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(3, activation=activation)(x))
    # The third class has a range far above the others and sets the step they share.
    kernel = np.random.default_rng(0).uniform(0.2, 1.0, (4, 3)) * [1.0, 1.0, 60.0]
    bias = np.full(3, bias_value)
    model.layers[-1].set_weights([kernel, bias])
    return model


def _inputs(n=64):
    return [np.random.default_rng(i).normal(size=(1, 8, 8, 1)).astype(np.float32) * 3 for i in range(n)]


@pytest.mark.parametrize("bias", [0.0, 0.5])  # a zero bias is left out of the TFLite model
def test_small_classes_get_finer_steps_and_the_scores_stay(tmp_path, bias):
    model, x = _model(bias_value=bias), _inputs()
    samples = [[v] for v in x]
    y = np.concatenate([model(v) for v in x])
    convert_to_tflite(model, lambda: samples, str(tmp_path / "one.tflite"))
    convert_to_tflite(model, lambda: samples, str(tmp_path / "each.tflite"), class_logit_max=y.max(axis=0))
    one, each = (
        np.concatenate([TFLiteRunner(str(tmp_path / f)).predict(v) for v in x]) for f in ("one.tflite", "each.tflite")
    )
    assert np.abs(each - y)[:, :2].mean() < 0.5 * np.abs(one - y)[:, :2].mean()
    assert np.abs(each - y).max() < 0.05 * np.abs(y).max()
    if bias:  # compilers for a chip check it, the interpreter does not read it
        interpreter = tf.lite.Interpreter(str(tmp_path / "each.tflite"), experimental_preserve_all_tensors=True)
        interpreter.allocate_tensors()
        (dense,) = (op for op in interpreter._get_ops_details() if op["op_name"] == "FULLY_CONNECTED")
        scales = {
            d["index"]: d["quantization_parameters"]["scales"].astype(float) for d in interpreter.get_tensor_details()
        }
        embedding, weights, offsets = (scales[i] for i in dense["inputs"])
        np.testing.assert_allclose(offsets, embedding * weights, rtol=1e-5)


def test_a_probability_output_or_a_wrong_class_count_is_refused(tmp_path):
    samples = [[v] for v in _inputs(8)]
    with pytest.raises(ValueError, match="logit output"):
        convert_to_tflite(_model("sigmoid"), lambda: samples, str(tmp_path / "a.tflite"), class_logit_max=np.ones(3))
    with pytest.raises(ValueError, match="2 class ranges for 3"):
        convert_to_tflite(_model(), lambda: samples, str(tmp_path / "b.tflite"), class_logit_max=np.ones(2))
