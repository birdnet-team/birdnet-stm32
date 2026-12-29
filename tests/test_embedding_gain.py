"""Tests for the bound on the embedding's batch-norm gain."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for trainer tests")

from birdnet_stm32.training.embedding_gain import EmbeddingGainMonitor, cap_embedding_gain, embedding_norm


def _model(norm_name="top_bn"):
    x = inputs = tf.keras.Input((4, 4, 3))
    x = tf.keras.layers.Conv2D(8, 1, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization(name=norm_name)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.ReLU(6)(x))
    return tf.keras.Model(inputs, tf.keras.layers.Dense(2)(x))


def _fit(model, cap):
    if cap:
        cap_embedding_gain(model, cap)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.5), loss="mse")
    rng = np.random.default_rng(0)
    model.fit(rng.normal(size=(32, 4, 4, 3)), 50 * rng.normal(size=(32, 2)), epochs=3, batch_size=8, verbose=0)
    norm = embedding_norm(model)
    return np.asarray(norm.gamma), np.asarray(norm.beta)


def test_cap_holds_through_training():
    gamma, beta = _fit(_model(), 1.5)
    assert gamma.max() <= 1.5 and beta.max() <= 0
    gamma, _ = _fit(_model(), 0)
    assert gamma.max() > 1.5  # the same training exceeds it without the cap


def test_cap_applies_at_once_and_is_not_saved(tmp_path):
    model = _model()
    embedding_norm(model).gamma.assign(np.full(8, 9.0))
    cap_embedding_gain(model, 3)
    np.testing.assert_allclose(embedding_norm(model).gamma, 3)
    model.save(tmp_path / "m.keras")
    loaded = tf.keras.models.load_model(tmp_path / "m.keras")
    assert embedding_norm(loaded).gamma.constraint is None


def test_wrapped_model_is_found():
    inner = _model()
    outer = tf.keras.Sequential([inner])
    assert embedding_norm(outer) is embedding_norm(inner)


def test_errors():
    with pytest.raises(ValueError, match="positive"):
        cap_embedding_gain(_model(), -1)
    with pytest.raises(ValueError, match="top_bn"):
        cap_embedding_gain(_model("other"), 3)


def test_monitor_warns_on_a_runaway_channel(capsys):
    model = _model()
    monitor = EmbeddingGainMonitor()
    monitor.set_model(model)
    monitor.on_epoch_end(0)
    assert "WARNING" not in capsys.readouterr().out
    embedding_norm(model).gamma.assign([1, 1, 1, 1, 1, 1, 1, 10])
    monitor.on_epoch_end(1)
    out = capsys.readouterr().out
    assert "1 channels above" in out and "WARNING" in out
