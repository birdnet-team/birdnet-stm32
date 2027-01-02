"""Unit tests for MagnitudeScalingLayer."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for magnitude tests")

from birdnet_edge.models.magnitude import MagnitudeScalingLayer


class TestMagnitudeScalingLayer:
    """Tests for MagnitudeScalingLayer."""

    def test_output_shape(self):
        """The curve preserves the input shape."""
        layer = MagnitudeScalingLayer(channels=8)
        y = layer(tf.random.uniform((2, 8, 16, 1)))
        assert y.shape == (2, 8, 16, 1)

    def test_get_config(self):
        """get_config should return a valid config dict."""
        layer = MagnitudeScalingLayer(channels=32)
        assert layer.get_config()["channels"] == 32

    def test_finite_output(self):
        """The output is finite for arbitrary input."""
        layer = MagnitudeScalingLayer(channels=8)
        x = tf.random.uniform((2, 8, 16, 1), minval=-1.0, maxval=1.0)
        assert np.all(np.isfinite(layer(x).numpy()))

    def test_starts_expansive(self):
        """The curve starts as a hinge sum with cumulative slope 0.40 -> 0.88."""
        layer = MagnitudeScalingLayer(channels=1)
        x = tf.constant(np.linspace(0.0, 2.0, 41, dtype=np.float32).reshape(1, 1, 41, 1))
        y = layer(x).numpy().ravel()
        slopes = np.diff(y) / np.diff(np.linspace(0.0, 2.0, 41))
        assert slopes[0] == pytest.approx(0.40, abs=1e-5)
        assert slopes[-1] == pytest.approx(0.88, abs=1e-5)
