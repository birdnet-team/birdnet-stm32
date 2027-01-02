"""MagnitudeScalingLayer: the learned piecewise-linear magnitude curve of the frontend.

A hinge sum built from 1x1 depthwise convolutions, ReLU and Add, applied per
band, so every op maps to the NPU. A compressive variant (concave, monotone)
reached the best float score and the worst INT8 score (docs/dev/int8-parity-plan.md),
so the curve is unconstrained and starts expansive.
"""

import tensorflow as tf
from tensorflow.keras import layers


class MagnitudeScalingLayer(layers.Layer):
    """Channel-wise piecewise-linear magnitude curve on 4-D tensors [B, H, W, C].

    Args:
        channels: Number of input channels (the mel bins).
        name: Layer name.
    """

    def __init__(self, channels: int, name: str = "mag_scale", **kwargs):
        super().__init__(name=name, **kwargs)
        self.channels = int(channels)
        self._quantization_hook = None

        # A learned hinge sum with unconstrained slopes, initialized expansive
        # (cumulative slope 0.40 -> 0.88).
        self._pwl_k0_dw = layers.DepthwiseConv2D(
            (1, 1),
            use_bias=False,
            depthwise_initializer=tf.keras.initializers.Constant(0.40),
            padding="same",
            name=f"{name}_pwl_k0_dw",
        )
        self._pwl_shift_dws = [
            layers.DepthwiseConv2D(
                (1, 1),
                use_bias=True,
                depthwise_initializer=tf.keras.initializers.Ones(),
                bias_initializer=tf.keras.initializers.Constant(-t),
                padding="same",
                name=f"{name}_pwl_shift{i + 1}_dw",
            )
            for i, t in enumerate((0.10, 0.35, 0.65))
        ]
        self._pwl_k_dws = [
            layers.DepthwiseConv2D(
                (1, 1),
                use_bias=False,
                depthwise_initializer=tf.keras.initializers.Constant(k),
                padding="same",
                name=f"{name}_pwl_k{i + 1}_dw",
            )
            for i, k in enumerate((0.25, 0.15, 0.08))
        ]

    def build(self, input_shape):
        """Build the hinge sublayers for the given input shape."""
        for layer in (self._pwl_k0_dw, *self._pwl_shift_dws, *self._pwl_k_dws):
            if not layer.built:
                layer.build(input_shape)
        super().build(input_shape)

    def call(self, x, training=None):
        """Apply the hinge sum to a 4-D tensor [B, H, W, C]."""
        branches = []
        branch = self._quantized_call(self._pwl_k0_dw, x)
        branches.append(self._quantized_activation(self._pwl_k0_dw.name, branch))
        for shift_dw, k_dw in zip(self._pwl_shift_dws, self._pwl_k_dws, strict=True):
            shifted = self._quantized_call(shift_dw, x)
            relu = self._quantized_activation(f"{shift_dw.name}_relu", tf.nn.relu(shifted))
            branch = self._quantized_call(k_dw, relu)
            branches.append(self._quantized_activation(k_dw.name, branch))
        y = branches[0]
        for j, b in enumerate(branches[1:], start=1):
            name = f"{self.name}_pwl_add_{j}"
            y = self._quantized_activation(name, tf.add(y, b, name=name))
        return y

    def set_quantization_hook(self, hook) -> None:
        """Install or remove a training-only internal quantization hook."""
        self._quantization_hook = hook

    def _quantized_call(self, layer, inputs):
        """Call a kernel layer through the QAT hook when one is installed."""
        if self._quantization_hook is None:
            return layer(inputs)
        return self._quantization_hook.kernel(layer, inputs)

    def _quantized_activation(self, name: str, inputs):
        """Mark an internal tensor as an INT8 activation boundary for QAT."""
        if self._quantization_hook is None:
            return inputs
        return self._quantization_hook.activation(name, inputs)

    def compute_output_shape(self, input_shape):
        """Output shape is identical to input shape."""
        return input_shape

    def get_config(self):
        """Return a serializable configuration dict."""
        cfg = super().get_config()
        cfg.update({"channels": self.channels})
        return cfg
