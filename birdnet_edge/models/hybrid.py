"""The first layer of a hybrid model, which takes a spectrogram (``birdnet_edge.audio.hybrid``) and not the waveform.

For running and converting the released hybrid models. Training them needs release 2.6 of the repository.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from birdnet_edge.audio.hybrid import ROWS
from birdnet_edge.models.frontend import SMOOTH_TAPS, AudioFrontendLayer
from birdnet_edge.models.magnitude import MagnitudeScalingLayer


class HybridFrontend(layers.Layer):
    """Spectrogram ``[B, ROWS, spec_width, 1]`` to bands ``[B, mel_bins, spec_width, 1]``.

    The rows are mixed into bands. Then follow the normalization and the magnitude curve per band, as in
    :class:`~birdnet_edge.models.frontend.AudioFrontendLayer`.

    Args:
        mel_bins: Number of bands.
        spec_width: Number of frames.
        name: Layer name.
    """

    def __init__(self, mel_bins: int, spec_width: int, name: str = "audio_frontend", **kwargs):
        super().__init__(name=name, **kwargs)
        self.mel_bins, self.spec_width = int(mel_bins), int(spec_width)
        # The checkpoints of release 2.6 address the weights by the names of these attributes.
        self.mel_mixer = layers.Conv2D(self.mel_bins, 1, use_bias=False, name=f"{name}_mel_mixer")
        # Not applied. Its weights are in every checkpoint, and so in the fingerprint of a backbone.
        self.band_smooth = layers.DepthwiseConv2D(
            (1, SMOOTH_TAPS), padding="same", use_bias=False, name=f"{name}_band_smooth"
        )
        self.band_bn = layers.BatchNormalization(epsilon=1e-3, name=f"{name}_band_bn")
        self.band_relu = layers.ReLU(name=f"{name}_band_relu")
        self.mag_layer = MagnitudeScalingLayer(channels=self.mel_bins, name=f"{name}_mag")

    def build(self, input_shape):
        """Build the sublayers."""
        self.mel_mixer.build((None, 1, self.spec_width, ROWS))
        for layer in (self.band_smooth, self.band_bn, self.mag_layer):
            layer.build((None, 1, self.spec_width, self.mel_bins))
        super().build(input_shape)

    def call(self, inputs, training=None):
        """Mix the rows into bands and calibrate the bands."""
        y = self.mel_mixer(tf.transpose(inputs, [0, 3, 2, 1]))  # [B, 1, spec_width, rows], as the NPU takes it
        y = self.band_relu(self.band_bn(y, training=training))
        return tf.transpose(self.mag_layer(y), [0, 3, 2, 1])

    def compute_output_shape(self, input_shape):
        """Return the static output shape."""
        return (input_shape[0], self.mel_bins, self.spec_width, 1)

    def get_config(self):
        """Return a serializable configuration for model saving/loading."""
        config = super().get_config()
        return {
            **config,
            "mode": "hybrid",
            "mag_scale": "pwl",
            "mel_bins": self.mel_bins,
            "spec_width": self.spec_width,
        }

    @classmethod
    def from_config(cls, config: dict):
        """Build from a serialized config, also from one of release 2.6, which has the arguments of the other frontends."""
        kept = ("name", "trainable", "dtype", "mel_bins", "spec_width")
        return cls(**{key: config[key] for key in kept if key in config})


# Keras files the weights of a layer under its class name, and in release 2.6 one class was both frontends.
HybridFrontend.__name__ = "AudioFrontendLayer"


class SavedFrontend:
    """Loads the frontend of a checkpoint: that for the waveform or that of a hybrid model, which share a class name."""

    @classmethod
    def from_config(cls, config: dict):
        """The layer that ``config`` describes.

        Raises:
            ValueError: This version has no such layer.
        """
        hybrid = config.get("mode") == "hybrid" and config.get("mag_scale") == "pwl"
        return (HybridFrontend if hybrid else AudioFrontendLayer).from_config(config)
