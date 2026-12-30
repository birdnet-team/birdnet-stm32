"""The trained network on inputs of any length.

The frontend and the backbone are convolutional, so their weights fit every input length. Only the pooling depends on
it. Up to ``ONE_MEAN_UP_TO_S`` seconds the embedding is the mean over the whole feature map. A longer input is pooled
over stretches as long as the model's chunk, every half chunk, with the last one aligned to the end; each stretch gives
an embedding and a score vector. One mean over a long input would dilute a single call. ``stretch_frames`` places the
stretches, for the pooling and for the targets.
"""

from __future__ import annotations

import tensorflow as tf

from birdnet_edge.models.frontend import AudioFrontendLayer

ONE_MEAN_UP_TO_S = 3.0
# The last stretch replaces the one before it when they start fewer map frames apart than this.
MIN_LAST_STEP = 4


def stretch_frames(width, stretch: int, step: int, one_mean: int) -> tuple[tf.Tensor, tf.Tensor]:
    """The stretches of a feature map of ``width`` frames: the first frame of each, and their size in frames.

    A map of up to ``one_mean`` frames is one stretch. A wider one has stretches of ``stretch`` frames every ``step``
    frames, the last one aligned to the end of the map.
    """
    long = width > one_mean
    last = tf.where(long, width - stretch, 0)
    regular = tf.where(long, (tf.maximum(last - MIN_LAST_STEP, 0)) // step + 1, 0)  # stretches before the last one
    index = tf.range(regular + 1)
    return tf.where(index < regular, index * step, last), tf.where(long, stretch, width)


class MapGeometry:
    """Feature-map frames of an input, and the stretches they are pooled over, for one model.

    Args:
        frontend: The model's audio frontend.
        map_frames: Time frames of the feature map in front of the pooling, at the chunk length.

    Raises:
        ValueError: The chunk length gives other frames through the any-length path than through the model.
    """

    def __init__(self, frontend: AudioFrontendLayer, map_frames: int):
        self.frontend = frontend
        self.stretch = int(map_frames)
        self.step = max(1, self.stretch // 2)
        self.reduction = frontend.spec_width // self.stretch
        chunk = int(frontend.sample_rate * frontend.chunk_duration)
        if frontend.frames_at(chunk) != frontend.spec_width or self.reduction * self.stretch != frontend.spec_width:
            raise ValueError(
                f"{frontend.spec_width} frames do not fill a chunk of {frontend.chunk_duration:g} s in whole feature-map "
                "frames, so the model has no equivalent at other input lengths (448 frames fill 2.5 s at 24 kHz)"
            )
        self.one_mean = max(self.stretch, self.frames(int(frontend.sample_rate * ONE_MEAN_UP_TO_S)))

    @classmethod
    def of(cls, model: tf.keras.Model) -> MapGeometry:
        """The geometry of a model built by ``build_model`` (or of a training wrapper around one)."""
        return cls(model.get_layer("audio_frontend"), model.get_layer("gap").input.shape[2])

    def frames(self, samples: int) -> int:
        """Feature-map frames of an input of ``samples`` samples."""
        return self.frontend.frames_at(samples) // self.reduction

    def stretch_starts(self, samples: int) -> list[float]:
        """Start of every stretch in an input of ``samples`` samples, in seconds; ``[0.0]`` for one mean over all.

        A stretch covers one chunk of audio from there.
        """
        width = self.frames(samples)
        if width <= self.one_mean:
            return [0.0]
        starts = stretch_frames(width, self.stretch, self.step, self.one_mean)[0].numpy().tolist()
        rate = self.frontend.sample_rate
        frame = self.reduction * self.frontend.geom.hop / rate
        latest = samples / rate - self.frontend.chunk_duration
        return [min(f * frame, latest) for f in starts]


class StretchPooling(tf.keras.layers.Layer):
    """Feature map ``[B, F, W, C]`` to the mean over each stretch, ``[B * stretches, C]``, in float32.

    Args:
        stretch: Frames of one stretch.
        step: Frames between the starts of two stretches.
        one_mean: Widest map that is pooled as a whole.
    """

    def __init__(self, stretch: int, step: int, one_mean: int, name: str = "stretch_pooling", **kwargs):
        super().__init__(name=name, dtype="float32", **kwargs)
        self.stretch, self.step, self.one_mean = int(stretch), int(step), int(one_mean)

    def frame_weights(self, width):
        """The share of every frame in every stretch, ``[stretches, width]``."""
        starts, size = stretch_frames(width, self.stretch, self.step, self.one_mean)
        frame = tf.range(width)[None, :]
        inside = tf.cast((frame >= starts[:, None]) & (frame < starts[:, None] + size), tf.float32)
        return inside / tf.cast(size, tf.float32)

    def call(self, x):
        """Average over the bands, then over every stretch of the time axis."""
        pooled = tf.einsum("sw,bwc->bsc", self.frame_weights(tf.shape(x)[2]), tf.reduce_mean(x, axis=1))
        return tf.reshape(pooled, [-1, x.shape[-1]])

    def compute_output_shape(self, input_shape):
        """The number of rows depends on the input length."""
        return (None, input_shape[-1])

    def get_config(self):
        """Return a serializable configuration dict."""
        return {**super().get_config(), "stretch": self.stretch, "step": self.step, "one_mean": self.one_mean}


def any_length_network(model: tf.keras.Model) -> tf.keras.Model:
    """``model`` on ``[B, samples, 1]`` with any number of samples, sharing its layers and weights.

    Returns:
        A model with the outputs ``(scores [B * stretches, classes], embeddings [B * stretches, channels])``, the
        stretches of one input in consecutive rows. At the chunk length both equal those of ``model``.
    """
    geometry = MapGeometry.of(model)
    frontend, gap = geometry.frontend, model.get_layer("gap")
    audio = tf.keras.Input((None, 1), name="audio")
    new = {id(frontend.output): frontend(audio)}
    layers = model.layers
    for layer in layers[layers.index(frontend) + 1 : layers.index(gap)]:
        inputs = [new[id(t)] for t in layer._inbound_nodes[0].input_tensors]  # noqa: SLF001
        new[id(layer.output)] = layer(inputs if len(inputs) > 1 else inputs[0])
    embedding = StretchPooling(geometry.stretch, geometry.step, geometry.one_mean)(new[id(gap.input)])
    scores = model.get_layer("pred")(model.get_layer("dropout")(embedding))
    return tf.keras.Model(audio, [scores, embedding], name="any_length")
