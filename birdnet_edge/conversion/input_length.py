"""A trained model at another input length, and as one file for every input length.

The weights fit every length; ``birdnet_edge.models.any_length`` has the rule how a feature map is pooled. An INT8 model
has one length, because its graph is static and calibrated: :func:`fixed_length_model` gives the Keras model that is
converted. The float exports, FP16 TFLite and ONNX, take any length: :func:`any_length_model` and
:func:`convert_any_length`.
"""

from __future__ import annotations

import tensorflow as tf

from birdnet_edge.models.any_length import MapGeometry, StretchPooling, stretch_frames


class ExportedStretchPooling(StretchPooling):
    """:class:`StretchPooling` with a matrix product for its einsum, which the ONNX exporter converts wrongly."""

    def call(self, x):
        """Average over the bands, then over every stretch of the time axis."""
        pooled = tf.matmul(self.frame_weights(tf.shape(x)[2])[None], tf.reduce_mean(x, axis=1))
        return tf.reshape(pooled, [-1, x.shape[-1]])


class FixedStretchPooling(tf.keras.layers.Layer):
    """:class:`StretchPooling` for one input whose length is known: a plain mean per stretch, ``[stretches, C]``.

    Args:
        starts: First feature-map frame of each stretch.
        size: Frames of a stretch.
    """

    def __init__(self, starts: list[int], size: int, **kwargs):
        super().__init__(**kwargs)
        self.starts, self.size = [int(s) for s in starts], int(size)

    def call(self, x):
        """Average over the bands and the frames of every stretch."""
        return tf.concat([tf.reduce_mean(x[:, :, s : s + self.size], axis=[1, 2]) for s in self.starts], axis=0)

    def compute_output_shape(self, input_shape):
        """One row per stretch of the one input."""
        return (len(self.starts), input_shape[-1])

    def get_config(self):
        """Return a serializable configuration dict."""
        return {**super().get_config(), "starts": self.starts, "size": self.size}


class StretchMaximum(tf.keras.layers.Layer):
    """Scores ``[stretches, classes]`` of one input to ``[1, classes]``: the best stretch of each class."""

    def call(self, scores):
        """Maximum over the stretches."""
        return tf.reduce_max(scores, axis=0, keepdims=True)

    def compute_output_shape(self, input_shape):
        """One row."""
        return (1, input_shape[-1])


class PeakNormalization(tf.keras.layers.Layer):
    """``birdnet_edge.audio.io.peak_normalize`` for ``[B, samples, 1]``, inside the model."""

    def call(self, audio):
        """Divide every input by its peak."""
        return audio / (tf.reduce_max(tf.abs(audio), axis=1, keepdims=True) + 1e-6)


class StretchStarts(tf.keras.layers.Layer):
    """First sample of every stretch of an input: ``MapGeometry.stretch_starts`` inside the model, in samples."""

    def __init__(self, geometry: MapGeometry, **kwargs):
        super().__init__(**kwargs)
        self.geometry = geometry

    def call(self, audio, feature_map):
        """One value per stretch."""
        g, f = self.geometry, self.geometry.frontend
        first, _ = stretch_frames(tf.shape(feature_map)[2], g.stretch, g.step, g.one_mean)
        latest = tf.maximum(tf.shape(audio)[1] - f.chunk_samples, 0)
        return tf.minimum(f.group_start(first, g.reduction), latest)

    def compute_output_spec(self, audio, feature_map):
        """The number of stretches depends on the input length."""
        return tf.keras.KerasTensor((None,), dtype="int32")


def copy_onto(model: tf.keras.Model, audio, replaced: dict[str, tf.keras.layers.Layer] | None = None) -> tuple:
    """Copies of the layers of ``model``, with its weights, applied to ``audio``.

    ``replaced`` has the layers to take instead of a copy, by the name of the layer; they keep their own weights.

    Returns:
        The feature map in front of the pooling, and the output of the last layer. The copies have one graph each,
        which the split of the frontend and of the head read.
    """
    tensors, weights, replaced = {id(model.inputs[0]): audio}, [], replaced or {}
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        inputs = [tensors[id(t)] for t in layer._inbound_nodes[0].input_tensors]  # noqa: SLF001
        copy = replaced.get(layer.name) or layer.__class__.from_config(layer.get_config())
        tensors[id(layer.output)] = copy(inputs if len(inputs) > 1 else inputs[0])
        if layer.weights and layer.name not in replaced:
            weights.append((copy, layer.get_weights()))
    for copy, values in weights:
        copy.set_weights(values)
    return tensors[id(model.get_layer("gap").input)], tensors[id(model.outputs[0])]


def fixed_length_model(model: tf.keras.Model, seconds: float) -> tf.keras.Model:
    """``model`` for inputs of ``seconds``, with copies of its layers; ``model`` itself at its own length.

    Up to ``ONE_MEAN_UP_TO_S`` it has the layers of ``model``. Above, it takes one input at a time, and its scores are
    the maximum over the stretches.

    Raises:
        ValueError: The model has no equivalent at other lengths, or the length is too short for one frame of the
            feature map.
    """
    frontend = model.get_layer("audio_frontend")
    samples = int(frontend.input_rate * seconds)
    if samples == model.inputs[0].shape[1]:
        return model
    geometry = MapGeometry.of(model)
    width = geometry.frames(samples)
    if width < 1:
        raise ValueError(f"An input length of {seconds:g} s is too short for the model")
    if width <= geometry.one_mean:
        audio = tf.keras.Input((samples, 1), name="audio")
        return tf.keras.Model(audio, copy_onto(model, audio)[1], name=model.name)
    starts, size = stretch_frames(width, geometry.stretch, geometry.step, geometry.one_mean)
    audio = tf.keras.Input(batch_shape=(1, samples, 1), name="audio")
    pooling = FixedStretchPooling(starts.numpy().tolist(), int(size), name="gap")
    _, scores = copy_onto(model, audio, {"gap": pooling})
    return tf.keras.Model(audio, StretchMaximum(name="stretch_maximum")(scores), name=model.name)


def any_length_model(model: tf.keras.Model, batch: int | None = None) -> tf.keras.Model:
    """``model`` for inputs of any length, with the peak normalization inside.

    Args:
        model: The trained model.
        batch: 1 for a model that takes one input at a time and also returns the scores of every stretch
            ``[stretches, classes]`` and the first sample of every stretch. None for a model with the scores
            ``[B, classes]`` alone.
    """
    geometry = MapGeometry.of(model)
    audio = tf.keras.Input(batch_shape=(batch, None, 1), name="audio")
    pooling = ExportedStretchPooling(geometry.stretch, geometry.step, geometry.one_mean)
    feature_map, rows = copy_onto(model, PeakNormalization(name="peak_normalization")(audio), {"gap": pooling})
    if batch == 1:
        starts = StretchStarts(geometry, name="stretch_starts")(audio, feature_map)
        return tf.keras.Model(audio, [StretchMaximum(name="stretch_maximum")(rows), rows, starts], name=model.name)
    by_input = tf.keras.layers.Lambda(lambda v: tf.reshape(v[0], [tf.shape(v[1])[0], -1, v[0].shape[-1]]))
    return tf.keras.Model(audio, tf.keras.layers.GlobalMaxPooling1D()(by_input([rows, audio])), name=model.name)


def convert_fp16(model: tf.keras.Model) -> bytes:
    """An FP16 TFLite model with the input and the output of ``model``: the FP16 file of a hybrid model."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    return bytes(converter.convert())


# Outputs of the any-length TFLite file, in this order.
OUTPUTS = ("scores", "stretch_scores", "stretch_starts")


def convert_any_length(model: tf.keras.Model) -> bytes:
    """An FP16 TFLite model for inputs ``[1, samples, 1]`` of any length, with the outputs ``OUTPUTS``."""
    from tensorflow.lite.tools import flatbuffer_utils

    network = any_length_model(model, batch=1)

    @tf.function(input_signature=[tf.TensorSpec([1, None, 1], tf.float32, name="audio")])
    def serve(audio):
        return dict(zip(OUTPUTS, network(audio, training=False), strict=True))

    converter = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    flat = flatbuffer_utils.read_model_from_bytearray(bytearray(converter.convert()))
    graph = flat.subgraphs[0]
    for index, name in zip(graph.outputs, OUTPUTS, strict=True):
        graph.tensors[index].name = name.encode()
    return bytes(flatbuffer_utils.convert_object_to_bytearray(flat))
