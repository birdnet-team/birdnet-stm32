"""A trained model for input at another sampling rate, and one FP16 file for several rates.

:func:`at_sampling_rate` resamples the filters of the frontend (``birdnet_edge.models.sampling_rate``); every other
layer keeps its weights. A file for several rates has one TFLite signature per rate, and the weights behind the filters
once.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from birdnet_edge.conversion.input_length import OUTPUTS, convert_any_length, copy_onto
from birdnet_edge.detection import signature_name
from birdnet_edge.models.sampling_rate import resampled_frontend

# The signatures of an FP16 file, for a model trained at one of these rates.
SAMPLING_RATES = (16_000, 22_050, 24_000, 32_000, 44_100, 48_000)


def at_sampling_rate(model: tf.keras.Model, sample_rate: int) -> tf.keras.Model:
    """``model`` for input at ``sample_rate``, with copies of its layers; ``model`` itself at its own rate.

    The scores are those of ``model`` on the input resampled with ``audio.io.fast_resample`` and not normalized again:
    sound above half the trained rate still counts in the peak of the input.

    Raises:
        ValueError: The rate has no frames that match those of the model.
    """
    frontend = model.get_layer("audio_frontend")
    if sample_rate == frontend.input_rate:
        return model
    resampled = resampled_frontend(frontend, sample_rate)
    audio = tf.keras.Input((resampled.chunk_samples, 1), name=model.inputs[0].name)
    return tf.keras.Model(audio, copy_onto(model, audio, {frontend.name: resampled})[1], name=model.name)


def convert_sampling_rates(model: tf.keras.Model, rates: tuple[int, ...] = SAMPLING_RATES) -> bytes:
    """An any-length FP16 TFLite model with one signature per rate, named by ``detection.signature_name``.

    A plain call of the interpreter runs the rate of ``model``, which has to be one of ``rates``: that part of the file
    is what ``convert_any_length`` gives.
    """
    own = model.get_layer("audio_frontend").input_rate
    ordered = [own, *(rate for rate in rates if rate != own)]
    return merge_signatures({rate: convert_any_length(at_sampling_rate(model, rate)) for rate in ordered})


def merge_signatures(files: dict[int, bytes]) -> bytes:
    """Join any-length TFLite models into one file, a signature for each. Equal weights are stored once.

    Args:
        files: The model per sampling rate; the first one is what a plain call of the interpreter runs.
    """
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite.tools import flatbuffer_utils

    def content(model, tensor):
        """What makes a stored tensor equal to another one; None for a tensor without data."""
        data = model.buffers[tensor.buffer].data
        if data is None or not len(data):
            return None
        return np.asarray(data, np.uint8).tobytes(), tuple(tensor.shape), tensor.type

    models = {rate: flatbuffer_utils.read_model_from_bytearray(bytearray(data)) for rate, data in files.items()}
    merged = next(iter(models.values()))
    held: dict[tuple, int] = {}  # content of a tensor -> its buffer
    for tensor in merged.subgraphs[0].tensors:
        if (key := content(merged, tensor)) is not None:
            held.setdefault(key, tensor.buffer)
    codes = [(c.builtinCode, c.deprecatedBuiltinCode, c.customCode, c.version) for c in merged.operatorCodes]
    merged.signatureDefs = []
    for rate, model in models.items():
        (graph,) = model.subgraphs
        if model is not merged:
            for tensor in graph.tensors:
                key = content(model, tensor)
                if key is not None and key not in held:
                    held[key] = len(merged.buffers)
                    merged.buffers.append(model.buffers[tensor.buffer])
                tensor.buffer = 0 if key is None else held[key]  # 0 is the empty buffer
            for operator in graph.operators:
                entry = model.operatorCodes[operator.opcodeIndex]
                code = (entry.builtinCode, entry.deprecatedBuiltinCode, entry.customCode, entry.version)
                if code not in codes:
                    codes.append(code)
                    merged.operatorCodes.append(entry)
                operator.opcodeIndex = codes.index(code)
            merged.subgraphs.append(graph)
        graph.name = signature_name(rate).encode()
        signature = schema.SignatureDefT()
        signature.signatureKey, signature.subgraphIndex = graph.name, len(merged.signatureDefs)
        signature.inputs, signature.outputs = (
            [_named(schema, name, index) for name, index in zip(names, tensors, strict=True)]
            for names, tensors in ((("audio",), graph.inputs), (OUTPUTS, graph.outputs))
        )
        merged.signatureDefs.append(signature)
    return bytes(flatbuffer_utils.convert_object_to_bytearray(merged))


def _named(schema, name: str, index: int):
    """An input or output of a signature."""
    entry = schema.TensorMapT()
    entry.name, entry.tensorIndex = name.encode(), int(index)
    return entry
