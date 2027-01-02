"""Cut a converted model down to part of its classes.

The outputs are independent, so the rows of the final layer that belong to the kept classes are a complete model for
them. The stored weights, the scales and with them every kept score stay exactly the same.
"""

from __future__ import annotations

import numpy as np


def select_outputs(tflite_model: bytes, keep: np.ndarray) -> bytes:
    """Keep the outputs ``keep`` (indices, in the new order) of a TFLite model that ends in a dense layer.

    Works on INT8 models of every input length, with one output step or one per class, on the classifier half of a
    split one, and on the any-length FP16 model with all its sampling rates. After the dense layer they may only have
    operations that treat every class alike: the maximum over the stretches of a long input, a dequantization, a
    scaling per class, a sigmoid.

    Raises:
        ValueError: The model does not end that way, or ``keep`` is empty, repeats an index or is out of range.
    """
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model_from_bytearray(bytearray(tflite_model))
    builtin = schema.BuiltinOperator

    def code(op):
        entry = model.operatorCodes[op.opcodeIndex]
        return max(entry.builtinCode, entry.deprecatedBuiltinCode)

    types = schema.TensorType
    dtypes = {types.INT8: np.int8, types.INT32: np.int32, types.FLOAT16: np.float16, types.FLOAT32: np.float32}
    keep = np.asarray(keep, np.int64)
    cut_buffers: set[int] = set()  # the sampling rates share the weights of the dense layer

    def select(graph) -> None:
        dense_at = max((i for i, op in enumerate(graph.operators) if code(op) == builtin.FULLY_CONNECTED), default=None)
        refused = ValueError("Selecting classes needs a model that ends in a dense layer with one output per class")
        if dense_at is None:
            raise refused
        dense = graph.operators[dense_at]
        per_class = {int(dense.outputs[0])}  # tensors with one column per class
        for op in graph.operators[dense_at + 1 :]:
            if not per_class & {int(i) for i in op.inputs}:
                continue  # the starts of the stretches
            if code(op) not in (builtin.REDUCE_MAX, builtin.DEQUANTIZE, builtin.MUL, builtin.LOGISTIC):
                raise refused
            per_class |= {int(i) for i in op.outputs}
            if code(op) == builtin.MUL:
                per_class |= {int(i) for i in op.inputs}
        if int(graph.outputs[0]) not in per_class:
            raise refused
        classes = int(graph.tensors[dense.inputs[1]].shape[0])
        if keep.size == 0 or len(np.unique(keep)) != keep.size or keep.min() < 0 or keep.max() >= classes:
            raise ValueError(f"The kept outputs must be distinct indices below {classes}")

        def cut(index: int, axis: int) -> None:
            """Keep the classes of tensor ``index`` along ``axis``: its data, its scales and its shape."""
            tensor = graph.tensors[index]
            q = tensor.quantization
            if q is not None and q.scale is not None and len(q.scale) == classes:
                q.scale = np.asarray(q.scale)[keep]
                q.zeroPoint = np.asarray(q.zeroPoint)[keep]
            data = model.buffers[tensor.buffer].data
            if data is not None and len(data) and tensor.buffer not in cut_buffers:
                dtype = dtypes[tensor.type]
                values = np.frombuffer(np.asarray(data, np.uint8).tobytes(), dtype).reshape(tensor.shape)
                buffer = schema.BufferT()
                buffer.data = np.frombuffer(np.take(values, keep, axis=axis).tobytes(), np.uint8)
                model.buffers[tensor.buffer] = buffer
                cut_buffers.add(tensor.buffer)
            tensor.shape = np.asarray(tensor.shape).copy()
            tensor.shape[axis] = keep.size
            if tensor.shapeSignature is not None and len(tensor.shapeSignature):
                tensor.shapeSignature = np.asarray(tensor.shapeSignature).copy()
                tensor.shapeSignature[axis] = keep.size

        # FP16 weights are stored in front of a DEQUANTIZE.
        stored = {int(op.outputs[0]): int(op.inputs[0]) for op in graph.operators if code(op) == builtin.DEQUANTIZE}
        for index in (int(i) for i in dense.inputs[1:3] if i >= 0):
            cut(index, 0)
            if index in stored:
                cut(stored[index], 0)
        for index in per_class:
            cut(index, 1)

    for graph in model.subgraphs:
        select(graph)
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model))
