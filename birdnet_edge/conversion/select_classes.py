"""Cut a converted model down to part of its classes.

The outputs are independent, so the rows of the final layer that belong to the kept classes are a complete model for
them. The INT8 values, the scales and with them every kept score stay exactly the same.
"""

from __future__ import annotations

import numpy as np


def select_outputs(tflite_model: bytes, keep: np.ndarray) -> bytes:
    """Keep the outputs ``keep`` (indices, in the new order) of an INT8 model that ends in a dense logit layer.

    Works on a whole model and on the classifier half of a split one, with one output step or one per class.

    Raises:
        ValueError: The model does not end in FULLY_CONNECTED, DEQUANTIZE and an optional MUL, or ``keep`` is empty,
            repeats an index or is out of range.
    """
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model_from_bytearray(bytearray(tflite_model))
    graph = model.subgraphs[0]
    builtin = schema.BuiltinOperator

    def code(op):
        entry = model.operatorCodes[op.opcodeIndex]
        return max(entry.builtinCode, entry.deprecatedBuiltinCode)

    tail = 3 if code(graph.operators[-1]) == builtin.MUL else 2
    ops = graph.operators[-tail:]
    if [code(op) for op in ops[:2]] != [builtin.FULLY_CONNECTED, builtin.DEQUANTIZE]:
        raise ValueError("Selecting classes needs an INT8 model that ends in a dense logit layer")
    dense = ops[0]
    classes = int(graph.tensors[dense.inputs[1]].shape[0])
    keep = np.asarray(keep, np.int64)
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
        if data is not None and len(data):
            dtype = {schema.TensorType.INT8: np.int8, schema.TensorType.INT32: np.int32}.get(tensor.type, np.float32)
            values = np.frombuffer(np.asarray(data, np.uint8).tobytes(), dtype).reshape(tensor.shape)
            buffer = schema.BufferT()
            buffer.data = np.frombuffer(np.take(values, keep, axis=axis).tobytes(), np.uint8)
            model.buffers[tensor.buffer] = buffer
        tensor.shape = np.asarray(tensor.shape).copy()
        tensor.shape[axis] = keep.size
        if tensor.shapeSignature is not None and len(tensor.shapeSignature):
            tensor.shapeSignature = np.asarray(tensor.shapeSignature).copy()
            tensor.shapeSignature[axis] = keep.size

    cut(dense.inputs[1], 0)
    if len(dense.inputs) > 2 and dense.inputs[2] >= 0:
        cut(dense.inputs[2], 0)
    for index in {int(i) for op in ops[1:] for i in (*op.inputs, *op.outputs)}:
        cut(index, 1)
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model))
