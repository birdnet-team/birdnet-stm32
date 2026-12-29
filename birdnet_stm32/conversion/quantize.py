"""Post-training quantization (PTQ) conversion from Keras to TFLite.

Provides representative dataset generation and TFLite conversion with
float32 I/O and INT8 internal ops for STM32N6 NPU deployment.
"""

import os
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from birdnet_stm32.audio.io import load_audio_file, peak_normalize
from birdnet_stm32.audio.spectrogram import get_spectrogram_from_audio
from birdnet_stm32.models.frontend import normalize_frontend_name
from birdnet_stm32.models.runners import allocated_interpreter


def calibration_source(data_path_train: str, classes: list[str] | None) -> list[str]:
    """Audio files that INT8 calibration draws from: the training files of the model's classes.

    The draw from them is stratified by class folder and seeded. Calibrating on
    field recordings instead (``--calibration_dir``, 1.5 to 2.1) was measured
    twice and never helped: 1.5 Raw catalog -0.022 at flat WABAD; 2.2's N6-B0
    with a 50/50 focal + field set, WABAD bench 0.4685 -> 0.4619.
    """
    from birdnet_stm32.data.dataset import load_file_paths_from_directory

    paths, _ = load_file_paths_from_directory(data_path_train, classes=classes)
    return paths


def stratified_sample_paths(
    file_paths: list[str],
    num_samples: int,
    *,
    seed: int,
    exclude: set[str] | None = None,
) -> list[str]:
    """Select an exact, deterministic, class-balanced audio manifest."""
    excluded = exclude or set()
    grouped: dict[str, list[str]] = defaultdict(list)
    for path in sorted(set(file_paths)):
        if path not in excluded:
            grouped[os.path.basename(os.path.dirname(path))].append(path)

    rng = random.Random(seed)
    class_names = sorted(grouped)
    rng.shuffle(class_names)
    for paths in grouped.values():
        rng.shuffle(paths)

    selected: list[str] = []
    offsets = {name: 0 for name in class_names}
    while len(selected) < num_samples:
        added = False
        for name in class_names:
            offset = offsets[name]
            paths = grouped[name]
            if offset < len(paths):
                selected.append(paths[offset])
                offsets[name] = offset + 1
                added = True
                if len(selected) == num_samples:
                    break
        if not added:
            break
    return selected


def representative_data_gen(
    file_paths: list[str], cfg: dict, num_samples: int = 100, snr_threshold: float = 0.0
) -> Iterator[list[np.ndarray]]:
    """Build a representative dataset generator for TFLite PTQ calibration.

    Yields one input tensor per iteration in the exact shape expected by the model.
    Includes quiet and nuisance recordings by default because they are part of
    the deployed input distribution and every requested calibration path must
    contribute deterministically. Callers may opt into energy filtering.

    Args:
        file_paths: Audio file paths to sample from.
        cfg: Training config dict (sample_rate, num_mels, spec_width, chunk_duration,
             fft_length, audio_frontend, mag_scale).
        num_samples: Maximum number of samples to draw.
        snr_threshold: Minimum RMS energy for a chunk to be included (0 to disable).

    Yields:
        Single-element list containing the input tensor with batch dimension.
    """
    sr = int(cfg["sample_rate"])
    num_mels = int(cfg["num_mels"])
    spec_width = int(cfg["spec_width"])
    cd = float(cfg["chunk_duration"])
    n_fft = int(cfg["fft_length"])
    frontend = normalize_frontend_name(cfg["audio_frontend"])
    mag_scale = cfg.get("mag_scale", "none")
    compression = cfg.get("input_compression", "none")
    T = int(sr * cd)

    if len(file_paths) == 0:
        raise ValueError("No audio files found for representative dataset generation.")
    # The caller owns sampling.  Keeping this iterator ordered makes calibration
    # reproducible and allows conversion and diagnostics to use the exact same
    # file manifest.
    sampled_paths = file_paths[: min(num_samples, len(file_paths))]
    # Bound calibration read length to a few chunks per file: longer reads waste
    # I/O and only the centre chunk is kept downstream.
    rep_max_duration = float(cfg.get("max_duration", 0)) or max(30.0, cd * 5.0)

    for path in tqdm(sampled_paths, desc="Generating rep. dataset", unit="file", dynamic_ncols=True):
        audio_chunks = load_audio_file(path, sample_rate=sr, max_duration=rep_max_duration, chunk_duration=cd)

        # Pick center chunk to avoid silence-only calibration
        if audio_chunks.shape[0] > 1:
            middle = audio_chunks.shape[0] // 2
            audio_chunks = audio_chunks[middle : middle + 1]

        if frontend == "librosa":
            specs = [
                get_spectrogram_from_audio(
                    ch,
                    sample_rate=sr,
                    n_fft=n_fft,
                    mel_bins=num_mels,
                    spec_width=spec_width,
                    mag_scale=mag_scale,
                    compression=compression,
                )
                for ch in audio_chunks
            ]
            pool = [s for s in specs if s is not None and np.size(s) > 0]
        elif frontend == "hybrid":
            specs = [
                get_spectrogram_from_audio(
                    ch, sample_rate=sr, n_fft=n_fft, mel_bins=-1, spec_width=spec_width, compression=compression
                )
                for ch in audio_chunks
            ]
            pool = [s for s in specs if s is not None and np.size(s) > 0]
        elif frontend == "raw":
            if isinstance(audio_chunks, np.ndarray):
                pool = [audio_chunks[i] for i in range(audio_chunks.shape[0])]
            else:
                pool = list(audio_chunks)
            pool = [c for c in pool if c is not None and np.size(c) > 0]
        else:
            raise ValueError(f"Invalid audio frontend: {frontend}")

        if len(pool) == 0:
            continue

        for sample in pool:
            if frontend == "raw":
                x = sample[:T]
                if x.shape[0] < T:
                    x = np.pad(x, (0, T - x.shape[0]))
                # Skip near-silent chunks
                rms = np.sqrt(np.mean(x**2))
                if snr_threshold > 0 and rms < snr_threshold:
                    continue
                x = peak_normalize(x)
                x = x.astype(np.float32)[None, :, None]
            elif frontend == "hybrid":
                x = sample.astype(np.float32)[None, :, :, None]
                # Skip near-silent spectrograms
                if snr_threshold > 0 and np.mean(np.abs(x)) < snr_threshold:
                    continue
            else:
                x = sample.astype(np.float32)[None, :, :, None]
                # Skip near-silent spectrograms
                if snr_threshold > 0 and np.mean(np.abs(x)) < snr_threshold:
                    continue
            yield [x]


# Activation ranges are set at this percentile of each tensor's values on the
# calibration data, not at their min/max: one rare outlier otherwise stretches a
# range and coarsens the INT8 grid for every other value. Measured on 2.0 Raw over
# 61 WABAD sites, INT8 window AUPRC 0.258 -> 0.286 (float 0.302) and 20% more
# annotated calls found at 0.5, at the same size and speed; the gain is all in the
# audio frontend's tensors. p99.9 clips too far (below min/max), p99.9999 too little.
ACTIVATION_RANGE_PERCENTILE = 99.999
# The raw frontend's tensors (filterbank, band magnitudes, PWL compressor) are cut harder. Their ranges are set by
# loud focal calls while soundscape bins sit a few INT8 steps above zero (N6-B0 on WABAD windows: median level 3-12
# of 255). Measured on 2.2's N6-B0 over 61 WABAD sites, INT8 window AUPRC 0.429 -> 0.437 (float 0.465), recall @0.5
# 0.357 -> 0.368, catalog cMAP 0.7115 -> 0.7150 (float 0.7341); the backbone keeps p99.999 (p99.99 there costs).
FRONTEND_RANGE_PERCENTILE = 99.99
FRONTEND_TENSORS = "audio_frontend"
_RANGE_BINS = 8192


def range_percentile(name: str) -> float:
    """The range percentile for an activation tensor (or QAT boundary) by name."""
    return FRONTEND_RANGE_PERCENTILE if FRONTEND_TENSORS in name else ACTIVATION_RANGE_PERCENTILE


def _binnable(lo: float, hi: float) -> bool:
    """Whether ``[lo, hi]`` splits into ``_RANGE_BINS`` finite bins in float32 tensors' precision.

    A tensor that is nearly constant on the calibration data (a saturated squeeze-and-excite gate, for one)
    can have a range only a few float steps wide; numpy cannot bin it, and there is nothing to clip anyway.
    """
    edges = np.linspace(np.float32(lo), np.float32(hi), _RANGE_BINS + 1, dtype=np.float32)  # numpy's own check
    return bool(hi > lo and np.all(np.diff(edges) > 0))


def _calibrated_ranges(model_content: bytes) -> dict[int, tuple[float, float]]:
    """Tensor index -> (min, max) for every tensor the calibration gave a range."""
    from tensorflow.lite.tools import flatbuffer_utils

    flat = flatbuffer_utils.read_model_from_bytearray(bytearray(model_content))
    ranges = {}
    for index, tensor in enumerate(flat.subgraphs[0].tensors):
        q = tensor.quantization
        if q is not None and q.min is not None and q.max is not None and len(q.min) == 1:
            ranges[index] = (float(q.min[0]), float(q.max[0]))
    return ranges


def clip_activation_ranges(
    calibrated: bytes,
    samples: list[list[np.ndarray]],
    percentile: float | Callable[[str], float] = range_percentile,
) -> bytes:
    """Shrink a calibrated model's activation ranges to a percentile of the calibration values.

    ``calibrated`` is the converter's calibrate-only model, whose tensors carry the
    min/max calibration measured. Each tensor's values on ``samples`` are binned
    between that min and max, and the range is cut to the given percentile at each
    end (the low end only where it is negative); ``percentile`` is one value or a
    function of the tensor name (default ``range_percentile``). The model input and
    outputs keep min/max: clipping the outputs would flatten the top scores. Ranges
    only shrink.
    """
    from tensorflow.lite.tools import flatbuffer_utils

    ranges = _calibrated_ranges(calibrated)
    interpreter = tf.lite.Interpreter(model_content=calibrated, experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    names = {d["index"]: d["name"] for d in interpreter.get_tensor_details()}
    input_index = interpreter.get_input_details()[0]["index"]
    keep = {input_index} | {d["index"] for d in interpreter.get_output_details()}
    watch = [i for i, (lo, hi) in ranges.items() if i not in keep and _binnable(lo, hi)]
    hist = {i: np.zeros(_RANGE_BINS, np.int64) for i in watch}
    for sample in samples:
        interpreter.set_tensor(input_index, np.asarray(sample[0], np.float32))
        interpreter.invoke()
        for i in watch:
            hist[i] += np.histogram(interpreter.get_tensor(i), bins=_RANGE_BINS, range=ranges[i])[0]

    flat = flatbuffer_utils.read_model_from_bytearray(bytearray(calibrated))
    tensors = flat.subgraphs[0].tensors
    for i in watch:
        total = hist[i].sum()
        if total == 0:
            continue
        tail = (100.0 - (percentile(names[i]) if callable(percentile) else percentile)) / 100.0
        lo, hi = ranges[i]
        edges = np.linspace(lo, hi, _RANGE_BINS + 1)
        cdf = np.cumsum(hist[i]) / total
        new_hi = min(hi, float(edges[min(_RANGE_BINS, np.searchsorted(cdf, 1.0 - tail) + 1)]))
        new_lo = max(lo, float(edges[np.searchsorted(cdf, tail)])) if lo < 0 else lo
        if new_hi <= new_lo:
            continue
        tensors[i].quantization.min = np.array([new_lo], np.float32)
        tensors[i].quantization.max = np.array([new_hi], np.float32)
    return bytes(flatbuffer_utils.convert_object_to_bytearray(flat))


# XNNPACK, TFLite's default CPU delegate, ignores the zero point of an INT8
# BATCH_MATMUL's right-hand operand (TF 2.21; the built-in kernel does not): an
# activation quantized with zero point z and scale s comes out shifted by z * s per
# unit of left-hand row sum. In channel attention (softmax rows sum to 1, times v)
# that put every output of the 2.5 attention arm's three blocks 4-8 INT8 steps off,
# and its logit MSE against float at 2.5 where N6-B0 without attention has 0.3.
# Ops that only move values share their input's range, so the chain behind the
# operand is centred with it; fixed-range ops (L2 norm, softmax) are left alone.
_RANGE_PRESERVING_OPS = frozenset({"RESHAPE", "TRANSPOSE"})


def center_matmul_operands(calibrated: bytes) -> bytes:
    """Give each BATCH_MATMUL's right-hand activation a range that quantizes with zero point 0.

    The range becomes ``[-m * 128 / 127, m]``, ``m`` its largest magnitude, which
    INT8 maps to scale ``m / 127`` and zero point 0 exactly. Applied to the same
    calibrate-only model as ``clip_activation_ranges``; ranges only grow.
    """
    from tensorflow.lite.tools import flatbuffer_utils

    ranges = _calibrated_ranges(calibrated)
    interpreter = tf.lite.Interpreter(model_content=calibrated)
    ops = interpreter._get_ops_details()  # noqa: SLF001
    producer = {out: op for op in ops for out in op["outputs"]}
    flat = flatbuffer_utils.read_model_from_bytearray(bytearray(calibrated))
    tensors = flat.subgraphs[0].tensors
    for op in ops:
        if op["op_name"] != "BATCH_MATMUL":
            continue
        chain, index = [], op["inputs"][1]
        while index in ranges:
            chain.append(index)
            source = producer.get(index)
            if source is None or source["op_name"] not in _RANGE_PRESERVING_OPS:
                break
            index = source["inputs"][0]
        if not chain or (source is not None and source["op_name"] in ("L2_NORMALIZATION", "SOFTMAX")):
            continue
        m = max(max(abs(lo), abs(hi)) for lo, hi in (ranges[i] for i in chain))
        for i in chain:
            tensors[i].quantization.min = np.array([-m * 128.0 / 127.0], np.float32)
            tensors[i].quantization.max = np.array([m], np.float32)
    return bytes(flatbuffer_utils.convert_object_to_bytearray(flat))


# The output grid of a logit model with one scale per class (``scale_output_per_class``). Each class gets the range
# [-OUTPUT_LOW * top, top], ``top`` its highest training logit with some headroom, at least OUTPUT_TOP_MIN: a class that
# rarely scores high keeps fine steps there, and logits far below any threshold are the ones cut.
OUTPUT_HEADROOM = 1.1
OUTPUT_TOP_MIN = 6.0
OUTPUT_LOW = 1.5


def scale_output_per_class(tflite_model: bytes, class_logit_max: np.ndarray) -> bytes:
    """Give each class of an INT8 logit model its own output step.

    One INT8 output tensor has one step for all classes, set by the class with the widest range (0.13 logits with
    2,819 classes). The final dense layer's weight and bias scales are divided by a factor per class, and a float
    multiplication by the same factors follows the DEQUANTIZE. The integer weights and the function stay as they were.
    On 61 WABAD sites the median step falls from 0.138 to 0.082 logits and the window AUPRC rises by 0.005.

    Args:
        tflite_model: INT8 model that ends in FULLY_CONNECTED, DEQUANTIZE with a float32 logit output.
        class_logit_max: Highest logit per class on the training data.

    Raises:
        ValueError: The model does not end that way, or the number of classes differs.
    """
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model_from_bytearray(bytearray(tflite_model))
    graph = model.subgraphs[0]
    builtin = schema.BuiltinOperator

    def code(op):
        entry = model.operatorCodes[op.opcodeIndex]
        return max(entry.builtinCode, entry.deprecatedBuiltinCode)

    dense, dequantize = graph.operators[-2:]
    if (code(dense), code(dequantize)) != (builtin.FULLY_CONNECTED, builtin.DEQUANTIZE):
        raise ValueError("A scale per class needs a model that ends in FULLY_CONNECTED, DEQUANTIZE (a logit output)")
    top = np.maximum(OUTPUT_HEADROOM * np.asarray(class_logit_max, np.float64), OUTPUT_TOP_MIN)
    old_output = int(graph.outputs[0])
    if top.size != graph.tensors[old_output].shape[-1]:
        raise ValueError(f"{top.size} class ranges for {graph.tensors[old_output].shape[-1]} outputs")
    reference = float(np.median(top))
    factor = (top / reference).astype(np.float32)

    for index in (i for i in dense.inputs[1:3] if i >= 0):  # -1: a bias of zeros is left out
        q = graph.tensors[index].quantization
        q.scale = (np.asarray(q.scale, np.float32) / factor).astype(np.float32)
    step = reference * (1.0 + OUTPUT_LOW) / 255.0
    q = graph.tensors[dense.outputs[0]].quantization
    q.scale = np.array([step], np.float32)
    q.zeroPoint = np.array([round(-128 + OUTPUT_LOW * reference / step)], np.int64)

    def add_tensor(name: bytes, buffer: int) -> int:
        tensor = schema.TensorT()
        tensor.name, tensor.type, tensor.buffer = name, schema.TensorType.FLOAT32, buffer
        tensor.shape = np.array([1, top.size], np.int32)
        graph.tensors.append(tensor)
        return len(graph.tensors) - 1

    data = schema.BufferT()
    data.data = np.frombuffer(factor.tobytes(), np.uint8)
    model.buffers.append(data)
    constant = add_tensor(b"class_scale", len(model.buffers) - 1)
    output = add_tensor(b"logits", 0)
    multiply = schema.OperatorCodeT()
    multiply.builtinCode = multiply.deprecatedBuiltinCode = builtin.MUL
    multiply.version = 1
    model.operatorCodes.append(multiply)
    op = schema.OperatorT()
    op.opcodeIndex = len(model.operatorCodes) - 1
    op.inputs, op.outputs = np.array([old_output, constant], np.int32), np.array([output], np.int32)
    op.builtinOptionsType, op.builtinOptions = schema.BuiltinOptions.MulOptions, schema.MulOptionsT()
    graph.operators.append(op)
    graph.outputs = np.array([output], np.int32)
    for signature in model.signatureDefs or []:
        for entry in signature.outputs or []:
            entry.tensorIndex = output
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model))


def convert_to_tflite(
    model: tf.keras.Model,
    rep_data_gen: Callable[[], Iterable[list[np.ndarray]]],
    output_path: str,
    per_tensor: bool = False,
    class_logit_max: np.ndarray | None = None,
) -> bytes:
    """Convert a Keras model to quantized TFLite with float32 I/O and INT8 internals.

    Full INT8 post-training quantization: the converter calibrates every
    activation range on ``rep_data_gen``, the ranges are clipped to
    ``range_percentile`` of the same data (``clip_activation_ranges``),
    BATCH_MATMUL right-hand operands are centred on zero
    (``center_matmul_operands``), and the model is quantized with those ranges.

    Args:
        model: Loaded Keras model.
        rep_data_gen: Callable returning an iterable of [input_tensor] for calibration.
        output_path: Path to save the .tflite model.
        per_tensor: If True, use per-tensor instead of per-channel quantization.
        class_logit_max: Highest training logit per class; the output then has a step per class
            (``scale_output_per_class``). None keeps one step.

    Returns:
        Raw TFLite model bytes.
    """
    samples = list(rep_data_gen())
    if not samples:
        raise ValueError("The representative dataset is empty")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32
    converter.representative_dataset = lambda: iter(samples)
    converter._experimental_new_quantizer = True
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    if per_tensor:
        converter._experimental_disable_per_channel = True
        print("Using per-tensor quantization (less accurate, use only if per-channel causes issues).")

    # The debugger exposes the calibrate-only model and quantizes from an edited one.
    debugger = tf.lite.experimental.QuantizationDebugger(converter=converter, debug_dataset=lambda: iter(samples[:1]))
    calibrated = clip_activation_ranges(bytes(debugger.calibrated_model), samples)
    debugger.calibrated_model = center_matmul_operands(calibrated)
    tflite_model = bytes(debugger.get_nondebug_quantized_model())
    if class_logit_max is not None:
        tflite_model = scale_output_per_class(tflite_model, class_logit_max)

    # Verify the public float32 I/O contract; audio is still quantized internally.
    interpreter = allocated_interpreter(model_content=tflite_model)
    in_dtype = interpreter.get_input_details()[0]["dtype"]
    out_dtype = interpreter.get_output_details()[0]["dtype"]
    if in_dtype != np.float32 or out_dtype != np.float32:
        raise RuntimeError(
            f"Quantized model has non-float32 I/O (input={in_dtype}, output={out_dtype}). "
            "Audio inputs require float32 I/O with INT8 internals only."
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    return tflite_model
