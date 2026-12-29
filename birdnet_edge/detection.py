"""Run a converted model on audio: windows, model input, inference, scores.

Needs NumPy, SciPy, SoundFile and a TensorFlow Lite runtime, not TensorFlow. The steps are those of
``reference/birdnet_edge_reference.py``; ``tests/test_detect.py`` compares the two.
"""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from birdnet_edge.audio.io import chunk_start_samples, fast_resample, peak_normalize
from birdnet_edge.training.config import ModelConfig

RUNTIMES = ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite.python.interpreter")
PRECISIONS = ("INT8", "FP16", "FP32")


def load_runtime():
    """The first installed TensorFlow Lite runtime of ``RUNTIMES``, as a module with ``Interpreter``.

    Raises:
        RuntimeError: None of them is installed.
    """
    for name in RUNTIMES:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise RuntimeError("no TensorFlow Lite runtime found; install one with: pip install ai-edge-litert")


@dataclass(frozen=True)
class ModelFiles:
    """The three files that describe one model."""

    model: Path
    config: Path
    labels: Path


def _sibling(model: Path, suffix: str) -> Path:
    """The file next to ``model`` that has its basename, with or without the precision token, and ``suffix``."""
    names = dict.fromkeys(
        model.stem.removesuffix(token) + suffix for token in ("", "_quantized", *(f"_{p}" for p in PRECISIONS))
    )
    for name in names:
        if (path := model.with_name(name)).is_file():
            return path
    raise FileNotFoundError(f"no {' or '.join(names)} next to {model}")


def _bundle_model(folder: Path, precision: str) -> Path:
    """The model file of ``precision`` in a bundle folder; ``auto`` is FP16 when the bundle has it, else INT8."""
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    wanted = ("FP16", "INT8") if precision == "auto" else (precision.upper(),)
    for token in wanted:
        found = sorted(folder.glob(f"*_{token}.tflite"))
        if len(found) > 1:
            raise ValueError(f"{folder} holds {len(found)} {token} models; pass one of them with --model_path")
        if found:
            return found[0]
    held = [token for token in PRECISIONS if any(folder.glob(f"*_{token}.tflite"))]
    nested = sorted({p.parent.name for token in wanted for p in folder.glob(f"*/*_{token}.tflite")})
    hint = f"; it has {', '.join(held)}" if held else ""
    if nested and not held:
        hint = f"; these folders in it have one: {', '.join(nested)}"
    raise FileNotFoundError(f"no {' or '.join(f'*_{token}.tflite' for token in wanted)} in {folder}{hint}")


def find_model(
    bundle: str | Path | None = None,
    model: str | Path | None = None,
    config: str | Path | None = None,
    labels: str | Path | None = None,
    precision: str = "auto",
) -> ModelFiles:
    """Resolve the model files from a bundle folder or from paths; ``model`` wins over ``bundle``.

    ``config`` and ``labels`` default to the files next to the model that share its basename.
    ``precision`` (``int8``, ``fp16``, ``fp32`` or ``auto``) picks the bundle's model file; ``auto``
    is FP16 when the bundle has it, else INT8.

    Raises:
        FileNotFoundError: A file is missing.
        ValueError: The folder holds several models of that precision, or neither ``bundle`` nor ``model`` is given.
    """
    if model is None:
        if bundle is None:
            raise ValueError("pass a bundle folder or a model")
        model = _bundle_model(Path(bundle), precision)
    model = Path(model)
    if not model.is_file():
        raise FileNotFoundError(f"{model} does not exist")
    files = ModelFiles(
        model,
        Path(config) if config else _sibling(model, "_model_config.json"),
        Path(labels) if labels else _sibling(model, "_labels.txt"),
    )
    for path in (files.config, files.labels):
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist")
    return files


def split_label(label: str) -> tuple[str, str]:
    """Scientific and common name of a label.

    Labels read ``<scientific>_<common>``; a label without that form is returned as the common name.
    """
    first, _, rest = label.partition("_")
    if rest and (" " in label or first == rest):
        return first, rest
    return "", label.replace("_", " ")


def audio_blocks(path: str | Path, sample_rate: int, seconds: float = 60.0) -> Iterator[np.ndarray]:
    """Read a file as mono float32 at ``sample_rate``, about ``seconds`` at a time: channels averaged, polyphase
    resampling. The blocks joined are the file resampled in one piece.
    """
    with sf.SoundFile(str(path)) as f:
        common = gcd(f.samplerate, sample_rate)
        up, down = sample_rate // common, f.samplerate // common
        # Whole multiples of ``down`` keep the resampler's phase. Its filter reaches 10 * max(up, down) / up samples
        # to each side, so that many are read around a block and their output is dropped.
        size = down * max(1, round(f.samplerate * seconds / down))
        margin = 0 if up == down else down * -(-(10 * max(up, down) // up + 1) // down)
        held, before = np.zeros(0, np.float32), 0  # samples not yet put out, after ``before`` samples of context
        while True:
            new = f.read(size + margin - (len(held) - before), dtype="float32", always_2d=True)
            held = np.concatenate([held, new.mean(axis=1)]) if len(new) else held
            last = len(held) - before < size + margin
            end = None if last else (before + size) * up // down
            block = fast_resample(held, f.samplerate, sample_rate)[before * up // down : end]
            if len(block):
                yield block
            if last:
                return
            keep = before + size - margin
            held, before = held[max(0, keep) :], min(margin, before + size)


def read_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    """A whole file from :func:`audio_blocks`."""
    return np.concatenate([np.zeros(0, np.float32), *audio_blocks(path, sample_rate)])


@dataclass(frozen=True)
class Detection:
    """One class above the threshold in one window; times in seconds."""

    start: float
    end: float
    scientific_name: str
    common_name: str
    score: float


class Detector:
    """A converted model, ready to score audio.

    Args:
        files: Model, config and labels, from :func:`find_model`.
        threads: Interpreter threads.

    Raises:
        ValueError: The config describes a model this version does not build, or the labels do not match its outputs.
        RuntimeError: No TensorFlow Lite runtime is installed.
    """

    def __init__(self, files: ModelFiles, threads: int = 1):
        self.config = ModelConfig.load(files.config)
        lines = files.labels.read_text(encoding="utf-8").splitlines()
        self.labels = [line.strip() for line in lines if line.strip()]
        self.sample_rate = int(self.config.sample_rate)
        self.window = float(self.config.chunk_duration)
        self.window_samples = int(self.sample_rate * self.window)
        self._interpreter = _allocated_interpreter(files.model, threads)
        self._input = self._interpreter.get_input_details()[0]["index"]
        output = self._interpreter.get_output_details()[0]
        self._output = output["index"]
        if output["shape"][-1] != len(self.labels):
            raise ValueError(f"{files.labels} has {len(self.labels)} labels, the model {output['shape'][-1]} outputs")

    def model_input(self, window: np.ndarray) -> np.ndarray:
        """One window as the model's input tensor, without the batch axis."""
        return peak_normalize(window)[:, None].astype(np.float32)

    def score_window(self, window: np.ndarray) -> np.ndarray:
        """Probability of every class in one window of ``window_samples`` samples."""
        self._interpreter.set_tensor(self._input, self.model_input(window)[None])
        self._interpreter.invoke()
        output = self._interpreter.get_tensor(self._output)[0]
        if self.config.output_activation == "logit":
            return np.asarray(1.0 / (1.0 + np.exp(-output.astype(np.float64))), dtype=np.float32)
        return np.asarray(output, dtype=np.float32)

    def score(
        self, audio: np.ndarray | Iterable[np.ndarray], overlap: float | None = None
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield the start sample and the scores of every window of a recording.

        Args:
            audio: Mono float32 at ``sample_rate``, whole or in blocks (:func:`audio_blocks`).
            overlap: Overlap of the windows in seconds; default: half a window.
        """
        size, windows = self.window_samples, (self.sample_rate, self.window, overlap)
        if overlap is None:
            windows = (self.sample_rate, self.window, self.window / 2)
        step = int(chunk_start_samples(3 * size, *windows)[1])
        held, first, start = np.zeros(0, np.float32), 0, 0  # samples from ``first`` on; the next window's start
        for block in [audio] if isinstance(audio, np.ndarray) else audio:
            held = np.concatenate([held, block])
            end = first + len(held)
            while start + size <= end:
                yield start, self.score_window(held[start - first : start - first + size])
                start += step
            drop = max(0, min(start, end - size) - first)  # the last window ends with the recording
            held, first = held[drop:], first + drop
        for tail in chunk_start_samples(first + len(held), *windows)[start // step :]:
            window = held[tail - first : tail - first + size]
            yield int(tail), self.score_window(np.pad(window, (0, size - len(window))))

    def detections(
        self, scores: np.ndarray, start: float, end: float, threshold: float = 0.5, top_k: int | None = None
    ) -> list[Detection]:
        """The classes of one window at or above ``threshold``, best first, at most ``top_k``."""
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            Detection(start, end, *split_label(self.labels[i]), float(scores[i]))
            for i in order
            if scores[i] >= threshold
        ]


def _allocated_interpreter(model: Path, threads: int):
    """An interpreter with its tensors allocated, on the built-in kernels when XNNPACK refuses the graph."""
    runtime = load_runtime()
    interpreter = runtime.Interpreter(model_path=str(model), num_threads=threads)
    try:
        interpreter.allocate_tensors()
        return interpreter
    except RuntimeError as exc:
        if "XNNPACK" not in str(exc):
            raise
    warnings.warn(f"XNNPACK cannot run {model.name}; using the built-in kernels", RuntimeWarning, stacklevel=3)
    kernels = runtime.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    interpreter = runtime.Interpreter(model_path=str(model), num_threads=threads, experimental_op_resolver_type=kernels)
    interpreter.allocate_tensors()
    return interpreter
