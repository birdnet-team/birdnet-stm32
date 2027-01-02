"""Run a converted model on audio: windows, model input, inference, scores.

Needs NumPy, SciPy, SoundFile and a TensorFlow Lite runtime, not TensorFlow. The steps are those of
``reference/birdnet_edge_reference.py``; ``tests/test_detect.py`` compares the two.
"""

from __future__ import annotations

import importlib
import re
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from birdnet_edge.audio.hybrid import ROWS, hybrid_input
from birdnet_edge.audio.io import chunk_start_samples, fast_resample, peak_normalize
from birdnet_edge.training.config import ModelConfig

RUNTIMES = ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite.python.interpreter")
PRECISIONS = ("INT8", "FP16", "FP32")
# Input length and sampling rate in a file name, after the precision.
_ENDING = r"(_[0-9.]+s)?(_[0-9.]+kHz)?"
# The input length of a release for all platforms, and of a file that takes any length.
DEFAULT_SECONDS = 3.0
# Name of the signature for one sampling rate, in a file that takes several.
_SIGNATURE = "sample_rate_"
# Shortest input of an any-length file: the models are not trained on less.
MIN_SECONDS = 1.25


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
    """The three files that describe one model, and why :func:`find_model` took it from its bundle."""

    model: Path
    config: Path
    labels: Path
    reason: str = ""


def model_family(stem: str) -> str:
    """The basename that the files of one model share: ``stem`` without precision, input length and sampling rate.

    ``X_INT8_3s``, ``X_INT8_3s_48kHz``, ``X_FP16``, ``X_INT8`` (up to 2.6) and ``X_quantized`` give ``X``.
    """
    return re.sub(rf"_(quantized|({'|'.join(PRECISIONS)}){_ENDING})$", "", stem)


def rate_token(sample_rate: int) -> str:
    """The end of the name of a file for another sampling rate than the trained one: ``_44.1kHz``."""
    return f"_{sample_rate / 1000:g}kHz"


def signature_name(sample_rate: int) -> str:
    """The signature of a TFLite file for input at ``sample_rate``: ``sample_rate_48000``."""
    return f"{_SIGNATURE}{sample_rate}"


def sibling(model: str | Path, suffix: str) -> Path:
    """The file next to ``model`` with ``suffix`` and its own basename, or else that of its family.

    Raises:
        FileNotFoundError: Neither exists.
    """
    model = Path(model)
    names = list(dict.fromkeys(stem + suffix for stem in (model.stem, model_family(model.stem))))
    for name in names:
        if (path := model.with_name(name)).is_file():
            return path
    raise FileNotFoundError(f"no {' or '.join(names)} next to {model}")


def _file_seconds(model: Path) -> float | None:
    """The input length in a file name, None without one."""
    found = re.search(r"_([0-9.]+)s(_[0-9.]+kHz)?$", model.stem)
    return float(found[1]) if found else None


def _pick(files: list[Path], token: str, seconds: float | None) -> Path | None:
    """The file of one precision for an input length; without a length the INT8 one for 3 s, or the only one.

    A file for another sampling rate than the trained one counts only where there is no other.
    """
    files = [f for f in files if not f.stem.endswith("kHz")] or files
    chosen = files
    if token == "INT8" and seconds is not None:
        # Whether a file without a length in its name (up to 2.6) fits is only known once it is open.
        chosen = [f for f in files if _file_seconds(f) in (seconds, None)]
    elif token == "INT8":
        chosen = [f for f in files if _file_seconds(f) == DEFAULT_SECONDS] or files
    if len(chosen) > 1:
        raise ValueError(
            f"{files[0].parent} holds {len(chosen)} {token} models ({', '.join(f.name for f in chosen)}); choose one "
            "with --chunk_duration or --model_path"
        )
    return chosen[0] if chosen else None


def _bundle_model(folder: Path, precision: str, seconds: float | None) -> tuple[Path, str]:
    """The model file of a bundle folder, and why it was taken.

    ``auto`` is INT8, the default file of a release, or FP16 for an input length without an INT8 file.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    held = {
        token: sorted(p for p in folder.glob(f"*_{token}*.tflite") if re.search(rf"_{token}{_ENDING}$", p.stem))
        for token in PRECISIONS
    }
    wanted = ("INT8", "FP16") if precision == "auto" else (precision.upper(),)
    for token in wanted:
        if model := _pick(held[token], token, seconds):
            if precision != "auto":
                reason = ""
            elif token == "FP16":
                reason = "auto: FP16, the bundle has no INT8 model" + (" for this length" if seconds else "")
            else:
                reason = "auto: the INT8 model for this length" if seconds else "auto: INT8 is the default"
            return model, reason
    names = ", ".join(p.name for files in held.values() for p in files)
    nested = sorted({p.parent.name for token in wanted for p in folder.glob(f"*/*_{token}*.tflite")})
    hint = f"; it has {names}" if names else ""
    if nested and not names:
        hint = f"; these folders in it have one: {', '.join(nested)}"
    length = "" if seconds is None else f" for {seconds:g} s"
    raise FileNotFoundError(f"no {' or '.join(wanted)} .tflite model{length} in {folder}{hint}")


def find_model(
    bundle: str | Path | None = None,
    model: str | Path | None = None,
    config: str | Path | None = None,
    labels: str | Path | None = None,
    precision: str = "auto",
    seconds: float | None = None,
) -> ModelFiles:
    """Resolve the model files from a bundle folder or from paths; ``model`` wins over ``bundle``.

    ``config`` and ``labels`` default to the files next to the model that share its basename.
    ``precision`` (``int8``, ``fp16``, ``fp32`` or ``auto``) and the input length ``seconds`` pick the bundle's
    model file. ``auto`` is INT8, or FP16 when the bundle has no INT8 model of that length. Without a length, the INT8
    model is the one for 3 s, or the only one.

    Raises:
        FileNotFoundError: A file is missing.
        ValueError: The folder holds several models that fit, or neither ``bundle`` nor ``model`` is given.
    """
    reason = ""
    if model is None:
        if bundle is None:
            raise ValueError("pass a bundle folder or a model")
        model, reason = _bundle_model(Path(bundle), precision, seconds)
    model = Path(model)
    if not model.is_file():
        raise FileNotFoundError(f"{model} does not exist")
    files = ModelFiles(
        model,
        Path(config) if config else sibling(model, "_model_config.json"),
        Path(labels) if labels else sibling(model, "_labels.txt"),
        reason,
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
    """One class above the threshold in one window, or in the best stretch of a long one; times in seconds."""

    start: float
    end: float
    scientific_name: str
    common_name: str
    score: float


class Detector:
    """A converted model, ready to score audio at :attr:`sample_rate`.

    A file for several sampling rates starts at the trained one; :meth:`set_sample_rate` changes it.

    Args:
        files: Model, config and labels, from :func:`find_model`.
        threads: Interpreter threads.
        seconds: Length of the windows. Only a file that takes any length has a choice; the default is the length of
            the file, or 3 s.

    Raises:
        ValueError: The config describes a model this version does not build or another input length than the file has,
            the labels do not match the outputs, or the file does not take ``seconds``.
        RuntimeError: No TensorFlow Lite runtime is installed.
    """

    def __init__(self, files: ModelFiles, threads: int = 1, seconds: float | None = None):
        self.config = ModelConfig.load(files.config)
        lines = files.labels.read_text(encoding="utf-8").splitlines()
        self.labels = [line.strip() for line in lines if line.strip()]
        self.sample_rate = self._own_rate = int(self.config.sample_rate)
        trained = float(self.config.chunk_duration)

        def size(length):
            return int(self.sample_rate * length)

        self.hybrid = self.config.audio_frontend == "hybrid"
        samples = input_samples(files.model)
        if self.hybrid:
            if _input_shape(files.model) != (ROWS, self.config.spec_width, 1):
                raise ValueError(f"{files.model.name} does not take the spectrogram that {files.config.name} describes")
            samples = size(trained)
        self.any_length = samples is None
        if self.any_length:
            self.window = DEFAULT_SECONDS if seconds is None else float(seconds)
            if self.window < MIN_SECONDS:
                raise ValueError(f"the shortest input of {files.model.name} is {MIN_SECONDS:g} s")
        else:
            self.window = trained
            if samples != size(trained):
                raise ValueError(
                    f"{files.model.name} takes {samples / self.sample_rate:g} s of audio, but {files.config.name} "
                    f"says {trained:g} s: it belongs to another file"
                )
            if seconds is not None and samples != size(seconds):
                raise ValueError(f"{files.model.name} takes {trained:g} s of audio, not {seconds:g} s")
        try:
            self._load(_interpreter(files.model, threads))
        except RuntimeError as exc:
            if "XNNPACK" not in str(exc):
                raise
            warnings.warn(
                f"XNNPACK cannot run {files.model.name}; using the built-in kernels", RuntimeWarning, stacklevel=2
            )
            self._load(_interpreter(files.model, threads, default_delegates=False))
        self.sample_rates = tuple(sorted(self._signatures)) or (self.sample_rate,)
        outputs = self._interpreter.get_output_details()[0]["shape"][-1]
        if outputs != len(self.labels):
            raise ValueError(f"{files.labels} has {len(self.labels)} labels, the model {outputs} outputs")

    def _load(self, interpreter) -> None:
        """Allocate the tensors of an interpreter for the window length and take it."""
        names = interpreter.get_signature_list() if self.any_length else {}
        self._signatures = {int(n.removeprefix(_SIGNATURE)): n for n in names if n.startswith(_SIGNATURE)}
        self._input = interpreter.get_input_details()[0]["index"]
        if self.any_length:
            self._resize(interpreter, self.window_samples)
        else:
            interpreter.allocate_tensors()
        self._interpreter = interpreter
        self._outputs = [output["index"] for output in interpreter.get_output_details()]

    def _resize(self, interpreter, samples: int) -> None:
        """Prepare an any-length model for inputs of ``samples`` samples."""
        interpreter.resize_tensor_input(self._input, [1, samples, 1])
        interpreter.allocate_tensors()
        self._size = samples

    @property
    def window_samples(self) -> int:
        """Length of the windows in samples at :attr:`sample_rate`."""
        return int(self.sample_rate * self.window)

    def set_sample_rate(self, sample_rate: int) -> int:
        """Take audio at the rate of the file that is nearest to ``sample_rate`` from here on, and return it.

        A file for one rate stays at it.
        """
        # Of two that are equally near, the higher one.
        self.sample_rate = min(self.sample_rates, key=lambda rate: (abs(rate - sample_rate), -rate))
        return self.sample_rate

    @property
    def default_overlap(self) -> float:
        """Overlap of the windows in seconds: half a window, at most 1.5 s."""
        return min(self.window / 2, 1.5)

    def model_input(self, window: np.ndarray) -> np.ndarray:
        """One window as the model's input tensor, without the batch axis."""
        if self.hybrid:
            return hybrid_input(window, self.config.spec_width)
        # An any-length file normalizes by itself.
        return (window if self.any_length else peak_normalize(window))[:, None].astype(np.float32)

    def score_window(self, window: np.ndarray) -> np.ndarray:
        """Probability of every class in one window: ``window_samples`` samples, or any number for an any-length file."""
        return self._scores(window)[0]

    def _scores(self, window: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Probability of every class, and the outputs of the model."""
        outputs = self._run(window)
        output = outputs[0][0]
        if self.config.output_activation == "logit":
            return np.asarray(1.0 / (1.0 + np.exp(-output.astype(np.float64))), dtype=np.float32), outputs
        return np.asarray(output, dtype=np.float32), outputs

    def _run(self, window: np.ndarray) -> list[np.ndarray]:
        """The outputs of the model for one window; of an any-length file scores, stretch scores, stretch starts."""
        if self.sample_rate != self._own_rate:
            run = self._interpreter.get_signature_runner(self._signatures[self.sample_rate])
            outputs = run(audio=self.model_input(window)[None])
            return [outputs[name] for name in ("scores", "stretch_scores", "stretch_starts")]
        if self.any_length and len(window) != self._size:
            self._resize(self._interpreter, len(window))
        self._interpreter.set_tensor(self._input, self.model_input(window)[None])
        self._interpreter.invoke()
        return [self._interpreter.get_tensor(index) for index in self._outputs]

    def score(
        self, audio: np.ndarray | Iterable[np.ndarray], overlap: float | None = None
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield the start sample and the scores of every window of a recording.

        Args:
            audio: Mono float32 at ``sample_rate``, whole or in blocks (:func:`audio_blocks`).
            overlap: Overlap of the windows in seconds; default: :attr:`default_overlap`.
        """
        for start, window in self.windows(audio, overlap):
            yield start, self.score_window(window)

    def windows(
        self, audio: np.ndarray | Iterable[np.ndarray], overlap: float | None = None
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield the start sample and the samples of every window; the arguments are those of :meth:`score`.

        A recording shorter than a window is padded with zeros. An any-length file takes it as it is, from
        ``MIN_SECONDS`` on.
        """
        size = self.window_samples
        shortest = int(self.sample_rate * MIN_SECONDS) if self.any_length else size
        windows = (self.sample_rate, self.window, self.default_overlap if overlap is None else overlap)
        step = int(chunk_start_samples(3 * size, *windows)[1])
        held, first, start = np.zeros(0, np.float32), 0, 0  # samples from ``first`` on; the next window's start
        for block in [audio] if isinstance(audio, np.ndarray) else audio:
            held = np.concatenate([held, block])
            end = first + len(held)
            while start + size <= end:
                yield start, held[start - first : start - first + size]
                start += step
            drop = max(0, min(start, end - size) - first)  # the last window ends with the recording
            held, first = held[drop:], first + drop
        for tail in chunk_start_samples(first + len(held), *windows)[start // step :]:
            window = held[tail - first : tail - first + size]
            yield int(tail), np.pad(window, (0, max(0, shortest - len(window))))

    def detect(
        self, window: np.ndarray, start: float, end: float, threshold: float = 0.5, top_k: int | None = None
    ) -> list[Detection]:
        """Score a window and return its classes at or above ``threshold``, best first, at most ``top_k``.

        ``start`` and ``end`` are the times of the window. An any-length file scores a window above 3 s in stretches;
        a detection then has the times of the stretch with its best score.
        """
        scores, outputs = self._scores(window)
        order = np.argsort(-scores, kind="stable")[:top_k]
        found = [int(i) for i in order if scores[i] >= threshold]
        times = {i: (start, end) for i in found}
        if self.any_length and found:
            stretches, first = outputs[1:3]
            if len(first) > 1:
                for i in found:
                    begin = start + first[stretches[:, i].argmax()] / self.sample_rate
                    times[i] = (begin, min(begin + self.config.chunk_duration, end))
        return [Detection(*times[i], *split_label(self.labels[i]), float(scores[i])) for i in found]


def _interpreter(model: Path, threads: int, default_delegates: bool = True):
    """An interpreter for a model file, without allocated tensors."""
    runtime = load_runtime()
    options = {}
    if not default_delegates:
        options["experimental_op_resolver_type"] = runtime.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    return runtime.Interpreter(model_path=str(model), num_threads=threads, **options)


def input_samples(model: str | Path) -> int | None:
    """Samples a model file takes, None for any number. For a hybrid model, the rows of its spectrogram."""
    samples = _input_shape(model)[0]
    return None if samples < 0 else samples


def _input_shape(model: str | Path) -> tuple[int, ...]:
    """Shape of the input without the batch axis, -1 for an open length."""
    return tuple(int(n) for n in _interpreter(Path(model), 1).get_input_details()[0]["shape_signature"][1:])
