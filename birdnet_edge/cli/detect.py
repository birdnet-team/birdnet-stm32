"""CLI entry point that runs a converted model on recordings or on a microphone. Needs no TensorFlow."""

import argparse
import csv
import os
import sys
import time
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf

from birdnet_edge.audio.io import fast_resample
from birdnet_edge.detection import Detection, Detector, audio_blocks, find_model

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".aif", ".aiff"}
CSV_COLUMNS = ("file", "start", "end", "scientific_name", "common_name", "score")
HEADER = f"{'start':>9} {'end':>9}  score  species"


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        prog="python -m birdnet_edge detect",
        description="Find species in recordings with a converted model. Prints one row per chunk and species.",
    )
    p.add_argument("audio", nargs="*", help="Audio files, or folders to search for them")
    p.add_argument("--bundle", help="Folder with a .tflite model, *_model_config.json and *_labels.txt")
    p.add_argument(
        "--precision",
        choices=("auto", "int8", "fp16", "fp32"),
        default="auto",
        help="Which model of the bundle to run (default: auto, INT8 unless the bundle has none for --chunk_duration)",
    )
    p.add_argument("--model_path", help="A .tflite model; wins over --bundle and --precision")
    p.add_argument("--model_config", help="Its _model_config.json (default: the one next to the model)")
    p.add_argument("--labels", help="Its _labels.txt (default: the one next to the model)")
    p.add_argument("--threshold", type=float, default=0.5, help="Lowest score to report, 0 to 1 (default: 0.5)")
    p.add_argument(
        "--chunk_duration",
        type=float,
        help="Length of the chunks in seconds: any with an FP16 model (default: 3), else the length of the model",
    )
    p.add_argument(
        "--overlap", type=float, help="Overlap of the chunks in seconds (default: half a chunk, at most 1.5 s)"
    )
    p.add_argument("--top_k", type=int, help="Report at most this many species per chunk")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU threads (default: up to 4)")
    p.add_argument("--save_csv", help="Also write the detections to this CSV file")
    p.add_argument(
        "--microphone",
        nargs="?",
        const="",
        metavar="DEVICE",
        help="Listen until Ctrl+C, to the default microphone or to a device number or name",
    )
    args = p.parse_args()
    if not args.bundle and not args.model_path:
        p.error("pass --bundle or --model_path")
    if bool(args.audio) == (args.microphone is not None):
        p.error("pass audio files or folders, or --microphone")
    if not 0 <= args.threshold <= 1:
        p.error("--threshold is 0 to 1")
    if args.threads < 1 or (args.top_k is not None and args.top_k < 1):
        p.error("--threads and --top_k are at least 1")
    return args


def audio_files(paths: list[str]) -> list[Path]:
    """The given files, and the audio files in the given folders and their subfolders."""
    files: list[Path] = []
    for path in map(Path, paths):
        if path.is_dir():
            inside = (p for p in path.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS)
            files += sorted(p for p in inside if not p.name.startswith("."))
        else:
            files.append(path)
    return files


def detect_file(detector: Detector, path: Path, args: argparse.Namespace) -> tuple[float, list[Detection]]:
    """Duration of a recording in seconds, and its detections in time order."""
    detector.set_sample_rate(sf.info(str(path)).samplerate)
    read = 0  # samples so far: all of the file when a window reaches beyond its end

    def blocks():
        nonlocal read
        for block in audio_blocks(path, detector.sample_rate):
            read += len(block)
            yield block

    found: list[Detection] = []
    for sample, window in detector.windows(blocks(), args.overlap):
        start = sample / detector.sample_rate
        end = min(start + detector.window, read / detector.sample_rate)
        found += detector.detect(window, start, end, args.threshold, args.top_k)
    return read / detector.sample_rate, found


def microphone_windows(sd, detector: Detector, device: str, overlap: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield the start in seconds and the samples of every window, recorded at the device's own sample rate.

    ``sd`` is the ``sounddevice`` module.
    """
    chosen = int(device) if device.isdigit() else device or None
    rate = int(sd.query_devices(chosen, "input")["default_samplerate"])
    detector.set_sample_rate(rate)
    size, step = int(rate * detector.window), int(rate * (detector.window - overlap))
    recorded = np.zeros(0, np.float32)
    position = 0
    with sd.InputStream(device=chosen, samplerate=rate, channels=1, dtype="float32") as stream:
        while True:
            block, overflowed = stream.read(size - len(recorded))
            if overflowed:
                print("Audio was lost: scoring is slower than the recording", file=sys.stderr)
            recorded = np.concatenate([recorded, block[:, 0]])
            window = fast_resample(recorded, rate, detector.sample_rate)[: detector.window_samples]
            yield position / rate, np.pad(window, (0, detector.window_samples - len(window)))
            recorded = recorded[step:]
            position += step


def report(source: str, found: list[Detection], writer) -> None:
    """Print detections as aligned rows and append them to the CSV file, when there is one."""
    for d in found:
        name = f"{d.common_name} ({d.scientific_name})" if d.scientific_name else d.common_name
        print(f"{d.start:9.2f} {d.end:9.2f}  {d.score:.3f}  {name}", flush=True)
        if writer:
            row = (source, f"{d.start:.3f}", f"{d.end:.3f}", d.scientific_name, d.common_name, f"{d.score:.4f}")
            writer.writerow(row)


def listen(detector: Detector, args: argparse.Namespace, writer, output) -> None:
    """Report the detections of a microphone until Ctrl+C."""
    import sounddevice

    overlap = detector.default_overlap if args.overlap is None else args.overlap
    print(f"Listening since {time.strftime('%Y-%m-%d %H:%M:%S')}, Ctrl+C to stop\n{HEADER}", flush=True)
    try:
        for start, window in microphone_windows(sounddevice, detector, args.microphone, overlap):
            end = start + detector.window
            report("microphone", detector.detect(window, start, end, args.threshold, args.top_k), writer)
            if output:
                output.flush()
    except KeyboardInterrupt:
        print()


def scan(detector: Detector, files: list[Path], args: argparse.Namespace, writer) -> int:
    """Report the detections of every file; returns the number of files that could not be read."""
    failed = count = 0
    seconds, began = 0.0, time.perf_counter()
    for path in files:
        try:
            duration, found = detect_file(detector, path, args)
        except (OSError, RuntimeError) as exc:  # soundfile's errors are RuntimeErrors
            print(f"Skipped {path}: {exc}", file=sys.stderr)
            failed += 1
            continue
        print(f"\n{path} ({duration:.1f} s)\n{HEADER if found else '  no detections'}")
        report(str(path), found, writer)
        seconds += duration
        count += len(found)
    took = time.perf_counter() - began
    print(f"\nDetections: {count}, files: {len(files) - failed}, audio: {seconds:.1f} s, time: {took:.1f} s")
    return failed


def main() -> None:
    """Load the model and report the detections of the recordings or the microphone."""
    args = get_args()
    live = args.microphone is not None
    files = audio_files(args.audio)
    if not live and not files:
        raise SystemExit(f"Error: no audio files in {', '.join(args.audio)}")
    try:
        model = find_model(
            args.bundle, args.model_path, args.model_config, args.labels, args.precision, args.chunk_duration
        )
        detector = Detector(model, args.threads, args.chunk_duration)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from None
    longest = detector.window - 0.1
    if args.overlap is not None and not 0 <= args.overlap <= longest:
        raise SystemExit(f"Error: --overlap is 0 to {longest:g} s for this model")
    print(f"Model: {model.model}", flush=True)
    why = f" ({model.reason})" if model.reason else ""
    print(f"Chunks: {detector.window:g} s{why}", flush=True)

    if args.save_csv:
        Path(args.save_csv).parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with open(args.save_csv, "w", newline="", encoding="utf-8") if args.save_csv else nullcontext() as output:
        writer = csv.writer(output) if output else None
        if writer:
            writer.writerow(CSV_COLUMNS)
        if live:
            listen(detector, args, writer, output)
        else:
            failed = scan(detector, files, args, writer)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
