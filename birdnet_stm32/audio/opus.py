"""Opus round trip of waveform windows with random encoder settings (training augmentation).

A share of the windows in a batch is encoded with libopus through ffmpeg and decoded again. Every encoder setting
is drawn per window: bitrate 12 to 48 kbit/s (weighted towards 24 to 27), VBR / constrained VBR / CBR, application
audio or voip, frame duration 10 to 60 ms, bandwidth automatic / wideband / super-wideband / fullband, complexity 0
to 10 and the encoder's input rate (16, 24 or 48 kHz).
"""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_POOL = ThreadPoolExecutor(12)
_RNG = np.random.default_rng()


def random_settings(rng: np.random.Generator) -> list[str]:
    """ffmpeg output options for one random libopus configuration."""
    kbps = int(np.clip(rng.normal(26, 8), 12, 48))
    opts = [
        "-ar", str(rng.choice([16000, 24000, 48000])),
        "-c:a", "libopus",
        "-b:a", f"{kbps}k",
        "-application", str(rng.choice(["audio", "voip"])),
        "-frame_duration", str(rng.choice([10, 20, 40, 60])),
        "-vbr", str(rng.choice(["on", "constrained", "off"])),
        "-compression_level", str(int(rng.integers(0, 11))),
    ]  # fmt: skip
    cutoff = int(rng.choice([0, 8000, 12000, 20000]))  # automatic, wideband, super-wideband, fullband
    return opts + (["-cutoff", str(cutoff)] if cutoff else [])


def round_trip(x: np.ndarray, sample_rate: int, options: list[str]) -> np.ndarray:
    """Encode and decode one mono float32 window; the result has the input's length. On an ffmpeg error: the input."""
    try:
        enc = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "-", *options,
             "-f", "ogg", "-"],
            input=x.astype("<f4").tobytes(), capture_output=True, check=True,
        ).stdout  # fmt: skip
        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-"],
            input=enc, capture_output=True, check=True,
        ).stdout  # fmt: skip
    except subprocess.CalledProcessError:
        return x
    y = np.frombuffer(dec[: len(dec) // 4 * 4], "<f4")
    if not len(y) or not np.isfinite(y).all() or np.abs(y).max() > 8.0:  # a broken decode: keep the uncoded window
        return x
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def opus_batch(samples: np.ndarray, sample_rate: int, share: float) -> np.ndarray:
    """Round-trip a random *share* of the windows of a [batch, samples, ...] float32 batch."""
    out = np.array(samples, dtype=np.float32, copy=True)
    picks = np.flatnonzero(_RNG.random(len(out)) < share)
    if len(picks):
        flat = out.reshape(len(out), -1)
        done = _POOL.map(lambda i: round_trip(flat[i], int(sample_rate), random_settings(_RNG)), picks)
        for i, y in zip(picks, done, strict=True):
            flat[i] = y
    return out
