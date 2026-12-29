"""Opus round trip of waveform windows with random encoder settings (training augmentation).

A share of the windows in a batch is encoded and decoded again with the system's libopus, called in this process.
Every encoder setting is drawn per window: bitrate 12 to 48 kbit/s (weighted towards 24 to 27), VBR / constrained
VBR / CBR, application audio or voip, frame duration 10 to 60 ms, bandwidth automatic / wideband / super-wideband /
fullband, complexity 0 to 10 and the encoder's input rate (16, 24 or 48 kHz).
"""

from __future__ import annotations

import ctypes
import ctypes.util
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from birdnet_edge.audio.io import fast_resample, peak_normalize

_POOL = ThreadPoolExecutor(12)
_RNG = np.random.default_rng()

# Constants of opus_defines.h.
_APPLICATIONS = {"voip": 2048, "audio": 2049}
_SET_BITRATE, _SET_MAX_BANDWIDTH, _SET_VBR, _SET_COMPLEXITY, _SET_VBR_CONSTRAINT = 4002, 4004, 4006, 4010, 4020
_GET_LOOKAHEAD = 4027
_BANDWIDTHS = {8000: 1103, 12000: 1104, 20000: 1105}  # wideband, super-wideband, fullband
_DECODER_RATE = 48000  # full band, as players decode; a lower output rate lets the decoder alias
# A coded window with less than this share of its energy left is not used: a call above the codec's band is gone from it.
_MIN_ENERGY_LEFT = 0.1
_MAX_PACKET = 4000  # bytes, the buffer size libopus recommends


@dataclass(frozen=True)
class OpusSettings:
    """One encoder configuration. ``cutoff`` is the audio bandwidth in Hz (8000, 12000 or 20000; 0 = automatic)."""

    rate: int = 24000
    kbps: int = 26
    application: str = "audio"
    frame_ms: int = 20
    vbr: str = "on"  # on, constrained or off
    complexity: int = 10
    cutoff: int = 0


@lru_cache(maxsize=1)
def _libopus() -> ctypes.CDLL:
    """Load libopus and declare the signatures of the functions used here."""
    name = ctypes.util.find_library("opus")
    if name is None:
        raise RuntimeError("libopus not found: install the system package (Debian/Ubuntu: libopus0)")
    lib = ctypes.CDLL(name)
    c_int, c_void_p = ctypes.c_int, ctypes.c_void_p
    floats, ints = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    lib.opus_encoder_create.restype = c_void_p
    lib.opus_encoder_create.argtypes = [ctypes.c_int32, c_int, c_int, ints]
    lib.opus_decoder_create.restype = c_void_p
    lib.opus_decoder_create.argtypes = [ctypes.c_int32, c_int, ints]
    lib.opus_encode_float.restype = ctypes.c_int32
    lib.opus_encode_float.argtypes = [c_void_p, floats, c_int, ctypes.c_char_p, ctypes.c_int32]
    lib.opus_decode_float.restype = c_int
    lib.opus_decode_float.argtypes = [c_void_p, ctypes.c_char_p, ctypes.c_int32, floats, c_int, c_int]
    lib.opus_encoder_destroy.restype = None
    lib.opus_encoder_destroy.argtypes = [c_void_p]
    lib.opus_decoder_destroy.restype = None
    lib.opus_decoder_destroy.argtypes = [c_void_p]
    lib.opus_encoder_ctl.restype = c_int  # variadic: the arguments are cast at each call
    return lib


def random_settings(rng: np.random.Generator) -> OpusSettings:
    """One random encoder configuration."""
    return OpusSettings(
        rate=int(rng.choice([16000, 24000, 48000])),
        kbps=int(np.clip(rng.normal(26, 8), 12, 48)),
        application=str(rng.choice(["audio", "voip"])),
        frame_ms=int(rng.choice([10, 20, 40, 60])),
        vbr=str(rng.choice(["on", "constrained", "off"])),
        complexity=int(rng.integers(0, 11)),
        cutoff=int(rng.choice([0, 8000, 12000, 20000])),
    )


def round_trip(x: np.ndarray, sample_rate: int, settings: OpusSettings) -> np.ndarray:
    """Encode and decode one mono float32 window.

    The result has the input's length and is aligned with it (the encoder's lookahead is cut). On a codec error the
    input is returned.
    """
    lib = _libopus()
    s, err = settings, ctypes.c_int()
    encoder = lib.opus_encoder_create(s.rate, 1, _APPLICATIONS[s.application], ctypes.byref(err))
    decoder = lib.opus_decoder_create(_DECODER_RATE, 1, ctypes.byref(err))
    try:
        if not encoder or not decoder:
            return x
        options = [
            (_SET_BITRATE, s.kbps * 1000),
            (_SET_VBR, int(s.vbr != "off")),
            (_SET_VBR_CONSTRAINT, int(s.vbr == "constrained")),
            (_SET_COMPLEXITY, s.complexity),
        ]
        if s.cutoff:
            options.append((_SET_MAX_BANDWIDTH, _BANDWIDTHS[s.cutoff]))
        for request, value in options:
            if lib.opus_encoder_ctl(ctypes.c_void_p(encoder), ctypes.c_int(request), ctypes.c_int32(value)) != 0:
                return x
        lookahead = ctypes.c_int32()
        lib.opus_encoder_ctl(ctypes.c_void_p(encoder), ctypes.c_int(_GET_LOOKAHEAD), ctypes.byref(lookahead))
        skip = lookahead.value * _DECODER_RATE // s.rate

        pcm = np.clip(fast_resample(np.asarray(x, np.float32), sample_rate, s.rate), -1.0, 1.0)
        n_in, n_out = s.rate * s.frame_ms // 1000, _DECODER_RATE * s.frame_ms // 1000
        frames = -(-max(len(pcm) + lookahead.value, 1) // n_in)
        pcm = np.ascontiguousarray(np.pad(pcm, (0, frames * n_in - len(pcm))), np.float32)
        out = np.zeros(frames * n_out, np.float32)
        packet = ctypes.create_string_buffer(_MAX_PACKET)
        floats = ctypes.POINTER(ctypes.c_float)
        for i in range(frames):
            size = lib.opus_encode_float(encoder, pcm[i * n_in :].ctypes.data_as(floats), n_in, packet, _MAX_PACKET)
            if size <= 0:
                return x
            if lib.opus_decode_float(decoder, packet, size, out[i * n_out :].ctypes.data_as(floats), n_out, 0) < 0:
                return x
    finally:
        if encoder:
            lib.opus_encoder_destroy(encoder)
        if decoder:
            lib.opus_decoder_destroy(decoder)
    y = fast_resample(out[skip:], _DECODER_RATE, sample_rate)[: len(x)]
    y = np.pad(y, (0, len(x) - len(y)))
    if not np.isfinite(y).all() or np.abs(y).max(initial=0.0) > 8.0:  # a broken decode: keep the uncoded window
        return x
    return y


def opus_batch(samples: np.ndarray, sample_rate: int, share: float) -> np.ndarray:
    """Round-trip a random *share* of the windows of a [batch, samples, ...] float32 batch.

    A coded window is peak-normalized again, as inference normalizes the audio it gets. A window whose energy the codec
    removes by more than 90% stays uncoded, because its label may describe the part that is gone.
    """
    out = np.array(samples, dtype=np.float32, copy=True)
    picks = np.flatnonzero(_RNG.random(len(out)) < share)
    if len(picks):
        flat = out.reshape(len(out), -1)
        settings = [random_settings(_RNG) for _ in picks]
        done = _POOL.map(lambda i, s: round_trip(flat[i], int(sample_rate), s), picks, settings)
        for i, y in zip(picks, done, strict=True):
            if float(y @ y) >= _MIN_ENERGY_LEFT * float(flat[i] @ flat[i]) > 0.0:
                flat[i] = peak_normalize(y)
    return out
