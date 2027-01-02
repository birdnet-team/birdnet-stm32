"""The input of a hybrid model: a spectrogram that is computed outside the model.

A hybrid model (2.0 Hybrid) takes the magnitudes of a short-time Fourier transform instead of the waveform. Its first
layer is ``birdnet_edge.models.hybrid``. The firmware computes the same input in ``firmware/Src/audio_stft.c``, and
``reference/birdnet_edge_reference.py`` describes it step by step. Such models are run and converted, not trained.

The arithmetic is float32, as on the device.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import rfft

FFT_LENGTH = 512
ROWS = FFT_LENGTH // 2  # the bin at half the sampling rate is dropped
# What the config of a hybrid model says about its input, next to ``spec_width``, the number of frames.
CONFIG = {"audio_frontend": "hybrid", "fft_length": FFT_LENGTH, "input_compression": "sqrt"}


def is_hybrid(config: dict) -> bool:
    """Whether a model config describes a hybrid model."""
    return config.get("audio_frontend") == "hybrid"


def hybrid_input(window: np.ndarray, spec_width: int) -> np.ndarray:
    """One window of audio as the input ``[ROWS, spec_width, 1]`` of a hybrid model, without the batch axis.

    The square root of the magnitudes of ``spec_width`` Hann-windowed frames, scaled to 0 to 1 over the window. Frame
    ``t`` is centered on sample ``t * hop``, with zeros outside the window. The level of the audio has no effect.
    """
    window = np.asarray(window, dtype=np.float32)
    hop = len(window) // spec_width
    # Periodic Hann: divided by the length, not by the length minus 1.
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(FFT_LENGTH) / FFT_LENGTH)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(window, ROWS), FFT_LENGTH)[::hop][:spec_width]
    magnitude = np.sqrt(np.abs(rfft(frames * hann.astype(np.float32), axis=1))[:, :ROWS].T)
    low, high = magnitude.min(), magnitude.max()
    return ((magnitude - low) / (high - low + np.float32(1e-10)))[:, :, None].astype(np.float32)
