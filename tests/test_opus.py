"""Opus round trip of training windows (needs the libopus system library)."""

import ctypes.util
from dataclasses import replace

import numpy as np
import pytest

from birdnet_stm32.audio import opus

pytestmark = pytest.mark.skipif(ctypes.util.find_library("opus") is None, reason="libopus not installed")
SR = 24000


def tone(seconds=1.0, freq=2000.0):
    t = np.arange(int(SR * seconds)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_round_trip_keeps_length_and_signal():
    x = tone()
    y = opus.round_trip(x, SR, opus.OpusSettings(kbps=24))
    assert y.shape == x.shape and y.dtype == np.float32
    assert not np.array_equal(x, y)
    spectrum = np.abs(np.fft.rfft(y))
    assert abs(np.argmax(spectrum) * SR / len(y) - 2000.0) < 20.0


@pytest.mark.parametrize("rate", [16000, 24000, 48000])
@pytest.mark.parametrize("frame_ms", [10, 60])
def test_the_result_is_aligned_with_the_input(rate, frame_ms):
    x = np.random.default_rng(1).normal(0, 0.1, SR).astype(np.float32)
    x = np.convolve(x, np.ones(8) / 8, "same").astype(np.float32)  # low-pass: energy in every bandwidth
    y = opus.round_trip(x, SR, opus.OpusSettings(rate=rate, frame_ms=frame_ms, kbps=48))
    lags = range(-40, 41)
    corr = [float(np.dot(x[100:-100], np.roll(y, -lag)[100:-100])) for lag in lags]
    assert abs(lags[int(np.argmax(corr))]) <= 1


def test_a_failing_encoder_returns_the_input():
    x = tone(0.2)
    np.testing.assert_array_equal(opus.round_trip(x, SR, replace(opus.OpusSettings(), rate=22050)), x)


def test_random_settings_are_valid_encoder_options():
    rng = np.random.default_rng(0)
    x = tone(0.5)
    for _ in range(8):
        y = opus.round_trip(x, SR, opus.random_settings(rng))
        assert y.shape == x.shape and np.isfinite(y).all() and not np.array_equal(x, y)


def test_batch_codes_the_requested_share():
    batch = np.stack([tone(0.3, f) for f in (500.0, 1000.0, 2000.0, 4000.0)])[:, :, None]
    np.testing.assert_array_equal(opus.opus_batch(batch, SR, 0.0), batch)
    coded = opus.opus_batch(batch, SR, 1.0)
    assert coded.shape == batch.shape
    assert all(not np.array_equal(coded[i], batch[i]) for i in range(len(batch)))
