"""Tests for rounding the training audio to the INT8 input grid."""

import random

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for the augmentation")

from test_input_lengths import TestOptions as LengthOptions
from test_input_lengths import audio, dataset, recording

from birdnet_edge.audio.augmentation import round_audio

AUDIO_STEP = 2 / 255  # the input step of a released INT8 model: 0.0078431, zero point 0


class TestAudioRounding:
    def test_values_are_on_the_input_grid(self):
        x = audio(1.0, 4)
        y = round_audio(tf.constant(x), 1.0).numpy()
        steps = y / (np.abs(x).max(axis=1, keepdims=True) * AUDIO_STEP)
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-3)
        assert steps.max() <= 127.001 and steps.min() >= -128.001
        assert np.abs(y - x).max() <= AUDIO_STEP / 2 + 1e-6

    def test_the_grid_scales_with_the_peak_of_a_mix(self):
        x = 0.25 * audio(1.0, 2)
        assert np.abs(round_audio(tf.constant(x), 1.0).numpy() - x).max() <= 0.25 * AUDIO_STEP / 2 + 1e-6

    def test_share_noise_and_silence(self):
        tf.random.set_seed(0)
        x = np.tile(audio(0.5, 1), (400, 1, 1))
        changed = (np.abs(round_audio(tf.constant(x), 0.3).numpy() - x).max(axis=(1, 2)) > 0).mean()
        assert changed == pytest.approx(0.3, abs=0.07)
        np.testing.assert_array_equal(round_audio(tf.zeros([2, 100, 1]), 1.0, -60, -40), np.zeros((2, 100, 1)))

        quantization = AUDIO_STEP / np.sqrt(12)
        rms = np.sqrt((x[0] ** 2).mean())
        for low, high in ((-20.0, -20.0), (-30.0, -10.0)):
            error = np.sqrt(((round_audio(tf.constant(x), 1.0, low, high).numpy() - x) ** 2).mean(axis=(1, 2)))
            level = 20 * np.log10(np.sqrt(np.maximum(error**2 - quantization**2, 1e-12)) / rms)
            assert level.min() > low - 1 and level.max() < high + 1

    def test_the_loader_rounds_and_keeps_the_targets(self, tmp_path):
        path = recording(tmp_path)

        def batch(**kwargs):
            np.random.seed(0), random.seed(0)
            return next(iter(dataset([path], ["bird"], None, **kwargs)))

        (x, y), (z, t) = batch(), batch(audio_rounding=[1.0])
        np.testing.assert_array_equal(y, t)
        assert 0 < np.abs(x - z).max() <= AUDIO_STEP / 2 + 1e-6


class TestRoundingOption:
    def test_off_by_default(self):
        assert LengthOptions.args().audio_rounding is None

    def test_values(self):
        assert LengthOptions.args("--audio_rounding", "0.5", "-60", "-40").audio_rounding == [0.5, -60.0, -40.0]

    @pytest.mark.parametrize("values", [["0"], ["1.5"], ["0.5", "-40"], ["0.5", "-40", "-60"], ["0.5", "--qat"]])
    def test_errors(self, values):
        with pytest.raises(SystemExit):
            LengthOptions.args("--audio_rounding", *values)
