"""The frontend's filterbank design: tap split, fused bank, the tensors equalization and QAT address by name."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required")

from birdnet_edge.models.frontend import EXPOSURE_GAIN, RAW_SPLIT, AudioFrontendLayer, raw_filterbank_geometry


def _layer(mel=16, width=32, sr=8000, cd=1):
    layer = AudioFrontendLayer(mel_bins=mel, spec_width=width, sample_rate=sr, chunk_duration=cd)
    layer.build(tf.TensorShape([None, int(sr * cd), 1]))
    return layer


def _waveform(n=2, samples=8000, seed=0):
    return (np.random.default_rng(seed).standard_normal((n, samples, 1)) * 0.3).astype(np.float32)


class TestTapSplit:
    def test_each_partial_accumulates_one_fold_of_taps(self):
        """112 taps at the release geometry: the count measured on the NPU."""
        for samples, width in [(60000, 448), (60000, 256), (48000, 256)]:
            geom = raw_filterbank_geometry(samples, width)
            assert geom.kernel == RAW_SPLIT == 4
            assert geom.window // RAW_SPLIT == geom.fold

    def test_the_partials_sum_to_one_long_convolution(self):
        """The split is exact: the same filter as a single kernel over the whole window."""
        layer = _layer()
        g = layer.geom
        wave = _waveform(1)
        y = tf.reshape(tf.constant(wave[:, : g.crop, :]), [-1, 1, g.crop // g.fold, g.fold])
        re_full, _ = layer.full_filterbank()  # [1, kernel, fold, M], the low exposure
        single = tf.nn.conv2d(y, tf.constant(re_full), strides=[1, 1, g.stride, 1], padding="VALID")
        total = tf.add_n([conv(y[:, :, i : i + g.stride * (g.frames - 1) + 1, :]) for i, conv in enumerate(layer.fb)])
        np.testing.assert_allclose(total[..., : layer.mel_bins].numpy(), single.numpy(), atol=1e-5)

    def test_full_filterbank_round_trips(self):
        layer = _layer()
        re_k, im_k = layer.full_filterbank()
        layer.set_full_filterbank(2 * re_k, im_k)
        assert np.allclose(layer.full_filterbank()[0], 2 * re_k)
        w = layer.fb[0].get_weights()[0]
        m = layer.mel_bins
        assert np.allclose(w[..., m : 2 * m], EXPOSURE_GAIN * w[..., :m])


class TestBandGains:
    def test_a_gain_reaches_both_components_and_both_exposures(self):
        """`equalize` scales bands through this method; the fused kernel holds all four parts side by side."""
        layer = _layer()
        m = layer.mel_bins
        before = layer.fb[1].get_weights()[0]
        gains = np.linspace(0.5, 2.0, m).astype(np.float32)
        layer.scale_filterbank_bands(gains)
        after = layer.fb[1].get_weights()[0]
        for part in range(4):
            np.testing.assert_allclose(
                after[..., part * m : (part + 1) * m], before[..., part * m : (part + 1) * m] * gains, rtol=1e-6
            )

    def test_a_wrong_gain_shape_is_refused(self):
        with pytest.raises(ValueError, match="one gain per band"):
            _layer().scale_filterbank_bands(np.ones(3, dtype=np.float32))


class TestTensorNames:
    def test_the_names_equalization_and_qat_watch(self):
        seen = []

        class Hook:
            def kernel(self, layer, inputs):
                return layer(inputs)

            def activation(self, name, inputs):
                seen.append(name)
                return inputs

        layer = _layer()
        layer.set_quantization_hook(Hook())
        layer(_waveform(n=1), training=False)
        for name in (
            "audio_frontend_fb_re",
            "audio_frontend_fb_im",
            "audio_frontend_magnitude",
            "audio_frontend_fb_part_0",
            "audio_frontend_fb_sum_3",
            "audio_frontend_band_smooth",
            "audio_frontend_band_relu",
        ):
            assert name in seen, name

    def test_the_envelope_is_non_negative(self):
        y = _layer()(_waveform(), training=False).numpy()
        assert y.shape == (2, 16, 32, 1) and y.min() >= 0.0
