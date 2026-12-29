"""Unit tests for AudioFrontendLayer."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for frontend tests")

from birdnet_edge.models.frontend import EXPOSURE_GAIN, AudioFrontendLayer, raw_filterbank_geometry


@pytest.fixture
def frontend_params():
    """Common frontend parameters."""
    return dict(mel_bins=64, spec_width=256, sample_rate=16000, chunk_duration=2)


class TestOutput:
    def test_output_shape(self, frontend_params):
        """The frontend produces (B, mel_bins, spec_width, 1)."""
        layer = AudioFrontendLayer(**frontend_params)
        y = layer(tf.random.uniform((2, 32000, 1)))
        assert y.shape == (2, 64, 256, 1)

    def test_output_is_nonnegative_and_finite(self, frontend_params):
        layer = AudioFrontendLayer(**frontend_params)
        y = layer(tf.random.uniform((2, 32000, 1), minval=-1.0, maxval=1.0))
        assert bool(tf.reduce_all(tf.math.is_finite(y)).numpy())
        assert float(tf.reduce_min(y).numpy()) >= 0.0

    def test_only_the_smoother_the_mix_and_the_curve_train(self, frontend_params):
        layer = AudioFrontendLayer(**frontend_params)
        layer.build(tf.TensorShape([None, 32000, 1]))
        assert all(not conv.trainable for conv in layer.fb)
        assert layer.exposure_mix.trainable and layer.band_smooth.trainable and layer.mag_layer.trainable


class TestSerializationRoundtrip:
    """The layer config roundtrips, and reads what 2.6 checkpoints serialize."""

    def test_get_config(self, frontend_params):
        config = AudioFrontendLayer(**frontend_params).get_config()
        assert config["mel_bins"] == 64 and config["spec_width"] == 256
        assert "mode" not in config

    def test_roundtrip(self, frontend_params):
        layer = AudioFrontendLayer(**frontend_params)
        assert AudioFrontendLayer.from_config(layer.get_config()).get_config() == layer.get_config()

    def serialized_by_2_6(self, layer):
        return {
            **layer.get_config(),
            "mode": "raw",
            "fft_length": 512,
            "init_mel": True,
            "mel_fmin": 150.0,
            "mel_fmax": None,
            "mel_norm": "slaney",
            "mag_scale": "pwl",
            "raw_magnitude": "l1",
            "raw_overlap": 2,
            "raw_bank": "fused",
            "raw_split_axis": "taps",
            "raw_exposure_gain": EXPOSURE_GAIN,
            "raw_exposure_mode": "compress",
            "is_trainable": False,
        }

    def test_reads_a_2_6_config(self, frontend_params):
        layer = AudioFrontendLayer(**frontend_params)
        again = AudioFrontendLayer.from_config(self.serialized_by_2_6(layer))
        assert again.get_config() == layer.get_config()

    @pytest.mark.parametrize(
        ("key", "value"), [("mode", "hybrid"), ("raw_bank", "pair"), ("raw_exposure_gain", 1.0), ("mag_scale", "none")]
    )
    def test_refuses_another_design(self, frontend_params, key, value):
        config = {**self.serialized_by_2_6(AudioFrontendLayer(**frontend_params)), key: value}
        with pytest.raises(ValueError, match="release 2.6"):
            AudioFrontendLayer.from_config(config)


class TestRawFilterbankGeometry:
    """The filterbank must cover the signal and stay NPU-mappable."""

    CONFIGS = [(24000, 2.5, 256), (24000, 2, 256), (24000, 3, 256), (48000, 2.5, 256), (16000, 2, 128)]

    @pytest.mark.parametrize(("sr", "cd", "width"), CONFIGS)
    def test_every_sample_is_read(self, sr, cd, width):
        """window >= hop, so no input sample falls between two frames."""
        g = raw_filterbank_geometry(int(sr * cd), width)
        assert g.window >= g.hop

    @pytest.mark.parametrize(("sr", "cd", "width"), CONFIGS)
    def test_stride_two_and_aligned_channels(self, sr, cd, width):
        """Folded stride is 2 and the fold is a full vector group.

        Measured on stedgeai: stride 2 keeps the convolution on the NPU while
        stride 3 pushes it to the Cortex-M55.
        """
        g = raw_filterbank_geometry(int(sr * cd), width)
        assert g.stride == 2
        assert g.fold % 8 == 0

    @pytest.mark.parametrize(("sr", "cd", "width"), CONFIGS)
    def test_emits_enough_frames(self, sr, cd, width):
        """The bank must produce at least spec_width frames without padding."""
        g = raw_filterbank_geometry(int(sr * cd), width)
        assert g.frames >= width
        assert g.crop % g.fold == 0

    def test_geometry_is_self_consistent(self):
        """window, fold, kernel and hop describe the same convolution."""
        g = raw_filterbank_geometry(60000, 256)
        assert g.window == g.kernel * g.fold
        assert g.hop == g.stride * g.fold

    def test_impossible_config_raises(self):
        """An unsatisfiable frame count fails loudly rather than silently."""
        with pytest.raises(ValueError, match="Cannot fit"):
            raw_filterbank_geometry(4000, 4096)


class TestFilterbankBehaviour:
    """Signal-level properties of the frontend."""

    def _layer(self, sr=24000, cd=2.5, width=256, mel=64):
        layer = AudioFrontendLayer(mel_bins=mel, spec_width=width, sample_rate=sr, chunk_duration=cd)
        layer.build(tf.TensorShape([None, int(sr * cd), 1]))
        layer._exposure_clamp = False  # noqa: SLF001
        return layer

    def _modulus(self, layer, wav):
        """|re| + |im| of the low exposure, before the smoother."""
        g = layer.geom
        y = tf.reshape(tf.constant(wav[None, : g.crop, None], tf.float32), [-1, 1, g.crop // g.fold, g.fold])
        z = tf.add_n([conv(y[:, :, i : i + g.stride * (g.frames - 1) + 1, :]) for i, conv in enumerate(layer.fb)])
        m = layer.mel_bins
        return (tf.abs(z[..., :m]) + tf.abs(z[..., 2 * m : 3 * m])).numpy()[0, 0]

    def test_responds_to_every_region_of_the_input(self):
        """Perturbing any sample changes the output: nothing is skipped."""
        layer = self._layer()
        g = layer.geom
        rng = np.random.default_rng(0)
        wav = (rng.standard_normal(g.crop) * 0.1).astype(np.float32)
        base = self._modulus(layer, wav)

        for offset in (0, g.hop // 3, g.hop // 2, g.hop - 1):
            probe = wav.copy()
            probe[[i * g.hop + offset for i in range(1, 100)]] += 1.0
            assert np.abs(self._modulus(layer, probe) - base).max() > 1e-3, f"offset {offset} ignored"

    def test_tuned_to_the_right_frequencies(self):
        """A pure tone excites the band whose centre frequency matches it."""
        layer = self._layer()
        sr, n = 24000, layer.geom.crop
        t = np.arange(n) / sr
        peaks = []
        for freq in (500.0, 2000.0, 6000.0):
            tone = np.sin(2 * np.pi * freq * t).astype(np.float32)
            peaks.append(int(self._modulus(layer, tone).mean(axis=0).argmax()))
        # Higher tones must peak in strictly higher mel bands.
        assert peaks[0] < peaks[1] < peaks[2], peaks

    def test_the_high_exposure_is_gain_times_the_low_one(self):
        layer = self._layer(mel=8, width=32, sr=8000, cd=1)
        m = layer.mel_bins
        kernel = layer.fb[0].get_weights()[0]
        np.testing.assert_allclose(kernel[..., m : 2 * m], EXPOSURE_GAIN * kernel[..., :m], rtol=1e-6)
        np.testing.assert_allclose(kernel[..., 3 * m :], EXPOSURE_GAIN * kernel[..., 2 * m : 3 * m], rtol=1e-6)

    def test_no_global_reduction_over_the_batch(self):
        """Each item is scaled independently of the rest of the batch."""
        layer = self._layer()
        rng = np.random.default_rng(1)
        a = (rng.standard_normal(60000) * 0.1).astype(np.float32)
        b = (rng.standard_normal(60000) * 0.1).astype(np.float32)

        alone = layer(tf.constant(a[None, :, None]), training=False).numpy()
        # Pair it with a much louder signal; `alone` must be unaffected.
        together = layer(tf.constant(np.stack([a, b * 50.0])[..., None]), training=False).numpy()[0]
        np.testing.assert_allclose(alone[0], together, rtol=1e-4, atol=1e-5)

    def test_smoothing_kernel_is_a_normalized_lowpass(self):
        """The per-band temporal smoother starts as a unit-sum Hann window."""
        layer = self._layer()
        taps = layer.band_smooth.get_weights()[0][0, :, 0, 0]
        assert taps.sum() == pytest.approx(1.0, rel=1e-5)
        assert taps.argmax() == len(taps) // 2
