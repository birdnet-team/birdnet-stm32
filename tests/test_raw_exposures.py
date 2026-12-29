"""The two-exposure filterbank: high copy = G x low copy, clamped, mixed per band into one channel."""

import numpy as np
import tensorflow as tf
from test_builder import tiny_model

from birdnet_edge.conversion.equalize import equalize_frontend, normalize_exposure_bank
from birdnet_edge.models.frontend import EXPOSURE_GAIN as G


def _model():
    return tiny_model(num_mels=16, spec_width=64, sample_rate=8000, chunk_duration=1.0, embeddings_size=16)


class _Grab:
    def __init__(self):
        self.values = {}

    def activation(self, name, x):
        self.values[name] = np.asarray(x)
        return x

    def kernel(self, layer, x):
        return layer(x)


def _frontend_tensors(model, x, clamp=True):
    fe = model.get_layer("audio_frontend")
    grab = _Grab()
    fe._exposure_clamp = clamp
    fe.set_quantization_hook(grab)
    try:
        out = tf.keras.Model(model.inputs, fe.output)(x, training=False).numpy()
    finally:
        fe.set_quantization_hook(None)
        fe._exposure_clamp = True
    return grab.values, out


def _audio(seed=0, n=2):
    return (0.3 * np.random.default_rng(seed).standard_normal((n, 8000, 1))).astype(np.float32)


def test_shapes_and_stem():
    model = _model()
    fe = model.get_layer("audio_frontend")
    assert (fe.band_channels, fe.calib_channels) == (32, 16)
    assert tuple(fe.output.shape[1:]) == (16, 64, 1)
    assert model.get_layer("stem_conv").kernel.shape[2] == 1
    assert model(_audio(), training=False).shape == (2, 3)


def test_high_copy_is_gain_times_low_until_the_clamp():
    model = _model()
    m = 16
    values, _ = _frontend_tensors(model, _audio(), clamp=False)
    re = values["audio_frontend_fb_re"]
    assert np.allclose(re[..., m:], G * re[..., :m], rtol=1e-4, atol=1e-5)
    values, _ = _frontend_tensors(model, _audio(), clamp=True)
    for name, v in values.items():
        if "_fb_" in name:
            assert np.abs(v).max() <= 1.0 + 1e-6, name


def test_kernel_layout_and_scaling_keep_the_ratio():
    fe = _model().get_layer("audio_frontend")
    re_k, im_k = fe.full_filterbank()
    fe.set_full_filterbank(2 * re_k, im_k)
    assert np.allclose(fe.full_filterbank()[0], 2 * re_k)
    fe.scale_filterbank_bands(np.linspace(0.5, 2.0, 16).astype(np.float32))
    w = fe.fb[0].get_weights()[0]
    assert np.allclose(w[..., 16:32], G * w[..., :16], rtol=1e-5)
    assert np.allclose(w[..., 48:64], G * w[..., 32:48], rtol=1e-5)


def test_normalization_fills_the_grid_and_keeps_the_low_path():
    model = _model()
    x = _audio(1, 4)
    _, before = _frontend_tensors(model, x, clamp=False)
    report = normalize_exposure_bank(model, [x[i : i + 1] for i in range(4)])
    assert report["exposure_norm_range"][0] > 0
    values, after = _frontend_tensors(model, x, clamp=False)
    fb = [v for k, v in values.items() if "_fb_part_" in k or "_fb_sum_" in k]
    # Every band's low copy (re: channels 0-15, im: 32-47) peaks at exactly 1.
    band_peak = np.max(
        [np.maximum(np.abs(v[..., :16]).max((0, 1, 2)), np.abs(v[..., 32:48]).max((0, 1, 2))) for v in fb], 0
    )
    active = band_peak > 1e-6
    assert np.allclose(band_peak[active], 1.0, atol=1e-5)
    # The output is unchanged (band_bn absorbed the gain), clamps off.
    assert np.allclose(before, after, atol=1e-4)


def test_equalize_keeps_the_function_after_the_bank_is_normalized():
    model = _model()
    x = _audio(2, 6)
    normalize_exposure_bank(model, [x[i : i + 1] for i in range(4)])
    report = equalize_frontend(model, [x[i : i + 1] for i in range(4)], [x[4:6]])
    assert report["max_abs_output_diff"] < 1e-3


def test_the_mix_is_one_knee_compressed_channel():
    fe = _model().get_layer("audio_frontend")
    (w,) = fe.exposure_mix.get_weights()
    assert w.shape == (1, 1, 32, 16)
    assert np.allclose(np.diag(w[0, 0, :16]), 1.0) and np.allclose(np.diag(w[0, 0, 16:]), 0.5)
    assert np.count_nonzero(w) == 32
