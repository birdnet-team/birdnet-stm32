"""The learned frequency spread of the filterbank: its filters, and the checkpoint that holds them."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for model tests")

from test_builder import tiny_model

from birdnet_edge.audio.mel import mel_frequencies
from birdnet_edge.conversion.equalize import normalize_exposure_bank
from birdnet_edge.models.frontend import AudioFrontendLayer
from birdnet_edge.models.runners import has_learned_filterbank, load_keras_model

SR = 24000


def noise(n=2, seconds=2.5, seed=0):
    x = np.random.default_rng(seed).uniform(-1, 1, (n, int(seconds * SR), 1)).astype(np.float32)
    return x / np.abs(x).max(axis=1, keepdims=True)


def frontend(learned=True, gain=None):
    """The release geometry: 128 bands, 256 taps, 150 Hz to 12 kHz."""
    layer = AudioFrontendLayer(128, 448, SR, 2.5, learned_filterbank=learned)
    layer.build((None, int(2.5 * SR), 1))
    if gain is not None:
        layer.scale_filterbank_bands(gain)
    return layer


def move(layer, scale=0.15, seed=0):
    rng = np.random.default_rng(seed)
    for weight in layer.spread_parameters:
        weight.assign(rng.normal(size=weight.shape) * scale)


def taps(layer):
    """``[bands, kernel]`` cosine and sine filters that the convolutions hold."""
    return [k[0].reshape(-1, layer.mel_bins).T for k in layer.full_filterbank()]


def model(learned=True, **kwargs):
    """A tiny model at 24 kHz with a normalized filterbank."""
    tf.keras.utils.set_random_seed(0)
    m = tiny_model(
        num_mels=64, spec_width=128, sample_rate=SR, chunk_duration=2.5, learned_filterbank=learned, **kwargs
    )
    normalize_exposure_bank(m, [noise(1, seed=9)])
    return m


def test_without_the_option_nothing_changes():
    fixed, learned = frontend(False), frontend()
    assert "learned_filterbank" not in fixed.get_config() and not fixed.spread_weights
    assert len(learned.weights) == len(fixed.weights) + 3
    for a, b in zip(fixed.get_weights(), learned.get_weights()[3:], strict=True):
        np.testing.assert_array_equal(a, b)
    # Without learn_filterbank() the layer runs on its taps and trains nothing new.
    x = noise()
    np.testing.assert_array_equal(fixed(x), learned(x))
    assert len(learned.trainable_variables) == len(fixed.trainable_variables)
    with pytest.raises(ValueError, match="without learned_filterbank"):
        fixed.learn_filterbank()


def test_the_start_is_the_fixed_filterbank():
    gain = np.random.default_rng(1).uniform(0.05, 0.3, 128).astype(np.float32)
    layer = frontend(gain=gain)
    before, x = taps(layer), noise()
    y = layer(x).numpy()
    layer.learn_filterbank()
    np.testing.assert_allclose(layer.spread_gains, gain, rtol=1e-5)
    np.testing.assert_allclose(layer(x), y, atol=5e-5 * np.abs(y).max())
    layer.write_filterbank()
    for a, b in zip(taps(layer), before, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())
    spread, mel = layer.band_spread(), mel_frequencies(130, 150, 12000)
    np.testing.assert_allclose(spread.centers, mel[1:-1], rtol=1e-6)
    np.testing.assert_allclose(spread.bandwidths, np.maximum((mel[2:] - mel[:-2]) / 2, 89.52), rtol=1e-4)
    np.testing.assert_allclose(frontend(False).band_spread(), spread, rtol=1e-6)


def test_moved_filters_follow_the_definition():
    """Against the definition written out in float64."""
    gain = np.random.default_rng(1).uniform(0.05, 0.3, 128).astype(np.float32)
    layer = frontend(gain=gain)
    layer.learn_filterbank()
    move(layer)
    layer.write_filterbank()

    gaps, widths = (np.asarray(v, np.float64) for v in layer.spread_parameters)
    mel = mel_frequencies(130, 150, 12000)
    distances = np.diff(mel) * np.exp(3 * gaps)
    edges = 150 + np.append(0, np.cumsum(distances / distances.sum() * 11850))
    centers = edges[1:-1]
    bandwidths = np.maximum((edges[2:] - edges[:-2]) / 2, SR * 6 / (2 * np.pi * 256))
    limit = SR * 4.5 / (2 * np.pi * 256)
    bandwidths = limit + (bandwidths - limit) * np.exp(2 * np.tanh(3 * widths / 2))
    sigmas = SR / (2 * np.pi * bandwidths)
    n = np.arange(256) - 127.5
    filters = np.exp(-0.5 * (n / sigmas[:, None]) ** 2) * np.exp(2j * np.pi * centers[:, None] * n / SR)
    filters *= (np.interp(centers, mel[1:-1], gain) / np.linalg.norm(filters, axis=1))[:, None]

    for have, want in zip(taps(layer), (filters.real, filters.imag), strict=True):
        np.testing.assert_allclose(have, want, atol=2e-5 * np.abs(want).max())
    np.testing.assert_allclose(layer.band_spread().centers, centers, rtol=1e-5)
    np.testing.assert_allclose(layer.band_spread().bandwidths, SR / (2 * np.pi * sigmas), rtol=1e-5)
    assert np.abs(centers - mel[1:-1]).max() > 100
    # The high exposure is the low one at 16 times the gain, and training computes with the same filters.
    kernel = layer.fb[1].get_weights()[0]
    np.testing.assert_array_equal(kernel[..., 128:256], 16 * kernel[..., :128])
    x = noise()
    y = layer(x).numpy()
    layer._learning = False
    np.testing.assert_allclose(layer(x), y, atol=1e-6 * np.abs(y).max())


def test_the_bands_keep_their_order_and_their_range_for_any_parameters():
    layer = frontend()
    for scale in (1, 5, 50):
        move(layer, scale)
        centers, bandwidths = layer.band_spread()
        assert (np.diff(centers) >= 0).all() and centers[0] >= 150 and centers[-1] <= 12000.1
        assert bandwidths.min() > SR * 4.5 / (2 * np.pi * 256) and np.isfinite(bandwidths).all()


@pytest.mark.parametrize("width", [-0.3, -1.0, -2.0, 1.0])
def test_a_narrow_or_wide_band_keeps_a_gradient_for_its_width(width):
    layer = frontend()
    layer.learn_filterbank()
    layer.spread_widths.assign(np.full(128, width))
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(tf.square(layer(noise())))
    assert np.all(tape.gradient(loss, layer.spread_widths).numpy())


def test_a_saved_model_holds_plain_filters_and_trains_on(tmp_path):
    m = model()
    m.get_layer("audio_frontend").learn_filterbank()
    move(m.get_layer("audio_frontend"))
    x = noise()
    y = m(x, training=False).numpy()
    m.save(tmp_path / "m.keras")
    model(learned=False).save(tmp_path / "fixed.keras")
    assert has_learned_filterbank(tmp_path / "m.keras") and not has_learned_filterbank(tmp_path / "fixed.keras")

    loaded = load_keras_model(str(tmp_path / "m.keras"))
    layer = loaded.get_layer("audio_frontend")
    np.testing.assert_allclose(loaded(x, training=False), y, atol=1e-6)
    assert not any(v.trainable for v in layer.spread_weights)
    layer.learn_filterbank()  # as a resumed run does
    np.testing.assert_allclose(loaded(x, training=False), y, atol=1e-6)
    assert [v.trainable for v in layer.spread_weights] == [True, True, False]
    with pytest.raises(ValueError, match="before learn_filterbank"):
        layer.scale_filterbank_bands(np.ones(64))

    rescaled = load_keras_model(str(tmp_path / "m.keras")).get_layer("audio_frontend")
    rescaled.scale_filterbank_bands(np.linspace(0.5, 1, 64))
    with pytest.raises(ValueError, match="differs from its learned spread"):
        rescaled.learn_filterbank()
