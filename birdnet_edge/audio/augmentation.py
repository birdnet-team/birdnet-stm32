"""SpecAugment (frequency/time masking) on the frontend output, in the graph, and rounding of the audio to 8 bits.

The frontend computes the spectrogram inside the model, out of the loader's reach, so
``spec_augment_tf`` masks it there. Mixup works on whole batches in TensorFlow ops:
``birdnet_edge.data.generator.mixup_batch``.
"""

import tensorflow as tf


def spec_augment_tf(
    spec: tf.Tensor,
    freq_mask_max: int = 8,
    time_mask_max: int = 25,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> tf.Tensor:
    """SpecAugment in TensorFlow ops on a batch ``[B, F, T, C]``, each sample masked independently.

    Runs on the frontend output during training only.

    Masked cells take their band's median over time in the same sample (per channel), not
    zero: the frontend maps silence to a band-dependent floor (median ~0.23 on
    N6-B0), so zeros would be a pattern no real input produces. Mask widths are drawn
    uniformly from ``[0, max)``.
    """
    shape = tf.shape(spec)
    b, f, t = shape[0], shape[1], shape[2]
    fill = tf.sort(spec, axis=2)[:, :, t // 2 : t // 2 + 1, :]  # [B, F, 1, C]: the band's median over time

    def _band_mask(n, length, max_width):
        pos = tf.range(length)[None, None, :]  # [1, 1, L]
        width = tf.random.uniform([b, n, 1], 0, tf.maximum(1, tf.minimum(max_width, length)), dtype=tf.int32)
        start = tf.cast(tf.random.uniform([b, n, 1]) * tf.cast(tf.maximum(1, length - width), tf.float32), tf.int32)
        return tf.reduce_any((pos >= start) & (pos < start + width), axis=1)  # [B, L]

    fmask = _band_mask(num_freq_masks, f, freq_mask_max)[:, :, None, None]
    tmask = _band_mask(num_time_masks, t, time_mask_max)[:, None, :, None]
    return tf.where(fmask | tmask, fill, spec)


# Step of the converted model's INT8 input: 256 levels over the peak-normalized range [-1, 1], zero on the grid.
AUDIO_STEP = 2.0 / 255.0


def round_audio(
    samples: tf.Tensor, probability: float, noise_low_db: float | None = None, noise_high_db: float | None = None
) -> tf.Tensor:
    """Round a random share of the inputs ``[B, T, 1]`` to the grid that the INT8 model quantizes its input to.

    The grid applies to the audio at peak 1; a mix with a lower peak is rounded on the grid scaled to its peak, as if
    it were peak-normalized first, and keeps its level. With a noise range, white noise at a random level between the
    two (dB relative to the input's RMS) is added to these inputs before the rounding.
    """
    batch = tf.shape(samples)[0]
    x = samples
    if noise_low_db is not None:
        level = tf.random.uniform([batch, 1, 1], noise_low_db, noise_high_db)
        rms = tf.sqrt(tf.reduce_mean(tf.square(samples), axis=1, keepdims=True))
        x = x + rms * tf.pow(10.0, level / 20.0) * tf.random.normal(tf.shape(samples))
    step = tf.reduce_max(tf.abs(x), axis=1, keepdims=True) * AUDIO_STEP
    rounded = tf.clip_by_value(tf.round(tf.math.divide_no_nan(x, step)), -128.0, 127.0) * step
    chosen = tf.random.uniform([batch, 1, 1]) < probability
    return tf.where(chosen, rounded, samples)
