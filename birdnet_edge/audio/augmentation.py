"""SpecAugment (frequency/time masking) on the frontend output, in the graph.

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
