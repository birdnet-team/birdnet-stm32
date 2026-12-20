"""Binary cross-entropy that leaves out classes with an unknown target.

A target below 0 (``birdnet_stm32.data.teacher.MASKED``) marks a class whose presence in the chunk is unknown:
a label set that names only some species, or a teacher score in the band where it is neither heard nor ruled out.
Such an entry adds nothing to the loss. The mean runs over all classes, as in Keras' ``binary_crossentropy``, so a
sample without masked classes has the same loss as before.
"""

from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="birdnet_stm32")
def masked_bce(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Per-sample BCE on probabilities, zero on entries with ``y_true < 0``."""
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    known = tf.cast(y_true >= 0.0, tf.float32)
    t = tf.clip_by_value(y_true, 0.0, 1.0)
    p = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    bce = -(t * tf.math.log(p) + (1.0 - t) * tf.math.log(1.0 - p))
    return tf.reduce_mean(bce * known, axis=-1)


class ClippedAUC(tf.keras.metrics.AUC):
    """AUC that reads a masked target (-1) as absent, so training metrics stay defined."""

    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(tf.clip_by_value(tf.cast(y_true, tf.float32), 0.0, 1.0), y_pred, sample_weight)
