"""Keep single channels of the pooled embedding from outgrowing the rest.

The pooled embedding is quantized with one INT8 step for all channels, and the NPU keeps the sum of the final dense
layer in 16 bits. A few channels with a large batch-norm gain set that step: the other channels then use a few of the
255 levels, and the sum falls into few steps on the chip. Two bounds on the last batch norm (gain at most ``cap``,
offset at most 0) limit how large a channel's average can get. They act on the weights and cost nothing at inference.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

EMBEDDING_NORM = "top_bn"
# Largest gain over the median gain. Runs with an even embedding stay below 1.7.
WARN_RATIO = 2.0


class AtMost(tf.keras.constraints.Constraint):
    """Clip a weight to ``limit`` from above after each optimizer step."""

    def __init__(self, limit: float):
        self.limit = float(limit)

    def __call__(self, w):
        return tf.minimum(w, tf.cast(self.limit, w.dtype))

    def get_config(self) -> dict:
        return {"limit": self.limit}


def embedding_norm(model: tf.keras.Model) -> tf.keras.layers.BatchNormalization | None:
    """The batch norm in front of the pooled embedding, also inside a wrapping train model; None without one."""
    for layer in model._flatten_layers():  # noqa: SLF001
        if layer.name == EMBEDDING_NORM:
            return layer
    return None


def cap_embedding_gain(model: tf.keras.Model, cap: float) -> None:
    """Bound the last batch norm's gain by ``cap`` and its offset by 0 for the rest of the training run.

    The bounds sit on the variables, not in the layer config, so a checkpoint loads without them and a resumed run
    sets them again.

    Raises:
        ValueError: The cap is not positive, or the backbone has no batch norm in front of the embedding.
    """
    if cap <= 0:
        raise ValueError(f"embedding gain cap must be positive, got {cap}")
    norm = embedding_norm(model)
    if norm is None:
        raise ValueError(f"--embedding_gain_cap needs a backbone with a '{EMBEDDING_NORM}' layer")
    for weight, limit in ((norm.gamma, cap), (norm.beta, 0.0)):
        weight.constraint = AtMost(limit)
        weight.assign(tf.minimum(tf.convert_to_tensor(weight), limit))


class EmbeddingGainMonitor(tf.keras.callbacks.Callback):
    """Print the last batch norm's median and largest gain per epoch, with a warning when a few channels run away."""

    def on_epoch_end(self, epoch, logs=None):
        norm = embedding_norm(self.model)
        if norm is None:
            return
        gain = np.abs(np.asarray(norm.gamma))
        median, top = float(np.median(gain)), float(gain.max())
        limit = WARN_RATIO * median
        print(
            f"\nEmbedding gain: median {median:.2f}, largest {top:.2f}, {int((gain > limit).sum())} channels above {limit:.2f}"
        )
        if top > limit:
            print(
                "WARNING: a few embedding channels outgrow the rest; the INT8 model loses resolution (--embedding_gain_cap)"
            )
