"""Training on several input lengths (``train --input_lengths``)."""

from __future__ import annotations

from typing import NamedTuple

import tensorflow as tf

from birdnet_edge.models.any_length import MapGeometry
from birdnet_edge.training.embedding_distillation import finite_audio


class InputLength(NamedTuple):
    """One input length: seconds, samples, share of the batches, and where its stretches start (seconds)."""

    seconds: float
    samples: int
    share: float
    starts: list[float]


def parse_input_lengths(spec: str) -> list[tuple[float, float]]:
    """``(seconds, share)`` pairs from ``"1.25:0.1,2.5:0.6,5:0.3"``.

    Raises:
        ValueError: A malformed pair, a length given twice, or shares that are not positive or do not sum to 1.
    """
    pairs = []
    for part in spec.split(","):
        try:
            seconds, share = (float(v) for v in part.split(":"))
        except ValueError as exc:
            raise ValueError(f"'{part}' is not seconds:share") from exc
        if not (seconds > 0 and share > 0):
            raise ValueError(f"'{part}': the length and the share must be positive")
        pairs.append((seconds, share))
    if len({seconds for seconds, _ in pairs}) < len(pairs):
        raise ValueError("a length is given twice")
    total = sum(share for _, share in pairs)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"the shares sum to {total:g}, not 1")
    return pairs


def plan_input_lengths(pairs: list[tuple[float, float]], model: tf.keras.Model) -> list[InputLength]:
    """The input lengths for one model.

    Raises:
        ValueError: A length is too short for one frame of the feature map.
    """
    geometry = MapGeometry.of(model)
    lengths = []
    for seconds, share in pairs:
        samples = int(geometry.frontend.sample_rate * seconds)
        if geometry.frames(samples) < 1:
            raise ValueError(f"an input length of {seconds:g} s is too short for the model")
        lengths.append(InputLength(seconds, samples, share, geometry.stretch_starts(samples)))
    return lengths


class InputLengthModel(tf.keras.Model):
    """Train a model on inputs of several lengths, on its labels alone.

    Called, it is the student at its own chunk length, so validation and checkpoints see the deployed graph.
    ``train_step`` takes ``[B, samples, 1]`` and one label row per stretch. The loss is the mean over the rows, so
    every batch weighs the same.

    Args:
        student: The model being trained. Its variables are shared.
        network: ``any_length_network(student)``.
    """

    def __init__(self, student: tf.keras.Model, network: tf.keras.Model):
        super().__init__(inputs=student.inputs, outputs=student.outputs, name=student.name)
        self.network = network
        # As in EmbeddingDistilledModel: steps with a repaired input, and steps whose update was dropped.
        self.repaired_inputs = tf.Variable(0, dtype=tf.int64, trainable=False, name="repaired_inputs")
        self.dropped_updates = tf.Variable(0, dtype=tf.int64, trainable=False, name="dropped_updates")

    def train_step(self, data):
        """The default Keras step through the any-length network, without the update when the loss is not finite."""
        x, y = data
        x, bad = finite_audio(x)
        self.repaired_inputs.assign_add(tf.cast(bad, tf.int64))
        with tf.GradientTape() as tape:
            y_pred, _ = self.network(x, training=True)
            loss = self.compute_loss(x=x, y=y, y_pred=y_pred, training=True)
            ok = tf.math.is_finite(loss)
            self._loss_tracker.update_state(
                tf.where(ok, loss, 0.0), sample_weight=tf.shape(x)[0] * tf.cast(ok, tf.int32)
            )
            scaled = self.optimizer.scale_loss(loss)
        variables = self.trainable_weights
        gradients = [g if g is None else tf.where(ok, g, tf.zeros_like(g)) for g in tape.gradient(scaled, variables)]
        self.optimizer.apply_gradients(zip(gradients, variables, strict=True))
        self.dropped_updates.assign_add(tf.cast(tf.logical_not(ok), tf.int64))
        return self.compute_metrics(x, y, y_pred)
