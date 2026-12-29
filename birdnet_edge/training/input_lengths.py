"""Training on several input lengths (``train --input_lengths``)."""

from __future__ import annotations

from typing import NamedTuple

import tensorflow as tf

from birdnet_edge.models.any_length import MapGeometry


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

    def train_step(self, data):
        """The default Keras step through the any-length network."""
        x, y = data
        with tf.GradientTape() as tape:
            y_pred, _ = self.network(x, training=True)
            loss = self.compute_loss(x=x, y=y, y_pred=y_pred, training=True)
            self._loss_tracker.update_state(loss, sample_weight=tf.shape(x)[0])
            scaled = self.optimizer.scale_loss(loss)
        variables = self.trainable_weights
        self.optimizer.apply_gradients(zip(tape.gradient(scaled, variables), variables, strict=True))
        return self.compute_metrics(x, y, y_pred)
