"""Validation utilities for comparing Keras vs. TFLite model outputs."""

from collections.abc import Callable, Iterable

import numpy as np
import tensorflow as tf
from scipy.special import expit

# Smallest cosine similarity between the probabilities of the float and the INT8 model, on class-stratified recordings.
# Release 2.6 and its regional models, 256 recordings: mean 0.92 to 0.95, fifth percentile 0.62 to 0.84. A constant
# output, the output for another recording and classes shifted by one reach a mean of 0.62 and a fifth percentile of
# 0.12 at most. The limits lie between the two groups, nearer the good models in the mean.
# On logits all of these are above 0.97: nearly every logit is far below 0, so all vectors point the same way.
MIN_COSINE_MEAN = 0.85
MIN_COSINE_P05 = 0.40


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Cosine similarity between two flattened arrays.

    When both vectors have negligible magnitude (e.g., background/noise class
    predictions near zero), returns 1.0 since both models agree on "no detection".

    Args:
        a: Flattened predictions from Keras.
        b: Flattened predictions from TFLite.
        eps: Small constant to avoid division-by-zero.

    Returns:
        Cosine similarity in [-1, 1].
    """
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    # Both near-zero: models agree on no-detection — treat as perfect match
    if an < eps and bn < eps:
        return 1.0
    # One near-zero but not both: genuine disagreement
    if an < eps or bn < eps:
        return 0.0
    return float(np.dot(a, b) / (an * bn))


def pearson_correlation(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Pearson correlation coefficient between two flattened arrays.

    Args:
        a: Flattened predictions from Keras.
        b: Flattened predictions from TFLite.
        eps: Small constant to guard against zero variance.

    Returns:
        Pearson r in [-1, 1].
    """
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < eps:
        return 1.0
    return float(np.dot(a, b) / denom)


def parity_metrics(
    reference: Callable[[np.ndarray], np.ndarray],
    candidate: Callable[[np.ndarray], np.ndarray],
    rep_data_gen: Callable[[], Iterable[list[np.ndarray]]],
    label: str = "",
    logits: bool | None = None,
) -> dict[str, float]:
    """Compare two prediction functions sample by sample and summarize the gap.

    Tail statistics are included alongside the means so a high average cannot
    hide a handful of badly quantized inputs.

    Args:
        reference: Callable mapping one input batch to the reference output.
        candidate: Callable mapping the same batch to the candidate output.
        rep_data_gen: Callable returning an iterable of ``[input_tensor]``.
        label: Optional prefix for the printed summary lines.
        logits: Whether class scores are logits (``True``) or probabilities (``False``); ``None`` for other outputs,
            such as embeddings.

    Returns:
        Distribution statistics for cosine similarity, MSE, MAE, and Pearson
        correlation. For class scores also ``probability_cosine_*``, the similarity of the probabilities, which
        :func:`gate_failures` reads.
    """
    cos_list, mse_list, mae_list, pcc_list, probability_list = [], [], [], [], []

    for sample in rep_data_gen():
        inputs = np.asarray(sample[0], dtype=np.float32)
        a = np.asarray(reference(inputs)).reshape(-1).astype(np.float64)
        b = np.asarray(candidate(inputs)).reshape(-1).astype(np.float64)

        cos_list.append(cosine_similarity(a, b))
        mse_list.append(float(np.mean((a - b) ** 2)))
        mae_list.append(float(np.mean(np.abs(a - b))))
        pcc_list.append(pearson_correlation(a, b))
        if logits is not None:
            probability_list.append(cosine_similarity(expit(a), expit(b)) if logits else cos_list[-1])

    prefix = f"{label} " if label else ""

    def _summ(name: str, vals: list[float]):
        if vals:
            print(
                f"{prefix}{name}: mean={np.mean(vals):.6f}  std={np.std(vals):.6f}  "
                f"min={np.min(vals):.6f}  max={np.max(vals):.6f}"
            )

    _summ("cosine of the probabilities", probability_list)
    _summ("cosine", cos_list)
    _summ("mse", mse_list)
    _summ("mae", mae_list)
    _summ("pearson_r", pcc_list)

    def _stats(name: str, values: list[float], empty: float) -> dict[str, float]:
        if not values:
            return {
                f"{name}_mean": empty,
                f"{name}_std": empty,
                f"{name}_min": empty,
                f"{name}_p05": empty,
                f"{name}_median": empty,
                f"{name}_p95": empty,
                f"{name}_max": empty,
            }
        array = np.asarray(values, dtype=np.float64)
        return {
            f"{name}_mean": float(np.mean(array)),
            f"{name}_std": float(np.std(array)),
            f"{name}_min": float(np.min(array)),
            f"{name}_p05": float(np.percentile(array, 5)),
            f"{name}_median": float(np.median(array)),
            f"{name}_p95": float(np.percentile(array, 95)),
            f"{name}_max": float(np.max(array)),
        }

    metrics: dict[str, float] = {"num_samples": float(len(cos_list))}
    metrics.update(_stats("cosine", cos_list, 0.0))
    metrics.update(_stats("mse", mse_list, float("inf")))
    metrics.update(_stats("mae", mae_list, float("inf")))
    metrics.update(_stats("pearson", pcc_list, 0.0))
    if logits is not None:
        metrics.update(_stats("probability_cosine", probability_list, 0.0))
    return metrics


def gate_failures(metrics: dict[str, float], min_mean: float, min_p05: float) -> list[str]:
    """What keeps a converted model from passing: one line per limit missed (a limit of 0 is off)."""
    limits = {"mean": min_mean, "p05": min_p05}
    values = {name: metrics[f"probability_cosine_{name}"] for name in limits}
    return [
        f"{name} cosine of the probabilities {values[name]:.4f} < {limit:.4f}"
        for name, limit in limits.items()
        if limit > 0 and not values[name] >= limit
    ]


def validate_models(
    keras_model: tf.keras.Model,
    tflite_model_path: str,
    rep_data_gen: Callable[[], Iterable[list[np.ndarray]]],
    logits: bool,
) -> dict[str, float]:
    """Compare Keras vs. TFLite predictions and print summary statistics.

    Runs the TFLite interpreter without delegates to minimize numeric differences.

    Args:
        keras_model: Loaded Keras model.
        tflite_model_path: Path to the converted .tflite model.
        rep_data_gen: Callable returning an iterable of [input_tensor].
        logits: Whether the models emit logits (else probabilities).

    Returns:
        The statistics of :func:`parity_metrics`.  Tail statistics are included so a high mean cannot hide
        badly quantized inputs.
    """
    # Go through the shared runner so INT8-I/O models are quantized/dequantized
    # exactly the way evaluation and deployment will do it.
    from birdnet_edge.models.runners import TFLiteRunner

    runner = TFLiteRunner(tflite_model_path)
    in_det = runner.interpreter.get_input_details()[0]
    out_det = runner.interpreter.get_output_details()[0]

    print(
        f"TFLite input shape: {in_det['shape']} ({np.dtype(in_det['dtype']).name}), "
        f"output shape: {out_det['shape']} ({np.dtype(out_det['dtype']).name})"
    )

    return parity_metrics(
        lambda inputs: keras_model(inputs, training=False).numpy(),
        runner.predict,
        rep_data_gen,
        logits=logits,
    )


ANY_LENGTH_SECONDS = (1.25, 2.5, 3.0, 5.0, 6.4, 10.0)


def any_length_parity(
    model: tf.keras.Model,
    predict: Callable[[np.ndarray], np.ndarray],
    samples_at: Callable[[float], Iterable[list[np.ndarray]]],
    logits: bool,
    lengths: tuple[float, ...] = ANY_LENGTH_SECONDS,
) -> dict[str, dict[str, float]]:
    """Compare an any-length file with the network that training uses for every length.

    Args:
        model: The Keras model.
        predict: Scores ``[1, classes]`` of an input ``[1, samples, 1]``.
        samples_at: Yields ``[audio]`` items of a length in seconds, peak-normalized. For a hybrid model, which has
            one length, its spectrograms.
        logits: Whether the models emit logits (else probabilities).
        lengths: Input lengths in seconds.

    Returns:
        Per length: the number of samples and the largest difference of any class score, as
        the models give it and as a probability.
    """
    from birdnet_edge.models.any_length import any_length_network

    hybrid = len(model.inputs[0].shape) == 4
    network = (lambda x, training: [model(x, training=training)]) if hybrid else any_length_network(model)
    results = {}
    for seconds in lengths:
        errors, count = np.zeros(2), 0
        for (audio,) in samples_at(seconds):
            want = np.asarray(network(audio, training=False)[0]).max(axis=0)
            # At another volume: the file normalizes by itself.
            got = np.asarray(predict(audio if hybrid else 0.25 * audio))[0]
            as_probability = expit(got) - expit(want) if logits else got - want
            errors = np.maximum(errors, [np.abs(got - want).max(), np.abs(as_probability).max()])
            count += 1
        if not count:
            raise RuntimeError(f"No audio to compare the models on at {seconds:g} s")
        results[f"{seconds:g}"] = {"samples": count, "max_error": errors[0], "max_probability_error": errors[1]}
    return results
