"""Equalize per-band INT8 ranges in the raw frontend without changing its function.

Every internal frontend tensor is quantized per tensor across all bands, and on
the v1.2 raw model a single band sets each range: the median band's typical
filterbank value is below one INT8 step. Three per-band rescalings are exact in
float, so they redistribute the grid without retraining:

1. **Filterbank gain** ``s`` (stage ``fb``). Multiply band c's quadrature
   kernels by ``s_c``. ``|x|``, the magnitude approximation and the per-band
   smoothing are all positively homogeneous per band, so every tensor up to
   ``band_bn`` scales by ``s_c``; ``band_bn`` absorbs it exactly (mean ``*s``,
   variance ``*s^2``, gamma corrected for epsilon).
2. **PWL input gain** ``t`` (stage ``pwl_in``). Scale ``band_bn`` gamma and beta
   by ``t_c`` (so ``band_relu`` scales by ``t_c``) and divide the ``k0`` and
   hinge-shift input weights by ``t_c``.
3. **Hinge gain** ``a`` (stage ``hinge``). Scale hinge i's shift weight and bias
   by ``a_i,c`` (its ReLU output scales by ``a_i,c``) and divide its slope
   ``k_i`` by it.

Per-channel symmetric weight quantization is invariant to a per-output-channel
scale, so the INT8 filterbank kernels are unchanged; what moves is how much of
each activation grid a band gets. The PWL output tensors feed the backbone as
spatial rows, where no per-band freedom exists, and are left alone.

Gains bring every band to the median band's p99.9 magnitude on calibration
inputs. Measured on the v1.2 raw model: +0.028 validation cMAP after
post-training quantization, +0.017 catalog cMAP after QAT, float output
unchanged to 6e-7. See ``docs/dev/int8-parity-plan.md``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import tensorflow as tf

from birdnet_stm32.conversion.split import find_embedding_layer
from birdnet_stm32.training.embedding_gain import EMBEDDING_NORM, embedding_norm

STAGES = ("fb", "pwl_in", "hinge")
EMBEDDING_STAGE = "embedding"  # ``equalize_embedding``: the pooled embedding's channels, on any frontend
PERCENTILE = 99.9
# Largest float output change accepted as "function-preserving".
MAX_OUTPUT_DIFF = 1e-3
# An even embedding's largest channel peaks at about 4 times the median channel; runaway ones reached 25.
MAX_SPREAD = 4.0
# Largest change of a score accepted from scaling the embedding: channels that reached the ReLU6 limit move a little.
MAX_EMBEDDING_DIFF = 0.1


class _Collector:
    """Frontend quantization hook that records per-band values of named tensors."""

    def __init__(self, names: set[str]):
        self.names = names
        self.values: dict[str, list[np.ndarray]] = {}

    def activation(self, name, x):
        if name in self.names:
            a = np.asarray(x)
            self.values.setdefault(name, []).append(a.reshape(-1, a.shape[-1]))
        return x

    def kernel(self, layer, x):
        return layer(x)


def band_percentiles(
    model: tf.keras.Model, frontend, tensors: Iterable[np.ndarray], names: set[str]
) -> dict[str, np.ndarray]:
    """Per-band ``PERCENTILE`` of ``|x|`` for each named frontend tensor."""
    collector = _Collector(names)
    frontend.set_quantization_hook(collector)
    probe = tf.keras.Model(model.inputs, frontend.output)
    try:
        for x in tensors:
            probe(x, training=False)
    finally:
        frontend.set_quantization_hook(None)
    return {n: np.percentile(np.abs(np.concatenate(v)), PERCENTILE, axis=0) for n, v in collector.values.items()}


def spread(p: np.ndarray) -> float:
    """Tensor range over the median band's percentile: what equalization shrinks."""
    return float(p.max() / max(np.median(p), 1e-12))


def gains(p: np.ndarray) -> np.ndarray:
    """Bring every active band to the median band's percentile; leave dead bands alone."""
    target = np.median(p[p > 0]) if np.any(p > 0) else 1.0
    return np.where(p > 1e-9, target / np.maximum(p, 1e-12), 1.0).astype(np.float64)


def equalize_raw_frontend(
    model: tf.keras.Model,
    tensors: Sequence[np.ndarray],
    check: Sequence[np.ndarray],
    stages: Iterable[str] = STAGES,
) -> dict:
    """Equalize ``model``'s raw frontend in place and return a report.

    Args:
        model: Float Keras model with a raw ``audio_frontend`` and a PWL magnitude.
        tensors: Calibration inputs (with batch dimension) that set the gains.
        check: Held-out inputs on which the float output must not change.
        stages: Subset of ``STAGES``.

    Raises:
        ValueError: The model is not a raw frontend, or a stage is unknown. Without a
            PWL only the ``fb`` stage applies; the others are dropped and reported.
        RuntimeError: The float output moved by more than ``MAX_OUTPUT_DIFF``;
            the weights are then already modified and must be discarded.
    """
    stages = set(stages)
    if not stages or not stages <= set(STAGES):
        raise ValueError(f"stages must be a non-empty subset of {STAGES}, got {sorted(stages)}")
    fe = model.get_layer("audio_frontend")
    if fe.mode != "raw":
        raise ValueError("Equalization is written for the raw frontend")
    dropped = sorted(stages - {"fb"}) if fe.mag_scale != "pwl" else []
    if dropped:
        # Without a PWL the band stage's output is the frontend's output, which
        # feeds the backbone as spatial rows: no per-band gain is free there.
        stages = stages & {"fb"}

    mag = fe.mag_layer
    n = fe.name
    hinge_names = [f"{s.name}_relu" for s in mag._pwl_shift_dws]  # noqa: SLF001
    watch = {f"{n}_fb_re", f"{n}_fb_im", f"{n}_magnitude", fe.band_relu.name, *hinge_names}
    reference = np.concatenate([model(x, training=False).numpy() for x in check])
    before = band_percentiles(model, fe, tensors, watch)
    report: dict = {"before": {k: spread(v) for k, v in before.items()}, "stages": sorted(stages)}
    if dropped:
        report["stages_dropped_without_pwl"] = dropped

    if "fb" in stages and fe.exposures > 1:
        # The clamps make a filterbank gain non-linear, and the bank is already
        # equalized: normalize_exposure_bank puts every band's low copy at +-1.
        report["fb_skipped"] = "two-exposure bank: normalized by normalize_exposure_bank"
    elif "fb" in stages:
        # One gain per band for both quadrature banks, so the magnitude stays meaningful.
        s = gains(np.maximum(before[f"{n}_fb_re"], before[f"{n}_fb_im"]))
        fe.scale_filterbank_bands(s)
        _rescale_band_bn(fe.band_bn, s)
        report["fb_gain_range"] = [float(s.min()), float(s.max())]

    if "pwl_in" in stages:
        current = band_percentiles(model, fe, tensors, {fe.band_relu.name})[fe.band_relu.name]
        t = gains(current)
        gamma, beta, mean, var = fe.band_bn.get_weights()
        fe.band_bn.set_weights([(gamma * t).astype(np.float32), (beta * t).astype(np.float32), mean, var])
        (k0,) = mag._pwl_k0_dw.get_weights()  # noqa: SLF001
        mag._pwl_k0_dw.set_weights([(k0 / t[None, None, :, None]).astype(np.float32)])  # noqa: SLF001
        for shift in mag._pwl_shift_dws:  # noqa: SLF001
            w, b = shift.get_weights()
            shift.set_weights([(w / t[None, None, :, None]).astype(np.float32), b])
        report["pwl_in_gain_range"] = [float(t.min()), float(t.max())]

    if "hinge" in stages:
        current = band_percentiles(model, fe, tensors, set(hinge_names))
        for shift, slope, name in zip(mag._pwl_shift_dws, mag._pwl_k_dws, hinge_names, strict=True):  # noqa: SLF001
            a = gains(current[name])
            w, b = shift.get_weights()
            shift.set_weights([(w * a[None, None, :, None]).astype(np.float32), (b * a).astype(np.float32)])
            (k,) = slope.get_weights()
            slope.set_weights([(k / a[None, None, :, None]).astype(np.float32)])
            report[f"{name}_gain_range"] = [float(a.min()), float(a.max())]

    after = band_percentiles(model, fe, tensors, watch)
    report["after"] = {k: spread(v) for k, v in after.items()}
    output = np.concatenate([model(x, training=False).numpy() for x in check])
    report["max_abs_output_diff"] = float(np.max(np.abs(output - reference)))
    if report["max_abs_output_diff"] > MAX_OUTPUT_DIFF:
        raise RuntimeError(
            f"Equalization changed the float model (max output diff {report['max_abs_output_diff']:.2e})"
        )
    return report


def _rescale_band_bn(bn, s: np.ndarray) -> None:
    """Absorb a per-channel input scale ``s`` into a BatchNormalization exactly (epsilon included)."""
    eps = float(bn.epsilon)
    gamma, beta, mean, var = bn.get_weights()
    new_var = var * s**2
    gamma = gamma * np.sqrt(new_var + eps) / (s * np.sqrt(var + eps))
    bn.set_weights([gamma.astype(np.float32), beta, (mean * s).astype(np.float32), new_var.astype(np.float32)])


def normalize_exposure_bank(model: tf.keras.Model, tensors: Sequence[np.ndarray]) -> dict:
    """Scale a two-exposure raw bank so every band's low copy spans exactly +-1.

    The low copy must fill the shared [-1, 1] grid without clipping, band by
    band: this is the filterbank equalization of a two-exposure model, and what
    lets the high copy (always ``raw_exposure_gain`` times the low one) saturate
    at 1/G of the band's range. ``R_b`` is band b's largest ``|value|`` over
    every partial convolution and partial sum of either quadrature component,
    measured with the clamps off. Both copies are divided by ``R_b`` and
    ``band_bn`` absorbs it, so the low path's function is unchanged wherever it
    stays below the clamp; the high path's saturation point moves with it.

    Args:
        model: Float Keras model with a two-exposure raw ``audio_frontend``.
        tensors: Calibration inputs (with batch dimension).

    Returns:
        Report with the range of ``R_b``.
    """
    fe = model.get_layer("audio_frontend")
    if fe.exposures != 2:
        raise ValueError("normalize_exposure_bank needs a two-exposure raw frontend")
    n, m = fe.name, int(fe.mel_bins)
    names = {f"{n}_fb_part_{i}" for i in range(fe.split)} | {f"{n}_fb_sum_{j}" for j in range(1, fe.split)}
    fe._exposure_clamp = False  # noqa: SLF001
    try:
        collector = _Collector(names)
        fe.set_quantization_hook(collector)
        probe = tf.keras.Model(model.inputs, fe.output)
        try:
            for x in tensors:
                probe(x, training=False)
        finally:
            fe.set_quantization_hook(None)
    finally:
        fe._exposure_clamp = True  # noqa: SLF001
    peak = np.max([np.max(np.abs(np.concatenate(v)), axis=0) for v in collector.values.values()], axis=0)
    # Channel layout [low re, high re, low im, high im], m each.
    r = np.maximum(peak[:m], peak[2 * m : 3 * m])
    r = np.where(r > 1e-9, r, 1.0)
    fe.scale_filterbank_bands((1.0 / r).astype(np.float32))
    # band_bn sees both copies as channels, or (compress) their per-band mix,
    # which is linear in the bank and so scales by 1/R_b as well.
    per_bn = 1.0 / r if fe.calib_channels == m else np.concatenate([1.0 / r, 1.0 / r])
    _rescale_band_bn(fe.band_bn, per_bn)
    return {"exposure_norm_range": [float(r.min()), float(r.max())], "exposure_gain": fe.raw_exposure_gain}


def equalize_embedding(
    model: tf.keras.Model, tensors: Sequence[np.ndarray], check: Sequence[np.ndarray], max_spread: float = MAX_SPREAD
) -> dict:
    """Scale the few embedding channels that outgrow the rest down, and the head's weights for them up.

    The pooled embedding has one INT8 step for all channels, and the NPU keeps the final layer's sum in 16 bits. A few
    channels far above the rest coarsen both. The last batch norm's gain and offset of a channel are multiplied by
    ``s``, its row of the head's kernel divided by ``s``. The function stays the same except where the channel reached
    the ReLU6 limit before: there it now passes values above it.

    Args:
        model: Float Keras model with a batch norm ``top_bn``, a pooled embedding and a dense head; edited in place.
        tensors: Calibration inputs (with batch dimension) that measure each channel's peak.
        check: Held-out inputs that measure the change of the output.
        max_spread: Channels peaking above this many times the median channel's peak are scaled to it.

    Returns:
        Report with the number of scaled channels, the spread before and after, and the largest output change.

    Raises:
        RuntimeError: The output moved by more than ``MAX_EMBEDDING_DIFF``; the model must be discarded.
    """
    norm = embedding_norm(model)
    head = model.layers[-1]
    if norm is None or not isinstance(head, tf.keras.layers.Dense):
        return {"embedding_skipped": f"no '{EMBEDDING_NORM}' in front of a dense head"}
    probe = tf.keras.Model(model.inputs, find_embedding_layer(model).output)
    peak = np.max([np.asarray(probe(x, training=False)).max(axis=0) for x in tensors], axis=0)
    limit = max_spread * float(np.median(peak))
    s = np.where(peak > limit, limit / np.maximum(peak, 1e-12), 1.0).astype(np.float32) if limit > 0 else None
    report = {"embedding_spread_before": spread(peak), "embedding_channels_scaled": 0}
    if s is None or (s == 1.0).all():
        return report
    reference = np.concatenate([model(x, training=False).numpy() for x in check])
    norm.gamma.assign(norm.gamma * s)
    norm.beta.assign(norm.beta * s)
    kernel, *bias = head.get_weights()
    head.set_weights([kernel / s[:, None], *bias])
    diff = float(np.abs(np.concatenate([model(x, training=False).numpy() for x in check]) - reference).max())
    after = np.max([np.asarray(probe(x, training=False)).max(axis=0) for x in tensors], axis=0)
    report.update(
        embedding_channels_scaled=int((s < 1).sum()),
        embedding_smallest_scale=float(s.min()),
        embedding_spread_after=spread(after),
        embedding_max_output_diff=diff,
    )
    if diff > MAX_EMBEDDING_DIFF:
        raise RuntimeError(f"Scaling the embedding changed the float model (max output diff {diff:.2e})")
    return report
