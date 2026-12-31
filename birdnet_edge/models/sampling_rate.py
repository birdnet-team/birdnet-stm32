"""The audio frontend on input of another sampling rate than the model was trained at.

A model runs on another rate by resampling its input, or by resampling its filters: the output of a filter on resampled
audio is a weighted sum of the resampled samples, each of them a weighted sum of the original ones. The weights of the
original samples are taps for the original rate. :class:`ResampledFrontend` has these taps. Its spectrogram is that of
the resampled audio up to float32 rounding, for any taps: fixed or learned filters, with a gain per band or without. The
resampling is ``audio.io.fast_resample``, that of the training.

- Everything above half the lower of the two rates is removed by the resampling filter in the taps.
- The hop is a fraction of a sample at most rates (117.6 samples at 22,050 Hz). The frames then repeat after a few
  frames and a whole number of samples (5 frames, 588 samples), and every frame of that group has filters of its own.
  No frame time is rounded.
- Each partial filterbank is resampled by itself, so the clamps act on the same values as at the trained rate.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import tensorflow as tf
from scipy.signal import firwin

from birdnet_edge.models.frontend import EXPOSURE_GAIN, AudioFrontendLayer

# Most frames before the frame times are a whole number of samples again. A hop is a multiple of 16 samples, so every
# model for 24 kHz fits 16, 22.05, 32, 44.1 and 48 kHz within 10; the default hop of 128 samples needs at most 5.
MAX_GROUP = 10
# scipy.signal.resample_poly's filter: a Kaiser window over this many samples of the lower rate to each side.
RESAMPLING_REACH = 10
RESAMPLING_BETA = 5.0


def resampling_weights(first: int, count: int, ratio: Fraction) -> tuple[int, np.ndarray]:
    """What ``count`` samples from ``first`` on of resampled audio take from the samples of the input.

    Args:
        first: First sample at the new rate.
        count: Number of samples at the new rate.
        ratio: New rate divided by the input's.

    Returns:
        The first input sample with a weight, which can be negative, and the weights ``[count, input samples]``.
    """
    up, down = ratio.numerator, ratio.denominator
    half = RESAMPLING_REACH * max(up, down)
    taps = up * firwin(2 * half + 1, 1.0 / max(up, down), window=("kaiser", RESAMPLING_BETA))
    out = np.arange(first, first + count) * down
    begin, end = -((half - int(out[0])) // up), (int(out[-1]) + half) // up
    at = out[:, None] - np.arange(begin, end + 1) * up + half
    return begin, np.where((at >= 0) & (at <= 2 * half), taps[np.clip(at, 0, 2 * half)], 0.0)


class ResampledFrontend(AudioFrontendLayer):
    """:class:`AudioFrontendLayer` for input at ``input_rate``; made from a trained one by :func:`resampled_frontend`.

    ``sample_rate`` stays the rate of the trained model. ``geom`` and the arguments of :meth:`set_full_filterbank`
    are in its samples.

    Args:
        input_rate: Sampling rate of the input in Hz.
        **kwargs: The arguments of :class:`AudioFrontendLayer`.

    Raises:
        ValueError: The frame times at this rate do not repeat within ``MAX_GROUP`` frames.
    """

    def __init__(self, input_rate: int, **kwargs: Any):
        self._input_rate = int(input_rate)
        super().__init__(**kwargs)

    @property
    def input_rate(self) -> int:
        """Sampling rate of the input in Hz."""
        return self._input_rate

    def _filterbank_layers(self, count: int, stride: int) -> list:
        """One convolution per partial filterbank and frame of a group."""
        g = self.geom
        self._ratio = Fraction(self.sample_rate, self.input_rate)
        hop = g.hop / self._ratio
        if hop.denominator > MAX_GROUP:
            raise ValueError(
                f"The frames of a model for {self.sample_rate} Hz have no equivalent at {self.input_rate} Hz; use a "
                "multiple of 75 or 125 Hz for a model with the default sampling rate and frames"
            )
        # (first input sample, input samples) of every partial filterbank of every frame of a group.
        self._reach = [None] * count * hop.denominator
        self._group = hop.denominator
        for i in range(count):
            for p in range(self._group):
                begin, weights = resampling_weights(p * g.hop + i * g.fold, g.fold, self._ratio)
                self._reach[i * self._group + p] = (begin, weights.shape[1])
        self._period = int(hop * self._group)
        if max(size for _, size in self._reach) > self._period:
            raise ValueError(f"A hop of {float(hop):g} samples at {self.input_rate} Hz is too short for the filters")
        return super()._filterbank_layers(len(self._reach), 1)

    def _build_filterbank(self) -> None:
        for conv, (_, size) in zip(self.fb, self._reach, strict=True):
            conv.build(tf.TensorShape([None, 1, None, size]))

    def set_full_filterbank(self, re_kernel: np.ndarray, im_kernel: np.ndarray) -> None:
        """Load the filters of the trained rate, ``[1, kernel, fold, M]``, resampled to the rate of the input."""
        g = self.geom
        for i in range(self.split):
            re_i, im_i = (k[0, i].astype(np.float64) for k in (re_kernel, im_kernel))
            taps = np.concatenate([re_i, EXPOSURE_GAIN * re_i, im_i, EXPOSURE_GAIN * im_i], axis=-1)
            for p in range(self._group):
                _, weights = resampling_weights(p * g.hop + i * g.fold, g.fold, self._ratio)
                self.fb[i * self._group + p].set_weights([(weights.T @ taps)[None, None].astype(np.float32)])

    def full_filterbank(self):
        """The filters of the trained rate cannot be read back.

        Raises:
            ValueError: Always.
        """
        raise ValueError("the filterbank is resampled: read the filters from the model at its trained rate")

    def _trained_samples(self, samples):
        """Samples at the trained rate that an input of ``samples`` samples (an int or a tensor) covers."""
        up, down = self._ratio.numerator, self._ratio.denominator
        return samples // down * up + samples % down * up // down  # in two steps: a long input fits INT32

    def frames_at(self, samples):
        """Output frames of an input of ``samples`` samples (an int or a tensor) that is not the chunk length."""
        return super().frames_at(self._trained_samples(samples))

    def layout(self, samples):
        """Folds at the trained rate, filterbank frames and output frames of an input of ``samples`` samples."""
        g = self.geom
        if isinstance(samples, int) and samples == self.chunk_samples:
            return g.crop // g.fold, g.frames, self.spec_width
        folds = self._trained_samples(samples) // g.fold
        return folds, (folds - g.kernel) // g.stride + 1, self.frames_at(samples)

    def group_start(self, index, frames: int):
        """First input sample of group ``index`` (an int or a tensor), each group ``frames`` output frames long."""
        return index * (frames * self._period) // self._group

    def partial_filterbanks(self, inputs, folds, frames):
        """Yield the output ``[B, 1, frames, filters]`` of every partial filterbank, clamped.

        The input is cut into pieces of one group of frames. A partial filterbank of one frame of the group reads the
        same samples of every piece: a slice of the channels.
        """
        lead = -min(begin for begin, _ in self._reach)
        groups = (frames + self._group - 1) // self._group
        samples = tf.shape(inputs)[1] if inputs.shape[1] is None else inputs.shape[1]
        largest = max if isinstance(samples, int) else tf.maximum
        # The resampling filter reaches beyond both ends, where the audio is silent.
        end = lead + max(begin for begin, _ in self._reach) + groups * self._period
        y = tf.pad(inputs, [[0, 0], [lead, largest(end - lead - samples, 0)], [0, 0]])

        def outputs(conv, begin, size):
            pieces = tf.reshape(
                y[:, lead + begin : lead + begin + groups * self._period, :], [-1, 1, groups, self._period]
            )
            return self._exposure_clip(self._quantized_call(conv, pieces[:, :, :, :size]))

        for i in range(self.split):
            rows = slice(i * self._group, (i + 1) * self._group)
            parts = [outputs(conv, *reach) for conv, reach in zip(self.fb[rows], self._reach[rows], strict=True)]
            if self._group == 1:
                yield parts[0]
            else:
                joined = tf.reshape(tf.concat(parts, axis=-1), [-1, 1, groups * self._group, 2 * self.band_channels])
                yield joined[:, :, :frames, :]

    def get_config(self):
        """Return a serializable configuration for model saving/loading."""
        return {**super().get_config(), "input_rate": self.input_rate}


def resampled_frontend(frontend: AudioFrontendLayer, input_rate: int) -> ResampledFrontend:
    """A copy of ``frontend`` for input at ``input_rate``. The filters are read from its taps, not from its spread.

    Raises:
        ValueError: The rate has no frames that match those of the model, or ``frontend`` is resampled itself.
    """
    if isinstance(frontend, ResampledFrontend):
        raise ValueError("the model was changed to another sampling rate already: start from the trained one")
    frontend.write_filterbank()
    config = {k: v for k, v in frontend.get_config().items() if k != "learned_filterbank"}
    copy = ResampledFrontend(input_rate=input_rate, **config)
    copy.build((None, copy.chunk_samples, 1))
    for name in ("band_smooth", "exposure_mix", "band_bn", "mag_layer"):
        getattr(copy, name).set_weights(getattr(frontend, name).get_weights())
    copy.set_full_filterbank(*frontend.full_filterbank())
    return copy
