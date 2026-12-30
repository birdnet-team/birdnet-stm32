"""The learned frequency spread of the frontend's filterbank (``train --learned_filterbank``).

Every filter stays a Gabor pair. Trained are where the filters sit and how wide they are:

- The distances between neighboring centers are ``softmax(log(mel distances) + STEP * gaps)`` of the range between the
  lowest and the highest frequency. The centers keep their order and stay in the range for any value of ``gaps``.
- The bandwidth of a band is ``limit + (base - limit) * exp(2 * tanh(STEP * width / 2))``. ``base`` is the bandwidth of
  the fixed filterbank at its center spacing: half the distance between its neighbors, and at least that of a Gaussian
  with a sigma of ``kernel / 6`` taps. ``limit`` is the bandwidth at a sigma of ``kernel / 4.5`` taps, which no band
  reaches, so a narrow band keeps a gradient.
- A filter has unit energy times a gain. The gain is a fixed function of the center frequency, measured once on the
  normalized fixed filterbank, so a band that moves stays near the same level under the clamp. It has no gradient.

With ``gaps`` and ``widths`` at 0 the filters are those of the fixed filterbank.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import tensorflow as tf

from birdnet_edge.audio.mel import mel_frequencies

# Scale of the parameters. An Adam step moves a parameter by about the learning rate, so this is a factor on the
# learning rate of the spread. It is part of what the parameters mean and the same for every model; a long run lowers
# the learning rate instead (:func:`rate_factor`).
STEP = 3.0
STEP_RUN = 58_680  # training steps of the runs that STEP was set with
WIDTH_RANGE = 2.0  # log of the largest change of a bandwidth's distance to the limit: a factor of 7.4
RANGES_HZ = (0, 500, 1000, 2000, 4000, 8000)  # lower edges of the frequency ranges in the summary


class Spread(NamedTuple):
    """Center and bandwidth of every band in Hz. The bandwidth is one standard deviation of the frequency response."""

    centers: np.ndarray
    bandwidths: np.ndarray


def rate_factor(steps: int) -> float:
    """Factor on the learning rate of the spread in a run of ``steps`` training steps, at most 1.

    The random part of the movement grows with the square root of the steps, so the factor falls with it.
    """
    return min(1.0, math.sqrt(STEP_RUN / max(1, steps)))


class FilterSpread:
    """Gabor filters from the parameters ``gaps [bands + 1]``, ``widths [bands]`` and ``gains [bands]``.

    Args:
        bands: Number of filters.
        kernel: Filter length in samples.
        sample_rate: Sampling rate in Hz.
        fmin: Lower end of the range in Hz.
        fmax: Upper end of the range in Hz.
    """

    def __init__(self, bands: int, kernel: int, sample_rate: int, fmin: float, fmax: float):
        self.bands, self.kernel, self.sample_rate = int(bands), int(kernel), int(sample_rate)
        self.fmin, self.fmax = float(fmin), float(fmax)
        self.edges = mel_frequencies(self.bands + 2, self.fmin, self.fmax)
        self.mel_centers = self.edges[1:-1]

    def _centers_and_sigmas(self, gaps, widths):
        """Centers in Hz and widths of the Gaussians in taps, both float32 ``[bands]``."""
        start = tf.constant(np.log(np.diff(self.edges)), tf.float32)
        distances = (self.fmax - self.fmin) * tf.nn.softmax(start + STEP * tf.convert_to_tensor(gaps))
        edges = tf.concat([[0.0], tf.cumsum(distances)], 0) + self.fmin
        spacing = (edges[2:] - edges[:-2]) / 2.0
        limit, narrowest = (self.sample_rate * k / (2 * np.pi * self.kernel) for k in (4.5, 6))
        factor = tf.exp(WIDTH_RANGE * tf.tanh(STEP * tf.convert_to_tensor(widths) / WIDTH_RANGE))
        bandwidths = limit + (tf.maximum(spacing, narrowest) - limit) * factor
        return edges[1:-1], self.sample_rate / (2 * np.pi * bandwidths)

    def _gains_at(self, centers, gains):
        """``gains``, given at the mel centers, interpolated at ``centers``; constant outside the mel centers."""
        grid, x = tf.constant(self.mel_centers, tf.float32), tf.stop_gradient(centers)
        i = tf.clip_by_value(tf.searchsorted(grid, x, side="right") - 1, 0, self.bands - 2)
        left, right = tf.gather(grid, i), tf.gather(grid, i + 1)
        t = tf.clip_by_value((x - left) / (right - left), 0.0, 1.0)
        return tf.gather(gains, i) * (1 - t) + tf.gather(gains, i + 1) * t

    def taps(self, gaps, widths, gains):
        """The cosine and the sine filters, each float32 ``[kernel, bands]``."""
        centers, sigmas = self._centers_and_sigmas(gaps, widths)
        n = tf.constant(np.arange(self.kernel) - (self.kernel - 1) / 2, tf.float32)[:, None]
        envelope = tf.exp(-0.5 * tf.square(n / sigmas))
        phase = 2 * np.pi / self.sample_rate * n * centers
        real, imag = envelope * tf.cos(phase), envelope * tf.sin(phase)
        norm = tf.sqrt(tf.reduce_sum(tf.square(real) + tf.square(imag), 0))
        scale = self._gains_at(centers, tf.convert_to_tensor(gains))
        return real / norm * scale, imag / norm * scale

    def spread(self, gaps, widths) -> Spread:
        """Center and bandwidth of every band, for reports and figures."""
        centers, sigmas = (v.numpy().astype(np.float64) for v in self._centers_and_sigmas(gaps, widths))
        return Spread(centers, self.sample_rate / (2 * np.pi * sigmas))

    def summary(self, gaps, widths) -> dict:
        """Bands per frequency range, how far they moved from the mel centers, and how close they are to their limits.

        The movement of a band is in units of the distance between the mel bands at its place. A band counts as
        narrowest within 2% of the smallest bandwidth that its parameter can give it at its present spacing.
        """
        centers, bandwidths = self.spread(gaps, widths)
        narrowest = self.spread(gaps, np.full(self.bands, -1e3, np.float32)).bandwidths
        top = int(self.fmax)
        edges = [f for f in RANGES_HZ if f < top] + [top]
        counts = np.histogram(centers, [*edges[:-1], top + 1])[0]
        moved = np.abs(centers - self.mel_centers) / ((self.edges[2:] - self.edges[:-2]) / 2)
        return {
            "bands_per_range": {f"{a}-{b}": int(c) for a, b, c in zip(edges[:-1], edges[1:], counts, strict=True)},
            "median_movement": round(float(np.median(moved)), 3),
            "largest_movement": round(float(moved.max()), 3),
            "narrowest_bands": int((bandwidths <= 1.02 * narrowest).sum()),
            "smallest_distance_hz": round(float(np.diff(centers).min()), 2),
            "largest_parameter": round(float(max(np.abs(np.asarray(v)).max() for v in (gaps, widths))), 3),
        }
