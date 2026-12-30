"""AudioFrontendLayer: the audio frontend inside the model, for the STM32N6 NPU.

The layer turns a peak-normalized waveform ``[B, samples, 1]`` into a
mel-like spectrogram ``[B, mel_bins, spec_width, 1]``: a fixed Gabor
quadrature filterbank, an L1 envelope, a per-band smoother and normalization,
a knee compressor over two exposures of the filterbank, and a piecewise-linear
magnitude curve.

Design constraints, in priority order:

1. **Cover the signal.** The filterbank kernel is at least as long as its hop,
   so every input sample reaches at least one output frame, and the analysis
   window is long enough to resolve bird harmonics.
2. **Represent magnitude, not phase.** A single real-valued bandpass filter
   oscillates with the carrier; sampling it at the hop rate aliases. The
   filterbank therefore emits a quadrature (cosine/sine) pair, and the
   envelope is ``|re| + |im|``: within 17% of the true modulus on its own, and
   the band smoother averages the ripple away (per-band correlation 0.998).
3. **Stay on the NPU.** No global reductions and no data-dependent scaling:
   every op here is a convolution, an elementwise op, or a layout change.
   Per-band calibration is learned (BatchNorm and the magnitude curve) rather
   than computed per sample at inference time.
4. **Compute the same thing on the NPU.** Compiling onto the NPU is not enough;
   the arithmetic has to survive it. Two measured NPU defects shape the layer:
   the filterbank is split into partial convolutions of one kernel row each
   (``RAW_SPLIT``) and ``|x|`` is built from ReLU/SUB/ADD (``_abs``). Verify any
   change here with ``stedgeai validate --mode target`` on trained weights.

The caller hands over a peak-normalized waveform (training, evaluation,
calibration and the firmware all do this), which is what makes fixed learned
gains valid in place of a per-sample normalization.
"""

from typing import NamedTuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from birdnet_edge.audio.augmentation import spec_augment_tf
from birdnet_edge.audio.mel import mel_frequencies
from birdnet_edge.models.filter_spread import FilterSpread, Spread
from birdnet_edge.models.magnitude import MagnitudeScalingLayer

# Gain of the filterbank's second exposure. Every frontend grid carries linear
# amplitude on one per-tensor INT8 scale, so quiet and dense field audio lands in
# the bottom few levels of each grid. The NPU has no wider activations, but its
# convolutions accumulate in INT32 and the requantization scale decides how much
# of that sum survives. So the fused bank carries every filter twice,
# [low re, high re, low im, high im]: the low copy normalized so its range is
# +-1 (``conversion.equalize.normalize_exposure_bank``), the high copy the same
# filter times EXPOSURE_GAIN. Each partial convolution and partial sum is
# clamped to +-1, which the converter folds into the op itself (RELU_N1_TO_1,
# still on the NPU), so both copies share one [-1, 1] grid: the high copy
# saturates on loud content and, below that, holds the sum at log2(G) more bits.
EXPOSURE_GAIN = 16.0
EXPOSURE_CLAMP = 1.0
# The two exposures are mixed per band before band_bn, y = low + a * high (a
# learned 1x1 convolution initialized to EXPOSURE_MIX_INIT): below the high
# copy's saturation the band is amplified 1 + G*a times, above it once, a knee
# compressor built from the clamp.
EXPOSURE_MIX_INIT = 0.5

# Analysis window as a multiple of the hop: window = RAW_OVERLAP * hop.
RAW_OVERLAP = 2
# Hops are rounded to this so the derived fold (hop // 2) is a multiple of 8.
_HOP_ALIGN = 16
# The filterbank convolution is emitted as RAW_SPLIT parallel convolutions, one
# per row of its kernel, summed. The decomposition is exact: a convolution is the
# sum of convolutions over a partition of its taps, but each partial convolution
# accumulates one ``fold`` of taps instead of all ``window`` of them.
#
# This is not an optimization. Measured on hardware with
# `stedgeai validate --mode target`, cosine of the filterbank output against the
# host, using trained weights:
#
#     split 1 (one 448-tap conv) .... 0.756
#     split 2 (224 taps each) ....... 0.864
#     split 4 (112 taps each) ....... 0.99956
#     split 8 (56 taps each) ........ 0.99950
#
# Undivided, the NPU returns wrong results for filters whose energy is spread
# across many taps, the low mel bands, whose Gabor atoms span the whole window.
# Splitting restores all of them. The partials are cut along the taps: each is a
# contiguous ``fold``-sample segment of the filter, which stays band-selective
# (a cut along the channels leaves a comb that aliases every frequency into
# every band). See docs/dev/audio-frontends.md.
RAW_SPLIT = 2 * RAW_OVERLAP

# Lowest band centre of the filterbank in Hz; the highest is Nyquist.
MEL_FMIN_HZ = 150.0

# Width of the per-band temporal lowpass applied after the modulus.
SMOOTH_TAPS = 5

# An input of another length than the chunk gives as many whole groups of this many frames as it holds: the time
# reduction of the backbone, so that no feature-map frame is computed from padding.
FRAME_GROUP = 32


def _hann_depthwise_init(shape, dtype=None):
    """Initialize a depthwise temporal kernel to a normalized Hann window."""
    taps = int(shape[1])
    w = np.hanning(taps + 2)[1:-1].astype(np.float32)
    w /= w.sum()
    kernel = np.zeros(tuple(int(s) for s in shape), dtype=np.float32)
    kernel[0, :, :, 0] = w[:, None]
    return tf.convert_to_tensor(kernel, dtype=dtype or tf.float32)


class RawGeometry(NamedTuple):
    """Layout of the folded raw filterbank.

    Attributes:
        hop: Distance between output frames, in input samples.
        window: Analysis window length, in input samples.
        fold: Interleaved channels the waveform is reshaped into.
        kernel: Convolution kernel width, in folded frames.
        stride: Convolution stride, in folded frames (always 2).
        crop: Input samples actually consumed (a whole number of folds).
        frames: Frames the convolution emits before slicing to spec_width.
    """

    hop: int
    window: int
    fold: int
    kernel: int
    stride: int
    crop: int
    frames: int


def raw_filterbank_geometry(num_samples: int, spec_width: int) -> RawGeometry:
    """Lay out the raw filterbank so its convolution runs on the NPU.

    A filterbank wants a long kernel and a hop of a few hundred samples. Fed
    to the N6 directly that is a large-stride convolution, which the compiler
    hands to the Cortex-M55 (measured).

    The fix is a polyphase view: reinterpret the waveform as ``hop / 2``
    interleaved channels (free — NHWC memory is contiguous, so ``[T, 1]`` and
    ``[T/fold, fold]`` are the same bytes) and convolve with **stride 2**. The
    arithmetic is identical to the long strided kernel, but every convolution
    now sits inside the NPU's supported stride range and sees a full channel
    group instead of a single input channel.

    Args:
        num_samples: Waveform length in samples.
        spec_width: Required number of output frames.

    Returns:
        The resolved :class:`RawGeometry`.

    Raises:
        ValueError: If no hop yields ``spec_width`` frames for this chunk.
    """
    if spec_width < 2:
        raise ValueError(f"spec_width must be >= 2, got {spec_width}")

    # frames >= spec_width  <=>  hop <= num_samples / (spec_width - 1 + RAW_OVERLAP)
    hop = (num_samples // (spec_width - 1 + RAW_OVERLAP) // _HOP_ALIGN) * _HOP_ALIGN
    if hop < 2 * _HOP_ALIGN:
        raise ValueError(
            f"Cannot fit {spec_width} frames into {num_samples} samples. "
            f"Lower --spec_width or lengthen --chunk_duration."
        )

    fold = hop // 2
    window = RAW_OVERLAP * hop
    kernel = RAW_SPLIT  # window // fold
    crop = (num_samples // fold) * fold
    frames = (crop // fold - kernel) // 2 + 1
    return RawGeometry(hop, window, fold, kernel, 2, crop, frames)


def gabor_filterbank(
    mel_bins: int,
    kernel: int,
    sample_rate: int,
    fmin: float,
    fmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build mel-spaced Gabor filters as a cosine/sine quadrature pair.

    Each band is a Gaussian-windowed complex exponential centred on a mel
    frequency, with its time-domain width set from the spacing to its
    neighbours so the bank's frequency response approximates a mel filterbank.
    Starting from this initialization, an untrained frontend already produces a
    mel-like spectrogram; training only refines it.

    Args:
        mel_bins: Number of filters (output channels).
        kernel: Filter length in samples.
        sample_rate: Sampling rate (Hz).
        fmin: Lowest band centre (Hz).
        fmax: Highest band centre (Hz).

    Returns:
        Tuple of ``(real, imag)`` arrays, each ``[mel_bins, kernel]`` float32,
        normalized to unit energy per band.
    """
    edges = mel_frequencies(int(mel_bins) + 2, float(fmin), float(fmax))
    centers = edges[1:-1].astype(np.float64)
    # Half the distance between neighbouring centres is the target bandwidth.
    bandwidths = np.maximum((edges[2:] - edges[:-2]) / 2.0, 1.0).astype(np.float64)

    n = np.arange(kernel, dtype=np.float64) - (kernel - 1) / 2.0
    # Gaussian envelope whose spectral width matches the target bandwidth,
    # clamped so the window stays inside the kernel.
    sigma = np.minimum(sample_rate / (2.0 * np.pi * bandwidths), kernel / 6.0)

    envelope = np.exp(-0.5 * (n[None, :] / sigma[:, None]) ** 2)
    phase = 2.0 * np.pi * centers[:, None] * n[None, :] / float(sample_rate)
    real = envelope * np.cos(phase)
    imag = envelope * np.sin(phase)

    # Unit energy per band so every filter starts on a comparable scale and the
    # INT8 activation range is not dominated by a few loud bands.
    norm = np.sqrt((real**2 + imag**2).sum(axis=1, keepdims=True)) + 1e-12
    return (real / norm).astype(np.float32), (imag / norm).astype(np.float32)


# Layer arguments that 2.6 checkpoints serialize and that are fixed now, with the value they must have. Models
# trained with another value are not loadable here.
_FIXED_ARGUMENTS = {
    "mode": "raw",
    "init_mel": True,
    "mel_fmin": MEL_FMIN_HZ,
    "mel_fmax": None,
    "mel_norm": "slaney",
    "mag_scale": "pwl",
    "raw_magnitude": "l1",
    "raw_overlap": RAW_OVERLAP,
    "raw_bank": "fused",
    "raw_split_axis": "taps",
    "raw_exposure_gain": EXPOSURE_GAIN,
    "raw_exposure_mode": "compress",
    "is_trainable": False,
}
# Serialized by 2.6 and unused by the raw frontend.
_IGNORED_ARGUMENTS = ("fft_length",)


class AudioFrontendLayer(layers.Layer):
    """Waveform ``[B, samples, 1]`` to spectrogram ``[B, mel_bins, spec_width, 1]``, in the graph.

    The filterbank is a fixed set of taps; the smoother, the exposure mix, the
    band normalization and the magnitude curve are learned.

    With ``learned_filterbank`` the layer also has the parameters of a learned
    frequency spread (``models.filter_spread``). They train only after
    :meth:`learn_filterbank`. From then on every call computes the filters from
    them, and saving the model writes the filters into the taps. A loaded model
    reads the taps alone, so it runs, converts and quantizes as one with a fixed
    filterbank.

    The weights do not depend on the input length. An input of another length than
    ``chunk_duration`` gives ``frames_at(samples)`` frames at the same hop.

    Args:
        mel_bins: Number of bands.
        spec_width: Number of output frames.
        sample_rate: Sampling rate in Hz.
        chunk_duration: Input length in seconds.
        learned_filterbank: Whether the layer has the parameters of a learned frequency spread.
        name: Layer name; QAT ranges and equalization address tensors by it.
    """

    def __init__(
        self,
        mel_bins: int,
        spec_width: int,
        sample_rate: int,
        chunk_duration: float,
        learned_filterbank: bool = False,
        name: str = "audio_frontend",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.mel_bins = int(mel_bins)
        self.spec_width = int(spec_width)
        self.sample_rate = int(sample_rate)
        self.chunk_duration = float(chunk_duration)
        # Training-only SpecAugment on the output: (freq_mask_max, time_mask_max) or None. Set by
        # ``train`` on the model it trains (cli/train.py), never saved in the config, so every
        # later load (finetune-head, QAT, convert, evaluation) runs without it.
        self.train_spec_augment = None
        # Channels of the band-wise tensors from the filterbank to the smoother (both exposures), and of
        # those from band_bn on (the exposure mix leaves one channel per band).
        self.band_channels = 2 * self.mel_bins
        self.calib_channels = self.mel_bins
        # Normalizing the low exposure needs the unclamped filterbank; never serialized.
        self._exposure_clamp = True
        # Training may install a duck-typed quantization hook that simulates
        # the INT8 boundaries hidden inside this custom layer. It is never
        # serialized, so deployment models retain the ordinary clean graph.
        self._quantization_hook = None
        self.split = RAW_SPLIT
        self.learned_filterbank = bool(learned_filterbank)
        # Set by ``learn_filterbank`` for a training run; never serialized.
        self._learning = False

        self.geom = raw_filterbank_geometry(int(self.sample_rate * self.chunk_duration), self.spec_width)
        if self.geom.fold % self.split:
            raise ValueError(f"fold {self.geom.fold} is not divisible by the filterbank split {self.split}")
        self.filter_spread = FilterSpread(
            self.mel_bins, self.geom.window, self.sample_rate, MEL_FMIN_HZ, self.sample_rate / 2.0
        )
        # Partial convolution i is kernel row i: one contiguous ``fold``-sample segment of every analysis window.
        self.fb = self._filterbank_layers(self.split, self.geom.stride)

        # Lowpass pooling over time, per band. A Gabor modulus is an envelope
        # estimate that rattles frame to frame, where a mel band integrates
        # power over its bandwidth; smoothing recovers that. Initialized to a
        # Hann window and left trainable, so each band can learn its own time
        # constant.
        self.band_smooth = layers.DepthwiseConv2D(
            kernel_size=(1, SMOOTH_TAPS),
            padding="same",
            use_bias=False,
            depthwise_initializer=_hann_depthwise_init,
            name=f"{name}_band_smooth",
        )

        # Per-band calibration: it replaces a per-sample max normalization, so it always trains.
        self.band_bn = layers.BatchNormalization(
            momentum=0.99,
            epsilon=1e-3,
            name=f"{name}_band_bn",
        )
        # ReLU, not ReLU6: the magnitude is already non-negative before BN, and
        # an upper clip would emit a MINIMUM op that the N6 runs in software.
        self.band_relu = layers.ReLU(name=f"{name}_band_relu")

        # Knee compressor over the two exposures: band b of the output mixes low band b and
        # high band b. Trained like the band stage.
        self.exposure_mix = layers.Conv2D(
            filters=self.mel_bins,
            kernel_size=(1, 1),
            use_bias=False,
            name=f"{name}_exposure_mix",
        )

        self.mag_layer = MagnitudeScalingLayer(channels=self.calib_channels, name=f"{name}_mag")

    @property
    def input_rate(self) -> int:
        """Sampling rate of the input in Hz."""
        return self.sample_rate

    @property
    def chunk_samples(self) -> int:
        """Input samples of one chunk."""
        return int(self.input_rate * self.chunk_duration)

    def group_start(self, index, frames: int):
        """First input sample of group ``index`` (an int or a tensor), each group ``frames`` output frames long."""
        return index * (frames * self.geom.hop)

    def _filterbank_layers(self, count: int, stride: int) -> list[layers.Conv2D]:
        """``count`` convolutions with 2 exposures x 2 components x mel_bins filters each."""
        return [
            layers.Conv2D(
                filters=2 * self.band_channels,
                kernel_size=(1, 1),
                strides=(1, stride),
                padding="valid",
                use_bias=False,
                trainable=False,
                name=f"{self.name}_fb_{i}",
            )
            for i in range(count)
        ]

    def frames_at(self, samples):
        """Output frames of an input of ``samples`` samples (an int or a tensor) that is not the chunk length."""
        frames = (samples // self.geom.fold - self.geom.kernel) // self.geom.stride + 1
        return frames // FRAME_GROUP * FRAME_GROUP

    def layout(self, samples):
        """Folds, filterbank frames and output frames of an input of ``samples`` samples (an int or a tensor)."""
        g = self.geom
        if isinstance(samples, int) and samples == self.chunk_samples:
            return g.crop // g.fold, g.frames, self.spec_width
        folds = samples // g.fold
        # All filterbank frames: the smoother reads past the last one kept.
        return folds, (folds - g.kernel) // g.stride + 1, self.frames_at(samples)

    def filterbank_convs(self) -> list[layers.Conv2D]:
        """Every convolution the filterbank is emitted as, in graph order."""
        return list(self.fb)

    def scale_filterbank_bands(self, gains: np.ndarray) -> None:
        """Multiply band ``c``'s filters by ``gains[c]``, both components and both exposures.

        Equalization's only handle on the filterbank. The two exposures scale
        together, so the high copy stays exactly ``EXPOSURE_GAIN`` times the low one.
        """
        if self._learning:
            raise ValueError("the filters are computed from their spread: scale them before learn_filterbank()")
        s = np.asarray(gains, dtype=np.float32)
        if s.shape != (self.mel_bins,):
            raise ValueError(f"expected one gain per band ({self.mel_bins}), got {s.shape}")
        per_kernel = np.concatenate([s] * 4)
        for conv in self.fb:
            (kernel,) = conv.get_weights()
            conv.set_weights([(kernel * per_kernel[None, None, None, :]).astype(np.float32)])

    def build(self, input_shape):
        """Build the sublayers and seed the filterbank."""
        self._build_filterbank()
        self._seed_gabor_weights()
        if self.learned_filterbank:
            self.spread_gaps = self._add_spread_weight("gaps", self.mel_bins + 1)
            self.spread_widths = self._add_spread_weight("widths", self.mel_bins)
            self.spread_gains = self._add_spread_weight("gains", self.mel_bins)

        band_shape = tf.TensorShape([None, 1, self.spec_width, self.band_channels])
        calib_shape = tf.TensorShape([None, 1, self.spec_width, self.calib_channels])
        if not self.band_smooth.built:
            self.band_smooth.build(band_shape)
        if not self.exposure_mix.built:
            self.exposure_mix.build(band_shape)
            m = self.mel_bins
            w = np.zeros((1, 1, 2 * m, m), dtype=np.float32)
            w[0, 0, np.arange(m), np.arange(m)] = 1.0
            w[0, 0, m + np.arange(m), np.arange(m)] = EXPOSURE_MIX_INIT
            self.exposure_mix.set_weights([w])
        if not self.band_bn.built:
            self.band_bn.build(calib_shape)
        if not self.mag_layer.built:
            self.mag_layer.build(tf.TensorShape([None, 1, None, self.calib_channels]))
        super().build(input_shape)

    def _build_filterbank(self) -> None:
        """Create the kernels of the filterbank."""
        for conv in self.fb:
            conv.build(tf.TensorShape([None, 1, self.geom.crop // self.geom.fold, self.geom.fold]))

    def _seed_gabor_weights(self) -> None:
        """Seed the filterbank with mel-spaced Gabor filters."""
        g = self.geom
        real, imag = gabor_filterbank(
            mel_bins=self.mel_bins,
            kernel=g.window,
            sample_rate=self.sample_rate,
            fmin=MEL_FMIN_HZ,
            fmax=self.sample_rate / 2.0,
        )

        def _to_folded_kernel(taps: np.ndarray) -> np.ndarray:
            """[M, window] -> Conv2D kernel [1, kernel, fold, M].

            Folding sends input sample ``p * fold + c`` to channel ``c`` of
            frame ``p``, so tap ``j * fold + c`` of the filter is the weight at
            (frame offset ``j``, channel ``c``): exactly a C-order reshape.
            """
            return taps.reshape(self.mel_bins, g.kernel, g.fold).transpose(1, 2, 0)[None]

        self.set_full_filterbank(_to_folded_kernel(real), _to_folded_kernel(imag))

    def partial_kernel(self, full: np.ndarray, i: int) -> np.ndarray:
        """Partial ``i``'s share of a full folded kernel ``[1, kernel, fold, M]``: kernel row ``i``."""
        return full[:, i : i + 1, :, :]

    def full_filterbank(self) -> tuple[np.ndarray, np.ndarray]:
        """Reassemble the full folded kernels ``[1, kernel, fold, M]`` (real, imag) of the low exposure.

        The high copy is always these times ``EXPOSURE_GAIN``.
        """
        g = self.geom
        m = self.mel_bins
        halves = []
        for part in (slice(0, m), slice(2 * m, 3 * m)):
            full = np.zeros((1, g.kernel, g.fold, m), dtype=np.float32)
            for i, conv in enumerate(self.fb):
                full[:, i : i + 1, :, :] = conv.get_weights()[0][..., part]
            halves.append(full)
        return halves[0], halves[1]

    def set_full_filterbank(self, re_kernel: np.ndarray, im_kernel: np.ndarray) -> None:
        """Load full folded kernels ``[1, kernel, fold, M]`` of the low exposure into the partial convolutions.

        The high copy is set to them times ``EXPOSURE_GAIN``.
        """
        for i in range(self.split):
            re_i, im_i = self.partial_kernel(re_kernel, i), self.partial_kernel(im_kernel, i)
            w = np.concatenate([re_i, EXPOSURE_GAIN * re_i, im_i, EXPOSURE_GAIN * im_i], axis=-1).astype(np.float32)
            self.fb[i].set_weights([w])

    def _add_spread_weight(self, name: str, size: int):
        weight = self.add_weight(
            name=f"spread_{name}", shape=(size,), initializer="zeros", autocast=False, dtype="float32"
        )
        weight.trainable = False  # until learn_filterbank()
        return weight

    @property
    def spread_parameters(self) -> list:
        """The trained parameters of the learned frequency spread; empty without one."""
        return [self.spread_gaps, self.spread_widths] if self.learned_filterbank else []

    @property
    def spread_weights(self) -> list:
        """Every weight that only a layer with ``learned_filterbank`` has."""
        return [*self.spread_parameters, self.spread_gains] if self.learned_filterbank else []

    def learn_filterbank(self) -> None:
        """Train the frequency spread from here on. Call it on a normalized filterbank, before the optimizer is built.

        The output does not change. The gain of each band is read from the taps while the spread is still at its start.

        Raises:
            ValueError: The layer has no learned spread, or its taps are not the filters that the spread describes
                (a filterbank rescaled after training).
        """
        if not self.learned_filterbank:
            raise ValueError("the frontend was built without learned_filterbank")
        if self._learning:
            return
        taps = self.full_filterbank()
        if not any(np.any(v.numpy()) for v in self.spread_parameters):
            self.spread_gains.assign(np.sqrt(sum((t**2).sum(axis=(0, 1, 2)) for t in taps)))
        for have, spread in zip(taps, self._learned_kernels(), strict=True):
            if (np.abs(spread.numpy() - have).max(axis=(0, 1, 2)) > 1e-3 * np.abs(have).max(axis=(0, 1, 2))).any():
                raise ValueError("the filterbank differs from its learned spread, so the spread cannot be trained on")
        for weight in self.spread_parameters:
            weight.trainable = True
        self._learning = True

    def _learned_kernels(self):
        """Full folded kernels ``[1, kernel, fold, M]`` (real, imag) of the low exposure, from the learned spread."""
        g = self.geom
        taps = self.filter_spread.taps(self.spread_gaps, self.spread_widths, self.spread_gains)
        return tuple(tf.reshape(t, [1, g.kernel, g.fold, self.mel_bins]) for t in taps)

    def write_filterbank(self) -> None:
        """Bring the taps up to date with the spread while it trains. Saving the model does it too."""
        if self._learning:
            self.set_full_filterbank(*(k.numpy() for k in self._learned_kernels()))

    def save_own_variables(self, store):
        """Save the layer. Keras saves it before its sublayers, so they save the taps written here."""
        self.write_filterbank()
        super().save_own_variables(store)

    def band_spread(self) -> Spread:
        """Center and bandwidth of every band in Hz."""
        fixed = np.zeros(self.mel_bins + 1, np.float32), np.zeros(self.mel_bins, np.float32)
        return self.filter_spread.spread(*(self.spread_parameters or fixed))

    def _apply_mag(self, x):
        """Dispatch to the magnitude scaling layer."""
        return self.mag_layer(x)

    def set_quantization_hook(self, hook) -> None:
        """Install or remove a training-only internal quantization hook."""
        self._quantization_hook = hook
        self.mag_layer.set_quantization_hook(hook)

    def _quantized_call(self, layer, inputs):
        """Call a kernel layer through the QAT hook when one is installed."""
        if self._quantization_hook is None:
            return layer(inputs)
        return self._quantization_hook.kernel(layer, inputs)

    def _quantized_activation(self, name: str, inputs):
        """Mark an internal tensor as an INT8 activation boundary for QAT."""
        if self._quantization_hook is None:
            return inputs
        return self._quantization_hook.activation(name, inputs)

    def _abs(self, x, name: str):
        """Quantization-safe |x| for the NPU: relu(x) + (relu(x) - x).

        ``relu(x) - x`` is exactly ``relu(-x)``, so this is the identity
        ``|x| = relu(x) + relu(-x)`` written without a negation. That matters:
        TFLite has no INT8 negate, so ``-x`` lowers to DEQUANTIZE -> NEG ->
        QUANTIZE and runs in software on the Cortex-M55, which cost six extra
        software epochs, about 2.0 of 6.7 ms per inference at 1 GHz. RELU, SUB
        and ADD all stay on the NPU, and this form is bit-exact on target (cos
        1.000000, l2r 0.00036).
        """
        pos = self._quantized_activation(f"{name}_pos", tf.nn.relu(x))
        neg = self._quantized_activation(f"{name}_neg", pos - x)
        return self._quantized_activation(name, pos + neg)

    def _calibrate(self, y, training):
        """Temporal lowpass, exposure mix, then per-band normalization and the magnitude curve."""
        y = self._quantized_call(self.band_smooth, y)
        # The smoother's output is its own INT8 tensor (a convolution follows), and
        # the mix folds band_bn and band_relu into itself.
        y = self._quantized_activation(f"{self.name}_band_smooth", y)
        y = self._quantized_call(self.exposure_mix, y)
        y = self.band_bn(y, training=training)
        y = self.band_relu(y)
        y = self._quantized_activation(self.band_relu.name, y)
        return self._apply_mag(y)

    def partial_filterbanks(self, inputs, folds, frames):
        """Fold the waveform and yield the output ``[B, 1, frames, filters]`` of every partial filterbank, clamped.

        ``folds`` and ``frames`` are those of :meth:`layout`.
        """
        g = self.geom
        # Reinterpret the waveform as `fold` interleaved channels. Free in NHWC
        # (same contiguous bytes), and it is what lets the convolution run at
        # stride 2, the only stride the NPU takes, while the effective hop
        # stays at `g.hop` samples.
        y = tf.reshape(inputs[:, : folds * g.fold, :], [-1, 1, folds, g.fold])

        # Sum of convolutions over a partition of the kernel's taps. Exactly the
        # full filterbank, but no partial convolution accumulates more than one
        # `fold` of taps, which is what the NPU computes correctly.
        def _part(i):
            # Kernel row i: folded frames i, i + stride, ...
            return y[:, :, i : i + g.stride * (frames - 1) + 1, :]

        learned = self._learned_kernels() if self._learning else None

        def _filter(i, conv):
            if learned is None:
                return self._quantized_call(conv, _part(i))
            re_i, im_i = (self.partial_kernel(k, i) for k in learned)
            kernel = tf.concat([re_i, EXPOSURE_GAIN * re_i, im_i, EXPOSURE_GAIN * im_i], axis=-1)
            return tf.nn.conv2d(_part(i), tf.cast(kernel, y.dtype), [1, 1, g.stride, 1], "VALID")

        for i, conv in enumerate(self.fb):
            yield self._exposure_clip(_filter(i, conv))

    def call(self, inputs, training=None):
        """Run the filterbank, take the envelope and calibrate: ``[B, T, 1]`` to ``[B, mel, W, 1]``."""
        folds, frames, width = self.layout(tf.shape(inputs)[1] if inputs.shape[1] is None else inputs.shape[1])

        # Each partial convolution output is its own INT8 tensor in the
        # converted graph, so it is a quantization boundary here too. QAT
        # without these simulated a nearly lossless filterbank.
        tag = f"{self.name}_fb"
        parts = [
            self._quantized_activation(f"{tag}_part_{i}", part)
            for i, part in enumerate(self.partial_filterbanks(inputs, folds, frames))
        ]
        total = parts[0]
        for j, part in enumerate(parts[1:], start=1):
            total = self._quantized_activation(f"{tag}_sum_{j}", self._exposure_clip(total + part))

        # The components are the two halves of the bank. Slicing a channel range is data
        # movement, not arithmetic: the halves inherit the bank's scale rather than
        # crossing a grid. Each half is [low, high].
        m = self.band_channels
        re = self._quantized_activation(f"{self.name}_fb_re", total[:, :, :, :m])
        im = self._quantized_activation(f"{self.name}_fb_im", total[:, :, :, m:])

        mag = self._calibrate(self._band_envelope(re, im), training)
        mag = mag[:, :, :width, :]
        out = tf.transpose(mag, [0, 3, 2, 1])  # [B,mel,W,1]
        if training and self.train_spec_augment:
            out = spec_augment_tf(out, *self.train_spec_augment)
        return out

    def _exposure_clip(self, x):
        """Clamp a filterbank tensor to the shared [-1, 1] grid of the two-exposure bank.

        The converter folds this into the producing CONV_2D or ADD, so it adds no
        op; it is what makes the high exposure saturate at its own requantization
        instead of widening the grid for both.
        """
        if not self._exposure_clamp:
            return x
        return tf.clip_by_value(x, -EXPOSURE_CLAMP, EXPOSURE_CLAMP)

    def _band_envelope(self, re, im):
        """Combine the quadrature pair into a non-negative band envelope, ``|re| + |im|``.

        About 17% ripple against the true modulus on its own, but the ripple beats
        at the carrier and the band smoother averages it away: the per-band
        correlation with ``sqrt(re^2 + im^2)`` is 0.998 after the smoother. The
        sum crosses 7 INT8 activation grids between the filterbank and the band
        stage, against 11 for an alpha-max-plus-beta-min envelope, which is the
        quantity the INT8 loss of this frontend tracks.

        ``|x|`` is built from ReLU/SUB/ADD rather than ``tf.abs``. The N6 NPU's
        ABS ignores its input's quantization zero-point: on an isolated ABS with
        zero-point -9 every element came back short by ``|zp| * scale`` (mean
        error -0.1543 against mae 0.1543, pure bias, cos 0.951). The filterbank
        sums feeding this never have a zero zero-point, so ABS is never safe here.
        """
        a = self._abs(re, f"{self.name}_abs_re")
        b = self._abs(im, f"{self.name}_abs_im")
        return self._quantized_activation(f"{self.name}_magnitude", a + b)

    def compute_output_shape(self, input_shape):
        """Return static output shape: (batch, mel_bins, frames, 1)."""
        samples = input_shape[1]
        frames = (
            self.spec_width if samples == self.chunk_samples else None if samples is None else self.frames_at(samples)
        )
        return (input_shape[0], self.mel_bins, frames, 1)

    @classmethod
    def from_config(cls, config):
        """Build from a serialized config.

        Checkpoints of 2.6 also carry the frontend's fixed arguments; they are checked, not applied.

        Raises:
            ValueError: A fixed argument has a value this version does not build.
        """
        config = dict(config)
        for key in _IGNORED_ARGUMENTS:
            config.pop(key, None)
        for key, fixed in _FIXED_ARGUMENTS.items():
            if key in config and config.pop(key) != fixed:
                raise ValueError(
                    f"The model's audio frontend differs from the one this version builds ({key} is not {fixed!r}); "
                    "use release 2.6 of the repository for it."
                )
        return cls(**config)

    def get_config(self):
        """Return a serializable configuration for model saving/loading."""
        base = super().get_config()
        if self.learned_filterbank:
            base["learned_filterbank"] = True
        base.update(
            {
                "mel_bins": self.mel_bins,
                "spec_width": self.spec_width,
                "sample_rate": self.sample_rate,
                "chunk_duration": self.chunk_duration,
                "name": self.name,
            }
        )
        return base
