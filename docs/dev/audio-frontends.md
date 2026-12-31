# Audio Frontend

`AudioFrontendLayer` in `birdnet_edge.models.frontend` is the first layer of
every model. It takes the peak-normalized waveform `[B, samples, 1]` and
returns a spectrogram `[B, mel_bins, spec_width, 1]` for the backbone, so the
whole pipeline is one model and nothing but the peak normalization runs
outside it. `HybridFrontend` in `birdnet_edge.models.hybrid` takes its place in 2.0
Hybrid, which this version [runs but does not train](../pretrained-models.md#hybrid-models).

```mermaid
flowchart LR
    W["WAV\nchunk"] --> F["Fold\nstride-2 view"] --> G["Gabor quadrature bank\n2 exposures, 4 partial convs"] --> M["|re| + |im|"] --> S["Smoother\nexposure mix\nBN + ReLU"] --> P["PWL curve\n→ CNN"]
```

## Design

- Each of the `mel_bins` filters is a Gaussian-windowed complex exponential
  centered on a mel frequency, as a cosine/sine pair. The filterbank is fixed in
  training, unless its [spread is learned](#learned-frequency-spread). Learned are the smoothing over time of each band, the batch norm,
  the mix of the two exposures per band and the magnitude curve.
- The magnitude is `|re| + |im|`. It has about 17% ripple against the true
  modulus, which beats at the carrier and which the smoother averages away: the
  per-band correlation with the true modulus is 0.998. The sum crosses 7 INT8
  activation grids between the filterbank and the band stage.
- The waveform is folded into `hop/2` interleaved channels. `[T, 1]` and
  `[T/fold, fold]` are the same bytes in NHWC, so the fold is free. It turns a
  long, large-stride convolution into a stride-2 convolution. Without the
  fold, the filterbank would exceed the STM32N6's
  [stride limit](../platforms/stm32n6/limits.md#summary).
- The bank carries every filter twice: the low exposure, normalized so its range
  is ±1 (`conversion.equalize.normalize_exposure_bank`), and the high exposure,
  the same filter times 16. Each partial convolution and partial sum is clamped
  to ±1, which the converter folds into the op. The high copy saturates on loud
  content and holds the sum at four more bits below that. A learned 1×1
  convolution mixes the two per band, initialized to `low + 0.5 · high`: a knee
  compressor built from the clamp.
- The STM32N6 takes fewer than 65,536 input samples. The weights fit any length;
  an input of another length than the chunk gives as many groups of 32 frames as it
  holds, at the same hop.

Two invariants of the geometry, both covered by tests:

- `window >= hop`, so every input sample reaches at least one output frame.
- folded `stride == 2` and `fold % 8 == 0`, so the convolution stays on the NPU.

## Learned frequency spread

With `train --learned_filterbank` the layer has three more weights, for *M* bands:

| Weight | Shape | Meaning |
|---|---|---|
| `spread_gaps` | M + 1 | Distances between neighboring centers: `softmax(log(mel distances) + 3 · gaps)` of the range |
| `spread_widths` | M | Bandwidth: `limit + (base − limit) · exp(2 · tanh(3 · widths / 2))` |
| `spread_gains` | M | Gain of the normalized filterbank at every mel center, not trained |

`models/filter_spread.py` computes the taps from them. The first two start at 0,
which gives the fixed filterbank within float32 rounding.

- `base` is the bandwidth of the fixed filterbank: half the distance between the
  neighbors, and at least that of a Gaussian with a sigma of a sixth of the kernel
  (89.5 Hz for 256 taps at 24 kHz). `limit` is the bandwidth at a sigma of 1/4.5 of
  the kernel (67.1 Hz). No band reaches it: the distance to it changes by a factor
  between 1/7.4 and 7.4, so closely spaced bands go down to 70.2 Hz. A narrow band
  keeps a gradient for its width, unlike with a hard limit. The gradient fades as the
  parameter grows and is 0 in float32 from about ±6.
- Every filter has unit energy times a gain. The gain is interpolated from
  `spread_gains` at the center of the band, without a gradient, so a band that moves
  stays near the level that the clamp at ±1 is set for.
- The factor 3 on both parameters acts as a factor on their learning rate, because
  the step of Adam does not depend on the size of the gradient. It was set in runs
  of 58,680 steps at a learning rate of 1.2e-3. The random part of the movement grows
  with the square root of the steps, so a longer run trains the two parameters at
  `sqrt(58,680 / steps)` times the learning rate, with the steps of all planned
  epochs. This factor is in the optimizer: the parameters mean the same in every
  checkpoint, and a run resumed with more epochs only takes smaller steps.

`AudioFrontendLayer.learn_filterbank()` starts the training of the spread; `train`
calls it after the filterbank is normalized. From then on every call computes the
filters from the weights, so validation sees the filters of the last step. Saving
the model writes them into the taps. The switch is not saved: a loaded model reads
the taps alone, and no step after training handles such a model differently.
`band_spread()` returns the centers and bandwidths of any loaded model.

The two parameters are excluded from weight decay. Gradient clipping is per variable
and only scales the step. Any value of the parameters gives ordered bands, so no
constraint is needed, and an average of them is a valid spread; an average of taps
would not be a Gabor filter.

## Other sampling rates

`conversion.sampling_rate.at_sampling_rate` gives a trained model for another input
rate; at its own rate it returns the model itself. `ResampledFrontend` in
`models/sampling_rate.py` replaces the filterbank and keeps every other weight.

- **The taps are resampled, not computed from centers and widths.** A filter output on
  resampled audio is a weighted sum of the original samples. These weights are the taps
  for the original rate: the trained taps times the matrix of the resampling. This keeps
  the gain of every band and any change of a tap, and works the same for fixed and
  learned filters. The spread parameters of a learned filterbank are not needed and not
  copied.
- The resampling is that of `audio.io.fast_resample` (`scipy.signal.resample_poly` with
  its default filter), which training uses. The spectrogram equals that of the resampled
  audio within float32 rounding. The filter has its -6 dB point at half the lower rate. It
  passes about 9% of a tone at 13 kHz and about 0.1% or less from 14 kHz on, so a loud
  sound just above 12 kHz still leaves a trace in the top bands, as it does after
  resampling.
- **No frame time is rounded.** The hop of 128 samples at 24 kHz is 85⅓, 117.6, 170⅔ and
  235.2 samples at 16, 22.05, 32 and 44.1 kHz. The frames repeat every 3 or 5 frames and
  a whole number of samples. Every frame of such a group has taps of its own, shifted by
  its fraction of a sample. The timing error is 0 at any length. One filterbank with the
  hop rounded to whole samples would drift by 9 to 39 ms in 10 s; one with every frame
  start rounded to a sample does not drift, but changes the ripple of the envelope and
  loses 2 to 4% of the detections.
- Each of the four partial filterbanks is resampled by itself, so the clamps at ±1 act
  on the same values as at 24 kHz. A partial filterbank reads a slice of the waveform
  folded by the length of a group, with stride 1.
- The filterbank has up to 12 times the taps in the file and takes up to 2.6 times the
  multiplications. It is a small part of the model: a 2.5 s chunk of 2.6 Raw FP16 takes
  20.4 ms at 44.1 kHz and 15.5 ms at 24 kHz on one thread of a PC.

`conversion.sampling_rate.merge_signatures` joins the FP16 files of all rates. Each rate
is a graph of its own in the file, and equal weights are stored once. The graph of
24 kHz comes first and is the one a call without a signature runs.

## NPU defects the frontend works around

The STM32N6 NPU miscomputes long filterbank convolutions and `ABS` with a
non-zero zero-point. The measurements and the rules that follow are in
[Limits of the Chip](../platforms/stm32n6/limits.md#wrong-results-without-an-error).

The frontend splits each filterbank into `RAW_SPLIT` partial convolutions along
the kernel: partial *k* is kernel row *k*, a 1 × 1 stride-2 convolution over all
112 folded channels of the input shifted by *k* frames. Each partial is one
contiguous 112-sample segment of the filter and stays band-selective, which
keeps the partial sums small in INT8. A split over channel groups computes the
same function in float but loses more in INT8 on broadband audio. `|x|` is built
from ReLU, SUB and ADD.

## Magnitude curve

The curve runs after the exposure mix and before the CNN body. It compresses the
dynamic range of the spectrogram: learned piecewise-linear compression from
depthwise convolution branches, with no log operations and no running
statistics.

## Checks for a changed frontend

Go through the
[checklist for the STM32N6](../platforms/stm32n6/limits.md#checklist-for-a-new-model)
and check that `convert` passes its [parity gate](../conversion.md#validation-metrics).
Verify any change on the board with `stedgeai validate --mode target` on trained
weights.
