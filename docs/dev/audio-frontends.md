# Audio Frontend

`AudioFrontendLayer` in `birdnet_edge.models.frontend` is the first layer of
every model. It takes the peak-normalized waveform `[B, samples, 1]` and
returns a spectrogram `[B, mel_bins, spec_width, 1]` for the backbone, so the
whole pipeline is one model and nothing but the peak normalization runs
outside it.

```mermaid
flowchart LR
    W["WAV\nchunk"] --> F["Fold\nstride-2 view"] --> G["Gabor quadrature bank\n2 exposures, 4 partial convs"] --> M["|re| + |im|"] --> S["Smoother\nexposure mix\nBN + ReLU"] --> P["PWL curve\n→ CNN"]
```

## Design

- Each of the `mel_bins` filters is a Gaussian-windowed complex exponential
  centered on a mel frequency, as a cosine/sine pair. The filterbank is fixed in
  training. Learned are the smoothing over time of each band, the batch norm,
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
