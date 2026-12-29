# Audio Frontends

`AudioFrontendLayer` in `birdnet_edge.models.frontend` implements three
frontend modes: `librosa`, `hybrid` and `raw`.

```mermaid
flowchart LR
    subgraph librosa ["librosa (precomputed mel)"]
        direction LR
        L1["WAV"] --> L2["Mel spectrogram\nhost or M55"] --> L3["→ model"]
    end
    subgraph hybrid ["hybrid"]
        direction LR
        H1["WAV"] --> H2["Linear STFT |X|\nhost or M55"] --> H3["Mel mixer\nConv2D 1×1"] --> H4["Mag scaling\n→ CNN"]
    end
    subgraph raw ["raw (waveform, default)"]
        direction LR
        R1["WAV"] --> R2["Gabor quadrature bank\nConv2D + BN + ReLU"] --> R3["Mag scaling\n→ CNN"]
    end
```

## Frontend modes

| | `librosa` | `hybrid` | `raw` (default) |
|---|---|---|---|
| Model input | `[B, num_mels, spec_width, 1]` mel spectrogram | `[B, fft_length // 2, spec_width, 1]` linear magnitude spectrogram | `[B, samples, 1]` peak-normalized waveform |
| Computed outside the model | STFT and mel projection | STFT | Nothing |
| In-graph ops | Magnitude scaling | Mel projection (1×1 Conv2D) and magnitude scaling | Filterbank, magnitude, temporal lowpass, BN, ReLU, magnitude scaling |
| Limits | Preprocessing must be reproduced on the device | STFT must be reproduced on the device | Highest activation memory; fewer than 65,536 input samples |

### `librosa` (precomputed)

The mel spectrogram is computed outside the model, on the host or on the
Cortex-M55 in the firmware. The computation is `birdnet_edge.audio.stft`,
specified in [Spectrogram Input](spectrogram-input.md); the librosa package is
not involved.

### `hybrid`

The model receives a linear magnitude STFT. A 1×1 Conv2D applies a mel filterbank
seeded from the Slaney mel basis in `birdnet_edge.audio.stft`. It stays fixed in
training.
Any device has to reproduce the STFT exactly as specified in
[Spectrogram Input](spectrogram-input.md).

### `raw` (waveform, default)

The model receives waveform samples and computes the spectrogram with a fixed
Gabor quadrature filterbank.

- Each of the `mel_bins` filters is a Gaussian-windowed complex exponential
  centered on a mel frequency, as a cosine/sine pair. The filterbank is fixed in
  training. Learned are the smoothing over time of each band, the batch norm,
  the mix of the two exposures per band and the magnitude compression.
- The magnitude is `max(|re|,|im|) + 0.4·min(|re|,|im|)`, within about 4% of
  the true modulus.
- The waveform is folded into `hop/2` interleaved channels. `[T, 1]` and
  `[T/fold, fold]` are the same bytes in NHWC, so the fold is free. It turns a
  long, large-stride convolution into a stride-2 convolution. Without the
  fold, the filterbank would exceed the STM32N6's
  [stride limit](../platforms/stm32n6/limits.md#summary).

Two invariants of the geometry, both covered by tests:

- `window >= hop`, so every input sample reaches at least one output frame.
- folded `stride == 2` and `fold % 8 == 0`, so the convolution stays on the NPU.

## NPU defects the raw frontend works around

The STM32N6 NPU miscomputes long filterbank convolutions and `ABS` with a
non-zero zero-point. The measurements and the rules that follow are in
[Limits of the Chip](../platforms/stm32n6/limits.md#wrong-results-without-an-error).

The frontend splits each filterbank into `RAW_SPLIT` partial convolutions along
the kernel (`raw_split_axis="taps"`): partial *k* is kernel row *k*, a 1 × 1
stride-2 convolution over all 112 folded channels of the input shifted by *k*
frames. Each partial is one contiguous 112-sample segment of the filter and
stays band-selective, which keeps the partial sums small in INT8. A split over
channel groups computes the same function in float but loses more in INT8 on
broadband audio. Checkpoints trained with the channel split still load.

## Magnitude scaling

Magnitude scaling runs after the mel projection or filterbank and before the
CNN body. It compresses the dynamic range of the spectrogram.

| Mode | Description |
|---|---|
| `pwl` | Learned piecewise-linear compression from depthwise convolution branches. No log operations, no running statistics. |
| `none` | No scaling. A baseline for comparisons. |

To compress a spectrogram input, use `--input_compression`: it runs before the
first INT8 tensor.

## Checks for a changed frontend

Go through the
[checklist for the STM32N6](../platforms/stm32n6/limits.md#checklist-for-a-new-model-or-frontend)
and check that the cosine similarity after quantization is above 0.95.
