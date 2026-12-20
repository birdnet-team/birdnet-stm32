# Audio Frontends

`AudioFrontendLayer` in `birdnet_stm32.models.frontend` implements three
frontend modes: `librosa`, `hybrid` and `raw`.

```mermaid
flowchart LR
    subgraph librosa ["librosa (precomputed mel)"]
        direction LR
        L1["WAV"] --> L2["Mel spectrogram\nhost or M55"] --> L3["→ model"]
    end
    subgraph hybrid ["hybrid"]
        direction LR
        H1["WAV"] --> H2["Linear STFT |X|\nhost or M55"] --> H3["Learned mel\nConv2D 1×1"] --> H4["Mag scaling\n→ CNN"]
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
Cortex-M55 in the firmware. The computation is `birdnet_stm32.audio.stft`,
specified in [Spectrogram Input](spectrogram-input.md); the librosa package is
not involved.

### `hybrid`

The model receives a linear magnitude STFT. A 1×1 Conv2D applies a learned mel
filterbank, seeded from the Slaney mel basis in `birdnet_stm32.audio.stft`.
Any device has to reproduce the STFT exactly as specified in
[Spectrogram Input](spectrogram-input.md).

### `raw` (waveform, default)

The model receives waveform samples and computes the spectrogram with a learned
Gabor quadrature filterbank.

- Each of the `mel_bins` filters is a Gaussian-windowed complex exponential
  centered on a mel frequency, learned as a cosine/sine pair. The bank starts
  from mel-spaced Gabor atoms.
- The magnitude is `max(|re|,|im|) + 0.4·min(|re|,|im|)`, within about 4% of
  the true modulus.
- The waveform is folded into `hop/2` interleaved channels. `[T, 1]` and
  `[T/fold, fold]` are the same bytes in NHWC, so the fold is free. It turns a
  long, large-stride convolution into a stride-2 convolution. The N6 runs
  convolutions with stride > 2 in software, so without the fold the filterbank
  would run on the Cortex-M55.

Two invariants of the geometry, both covered by tests:

- `window >= hop`, so every input sample reaches at least one output frame.
- folded `stride == 2` and `fold % 8 == 0`, so the convolution stays on the NPU.

!!! danger "Raw frontend memory limit"
    The raw input must stay below the 16-bit activation size limit (65,536
    samples) of the STM32N6 NPU. At 24 kHz that caps the chunk at about 2.7 s.
    Longer chunks need a lower sample rate or a different frontend.

## NPU defects the raw frontend works around

The STM32N6 NPU miscomputes two constructs. Both were measured on hardware with
`stedgeai validate --mode target`. Neither shows in `stedgeai analyze`, in
board timings, or on background audio.

### Long filterbank convolutions

A trained filterbank emitted as one convolution (112 input channels × 1×4
kernel, 448 taps) is computed wrong on the NPU. The failing filters are the low
mel bands, whose energy is spread over many taps. Random weights with the same
geometry validate at cos 0.9999, so a random-weight check does not catch it.

`RAW_SPLIT` in `birdnet_stm32/models/frontend.py` emits each quadrature
filterbank as parallel convolutions that are summed. The decomposition is
exact; each partial convolution accumulates fewer taps. Filterbank output on
target, trained weights:

| `RAW_SPLIT` | taps per conv | cos |
|---|---|---|
| 1 | 448 | 0.756 |
| 2 | 224 | 0.864 |
| **4** (default) | **112** | **0.99956** |
| 8 | 56 | 0.99950 |

The split runs along the kernel (`raw_split_axis="taps"`): partial *k* is kernel
row *k*, a 1 × 1 stride-2 convolution over all 112 folded channels of the input
shifted by *k* frames. Each partial is one contiguous 112-sample segment of the
filter and stays band-selective, which keeps the partial sums small in INT8. A
split over channel groups computes the same function in float but loses more in
INT8 on broadband audio. Checkpoints trained with the channel split still load.

`scripts/npu_conv_repro.py` reproduces the defect in a single Conv2D.

### `ABS` ignores the zero-point

An `ABS` on a tensor with a non-zero zero-point returns every element short by
`|zp| * scale`. The frontend computes `|x|` as `relu(x) + (relu(x) - x)`.

Do not write it as `relu(x) + relu(-x)`: TFLite has no INT8 negate, so `-x`
becomes a DEQUANTIZE → NEG → QUANTIZE round trip on the Cortex-M55. ReLU, SUB
and ADD stay on the NPU, and the SUB form is bit-exact on target.

### Result

| Model on target | cos |
|---|---:|
| Without either workaround | 0.285 |
| With the split | 0.526 |
| With both | 0.999747 |

`hybrid` has neither a long filterbank nor an `ABS` and validates bit-exactly
on target.

## Magnitude scaling

Magnitude scaling runs after the mel projection or filterbank and before the
CNN body. It compresses the dynamic range of the spectrogram.

| Mode | Description |
|---|---|
| `pwl` | Learned piecewise-linear compression from depthwise convolution branches. No log operations, no running statistics. |
| `none` | No scaling. A baseline for comparisons. |

To compress a spectrogram input, use `--input_compression`: it runs before the
first INT8 tensor.

## N6 compatibility checklist

When modifying or adding frontends, verify:

- [ ] Channel counts are multiples of 8
- [ ] No ops that expand beyond 16-bit activation limits
- [ ] No `ABS` on a tensor whose zero-point can be non-zero; use
      `relu(x) + (relu(x) - x)`
- [ ] All ops are in the [STM32N6 NPU operator set](https://stm32ai-cs.st.com/assets/embedded-docs/command_line_interface.html)
- [ ] `stedgeai analyze` passes on the exported TFLite
- [ ] `stedgeai validate --mode target` passes on the exported TFLite with the
      trained weights; see
      [Validate on-device](../deployment.md#step-6-validate-on-device)
- [ ] Cosine similarity > 0.95 after quantization

`analyze` reports operator coverage and memory, not arithmetic. A layer can
compile for the NPU, report plausible timings and return wrong numbers, and
the error can depend on the weights.

Pair `cos` with `mae`. Cosine is scale-invariant, so a gain error or a constant
offset can still score close to 1. Do not use `l2r`: it divides by the norm of
the reference, which is small for a sparse multi-label output.
