# Limits of the Chip

What a model must respect to run on the STM32N6's Neural-ART NPU. The released
models and the default training settings are within these limits. An operation
outside them runs on the Cortex-M55, which is slower, or does not compile.

`stedgeai analyze` reports operators, memory and the operations that run in
software. Run it on every changed architecture. It does not check the
arithmetic; see [Wrong results without an error](#wrong-results-without-an-error).

## Summary

| Limit | Consequence |
|---|---|
| INT8 activations only | INT16 is not supported, and float operations run on the Cortex-M55 |
| Fewer than 65,536 input samples | A raw model at 24 kHz takes at most about 2.7 s of audio; 2.5 s is the tested setting. Longer chunks need a lower sample rate or another frontend |
| Convolution stride 1 or 2 | A larger stride runs on the Cortex-M55. `--b0_blocks` refuses it |
| Channel counts in multiples of 8 | Other counts waste compute or fail to compile |
| One network | The firmware and `stedgeai` run a single network, so a [split model](../../conversion.md#backbone-and-classifier-split) is flashed as the single file |

## Operators

Verified with X-CUBE-AI 10.2; the support can change between versions.

| Category | Supported operators |
|---|---|
| Convolution | Conv2D, DepthwiseConv2D |
| Normalization | BatchNormalization (fused into conv) |
| Activation | ReLU, ReLU6, Sigmoid |
| Pooling | GlobalAveragePooling2D, AveragePooling2D, MaxPooling2D |
| Arithmetic | Add, Multiply |
| Reshape | Reshape, Flatten |
| Linear | Dense (MatMul + BiasAdd) |
| Other | Concatenate, Pad |

Not supported:

- `Softmax`: use `Sigmoid` for multi-label classification
- `LayerNormalization`: use `BatchNormalization`
- `GRU` and `LSTM`
- `ResizeBilinear` and `ResizeNearestNeighbor`
- `Exp`, `Log` and `Pow`

The L2 norm of a channel-attention block (`--attention_stages`) runs in float on
the Cortex-M55 and adds inference time.

## Channel alignment

The NPU computes channels in groups of 8. The model builder rounds every
channel count with `_make_divisible(channels, 8)` in
`birdnet_edge/models/blocks.py`. With `alpha=0.1`, a stage of 64 channels gets
8 instead of 6.4.

## Memory

- The activations must fit into the internal RAM. Those of 2.2 to 2.6 Raw take
  1,751 kB of NPU RAM and no CPU RAM.
- The weights are read from external flash, and the application has its own
  1 MB of RAM, which the hybrid models nearly fill. See
  [Hardware](firmware/hardware.md#neural-art-npu) and
  [Application Buffers](firmware/hardware.md#application-buffers).

## Precision of the final layer

The NPU keeps the final layer's sum in 16 bits, so a coarse embedding makes the
board's scores differ from the host's.
[`equalize`](../../conversion.md#before-conversion-equalize) rescales the
embedding's strongest channels. On 2.6 Raw, the difference between board and
host was 0.43 logits without this step and 0.11 with it (root mean square over
10 clips, with an output step per class).

The [output step per class](../../conversion.md#output-step-per-class) adds
0.1 ms to a chunk.

## Wrong results without an error

The NPU miscomputes two constructs. Both were measured with
`stedgeai validate --mode target`. Neither shows in `stedgeai analyze`, in
board timings, or on background audio. The raw frontend avoids both.

### Long filterbank convolutions

A trained filterbank emitted as one convolution (112 input channels × 1×4
kernel, 448 taps) is computed wrong. The failing filters are the low mel bands,
whose energy is spread over many taps. Random weights with the same geometry
validate at cos 0.9999, so a check with random weights does not catch it.

`RAW_SPLIT` in `birdnet_edge/models/frontend.py` emits each filterbank as
parallel convolutions that are summed. The decomposition is exact; each partial
convolution accumulates fewer taps. Filterbank output on the target, trained
weights:

| `RAW_SPLIT` | taps per conv | cos |
|---|---|---|
| 1 | 448 | 0.756 |
| 2 | 224 | 0.864 |
| **4** (default) | **112** | **0.99956** |
| 8 | 56 | 0.99950 |

`scripts/npu_conv_repro.py` reproduces the defect in a single Conv2D.

### `ABS` ignores the zero-point

An `ABS` on a tensor with a non-zero zero-point returns every element short by
`|zp| * scale`. The frontend computes `|x|` as `relu(x) + (relu(x) - x)`.

Do not write it as `relu(x) + relu(-x)`: TFLite has no INT8 negate, so `-x`
becomes a DEQUANTIZE → NEG → QUANTIZE round trip on the Cortex-M55. ReLU, SUB
and ADD stay on the NPU, and the SUB form is bit-exact on the target.

### Effect on a model

| Model on target | cos |
|---|---:|
| Without either workaround | 0.285 |
| With the split | 0.526 |
| With both | 0.999747 |

A hybrid model has neither a long filterbank nor an `ABS` and validates
bit-exactly on the target.

## Checklist for a new model or frontend

- [ ] Channel counts are multiples of 8
- [ ] The input has fewer than 65,536 elements
- [ ] Strides are 1 or 2
- [ ] No `ABS` on a tensor whose zero-point can be non-zero
- [ ] `stedgeai analyze` passes on the exported TFLite file
- [ ] `stedgeai validate --mode target` passes with the trained weights; see
      [Validate on-device](deployment.md#step-6-validate-on-device) for the
      values to read
