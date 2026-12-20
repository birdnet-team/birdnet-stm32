# INT8 quality on device

Measurements of the float-to-INT8 loss per frontend on the 1.2 to 1.7 models,
the changes that reduced it, and the ideas that did not help. Read it before
starting quantization work.

## Summary

- **The device reproduces the host.** The on-target check and the board parity
  test pass for every model below, so every loss on this page is host-side
  quantization.
- **Compress the spectrogram before the first INT8 tensor.** Taking the square
  root of the STFT magnitude before the model quantizes its input cut the
  float-to-INT8 loss of the `hybrid` frontend from −0.042 to −0.013 cMAP.
- **The `raw` frontend loses its precision in the filterbank.** Per-band gain
  equalization (`equalize`) and a QAT simulation that matches the converter
  recover about 40% of the loss: catalog INT8 0.5895 → 0.6173.
- **A second filterbank exposure** with a knee compressor inside the NPU cut
  the raw model's INT8 loss on field audio by more than half.

## Results

Catalog cMAP: 9,767 files, 1.25 s overlap, max pooling. All models use the v1.2
USNE architecture (100 classes, `alpha` 1.0, 512-d embedding).

| model | float | INT8 | float → INT8 | ms / file |
|---|---:|---:|---:|---:|
| raw, v1.2 shipped | 0.6595 | 0.5895 | −0.070 | 71 |
| hybrid, v1.2 recipe | 0.6458 | 0.6042 | −0.042 | 113 |
| raw, equalized, QAT | 0.6595 | 0.6069 | −0.053 | 72 |
| raw, equalized, QAT with the simulation fixes | 0.6595 | 0.6161 | −0.043 | 71 |
| **raw, equalized, QAT, 1.3 release conversion** | 0.6595 | **0.6173** | **−0.042** | **71** |
| precomputed mel (`librosa`), `log` input | 0.6145 | 0.6068 | −0.008 | not timed |
| **hybrid, `sqrt` input, 1.3 release conversion** | **0.6624** | **0.6498** | **−0.013** | **117** |

Operational measurement (`measure-operational`, 3 seeds × 3,000 files, max
pooling), macro detection / false-alarm rate:

| model | @0.25 | @0.5 | @0.75 | hard-neg FA @0.5 | top-1 | MRR |
|---|---|---|---|---:|---:|---:|
| raw, v1.2 shipped | 0.598 / 0.331 | 0.562 / 0.229 | 0.481 / 0.133 | 0.237 | 0.602 | 0.701 |
| raw, equalized | 0.617 / 0.304 | 0.576 / 0.219 | 0.487 / 0.125 | 0.169 | 0.626 | 0.723 |
| raw, equalized + simulation fixes | 0.629 / 0.315 | 0.596 / 0.235 | 0.523 / 0.141 | 0.293 | 0.634 | 0.728 |
| **raw, 1.3 release** | **0.630 / 0.301** | **0.591 / 0.218** | **0.502 / 0.127** | **0.192** | **0.638** | **0.732** |
| **hybrid, `sqrt` input, 1.3 release** | **0.655 / 0.290** | **0.614 / 0.212** | **0.527 / 0.132** | **0.146** | **0.659** | **0.755** |

Device checks (`stedgeai validate --mode target`, gate cos ≥ 0.99 and
mae ≤ 1/256; `board-test --host_audio_dir` on 25 files):

| model | cos | mae | board parity | max \|board − host\| |
|---|---:|---:|---|---:|
| raw, v1.2 shipped | 0.999648 | 0.000453 | 25/25, 3 flagged | 0.054 |
| raw, equalized | 0.999682 | 0.000609 | 25/25, 1 flagged | 0.071 |
| raw, equalized + simulation fixes | 0.999806 | 0.000359 | **24/25** | 0.075 |
| **raw, 1.3 release** | 0.999445 | 0.000633 | **25/25, 1 flagged** | 0.043 |
| **hybrid, `sqrt` input, 1.3 release** | 0.998863 | 0.000588 | **25/25, 0 flagged** | **0.032** |

The one parity failure is a score of 0.476 on the board against 0.551 on the host,
across the 0.5 detection threshold. All 25 files keep the same top-1. See
[Open questions](#open-questions).

## What worked

### Compress the input where it is computed

With `hybrid` and precomputed mel, the spectrogram is computed outside the model
(on the host in training, on the Cortex-M55 on device). `--input_compression
sqrt|log` compresses it there, before min-max normalization, so the model's
first INT8 tensor already holds compressed values. Compressing inside the graph
cannot do this, because the linear magnitude is rounded onto the INT8 grid
first. The firmware applies the same compression (`spec_compress`, selected by
`APP_INPUT_COMPRESSION` from the model config) at a cost of 4 ms per file.

- `hybrid` + `sqrt`: +0.017 float and +0.045 INT8 over uncompressed hybrid. QAT
  made it worse at every epoch, so the shipped INT8 model is plain post-training
  quantization.
- Precomputed mel + `log`: the smallest quantization loss of any frontend
  (−0.008), but its float model is 0.048 weaker than `hybrid` + `sqrt`. It
  seems that 256 linear bins with a learned mel mixer beat 64 fixed mel bands.
  QAT did not help here either. It compiles for the N6 (only the input quantize
  and output dequantize run in software). It was not tested on the board.

In training, chunks are still ranked by activity on the **uncompressed**
spectrogram, so compression changes only what the model sees, not which chunks
a file contributes.

### Raw: find the loss, then fix it

Attribution with TFLite's `QuantizationDebugger`, keeping one group of ops in
float at a time, on the v1.2 raw QAT model (2,513-file validation subset):

| kept in float | cMAP | vs INT8 |
|---|---:|---:|
| nothing (the shipped INT8 model) | 0.6229 | 0 |
| filterbank convolutions and their sums (14 ops) | 0.6432 | +0.020 |
| whole frontend | 0.6470 | +0.024 |
| everything except backbone and head | 0.6535 | +0.031 |
| everything (float) | 0.6610 | +0.038 |

`|x|`, min/max, band smoothing and the PWL each recover ≤ 0.001, and so does the
backbone. The loss is in the linear filterbank tensors, before any compression:
at the filterbank output the median band's typical value spans 0.3 of the 255
INT8 steps, and one band near 500 Hz sets the range for all of them. Three
changes addressed it:

1. **Per-band gain equalization** (function-preserving, absorbed by the
   following BatchNorm). It is exact in float and gave +0.028 after
   post-training quantization and +0.017 on the catalog after QAT. Most of the
   remaining range problem is dynamic range *within* each band, which
   equalization cannot fix.
2. **QAT simulated what the converter does not do.** The fake-quant graph scored
   0.021 above the converted model, which is the same score as keeping the
   filterbank in float. QAT never quantized the partial filterbank convolution
   outputs, which are separate INT8 tensors in the converted graph. The frontend
   marks each one as a quantization boundary; this is training-only and the
   deployment graph is unchanged. The simulation also ignored TFLite's range
   ties: INT8 `MINIMUM` forces its inputs onto its output's scale, which
   saturated `|re|` and `|im|` at 4.31 against a real 7.08. The magnitude is
   `b + 0.4a + 0.6 relu(a − b)`, the same function as
   `max(a, b) + 0.4 min(a, b)` but without tying ops. With both fixes and
   `--qat_range_refresh` (ranges recalibrated on the current weights after every
   epoch), simulated and converted cMAP agree within 0.001–0.004.
3. Together: catalog INT8 0.6161 (+0.027 over v1.2).

All three are in the package: `python -m birdnet_stm32 equalize`, and the
simulation fixes plus `--qat_range_refresh` (on by default) in every QAT run.

### Raw: a second exposure, and compression inside the NPU

The 1.6 raw model lost its INT8 accuracy mostly on field audio, and most on
the densest and the sparsest windows, while hybrid lost almost nothing. The
cause is level starvation: every frontend tensor carries linear amplitude on
one per-tensor INT8 scale, so a quiet band sits in the bottom few levels of
each grid (86% of frontend values within two levels of zero). In a simulation
of the INT8 graph, widening only the frontend's grids to 12 bits recovered
about three quarters of the field loss; 16 bits added nothing more.

The NPU has no wider activations, but every convolution sums in INT32 and only
the requantization scale decides how much of that sum survives. So the fused
filterbank carries every filter twice, the second time at gain 16, and each
partial convolution and partial sum is clamped to ±1. The converter folds the
clamp into the CONV_2D or ADD (a fused `RELU_N1_TO_1`), which the NPU runs
correctly: on the target, the frontend alone matches the host at cosine 0.998.
Below the clamp, the high copy holds the sum at four more bits.

Handing both copies to the backbone recovered little: the band stage's batch
normalization brings every channel to a similar spread, and from there on both
copies of a quiet band share the low copy's resolution. What works is mixing
them per band before the band stage, `low + a · high` with a learned `a`: a knee
compressor at 1/16 of each band's range, so every grid after the mix carries a
compressed envelope: compression before the grids, as in hybrid, as far
forward as the NPU allows. With it, QAT matters little (its checkpoint
selection picks epoch 0–2).

Order matters. Trained from scratch with the compressor, a model loses about
0.016 float window AUPRC on field audio; a model trained on the linear
envelope and then switched (`add-exposure`, then a 20-epoch fine-tune) keeps
its float accuracy and loses less in INT8. On the 1.6 raw model:

| INT8 | WABAD event recall @0.5 | Window AUPRC (pooled) | Catalog cMAP |
|---|---:|---:|---:|
| 1.6 raw | 0.255 | 0.352 | 0.7134 |
| the same fine-tune without the second exposure | 0.255 | 0.347 | 0.7062 |
| **with the second exposure** | **0.309** | **0.390** | **0.7208** |

The field INT8 loss (float → INT8 window AUPRC) falls from 0.080 to 0.034. The
cost: twice the filterbank MACs (about 98 M in total), an arena of 533 kB
instead of 342 kB, the same three software epochs.

Measured along the way and not adopted: running the whole model at several
input gains and taking the maximum (it helps the sparsest windows in INT8, but
clipping ruins dense ones, and a deployment runs one pass); a knee at 1/64
(more compression, more float lost); a 10-epoch fine-tune at a quarter of the
learning rate (below the 20-epoch recipe in the field).

## Measured and not adopted

| idea | result |
|---|---|
| Compressive PWL inside the graph (`--mag_scale cpwl`, removed in 1.3.0) | Best float of any raw model (0.6608), worst INT8 (post-training 0.4878, QAT 0.5798) |
| Percentile-clipped QAT ranges (`--qat_calibration_percentile`, removed in 1.3.0) | p99.9 and p99.99 both below p100 |
| Longer QAT (16 epochs instead of 8) | +0.002 on the unfixed simulation. With the fixes and frozen BatchNorm, 16 epochs at 5e-5: 0.6123 against 0.6161 |
| Faster QAT (LR 2e-4) | The float model collapses within two epochs (0.685 → 0.588) |
| QAT on a compressed-input model | Worse than post-training quantization at every epoch, for both `sqrt` and `log` |
| INT16 activations on the NPU | Not supported: Neural-ART takes INT8 only, and float ops run in software on the M55 |
| Float filterbank on the M55 | Recovers +0.020, but NPU stage 11 → 254 ms per file (6× the hybrid STFT doing the same job) |
| STFT inside the model | stedgeai 10.2 cannot compile it; see [Spectrogram Input](spectrogram-input.md#why-the-stft-is-not-inside-the-model) |

## Reproducing the models

The commands for the current recipe are in
[Training](../training.md#release-pipeline). `input_compression` is stored in
the model config, so evaluation, conversion calibration, `board-test` and the
generated firmware config pick it up without further flags.

A model counts as validated only after the device checks in
[Release Process](release-process.md) pass.

## Open questions

- **Parity residual on equalized raw models.** The two experiment conversions
  of equalized raw models showed NPU-versus-TFLite score gaps of ~0.07 against
  0.054 for v1.2, and one crossed the detection threshold. The 1.3 release
  conversion of the same checkpoint (no MIN/MAX in the graph) measures 0.043,
  so the residual looks tied to the old magnitude graph rather than to
  equalization. Not yet confirmed per layer (`stedgeai validate
  --cut-output-layers`).
- **Truly earlier QAT.** Every QAT run fine-tuned a finished float model.
  Training with fake quantization from the start is untested.
- **Capacity.** The 512-d embedding was chosen before the raw frontend computed
  correctly on the NPU. Whether a narrower head quantizes as well is open.

## Measurement protocol

- **Catalog**: `evaluate --overlap 1.25 --pooling max` on the full 9,767-file
  catalog test set. Numbers on `--validation_subset` are biased upward and only
  comparable within one draw.
- **Operational**: `measure-operational`, 3 seeds × 3,000 files, max pooling,
  all models in one command.
- **Device**: `stedgeai validate --mode target` and
  `board-test --host_audio_dir` must both pass before a number counts. See
  [Release Process](release-process.md).
