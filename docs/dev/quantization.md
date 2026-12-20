# Quantization

## Strategy

Trained Keras models are converted to INT8 TFLite for the STM32N6 NPU by
post-training quantization (PTQ), optionally after quantization-aware
fine-tuning (QAT).

| Aspect | Choice | Rationale |
|---|---|---|
| Weight precision | INT8 | Required by N6 NPU |
| Activation precision | INT8 | Required by N6 NPU |
| I/O precision | Float32 | Public audio API contract; internal audio quantization still occurs |
| Calibration | Representative dataset | 1024 samples from training data |

## QAT (quantization-aware training)

QAT fine-tunes a float checkpoint with simulated INT8 kernels and activation
boundaries. The selected epoch is the one with the highest validation cMAP of
the converted INT8 model. Teacher losses and PR-AUC are diagnostics.

```bash
python -m birdnet_stm32 train --qat \
  --checkpoint_path checkpoints/model.keras \
  --data_path_train data/train --data_path_val data/validation \
  --qat_calibration_samples 1024 --epochs 8 --learning_rate 2e-5
```

An explicit disjoint validation directory is required. The evaluator uses
file-level max pooling and 50% overlap by default; `--validation_pooling` and
`--validation_overlap` define the policy. Catalog-test files are not used for
checkpoint selection. Each epoch costs a conversion and file evaluations in
addition to training.

### Selection and artifacts

Before training, the run scores the float teacher and the starting converted
model. After each epoch it synchronizes the frontend weights, converts with the
same cached calibration tensors and measures class-macro average precision with
the CLI's evaluator. Epoch zero is kept if fine-tuning does not improve its
INT8 score. A failed conversion or an incomplete validation manifest fails the
run.

The run saves a matching pair, `<checkpoint>_qat.keras` and
`<checkpoint>_qat_INT8.tflite`, with config, labels and a `_qat_selection.json`
report. The report records the selected epoch, both hashes, original float
cMAP, post-QAT float cMAP, actual INT8 cMAP, calibration identity and evaluation
policy. The reported total drop is measured against the float reference.
Compare runs on the selected TFLite file; a reconversion is a different file
and must be evaluated again. A run does not overwrite existing QAT outputs; use
a new directory.

A release still needs the checks in [Release Process](release-process.md).

### Simulation

BatchNorm statistics and affine parameters are frozen in both the clean and
cloned QAT frontends. Kernels use symmetric per-channel fake quantization;
activations use per-tensor grids. The sigmoid head simulates both the logit
boundary and TFLite's fixed 1/256 probability grid.

Every tensor the converter quantizes is a boundary in the simulation,
including each partial filterbank convolution output inside the raw frontend.
Activation ranges use the converter's percentiles and are recalibrated on the
current weights after every epoch (`--qat_range_refresh`, on by default).
Simulated and converted validation cMAP agree to within a few thousandths; both
are logged (`val_sim_int8_cmap`, `val_int8_cmap`). Converter fusion and
rounding can still differ, so selection uses the converted model.

The PWL frontend is a learned hinge sum. Training does not constrain it to be
monotone or concave.

### Losses

Supervised BCE is combined with Bernoulli KL and optional mean and tail cosine
losses against the frozen teacher. Change one weight at a time and judge the
converted INT8 cMAP.

## Representative dataset

The calibration dataset:

- **Source**: deterministic, class-stratified training files, center-cropped to chunk duration.
- **Size**: 1024 samples (default).
- **Diversity**: quiet, nuisance and positive examples. There is no energy
  filtering by default.
- **Holdout**: validation paths are stratified and disjoint from calibration.
- **Provenance**: conversion reports include manifest counts, class coverage,
  and SHA-256 identities.
- **Target**: mean cosine similarity ≥ 0.95 and fifth percentile ≥ 0.90.

## Cosine similarity troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Cosine sim 0.90–0.95 | Activation outliers or weak QAT coverage | Compare deterministic sample-count sweeps and inspect task-level deltas |
| Cosine sim varies across runs | Input manifest or preprocessing changed | Compare the recorded calibration and validation manifests |
| stedgeai analyze fails | Unsupported op in model | Check operator, simplify model |

## Channel alignment

The N6 NPU vectorizes computation in groups of 8 channels. Misaligned channel
counts either:

- Waste compute cycles (padding to next multiple of 8)
- Fail compilation entirely

The model builder enforces alignment via `_make_divisible(channels, 8)`. When
adding new layers or architectures, always maintain this constraint.

## Validation workflow

After conversion:

```mermaid
flowchart LR
    A[".keras model"] --> B["birdnet_stm32 convert\nPTQ → .tflite"]
    B --> C{"Cosine sim\n> 0.95?"}
    C -->|Yes| D["stedgeai analyze\nN6 compatibility"]
    C -->|No| E["Audit calibration\nor run QAT"]
    E --> B
    D --> F{"All ops\nsupported?"}
    F -->|Yes| G["stedgeai validate\non-device"]
    F -->|No| H["Simplify model\nor remove op"]
    H --> B
```

A conversion is written to a temporary file and moved into place only after
the parity gates pass. A failed command leaves a diagnostic report and no
`.tflite`.
