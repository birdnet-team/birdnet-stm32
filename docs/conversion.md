# Model Conversion

`convert` turns a trained Keras model into an INT8 TFLite model by
post-training quantization. Weights and activations are INT8; input and output
stay float32. The file runs on a CPU as it is; the compilers of NPUs take it as
their input (see [Platforms](platforms/index.md)). On request, `convert` also
writes float files that take [any input length](#input-length). A file can also take
another [sampling rate](#sampling-rate) than the 24 kHz of the training.

## Basic usage

```bash
python -m birdnet_edge convert \
  --checkpoint_path checkpoints/my_model.keras \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_train data/train
```

This produces:

| File | Content |
|---|---|
| `my_model_INT8_2.5s.tflite` | Quantized TFLite model |
| `my_model_INT8_2.5s_labels.txt` | Ordered output labels |
| `my_model_INT8_2.5s_model_config.json` | Model config of the converted model |
| `my_model_INT8_2.5s_validation_data.npz` | Validation inputs for a comparison on a device |
| `my_model_FP32.keras` | The Keras model without the final sigmoid; not with `--output_activation sigmoid`, another `--chunk_duration` or another `--sample_rate` |

The name ends in the precision and the input length, and in the sampling rate if it
is not the trained one. `--output_path` sets another one.

`--split_head` adds the [backbone and classifier](#backbone-and-classifier-split)
files.

## Input length

The weights fit every input length. An INT8 file has one, because its activation
ranges are calibrated for it:

```bash
# INT8 for 3 s, and FP16 and ONNX for any length
python -m birdnet_edge convert \
  --checkpoint_path checkpoints/my_model.keras \
  --data_path_train data/train \
  --chunk_duration 3 --export_fp16 --export_onnx
```

| File | Input | Output |
|---|---|---|
| `my_model_INT8_3s.tflite` | `[1, 72000, 1]`, peak-normalized | Scores `[1, classes]` |
| `my_model_FP16.tflite` | `[1, samples, 1]`, any volume | Scores `[1, classes]`, scores per stretch, first sample of every stretch |
| `my_model_FP32.onnx` | `[batch, samples, 1]`, any volume | Scores `[batch, classes]` |

- `--chunk_duration` sets the length of the INT8 file (default: the length the
  model was trained with). The file has its own calibration, its own
  [parity check](#validation-metrics) and a config with its length. The split
  files get the same length.
- Up to 3 s, a file pools the whole input. Above, it pools stretches of 2.5 s and
  returns the best score of each class, as in
  [training](training.md#input-lengths).
- `convert` prints a warning for an INT8 file with 65,536 input samples or more, which
  the STM32N6 does not take. `deploy` and `board-test` refuse such a file.
- The any-length files are written after they agree with the Keras model at 1.25,
  2.5, 3, 5, 6.4 and 10 s: probabilities within 0.1 for FP16, outputs within 0.001
  for ONNX. The other sampling rates of the FP16 file are checked at 2.5, 3 and 10 s.
  ONNX needs `pip install 'birdnet-edge[release]'`.
- Any length needs a model whose frames fill its chunk, as the default 448 frames
  fill 2.5 s at 24 kHz.
- A [hybrid model](pretrained-models.md#hybrid-models) has one length and one sampling
  rate. Its FP16 and ONNX files take the same input as its INT8 file.

[Input and Output Contract](inference.md#any-length-files) says how to call the
any-length files.

## Sampling rate

The first layer of the model is a bank of filters. `convert` can compute the same
filters for another sampling rate, so that a device or program does not have to
resample its audio. All other weights stay the same.

```bash
# INT8 for 3 s at 48 kHz
python -m birdnet_edge convert \
  --checkpoint_path checkpoints/my_model.keras \
  --data_path_train data/train \
  --chunk_duration 3 --sample_rate 48000
```

| File | Without `--sample_rate` | With `--sample_rate 48000` |
|---|---|---|
| INT8 | `my_model_INT8_3s.tflite`, 24 kHz | `my_model_INT8_3s_48kHz.tflite` |
| FP16 (`--export_fp16`) | `my_model_FP16.tflite`, 16, 22.05, 24, 32, 44.1 and 48 kHz | `my_model_FP16_48kHz.tflite` |
| ONNX (`--export_onnx`) | `my_model_FP32.onnx`, 24 kHz | `my_model_FP32_48kHz.onnx` |

- **Everything above 12 kHz is discarded.** A higher rate saves the resampling; it does
  not let the model hear more. Below 24 kHz, the bands above half the rate stay empty,
  and calls there are missed.
- **Give the rate correctly.** The model cannot detect it. Audio at another rate than
  the file is made for shifts every call in pitch and time, and the scores are wrong
  without an error.
- The scores are close to those of the same audio resampled to 24 kHz: with 2.6 Raw FP16,
  at least 0.995 of the detections at 0.5 are the same. One difference remains: the input
  is divided by its peak, and sound above 12 kHz counts in the peak.
- `--sample_rate` takes every multiple of 75 or 125 Hz. The six rates of the FP16 file
  are tested.
- The FP16 file for six rates holds the filters of each and the other weights once:
  22.4 MB instead of 14.4 MB for 2.6 Raw. A program that loads it needs more memory,
  see [Memory](platforms/pc-raspberry-pi.md#memory). For one rate, `--sample_rate` makes
  the smaller file, also with 24000.

[Input and Output Contract](inference.md#sampling-rates) says how to choose the rate
of an FP16 file in a program.

A released `_FP32.keras` converts the same way. Its config does not hold the
values for an [output step per class](#output-step-per-class).

## How it works

```mermaid
flowchart TD
    A[".keras model"] --> B["Load model\n+ model_config.json"]
    B --> C["Build representative\ndataset (1024 samples)"]
    C --> D["TFLite PTQ\nfloat32 I/O, INT8 internals"]
    D --> E["Validate: Keras vs. TFLite\ncosine sim, MSE, Pearson r"]
    E --> F{"Mean + p05\nparity pass?"}
    F -->|Yes| G["Promote\n.tflite + .npz"]
    F -->|No| H["Diagnostic report only"]
    G -->|"--split_head"| I["Split at the embedding layer\nbackbone + classifier head"]
    I --> J{"Chained\nparity pass?"}
    J -->|Yes| K["Promote\nboth halves + .gz"]
    J -->|No| H
```

The conversion writes to a temporary file. The final `.tflite` appears only
after validation passes, so a failed conversion leaves no model behind. The
checkpoint is only read. An `--output_path` whose files would replace the
checkpoint or its config is refused.

## Validation metrics

After conversion, the command compares the Keras and TFLite outputs on held-out
samples:

| Metric | Target | Description |
|---|---|---|
| Mean cosine similarity of the probabilities | ≥ 0.85 | Average agreement of the score vectors |
| Fifth percentile of the same | ≥ 0.40 | Agreement on the worst samples |
| Cosine similarity, MSE, MAE and Pearson r of the outputs | none | For information |

The command fails if either target is missed. The logits of a model with many
classes are nearly all far below 0. Their cosine similarity is therefore above
0.95 for any two recordings, and even for a model with a constant output, so it
decides nothing. On 2.6 and its regional models:

| Compared with the float model (256 recordings) | Mean | Fifth percentile |
|---|---:|---:|
| INT8 model | 0.924 to 0.953 | 0.619 to 0.844 |
| Constant output | up to 0.616 | up to 0.123 |
| Output for another recording | up to 0.374 | up to 0.017 |
| Classes shifted by one | up to 0.295 | up to 0.002 |

The limits find a broken conversion. They do not measure accuracy: a constant
offset of 0.5 logits passes. Compare the converted model with
[`evaluate`](evaluation.md) for that. Common causes of a failure:

- a representative dataset so diverse that it widens the INT8 ranges,
- activation ranges that are too wide for INT8.

Check the calibration data first. If post-training quantization does not pass,
fine-tune with [QAT](training.md#quantization-aware-training-qat) and convert
again.

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--checkpoint_path` | *(required)* | Path to trained `.keras` model |
| `--model_config` | *(inferred)* | Path to `_model_config.json` |
| `--output_path` | *(inferred)* | Output `.tflite` path |
| `--data_path_train` | *(required)* | Training audio for calibration and validation |
| `--random_calibration` | off | Calibrate and validate on random noise instead, for tests of the toolchain; the report records it |
| `--chunk_duration` | the model's | Input length of the INT8 file in seconds (see [Input length](#input-length)) |
| `--sample_rate` | the model's | Sampling rate of the input in Hz, for every file (see [Sampling rate](#sampling-rate)) |
| `--num_samples` | 1024 | Number of representative samples |
| `--validate_samples` | 256 | Samples for Keras vs. TFLite validation |
| `--min_cosine_sim` | 0.85 | Fail if the mean cosine similarity of the probabilities is below this |
| `--min_cosine_p05` | 0.40 | Fail if its fifth percentile is below this |
| `--per_tensor` | off | Use per-tensor quantization instead of per-channel |
| `--single_output_step` | off | One INT8 output step for all classes, without the float multiplication of the [output step per class](#output-step-per-class) |
| `--batch_validate` | 0 | Run validation N times with different seeds, report worst-case |
| `--export_fp16` | off | Also write `_FP16.tflite` for any input length and six sampling rates |
| `--export_onnx` | off | Also write `_FP32.onnx` for any input length (requires `tf2onnx`, `onnx`, and `onnxruntime`) |
| `--split_head` | off | Also emit the backbone/classifier pair (see [Backbone and classifier split](#backbone-and-classifier-split)) |
| `--backbone_path` | None | Convert only the head against this already-quantized backbone (see [Updating the head against a flashed backbone](#updating-the-head-against-a-flashed-backbone)); mutually exclusive with `--split_head` |
| `--allow_backbone_mismatch` | off | Proceed when the checkpoint's backbone does not match `--backbone_path`; diagnostics only |
| `--output_activation` | `logit` | `logit` leaves the final sigmoid to the caller; `sigmoid` keeps it (see [Probability or logit output](#probability-or-logit-output)) |
| `--report_json` | None | Save structured JSON conversion report |

## Probability or logit output

By default the converted model emits logits (`--output_activation logit`). An
INT8 probability sits on a grid with a step of 1/256, which floors every score
below about 0.002. A logit grid resolves small scores better, which improves
ranking across many classes.

The model config records `"output_activation"`. `evaluate`, `board-test` and
`measure-operational` apply the sigmoid automatically. Outside this package,
apply `1 / (1 + exp(-x))`, or compare logits against `log(t / (1 - t))`. See
[Input and Output Contract](inference.md#model-output).

## Before conversion: equalize

`equalize` rescales weights so that the INT8 grids are used evenly. Run it on
the float checkpoint before [QAT](training.md#quantization-aware-training-qat)
or conversion.

| Stage | What it rescales |
|---|---|
| `pwl_in`, `hinge` | The frontend's bands. Exact in float |
| `embedding` | Channels of the pooled embedding that peak above 4 times the median channel. Their batch-norm gain goes down and their weights in the final layer go up. Exact except where a channel had reached the ReLU6 limit |

A few strong embedding channels coarsen the INT8 step of all the others. On an
NPU that sums the final layer in 16 bits, this also makes its scores differ from
the host's; see
[Precision of the final layer](platforms/stm32n6/limits.md#precision-of-the-final-layer).

`--stages` selects the stages; the default is all three.

## Quantization details

| Aspect | Setting |
|---|---|
| Scheme | Full integer quantization: INT8 weights and activations |
| Input and output | float32 |
| Kernels | Per-channel by default. `--per_tensor` uses one scale per tensor; use it only if a device's compiler rejects the per-channel model |
| Calibration | A deterministic, class-stratified sample of the training data, including quiet and noise recordings. Validation samples are disjoint from it |
| Report | `--report_json` records sample counts, per-class coverage and SHA-256 identities of both sample lists |

### Activation ranges

An INT8 activation has 256 steps spread over its range. The TFLite converter
sets the range to the minimum and maximum seen on the calibration data, so one
rare loud input coarsens the grid for every other value.

`convert` cuts each range to a percentile of the activation's values on the
calibration data: 99.99 for the raw frontend's tensors and 99.999 for the rest.
Input and output keep their minimum and maximum. Only the stored ranges change;
the graph, the size and the speed stay the same.

### Two-exposure PWL

A raw frontend with a PWL compressor is converted as two paths: one for quiet
values and one for loud values, each on its own INT8 grid. Their sum equals the
original PWL exactly in float. The float model, its checkpoint and the ONNX
export are unchanged.

The rewrite is in `birdnet_edge/conversion/pwl_split.py`.

### Output step per class

An INT8 output tensor has one step for all classes. With 2,819 classes, a few
classes with a wide logit range set a step of 0.14 logits for all of them. When
the model config holds each class's highest training logit (`class_logit_max`,
written by [`finetune-head`](training.md#head-fine-tuning)), `convert` gives
every class its own step: the final layer's weight scales are divided by a
factor per class, and a float multiplication by the same factors follows the
dequantization. The integer weights stay the same. The median step of 2.6 Raw is
0.08 logits and the WABAD window AUPRC rises by 0.005. Some compilers reject the
float multiplication, for example that of the
[Coral Edge TPU](platforms/coral-ethos-u.md#coral-edge-tpu);
`--single_output_step` leaves it out.

This applies to logit outputs. A config without the values gives one step. The
config of the converted model keeps them, so its `_FP32.keras` file converts with
the same steps.

## Smaller models for a place or a species list

`select-classes` cuts a converted model down to part of its classes. See
[Species Lists and Places](species-lists.md).

## Backbone and classifier split

With `--split_head`, conversion also emits the model as two files: a backbone
that maps audio to an embedding vector, and a classifier head that maps the
embedding to class scores.

The backbone is installed on a device once. The head is the only part that
changes with the species list, and it is small enough to send over a narrowband
link.

```mermaid
flowchart LR
    A["audio"] --> B["backbone.tflite
installed once"]
    B --> C["embeddings"]
    C --> D["classifier.tflite
sent over the air"]
    D --> E["per-class scores"]
```

`--split_head` writes:

| File | Content |
|---|---|
| `my_model_INT8_2.5s_backbone.tflite` (+ `.gz`) | Audio to embeddings |
| `my_model_INT8_2.5s_backbone.tflite.fingerprint.json` | SHA-256 over the backbone's float weights |
| `my_model_INT8_2.5s_classifier.tflite` (+ `.gz`) | Embeddings to scores |
| `my_model_INT8_2.5s_classifier_labels.txt` | The head's label list |

How it works:

- The model is split at the global-average-pooling layer (`gap`). The head is
  the dropout and the classifier `Dense` after it.
- The backbone is calibrated on the same audio as the whole model. The head is
  calibrated on the embeddings the quantized backbone produces for that audio.
- The chained pair (TFLite backbone into TFLite head) must pass the same cosine
  targets against the Keras model as the whole model. Both halves are written
  only after that check passes.
- With an input above 3 s, the backbone gives one embedding per stretch and the
  head returns the maximum.
- `--split_head` roughly doubles the conversion time.

The conversion report records `size_bytes`, `gzip_bytes` and `int8_sparsity`
for both halves under `split`. The head holds `embedding_dim × num_classes`
INT8 weights plus about 2 kB of TFLite overhead.

!!! warning "A device has to run two networks"
    The pair needs two networks run back to back, with the embedding passed
    between them. A device that runs one network takes the single file.

### Updating the head against a flashed backbone

`--backbone_path` converts only a head and calibrates it on the embeddings of
that exact backbone `.tflite`:

```bash
python -m birdnet_edge convert \
  --checkpoint_path checkpoints/my_model_probe.keras \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_train data/new_classes/train \
  --output_path checkpoints/new_head.tflite \
  --backbone_path release/MyModel_INT8_backbone.tflite
```

The backbone is not converted again, so it stays identical to the one on the
device. A backbone for another input length than the model's needs that length as
`--chunk_duration`. Two files come out:

| File | Content |
|---|---|
| `new_head_classifier.tflite` (+ `.gz`, labels) | The head to send to the device |
| `new_head.tflite` | Backbone plus head as one network, for firmware that runs a single network |

The conversion compares the fingerprint of the checkpoint's backbone with the
flashed backbone's `.fingerprint.json` and stops on a mismatch:

```
RuntimeError: Backbone mismatch: probe.keras carries backbone a3e37e27... but
release/MyModel_INT8_backbone.tflite was built from 121c0428.... A head
calibrated against a different backbone will not work on a device flashed with
this one. Was the backbone left frozen during fine-tuning?
```

A mismatch means the backbone was not frozen during fine-tuning.
`--allow_backbone_mismatch` overrides the check for diagnostics and marks the
conversion report.

### Running a split model

`evaluate` takes the head as a second argument and chains the two:

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/my_model_INT8_2.5s_backbone.tflite \
  --classifier_path checkpoints/my_model_INT8_2.5s_classifier.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test
```
