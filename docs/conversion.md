# Model Conversion

`convert` turns a trained Keras model into an INT8 TFLite model by
post-training quantization. Weights and activations are INT8; input and output
stay float32.

## Basic usage

```bash
python -m birdnet_stm32 convert \
  --checkpoint_path checkpoints/my_model.keras \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_train data/train
```

This produces:

| File | Content |
|---|---|
| `my_model_quantized.tflite` | Quantized TFLite model |
| `my_model_quantized_labels.txt` | Ordered output labels |
| `my_model_quantized_validation_data.npz` | Validation inputs for the on-device comparison |

`--split_head` adds the [backbone and classifier](#backbone-and-classifier-split)
files.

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
after validation passes, so a failed conversion leaves no model behind.

## Validation metrics

After conversion, the command compares the Keras and TFLite outputs on held-out
samples:

| Metric | Target | Description |
|---|---|---|
| Mean cosine similarity | ≥ 0.95 | Average directional agreement of output vectors |
| Fifth-percentile cosine | ≥ 0.90 | Agreement on the worst samples |
| MSE | Low | Mean squared error |
| MAE | Low | Mean absolute error |
| Pearson r | > 0.95 | Linear correlation |

The command fails if either cosine target is missed. Common causes:

- a representative dataset so diverse that it widens the INT8 ranges,
- activation ranges that are too wide for INT8,
- channel counts that are not multiples of 8.

Check the calibration data first. If post-training quantization does not pass,
fine-tune with [QAT](training.md#quantization-aware-training-qat) and convert
again.

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--checkpoint_path` | *(required)* | Path to trained `.keras` model |
| `--model_config` | *(inferred)* | Path to `_model_config.json` |
| `--output_path` | *(inferred)* | Output `.tflite` path |
| `--data_path_train` | None | Training data for representative dataset |
| `--num_samples` | 1024 | Number of representative samples |
| `--validate_samples` | 256 | Samples for Keras vs. TFLite validation |
| `--min_cosine_sim` | 0.95 | Fail conversion if cosine similarity is below this |
| `--min_cosine_p05` | 0.90 | Fail conversion if fifth-percentile cosine is below this |
| `--per_tensor` | off | Use per-tensor quantization instead of per-channel |
| `--batch_validate` | 0 | Run validation N times with different seeds, report worst-case |
| `--export_onnx` | off | Export and validate ONNX (requires `tf2onnx`, `onnx`, and `onnxruntime`) |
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
[Reference Implementation](inference.md#model-output).

## Before conversion: equalize

`equalize` rescales weights so that the INT8 grids are used evenly. Run it on
the float checkpoint before [QAT](training.md#quantization-aware-training-qat)
or conversion.

| Stage | What it rescales |
|---|---|
| `fb`, `pwl_in`, `hinge` | The raw frontend's bands. Exact in float |
| `embedding` | Channels of the pooled embedding that peak above 4 times the median channel. Their batch-norm gain goes down and their weights in the final layer go up. Exact except where a channel had reached the ReLU6 limit |

A few strong embedding channels coarsen the INT8 step of all the others. The
NPU also keeps the final layer's sum in 16 bits, so a coarse embedding makes the
board's scores differ from the host's. On 2.6 Raw this difference was 0.43
logits before the embedding stage and 0.11 after it (root mean square over 10
clips, with an output step per class after it).

`--stages` selects the stages; the default is all four.

## Quantization details

| Aspect | Setting |
|---|---|
| Scheme | Full integer quantization: INT8 weights and activations |
| Input and output | float32 |
| Kernels | Per-channel by default. `--per_tensor` uses one scale per tensor; use it only if `stedgeai` rejects the per-channel model |
| Calibration | A deterministic, class-stratified sample of the training data, including quiet and noise recordings. Validation samples are disjoint from it |
| Report | `--report_json` records sample counts, per-class coverage and SHA-256 identities of both sample lists |

### Activation ranges

An INT8 activation has 256 steps spread over its range. The TFLite converter
sets the range to the minimum and maximum seen on the calibration data, so one
rare loud input coarsens the grid for every other value.

`convert` cuts each range to a percentile of the activation's values on the
calibration data: 99.99 for the raw frontend's tensors and 99.999 for the rest.
Input and output keep their minimum and maximum. Only the stored ranges change;
the graph, the size and the on-device speed stay the same.

### Two-exposure PWL

A raw frontend with a PWL compressor is converted as two paths: one for quiet
values and one for loud values, each on its own INT8 grid. Their sum equals the
original PWL exactly in float. The float model, its checkpoint and the ONNX
export are unchanged, and every op stays on the NPU.

The rewrite is in `birdnet_stm32/conversion/pwl_split.py`.

### Output step per class

An INT8 output tensor has one step for all classes. With 2,819 classes, a few
classes with a wide logit range set a step of 0.14 logits for all of them. When
the model config holds each class's highest training logit (`class_logit_max`,
written by [`finetune-head`](training.md#head-fine-tuning)), `convert` gives
every class its own step: the final layer's weight scales are divided by a
factor per class, and a float multiplication by the same factors follows the
dequantization. The integer weights stay the same. The median step of 2.6 Raw is
0.08 logits, the WABAD window AUPRC rises by 0.005, and an inference takes
0.1 ms longer.

This applies to logit outputs. A config without the values gives one step.

### ONNX export

`--export_onnx` exports with the Keras 3 ONNX exporter. The ONNX checker runs,
then 16 held-out samples must pass ONNX Runtime parity (`cosine_min >= 0.9999`
and `max_abs_error <= 1e-4`). Install the tools with
`pip install 'birdnet-stm32[release]'`.

## Smaller models for a place or a species list

`select-classes` cuts a converted model down to part of its classes. The kept
rows of the final layer are copied as they are, so every kept score is
identical to the full model's. Nothing is retrained, and no training data is
needed. The result runs on the board like any other model.

```bash
# The 300 most likely species of one place, from the BirdNET+ Geomodel
python -m birdnet_stm32 select-classes \
  --model_path <bundle>_INT8.tflite --model_config <bundle>_model_config.json \
  --geomodel "BirdNET+_Geomodel_V4.1_Global_17K_FP32.tflite" \
  --location 50.83 12.92 --num_species 300 \
  --output_path models/chemnitz.tflite

# Your own list: one species per line, scientific name, common name or label
python -m birdnet_stm32 select-classes \
  --model_path <bundle>_INT8.tflite --model_config <bundle>_model_config.json \
  --species_list my_species.txt --output_path models/my_species.tflite
```

With both, the list comes first and the geomodel fills it up to
`--num_species`. The geomodel is a separate download
([birdnet-team/geomodel](https://github.com/birdnet-team/geomodel/releases)):
the `_FP32.tflite` file and the `_Labels.txt` file next to it.

| Argument | Default | Description |
|---|---|---|
| `--model_path` | *(required)* | INT8 `.tflite` model, or the classifier half of a split one |
| `--model_config` | *(required)* | The model's `_model_config.json` |
| `--output_path` | *(required)* | Output `.tflite`; config and labels are written next to it |
| `--species_list` | None | Species to keep, one per line |
| `--geomodel` | None | BirdNET+ Geomodel `.tflite`; needs `--location` |
| `--geomodel_labels` | *(inferred)* | Labels file of the geomodel |
| `--location` | None | Latitude and longitude; repeat it for several places, the scores are averaged |
| `--weeks` | whole year | Weeks to average, 1 to 48 (four per month) |
| `--num_species` | 300 | Number of species to reach with `--geomodel` |

Dog, human and the non-bird sounds are always kept.

## Backbone and classifier split

With `--split_head`, conversion also emits the model as two files: a backbone
that maps audio to an embedding vector, and a classifier head that maps the
embedding to class scores.

The backbone is flashed once. The head is the only part that changes with the
species list, and it is small enough to send over a narrowband link.

```mermaid
flowchart LR
    A["audio"] --> B["backbone.tflite
flashed once"]
    B --> C["embeddings"]
    C --> D["classifier.tflite
sent over the air"]
    D --> E["per-class scores"]
```

`--split_head` writes:

| File | Content |
|---|---|
| `my_model_quantized_backbone.tflite` (+ `.gz`) | Audio to embeddings |
| `my_model_quantized_backbone.tflite.fingerprint.json` | SHA-256 over the backbone's float weights |
| `my_model_quantized_classifier.tflite` (+ `.gz`) | Embeddings to scores |
| `my_model_quantized_classifier_labels.txt` | The head's label list |

How it works:

- The model is split at the global-average-pooling layer (`gap`). The head is
  the dropout and the classifier `Dense` after it.
- The backbone is calibrated on the same audio as the whole model. The head is
  calibrated on the embeddings the quantized backbone produces for that audio.
- The chained pair (TFLite backbone into TFLite head) must pass the same cosine
  targets against the Keras model as the whole model. Both halves are written
  only after that check passes.
- `--split_head` roughly doubles the conversion time.

The conversion report records `size_bytes`, `gzip_bytes` and `int8_sparsity`
for both halves under `split`. The head holds `embedding_dim × num_classes`
INT8 weights plus about 2 kB of TFLite overhead.

!!! warning "The firmware runs one network"
    The firmware and the `stedgeai` deployment path compile a single network.
    Running the split pair on the device needs two networks run back to back
    with the embedding passed between them, which the firmware does not do.

### Updating the head against a flashed backbone

`--backbone_path` converts only a head and calibrates it on the embeddings of
that exact backbone `.tflite`:

```bash
python -m birdnet_stm32 convert \
  --checkpoint_path checkpoints/my_model_probe.keras \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_train data/new_classes/train \
  --output_path checkpoints/new_head.tflite \
  --backbone_path release/MyModel_INT8_backbone.tflite
```

The backbone is not converted again, so it stays identical to the one on the
device. Two files come out:

| File | Content |
|---|---|
| `new_head_classifier.tflite` (+ `.gz`, labels) | The head to send to the device |
| `new_head.tflite` | Backbone plus head as one network, for testing with the single-network firmware |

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
python -m birdnet_stm32 evaluate \
  --model_path checkpoints/my_model_quantized_backbone.tflite \
  --classifier_path checkpoints/my_model_quantized_classifier.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test
```
