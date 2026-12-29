# Evaluation

`evaluate` scores a trained or quantized model on a test dataset. To list the
detections in a recording instead, use [`detect`](detect.md).

## Basic usage

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/my_model_quantized.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test \
  --pooling lme
```

The command:

1. Loads a `.keras` or `.tflite` model.
2. Reads `_model_config.json` for frontend and chunking parameters.
3. Splits the first 60 s of each test file into chunks (no overlap unless
   `--overlap` is set).
4. Runs batched inference on all chunks.
5. Pools chunk-level scores to file-level predictions.
6. Reports metrics and per-class statistics.

## Pooling methods

Chunk scores are pooled into file-level predictions with `--pooling`:

| Method | Formula | Use case |
|---|---|---|
| `avg` | Arithmetic mean | Baseline |
| `max` | Element-wise maximum | The target is present in few chunks |
| `lme` | $\frac{1}{\beta} \log \left( \frac{1}{N} \sum_{i=1}^{N} e^{\beta \cdot s_i} \right)$ | Between avg and max |

LME (log-mean-exponential) uses a fixed $\beta = 10$.

## Operational measurement

`measure-operational` scores a converted INT8 model at a fixed threshold and
reports the detections and false alarms a device would produce. It accepts
INT8 TFLite models only and needs a test set with hard negatives.

It scores whole files. Each draw is a class-balanced set of `--num_files`
recordings, pinned by seed (`--seeds`, a list). The first 60 s of each file is cut into chunks with
`--chunk_overlap` (default: half the chunk), every chunk is scored, and the
scores are pooled per file (`--pooling`, default `max`). A noise file counts as
an alarm if any of its chunks does.

Two views of the pooled scores are reported per draw:

- **At each threshold**: `detection_rate` (top-1 correct and confident),
  `false_alarm_rate` (top-1 wrong but confident), their macro versions, and
  `negative_alarm_rate` on hard negatives.
- **As a ranked species list**, without a threshold: `top_k_rates` and
  `macro_top_k_rates` for k = 1, 3, 5 (how often the labeled species is in the
  top k), plus `mean_reciprocal_rank` and `median_rank`. Ties count against the
  labeled species.

Pass the limits to check as a JSON profile with `--gate_profile`:

```json
{
  "threshold": 0.5,
  "min_detection_rate": 0.70,
  "min_macro_detection_rate": 0.60,
  "max_false_alarm_rate": 0.10,
  "max_macro_false_alarm_rate": 0.15,
  "max_negative_alarm_rate": 0.05,
  "min_macro_top_k_rates": {"5": 0.80}
}
```

`min_macro_top_k_rates` is optional; the other fields are required. The values
above are examples. Set them against a reference model on the same test set.

```bash
python -m birdnet_edge measure-operational \
  --model_path release/model_INT8.tflite \
  --model_config release/model_model_config.json \
  --data_path_test data/test \
  --gate_profile release_gate.json \
  --report_json report/model_INT8_operational.json
```

The command exits nonzero if any limit is missed, judged on the worst seed. The
report records hashes of the model, config, class order, file list and profile.

## Metrics

| Metric | Description |
|---|---|
| ROC-AUC (micro) | Area under receiver operating characteristic, averaged over all class decisions |
| `cmAP` | Class-macro average precision: mean AP over all classes of the model. A class without a test file counts as 0, so this number is low on a test set with few of the classes |
| `cmAP_present_classes` | Mean AP over the classes that have test files; `classes_with_positives` is their number |
| mAP | Micro average precision over all decisions |
| Precision | At threshold 0.5, file-level |
| Recall | At threshold 0.5, file-level |
| F1 | Harmonic mean of precision and recall at threshold 0.5 |

A file that cannot be read is named and left out of the scores, and the command
ends with exit code 1.

The command also prints the top-10 and bottom-10 classes ranked by average
precision.

## Confusion matrix

Use `--confusion_matrix` to print an ASCII confusion matrix to stdout. Use
`--save_cm_plot path/to/plot.png` to save a matplotlib figure.

## Threshold optimization

By default, evaluation uses a fixed threshold of 0.5. Use `--optimize_thresholds`
to find the per-class threshold that maximizes F1 via the precision-recall curve.
Optimal thresholds are printed sorted by value.

## Species-level AP report

Use `--species_report path/to/species.csv` to save a per-species average
precision report with bootstrap confidence intervals. The CSV includes columns:

| Column | Description |
|---|---|
| `class` | Species name |
| `ap` | Point-estimate average precision |
| `ci_lower` | 95% confidence interval lower bound |
| `ci_upper` | 95% confidence interval upper bound |
| `n_positive` | Number of positive test files for this class |
| `n_total` | Total number of test files |

Control the number of bootstrap resamples with `--n_bootstrap` (default 1000).
Higher values give more stable intervals and take longer.

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/my_model_quantized.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test \
  --species_report report/species_ap.csv \
  --n_bootstrap 2000
```

## DET curve

The Detection Error Tradeoff (DET) curve plots false rejection rate (FRR)
against false acceptance rate (FAR) across thresholds.

- `--det_curve`: print an ASCII DET curve to stdout
- `--save_det_plot path/to/det.png`: save a matplotlib DET curve image

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/my_model_quantized.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test \
  --det_curve --save_det_plot report/det_curve.png
```

## Latency measurement

`--benchmark_latency` measures the inference time per chunk and adds these
statistics to the metrics output:

| Metric | Description |
|---|---|
| `latency_mean_ms` | Mean inference time per chunk (ms) |
| `latency_median_ms` | Median inference time per chunk (ms) |
| `latency_p95_ms` | 95th percentile latency (ms) |
| `latency_p99_ms` | 99th percentile latency (ms) |
| `total_chunks` | Total number of chunks processed |

!!! note "Host timing"
    Latency is measured on the host. For on-device timing, use `board-test`
    (see
    [Board test](platforms/stm32n6/deployment.md#board-test)).

## Benchmark mode

`--benchmark path/to/benchmark.json` saves a JSON report with all metrics, the
per-species AP, the model config and the latency statistics:

```json
{
  "model_path": "checkpoints/my_model_quantized.tflite",
  "num_classes": 10,
  "num_files": 499,
  "metrics": {
    "roc-auc": 0.8521,
    "cmAP": 0.7834,
    "f1": 0.6912,
    "latency_mean_ms": 12.3,
    "latency_p95_ms": 14.1
  },
  "per_class_ap": {
    "northern_cardinal": 0.9142,
    "wind": 0.1191
  },
  "species": [ ... ],
  "config": { ... }
}
```

`per_class_ap` maps each class name to its average precision and is written
whenever `--benchmark` is used. `--species_report` adds bootstrap confidence
intervals under `species`.

With many classes, compare `per_class_ap` within groups (for example by amount
of training data or taxonomic group) as well as the macro average.

To include latency stats in the benchmark, combine with `--benchmark_latency`:

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/my_model_quantized.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test --pooling lme \
  --benchmark report/benchmark.json --benchmark_latency \
  --species_report report/species_ap.csv
```

## HTML report

`--report_html path/to/report.html` writes a single HTML file with:

- the summary metrics table,
- the per-species average precision table (with `--species_report` or
  `--benchmark`),
- the confusion matrix heatmap.

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/my_model_quantized.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test --pooling lme \
  --report_html report/eval_report.html
```

## Saving results

Use `--save_csv` to export per-file predictions. Evaluation run CSVs are stored
in `report/eval_runs/` with the naming convention:

```
{run_number}_{frontend}_{mag}_{alpha}_{depth}_{embed}_{batch}_{maxsamples}.csv
```

## Full argument reference

| Argument | Default | Description |
|---|---|---|
| `--model_path` | *(required)* | Path to `.keras` or `.tflite` model; the backbone of a split model |
| `--classifier_path` | None | Classifier `.tflite` that follows the backbone in `--model_path` |
| `--model_config` | *(inferred)* | Path to `_model_config.json` |
| `--data_path_test` | *(required)* | Test data root with class subfolders |
| `--max_files` | -1 (all) | Max files per class |
| `--batch_size` | 16 | Chunk inference batch size |
| `--pooling` | avg | `avg`, `max`, or `lme` |
| `--overlap` | 0 | Chunk overlap in seconds |
| `--save_csv` | None | Path to save per-file predictions as CSV |
| `--confusion_matrix` | False | Print ASCII confusion matrix |
| `--save_cm_plot` | None | Save confusion matrix plot to image file |
| `--optimize_thresholds` | False | Find per-class optimal F1 thresholds |
| `--benchmark` | None | Save structured JSON benchmark report to this path |
| `--benchmark_latency` | False | Measure per-chunk inference latency (mean, median, p95, p99) |
| `--species_report` | None | Save per-species AP report with 95% bootstrap CI to CSV |
| `--n_bootstrap` | 1000 | Number of bootstrap resamples for CI estimation |
| `--det_curve` | False | Print ASCII DET curve |
| `--save_det_plot` | None | Save DET curve plot to image file |
| `--report_html` | None | Generate a self-contained HTML evaluation report |
| `--profile_memory` | False | Report the peak memory (RSS) during inference |

## Full evaluation example

All reporting options in one command:

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/my_model_quantized.tflite \
  --model_config checkpoints/my_model_model_config.json \
  --data_path_test data/test \
  --pooling lme \
  --confusion_matrix --save_cm_plot report/confusion_matrix.png \
  --optimize_thresholds \
  --benchmark report/benchmark.json --benchmark_latency \
  --species_report report/species_ap.csv --n_bootstrap 2000 \
  --det_curve --save_det_plot report/det_curve.png \
  --report_html report/eval_report.html \
  --save_csv report/predictions.csv
```
