# Experiment Tracking

Conventions for naming training runs and comparing evaluation results.

## Checkpoint naming

Training produces a set of files with a shared name prefix:

```
checkpoints/
├── {name}.keras                        # Trained model
├── {name}_model_config.json            # Model configuration
├── {name}_labels.txt                   # Class labels (one per line)
├── {name}_history.csv                  # Training loss/metrics per epoch
├── {name}_curves.png                   # Training curves plot
├── {name}_train_state.json             # LR, epoch, optimizer state metadata
├── {name}_INT8_2.5s.tflite             # Quantized TFLite model
└── {name}_INT8_2.5s_validation_data.npz  # Validation I/O for on-device comparison
```

The default name is `best_model`. Use `--checkpoint_path` to give each
experiment a descriptive internal name.

Release assets use different names; see
[Release Process](release-process.md#model-naming).

## Evaluation run naming

Evaluation results are stored in `report/eval_runs/` with the naming convention:

```
{run_number}_{backbone}_{embed}_{batch}_{maxsamples}.csv
```

For example: `001_n6b0_1280_32_500.csv`

The filename carries the main hyperparameters.

## Benchmark JSON

Use `--benchmark` during evaluation to produce a structured JSON report:

```bash
python -m birdnet_edge evaluate \
  --model_path checkpoints/best_model_INT8_2.5s.tflite \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_test data/test --benchmark
```

The benchmark JSON includes:

- Model metadata (backbone, embeddings size, num_classes)
- All metrics (ROC-AUC, cmAP, mAP, F1, precision, recall)
- Per-species AP (if `--species_report` is also set)
- Latency statistics (if `--benchmark_latency` is also set)
- Timestamp and model file hash for reproducibility

## Comparing experiments

### Manual comparison

Compare CSV files in `report/eval_runs/`:

```bash
# List all runs sorted by cmAP
head -1 report/eval_runs/001_*.csv  # Header
for f in report/eval_runs/*.csv; do
  tail -1 "$f" | awk -F, '{printf "%-60s cmAP=%.4f\n", FILENAME, $3}'
done | sort -t= -k2 -rn
```

## Tips

- **Name experiments descriptively**: use `--checkpoint_path` to encode the
  experiment variant (for example,
  `checkpoints/n6b0_dropout0.keras`).
- **Keep training data fixed**: changing the dataset between experiments
  invalidates comparisons. Use `--max_samples` to cap training data size
  for controlled experiments.
- **Use `--benchmark`**: JSON is easier to parse than CSV.
- **Record the git commit**: note which commit each experiment was run on to
  enable reproduction.
