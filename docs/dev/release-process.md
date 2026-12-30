# Release Process

How to prepare a software release and its model assets.

## Versioning

BirdNET Edge follows [Semantic Versioning](https://semver.org/):

- **MAJOR**: breaking CLI, configuration, firmware, or model-contract changes;
- **MINOR**: backward-compatible features;
- **PATCH**: backward-compatible fixes and documentation updates.

Keep the version synchronized in:

1. `pyproject.toml` (`[project] version`);
2. `birdnet_edge/__init__.py` (fallback `__version__`);
3. `CITATION.cff` (`version` and `date-released`);
4. the README badge and `CHANGELOG.md`.

The package version is full SemVer (`2.1.0`); repository tags and GitHub
releases use the short form `v<MAJOR.MINOR>`, such as `v2.1`.

## Model naming

The names of the files, for models from 2.7 on and before, are in
[AGENTS.md](https://github.com/birdnet-team/birdnet-stm32/blob/master/AGENTS.md#model-release-names).

One trained checkpoint gives every file of a release:

```bash
NAME=release/BirdNET_Edge_GLOBAL_3K_V2.7/BirdNET_Edge_GLOBAL_3K_V2.7
convert() { python -m birdnet_edge convert --checkpoint_path "$CHECKPOINT" \
  --model_config "$CONFIG" --data_path_train "$TRAIN" "$@"; }

convert --output_path ${NAME}_INT8_2.5s.tflite --export_fp16 --export_onnx   # also _FP32.keras
convert --output_path ${NAME}_INT8_3s.tflite --chunk_duration 3
```

`convert` writes a config and labels for each TFLite file. In the bundle, rename the
config and the labels of the 2.5 s file to `<basename>_model_config.json` and
`<basename>_labels.txt`, keep the config of the 3 s file, and drop the others: they
are identical.

If a step after training changes the release checkpoint (head fine-tune,
equalization, QAT), also keep the untouched trained checkpoint as
`<basename>_original_FP32.keras`.

## 1. Prepare the repository

Work from the intended release branch with a clean, up-to-date worktree, then
run the complete checks:

```bash
pytest -v --cov=birdnet_edge
ruff check .
ruff format --check .
mkdocs build --strict
python -m build
```

Inspect the built wheel metadata and verify that the installed package reports
the intended version.

## 2. Validate the model

A converted file is not a validated model. The release gate requires all of
the following:

1. Load the deployable Keras checkpoint and run a smoke inference.
2. Convert to full INT8 TFLite with float32 I/O and representative calibration, for
   3 s and for 2.5 s, and to FP16 for any length.
3. Pass the configured Keras/TFLite parity threshold on held-out examples, each
   file at its own input length.
4. Evaluate float and INT8 models on the same frozen test set and report metric
   deltas. Threshold-free ROC-AUC and class-macro AP are the primary comparison;
   never optimize thresholds on the release test set.
5. Export ONNX, run the ONNX checker, and smoke-test it in an ONNX runtime.
6. Run `stedgeai analyze` or `stedgeai generate` for the STM32N6 target and
   retain its compatibility/memory report. Steps 6–8 take the `_INT8_2.5s` file.
   Release gates run on ST
   Edge AI Core 4.1 with the epoch controller (see
   [Deployment](../platforms/stm32n6/deployment.md#step-1-install-st-edge-ai-core)); steps 6–8
   must all use the same core version, which the report header records.
7. Run `stedgeai validate --mode target` on the physical board and retain the
   cross-accuracy report. **The gate is `cos >= 0.99` and `mae <= 1/256`
   (one output LSB) against the host reference**, measured on the release
   weights. Both are needed: cosine cannot see a gain error or a constant
   offset, `mae` can. Do not gate on `l2r`: it divides by the reference norm,
   which a sparse multi-label output keeps small.
8. Run the custom firmware on the physical board and retain the board report.
   The board report must include predictions on audio the model recognizes,
   compared against the host's predictions on the same files, in addition to
   timing and memory.

!!! danger "Timing is not evidence of correctness"
    A model can flash, execute every epoch, report plausible NPU timings and
    compute wrong values. On background audio a broken model and a working one
    both return low scores. See
    [Limits of the Chip](../platforms/stm32n6/limits.md#wrong-results-without-an-error).

    Build the board's audio set from files the host model classifies
    confidently, and record the host prediction per file next to the board's.
    The firmware reads only the first chunk of each file, so the vocalization
    must fall inside it.

Metric gates:

- **INT8 catalog cMAP is at most 0.05 below the float checkpoint before
  compression**, that is, after training and the head fine-tune. Equalization
  is exact in float.
- **Keras-to-TFLite parity is a breakage check.** The converter compares the
  probabilities of both models: mean cosine similarity at least 0.85, fifth
  percentile at least 0.40. See
  [Validation metrics](../conversion.md#validation-metrics) for how the limits
  were set. Whether the device computes what the host computes is
  answered by step 7 (`cos >= 0.99`, `mae <= 1/256`) and step 8.
- There are no absolute accuracy floors and no operational floors.
  `measure-operational` is reported, measured per file with overlapping chunks
  pooled per recording.

The converter writes the final TFLite file only after the mean and tail parity
gates pass. If they fail, check the calibration data first, use QAT if
post-training quantization does not pass, then repeat every later check.

## 3. Stage model assets

Binary assets are not committed. Stage them under the gitignored directory:

```text
release/<model-basename>/
```

### Published bundle

The uploaded bundle contains exactly:

| File | Purpose |
|---|---|
| `<basename>_FP32.keras` | Deployable FP32 Keras checkpoint used for exports |
| `<basename>_original_FP32.keras` | Untouched trained checkpoint; only when a later step changed the release checkpoint |
| `<basename>_INT8_3s.tflite`, `<basename>_INT8_2.5s.tflite` | Validated full-INT8 models with float32 I/O |
| `<basename>_INT8_2.5s_backbone.tflite`, `<basename>_INT8_2.5s_classifier.tflite` | The INT8 model split at the embedding, when exported split |
| `<basename>_FP16.tflite` | Validated FP16 model for any input length, with a signature for each of six sampling rates |
| `<basename>_FP32.onnx` | Validated FP32 ONNX export for any input length |
| `<basename>_model_config.json` | Input, architecture, and class contract at 2.5 s |
| `<basename>_INT8_3s_model_config.json` | The same for the 3 s file |
| `<basename>_labels.txt` | Ordered output labels |
| `<basename>_model_card.md` | Contract, provenance, intended target, and file guide |
| `LICENSE-MODELS.md` | Apache License 2.0 covering the model artifacts |
| `ACCEPTABLE_USE.md` | BirdNET acceptable use policy (guidance, not a license condition) |

Benchmark and validation reports, the compiler report, fixed validation inputs,
`manifest.json` and checksum files are not published. Public files must not
contain local paths.

### Validation record

Every check still runs. `assemble_release.py` writes the full record to a
sibling directory:

```text
release/<model-basename>_audit/
```

This holds `manifest.json` (identity, dataset and code revisions, gate results,
sizes, and hashes) plus the conversion, benchmark, and board reports. Keep it
and do not upload it. Training histories, raw logs, and temporary exports
stay out of both directories.

## 4. Commit, tag, and publish

Keep the repository preparation and any quantization fix in focused commits.
After review, create an annotated tag and push it:

```bash
git tag -a vX.Y -m "Release vX.Y"
git push origin <release-branch> --tags
```

Create a GitHub release from the tag, copy the matching changelog section into
the release notes, and upload every file from the staged model directory.
Verify uploaded checksums before announcing the release.

The `docs.yml` workflow publishes MkDocs from the default branch. Confirm the
deployed documentation after the release merge.
