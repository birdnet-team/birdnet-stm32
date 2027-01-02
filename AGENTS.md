# Repository agent conventions

## Model release names

A model from 2.7 on uses this basename:

`BirdNET_Edge_<REGION>_<SPECIES_COUNT>_V<MAJOR.MINOR>`

Its files are the basename, the precision and, for INT8, the input length:

| File | For |
|---|---|
| `<basename>_INT8_3s.tflite` | All platforms, the default |
| `<basename>_INT8_2.5s.tflite` | STM32N6 (fewer than 65,536 input samples) and Coral |
| `<basename>_FP16.tflite` | Any input length from about 1.25 s, 16 to 48 kHz |
| `<basename>_FP32.keras`, `<basename>_FP32.onnx` | Retraining and conversion; ONNX Runtime, any input length |

- Use an uppercase region code. The northeastern United States code is `USNE`;
  a model for birds worldwide is `GLOBAL`.
- `SPECIES_COUNT` counts bird species only. Nuisance and background outputs stay
  in the label/config contract but do not change this number. From 1,000 bird
  species on it is rounded to thousands with a `K` suffix (`GLOBAL_3K`). The
  exact count is in the model card and the config.
- The precision token is exactly one of `_FP32`, `_FP16` and `_INT8`. It
  describes the stored model computation; the INT8 TFLite model still has
  float32 audio I/O.
- The input length is in seconds without trailing zeros (`_3s`, `_2.5s`). A file
  without it takes any length, except the `.keras` file, which has the trained
  length. `convert` writes these names by itself.
- A file for one sampling rate other than 24 kHz has the rate at the end, in kHz without
  trailing zeros: `<basename>_INT8_2.5s_48kHz.tflite`, `<basename>_FP16_22.05kHz.tflite`.
  Its config has the same name. Released INT8 files are for 24 kHz.
- Split deployment artifacts append `_backbone` or `_classifier` at the end, such
  as `<basename>_INT8_2.5s_backbone.tflite`. The classifier's outputs follow the
  family's `_labels.txt`.
- `<basename>_labels.txt` and `<basename>_model_config.json` are shared. The
  config has the trained length, 2.5 s, and serves every file without its own. An
  INT8 file of another length has a config with its own name,
  `<basename>_INT8_3s_model_config.json`.
- Validation data and reports append the precision and the length before their
  descriptive suffix, such as `_INT8_3s_validation_data.npz`.
- A published bundle and its zip are lean: the model files, the labels, the
  configs, the model card and the two license files. Compressed copies (`.gz`),
  the backbone fingerprint, the compiler report and the classifier's own labels
  are still produced and validated, but stay in the bundle's `_audit` record.
- Models up to 2.6 keep their names:
  `BirdNET_Tiny_N6_<REGION>_<SPECIES_COUNT>_V<MAJOR.MINOR>`, from 1.3 on with the
  frontend token (`_Raw`, `_Hybrid`) after the version, and `_INT8` without a
  length. `detect` and the reference script load both forms.
- If quantization-aware training changes the deployable checkpoint, preserve
  the untouched pre-QAT checkpoint as `<basename>_original_FP32.keras` and use
  `<basename>_FP32.keras` for the checkpoint from which release exports were
  made.
- Python packages use full SemVer (`2.1.0` in `pyproject.toml`). Repository tags
  and GitHub releases use the short `v<MAJOR.MINOR>` form (`v2.1`), as every tag
  from `v1.3` on does; the model basename uses the matching `V2.1` token.
- Stage binary assets only under the gitignored `release/<basename>/` directory.

Do not publish an artifact that merely converted successfully. A release model
must pass the configured Keras/TFLite parity gate, load in each advertised
runtime, pass ONNX validation when ONNX is included, and its `_INT8_2.5s` file must
compile for STM32N6.
Record checksums and the validation reports in the staged release directory.
Exclude raw training histories, temporary conversions, and raw logs from public
bundles. Sanitize copied reports and manifests so they do not expose
machine-local paths, and include a concise model card for each public bundle.

## Documentation

`CONTRIBUTING.md` has the writing rules for the README and the user docs.
In addition:

- The README and the pages outside `docs/dev/` carry no release procedure,
  naming rules, gates or experiment logs. Those are in this file,
  `CONTRIBUTING.md` and `docs/dev/`.
- The README is an entry page: what the project is, how to try it, links into
  `docs/`. It has no model table, no timings and no facts about one platform.
  The project files GitHub links to (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, `ACCEPTABLE_USE.md`, `CHANGELOG.md`) stay in the root;
  `docs/gen_project_pages.py` mirrors them into the documentation.
- A release adds its history to `CHANGELOG.md` only. In the user docs it adds
  or replaces table rows: the model tables in `docs/pretrained-models.md`, and the benchmark and cost tables in
  `docs/benchmarks.md`.
- `docs/pretrained-models.md` keeps the anchor `the-global-benchmark-20`;
  changelog entries up to 2.5 link to it.
- Published plots are in the xkcd style on white, 16:9. They show the newest
  release and the reference models, on the species all of them cover. The README
  has the precision-recall plot and the compute plot; the rest is in
  `docs/benchmarks.md`.
- `docs/assets/header.png`, the header of the README and the docs home page, shows
  numbers of the newest model (size, classes, shapes). `scripts/make_header.py`
  redraws it from the released bundle; run it for each release.
- Published scores are from the INT8 model as flashed, on WABAD with 2.5 s
  windows at a 1.25 s hop, with three decimals. Name the species and call
  counts a row was scored on when they differ between rows.
- General pages do not assume a board. A fact about a chip is written once, in
  the section of its platform (for the STM32N6 `docs/platforms/stm32n6/`), and
  general pages link to it. Cost tables have one column per platform. A platform
  that nobody has run is marked untested and gets no speed.
- PC timings are the median of 40 runs after 5 warm-up runs on one thread, with
  the CPU and the runtime version named.
- Published STM32N6 timings are per 2.5 s chunk in the firmware's 400 MHz clock
  profile, as `board-test` measures them, without the SD-card read. Times from
  `stedgeai validate` come from ST's validation firmware (CPU 800 MHz, NPU
  1 GHz) and are not comparable.
- `tests/test_cli_defaults.py::TestDocumentedArguments` requires one table row
  per `train` option in `docs/training.md`.
