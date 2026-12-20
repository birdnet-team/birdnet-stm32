# BirdNET-STM32

<p align="center">
  <img src="birdnet-logo.png" alt="BirdNET Live" width="250"><br>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/code-MIT-green.svg" alt="Code license: MIT"></a>
  <a href="LICENSE-MODELS.md"><img src="https://img.shields.io/badge/models-Apache--2.0-green.svg" alt="Model license: Apache 2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?logo=python&logoColor=white" alt="Python 3.12+"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/test.yml"><img src="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/test.yml/badge.svg?branch=master" alt="Tests"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/lint.yml"><img src="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/lint.yml/badge.svg?branch=master" alt="Lint"></a>
  <a href="https://birdnet-team.github.io/birdnet-stm32"><img src="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/docs.yml/badge.svg?branch=master" alt="Documentation build"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/releases/latest"><img src="https://img.shields.io/github/v/release/birdnet-team/birdnet-stm32?display_name=tag&sort=semver" alt="Latest release"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/releases/latest"><img src="https://img.shields.io/badge/bird%20species-2%2C518-orange.svg" alt="Latest release: 2,518 bird species"></a>
</p>

Bird sound classification for edge deployment on the [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html) development board with neural processing unit (NPU).

**[Read the full BirdNET-STM32 documentation](https://birdnet-team.github.io/birdnet-stm32)** for setup, training, conversion, evaluation, and deployment guides.

<img src="docs/assets/stm32n6570-dk.jpg" alt="STM32N6570-DK board" style="width: 100%;" />

A compact DS-CNN trained on raw waveforms or spectral features, quantized to
INT8 with post-training quantization or quantization-aware fine-tuning, and
deployed using ST Edge AI Core. The standalone firmware supports raw
waveform, hybrid STFT, and precomputed-mel deployment paths. A released raw
model scores a 2.5-second window at 24 kHz in **22–91 ms on the NPU**, with CPU
and NPU at 400 MHz. Release 2.0 was the first global model, 1,007 bird species
from around the world. Release 2.4 ships a raw model on the N6-B0 backbone of
2.2, trained on more data with the BirdNET+ V3.0 release as its teacher: 29%
more of WABAD's annotated calls than 2.2 Raw at the same 62 ms and 5.6 MB, and
95% of the calls of 2.3 Raw at 68% of its NPU time and 42% of its size; the
hybrid model stays 2.0 Hybrid. Release 2.5 gives the 2.4 model 2,819 outputs:
2,518 bird species, 295 amphibians, mammals, insects and reptiles, and six
non-bird sounds, at 69 ms and 7.9 MB.

## Running the models anywhere: the reference implementation

**[`reference/`](reference/)** is the specification of the audio processing a
model needs — windows, normalization, the hybrid STFT, logits, pooling — as
one readable Python file with no dependency on this package, plus the same
frontend in portable C with CMSIS-DSP's FFT, ready to drop into a firmware. It comes with a synthetic test recording and the
value of every intermediate stage on it for each released model, so a port can
be checked step by step:

```bash
python reference/birdnet_tiny_reference.py --bundle <bundle-dir> --audio recording.wav --explain
python reference/birdnet_tiny_reference.py --bundle <bundle-dir> \
    --check-vectors reference/vectors/<bundle>.json
```

The same contract is documented in
[Reference Implementation](https://birdnet-team.github.io/birdnet-stm32/inference/).

## Quick start

```bash
# Install
git clone https://github.com/birdnet-team/birdnet-stm32.git
cd birdnet-stm32
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Train (the defaults are the release recipe: raw frontend, 2.5 s at 24 kHz)
python -m birdnet_stm32 train \
  --data_path_train data/train

# Convert to quantized TFLite
python -m birdnet_stm32 convert \
  --checkpoint_path checkpoints/best_model.keras \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_train data/train

# Evaluate
python -m birdnet_stm32 evaluate \
  --model_path checkpoints/best_model_quantized.tflite \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_test data/test --pooling lme

# Apply an explicit operational release profile to the INT8 artifact
python -m birdnet_stm32 measure-operational \
  --model_path checkpoints/best_model_quantized.tflite \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_test data/test --gate_profile gate.json \
  --report_json report/operational.json

# Deploy to STM32N6570-DK (requires config.json; see config.example.json)
python -m birdnet_stm32 deploy

# On-board integration test (requires SD card with test audio)
python -m birdnet_stm32 board-test
```

### SD card preparation for board-test

The `board-test` command runs inference entirely on the STM32N6570-DK. It reads
WAV files from the SD card, applies the model-specific preprocessing on the
board (peak normalization for `raw`, STFT for `hybrid`, or STFT + mel for
`librosa`), and runs the model on the NPU. **WAV files must match the model's
sample rate**, recorded in `_model_config.json`; mismatches are skipped.

Prepare the SD card as follows:

1. Format as FAT32.
2. Create an `audio/` directory at the root.
3. Copy `.wav` files (mono or stereo, 16-bit PCM) into `audio/`.
   Each file should be at least as long as the model's chunk duration (default 2.5 s).
4. Insert the SD card into the STM32N6570-DK board slot.

See the [full documentation](https://birdnet-team.github.io/birdnet-stm32) for detailed guides on [dataset preparation](https://birdnet-team.github.io/birdnet-stm32/dataset/), [training](https://birdnet-team.github.io/birdnet-stm32/training/), [conversion](https://birdnet-team.github.io/birdnet-stm32/conversion/), [evaluation](https://birdnet-team.github.io/birdnet-stm32/evaluation/), and [deployment](https://birdnet-team.github.io/birdnet-stm32/deployment/).

## Pre-trained models

Trained and converted models are published as release assets. Not every release
ships every frontend, so the current models live in different releases:

| Model | Release | Use it for |
|---|---|---|
| **`BirdNET_Tiny_N6_GLOBAL_3K_V2.5_Raw`** | [v2.5](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.5) (latest) | The model with the most species: 2,518 birds, 295 other animals and six non-bird sounds, all on the NPU, 69 ms per chunk, 7.9 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.4_Raw` | [v2.4](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | The small model: 1,007 bird species, 62 ms per chunk, 5.6 MB; 9% more of WABAD's calls than 2.5 Raw at threshold 0.5 on the species both cover |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.3_Raw` | [v2.3](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | The most accurate model: 5% more of WABAD's calls than 2.4 Raw, at 91 ms per chunk and 13.2 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` | [v2.0](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | The current hybrid model; 2.1 to 2.5 have no hybrid model |

### What's in a bundle

Every file shares one basename, `BirdNET_Tiny_N6_<REGION>_<SPECIES>_V<VERSION>`,
with a `_Raw` or `_Hybrid` frontend suffix:

- **`_Raw`** takes 2.5 s of audio; the whole pipeline runs on the NPU (128 ms per
  file on the board for 2.5 Raw, 121 ms for 2.4 Raw, 150 ms for 2.3 Raw, 82 ms for 2.0 Raw, including
  the SD-card read). This is the reference release model, and from 2.1 the most
  accurate one.
- **`_Hybrid`** takes a spectrogram the firmware computes on the Cortex-M55
  (113 ms per file for 2.0 Hybrid). On any other device, compute its input
  exactly as specified in
  [Spectrogram Input](https://birdnet-team.github.io/birdnet-stm32/dev/spectrogram-input/).


| File | Use it for |
|---|---|
| `<basename>_INT8.tflite` | Deploying to the STM32N6 — this is the model you flash |
| `<basename>_model_config.json` | Input, frontend, and class contract; drives firmware config |
| `<basename>_labels.txt` | Ordered output labels |
| `<basename>_FP32.keras` | Host inference, fine-tuning, re-conversion |
| `<basename>_original_FP32.keras` | The checkpoint before the last post-training step (before equalization in 2.0, before the head fine-tune and equalization in 2.1, before quantization-aware training from 2.2), for retraining from it |
| `<basename>_FP32.onnx` | Host and interchange inference |
| `<basename>_model_card.md` | Contract, provenance, measured accuracy, and on-board timing |

A bundle whose model was exported split also carries
`<basename>_INT8_backbone.tflite` and `<basename>_INT8_classifier.tflite`; the
classifier's outputs follow `_labels.txt`. (Bundles up to 1.5 also carried
`.gz` copies, the backbone's fingerprint, the head's own labels and the compiler
report; from 1.6 a bundle holds only what the table lists.) The firmware runs a single network, so `_INT8.tflite` is still what you
flash; the pair exists so a species-list change can be pushed as a few kilobytes
instead of the whole model. See the
[conversion guide](https://birdnet-team.github.io/birdnet-stm32/conversion/#backbone-and-classifier-split).

The TFLite model, config, and labels are a single contract — keep them together
and never mix files across bundles. Models are licensed under the
[Apache License 2.0](LICENSE-MODELS.md); the bundle also carries the
[acceptable use policy](ACCEPTABLE_USE.md).

### Running a bundle on the board

Everything the firmware needs is in the bundle — no extra downloads.

1. Install the toolchain (ST Edge AI Core 4.1, STM32CubeProgrammer/IDE, ARM GNU) and copy
   `config.example.json` to `config.json`, filling in your local tool paths.
2. Prepare an SD card with test audio as described above, matching the sample
   rate in `_model_config.json`.
3. Compile, flash, and run on the NPU:

   ```bash
   # The globs below pick files out of the bundle, so this does not depend on
   # which region or version you downloaded.
   BUNDLE=~/Downloads/<bundle>

   python -m birdnet_stm32 board-test \
     --model_path    "$BUNDLE"/*_INT8.tflite \
     --model_config  "$BUNDLE"/*_model_config.json \
     --labels        "$BUNDLE"/*_labels.txt
   ```

The command generates the N6 binary, flashes the board over serial, runs
inference on every WAV on the SD card, and streams the top predictions back over
UART. See the [deployment guide](https://birdnet-team.github.io/birdnet-stm32/deployment/)
for toolchain setup and troubleshooting.

## Features

### Training

- **Audio frontends**: `raw` (waveform → learned Gabor quadrature filterbank, default), `hybrid` (linear STFT + learned mel mixer), and `librosa` (precomputed mel). All three are supported by the standalone firmware. `hybrid` and `librosa` take an optional `--input_compression` (`sqrt`, `log`) applied before the first INT8 tensor. The `mfcc` and `log_mel` modes were removed in 1.2.0.
- **Magnitude scaling**: `pwl` (learned piecewise-linear, quantization-friendly) and `none` (pass-through ablation baseline). `pcen` and `db` were removed in 1.2.0 — dB's log op creates exactly the wide dynamic range INT8 cannot hold, and PCEN was never used by a release.
- **Model**: N6-B0 (default, the backbone of 2.2 and 2.4): EfficientNet-B0 with ReLU6, no squeeze-and-excite and a bounded residual stream, built for INT8 on the N6 (4.9 M parameters, 539 M MACs, 62 ms on the STM32N6570-DK); 2.3's wider N6-B0 (`--backbone efficientnet_b0_n6w`, expansion 4 in stages 2–4 and the residual stream doubled in stages 4–6, 12.1 M parameters, 91 ms); or the DS-CNN of the releases up to 2.1, with configurable width (`--alpha`) and depth (`--depth_multiplier`) over plain depthwise separable blocks
- **Augmentation**: Dirichlet multi-source mixup with multi-label union targets for overlapping vocalizations, SpecAugment (on by default), smart crop for long recordings
- **Optimization**: linear warmup into cosine LR decay, Adam/SGD/AdamW, gradient clipping (on by default), mixed precision (FP16). Standard training checkpoints track exact validation cMAP; QAT selects matching Keras/TFLite artifacts using actual converted INT8 file cMAP, including the starting checkpoint
- **QAT** (four epochs after the head fine-tune, part of the recipe again from 2.2): native Keras 3 quantization-aware fine-tuning via `--qat` — uses the converter's exact calibration manifest to simulate the INT8 input, per-channel kernels, fused activation boundaries, and otherwise-opaque raw-frontend internals; frozen-teacher KL plus mean and configurable worst-sample cosine consistency protect probability calibration and lower-tail parity while exact converted INT8 validation cMAP selects the deployment checkpoint
- **Linear probing**: `--linear_probe` freezes a pretrained backbone and trains only the classifier head

### Conversion

- **Post-training quantization**: INT8 internals, float32 I/O, per-channel (default) or per-tensor; activation ranges cut to a percentile of the calibration data instead of its min/max, the raw frontend's at 99.99 and the rest at 99.999 (2.0 Raw on WABAD: AUPRC 0.258 → 0.286, float 0.302); a raw PWL frontend converted as its float-exact two-exposure rewrite (2.2's N6-B0: AUPRC 0.437 → 0.441, float 0.465)
- **Logit output** by default: the converted model leaves the sigmoid to the caller, keeping scores off the INT8 1/256 grid
- **Backbone/classifier split**: `--split_head` also emits the backbone (audio to embeddings) and the classifier head (embeddings to scores) as separate gated artifacts with deterministic `.gz` copies, so a species-list change can be pushed over a narrowband satellite link as a few kB instead of the whole model. The head is calibrated on the quantized backbone's embeddings, and the chained pair must clear the same parity gates as the monolithic model
- **Validation**: mean and tail cosine similarity, MSE, MAE, and Pearson r on a deterministic held-out calibration split
- **Atomic quality gate**: failed conversions never promote a release-looking `.tflite`
- **ONNX export**: `--export_onnx` uses the Keras 3 exporter, ONNX checker, and ONNX Runtime parity gate (requires `tf2onnx`, `onnx`, and `onnxruntime`)

### Evaluation

- **Pooling**: avg, max, LME (log-mean-exponential)
- **Metrics**: ROC-AUC, cmAP, mAP, precision, recall, F1
- **Species AP report**: per-species AP with bootstrap 95% CI (`--species_report`)
- **DET curve**: detection error tradeoff (`--det_curve`, `--save_det_plot`)
- **Latency measurement**: per-chunk inference timing (`--benchmark_latency`)
- **Benchmark JSON**: structured report for experiment tracking (`--benchmark`)
- **HTML report**: self-contained evaluation report (`--report_html`)

### Public benchmark results

Published models are scored on **WABAD** ([Zenodo 14191524](https://zenodo.org/records/14191524)),
a public passive acoustic monitoring benchmark — 59,418 annotated calls across
61 sites on six continents, 434 of its species inside the 2.x output list. Every figure is from the INT8 model that gets flashed, on 2.5 s windows at a 1.25 s hop, pooled over all sites.

| Model | Event recall @0.5 | Window cMAP | Window AUPRC | Params | Compute per 2.5 s chunk |
|---|---:|---:|---:|---:|---:|
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Raw_INT8` | 0.165 | 0.190 | 0.282 | 1.94 M | **22 ms** (all NPU) |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid_INT8` | 0.183 | 0.209 | 0.303 | 1.88 M | 53 ms (33 ms STFT on the M55) |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.1_Raw_INT8` | 0.274 | 0.241 | 0.356 | 3.70 M | 32 ms (all NPU) |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.2_Raw_INT8` | 0.401 | 0.309 | 0.445 | 4.88 M | 62 ms (all NPU) |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.3_Raw_INT8` | **0.547** | **0.362** | **0.510** | 12.15 M | 91 ms (all NPU) |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.4_Raw_INT8` | 0.519 | 0.341 | 0.492 | 4.88 M | 62 ms (all NPU) |
| **`BirdNET_Tiny_N6_GLOBAL_3K_V2.5_Raw_INT8`**, the 437 species of 2.4 | 0.477 | 0.348 | 0.494 | 7.19 M | 69 ms (all NPU) |
| **`BirdNET_Tiny_N6_GLOBAL_3K_V2.5_Raw_INT8`**, all 671 species it covers (70,706 calls) | 0.445 | 0.296 | 0.459 | 7.19 M | 69 ms (all NPU) |
| BirdNET+ V3.0 preview 3.1, the teacher | 0.545 | 0.459 | 0.597 | 135 M | does not run on this hardware |

![WABAD precision-recall curves by region for 2.3 Raw, 2.4 Raw, 2.5 Raw, BirdNET+ V3.0 Release and BirdNET V2.4](docs/assets/wabad_pr_by_region.png)

Precision against recall over every window-species decision, on the 434 species
every plotted model covers; the BirdNET Tiny models in INT8 as flashed, the
teacher and BirdNET V2.4 in float.

Timings are measured on an STM32N6570-DK for one chunk, excluding the audio
read, with CPU, NPU and buses at 400 MHz (the firmware's clock profile, no
overdrive). Raw runs its learned filterbank on the NPU, so it skips the 33 ms
STFT that hybrid computes on the Cortex-M55. Raw computes its filterbank twice,
the second time at 16x gain, compressing the two into one envelope so quiet field
audio survives its INT8 grids. With 1,007 species the 2.0 hybrid finds 11% more
annotated calls than 2.0 raw. 2.1 widened the raw backbone where 2.0 used its
width and refit the classifier after training: 66% more calls than 2.0 Raw. 2.2
replaces the backbone with N6-B0, an EfficientNet-B0 built for INT8 on the N6
(ReLU6, no squeeze-and-excite, a bounded residual stream), adds two epochs of
quantization-aware training and converts the frontend's compressor as two
exposures: 46% more calls than 2.1 Raw, more in every region, keeping 95.5% of
its float AUPRC in INT8, at 62 ms per chunk. 2.3 widens N6-B0 where 2.2 used its
width (the residual stream of stages 4–6 doubled) and trains on dataset v0.5.0,
with more recordings for the species that had the least, field negatives and
confirmed absences, then four epochs of quantization-aware training: 36% more
calls than 2.2 Raw, more in every region, keeping 98.3% of its float AUPRC in
INT8, at 91 ms per chunk. It also scores higher overall: at 2.2's window
precision it finds 24% more annotated windows. 2.4 goes back to 2.2's N6-B0 and
trains it on dataset v0.6.0 with the BirdNET+ V3.0 Global 12K release as the
teacher: 29% more calls than 2.2 Raw at the same 62 ms per chunk and 5.6 MB,
and 5% fewer than 2.3 Raw (AUPRC 0.492 against 0.510) at 68% of its NPU time,
keeping 98.0% of its float AUPRC in INT8. 2.4 Raw is scored on the current
WABAD annotation mapping (59,652 calls, 437 species; +0.4%). 2.5 is the 2.4
model with 2,819 outputs, trained on dataset v0.8.0: it scores 671 WABAD
species, 234 more than 2.4. On the 437 species both cover it has the same AUPRC
(0.494 against 0.492) but lower scores: at threshold 0.5 it finds 8% fewer
calls, at 0.25 it finds 0.544 of them. The added species score lower (AUPRC
0.307). It keeps 97.2% of its float AUPRC in INT8 and takes 69 ms per chunk and
7.9 MB. 2.0 Hybrid stays the hybrid model.

Per-version history and what each metric means:
[Pre-trained Models](https://birdnet-team.github.io/birdnet-stm32/pretrained-models/#benchmark-results).

### Deployment

- **ST Edge AI Core / stedgeai** (4.1; 4.0 and X-CUBE-AI 10.2 also work): generate → flash → validate pipeline, with the NPU's epoch controller from 4.0
- **Board test**: standalone on-device inference (`board-test`) — reads WAV from SD, performs frontend-specific preprocessing, runs the NPU, and captures results over UART


## License

- **Source code**: [MIT License](LICENSE.md)
- **Model artifacts** (checkpoints, `.tflite`/`.onnx` exports, labels, model config): [Apache License 2.0](LICENSE-MODELS.md)
- **Third-party firmware sources**: STMicroelectronics (BSD-3-Clause) and ChaN's FatFs retain their original licenses — see [firmware/THIRD_PARTY_LICENSES.md](firmware/THIRD_PARTY_LICENSES.md).
- **STM tools and scripts**: see respective documentation for license details.

## Citation

```bibtex
@article{kahl2025birdnetstm32,
  title={A quantization-friendly audio classification pipeline for embedded bioacoustics on microcontroller NPUs},
  author={Kahl, Stefan and Marshall, Isabella and Chaopricha, Patrick T. and Aceto, Jordan and Klinck, Holger},
  year={2025}
}
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines. AI-assisted contributions are welcome — keep PRs focused and review every line.

## Acceptable Use

BirdNET is built to support biodiversity research and conservation. See
[ACCEPTABLE_USE.md](ACCEPTABLE_USE.md) for how we expect the code and models to be used,
including uses we consider unacceptable and guidance on branding derivative work.

## Funding

Our work in the Cornell K. Lisa Yang Center for Conservation Bioacoustics is made possible by the generosity of K. Lisa Yang to advance innovative conservation technologies to inspire and inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research, Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment, Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German Federal Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche Bundesstiftung Umwelt (project 39263/01) and the European Social Fund.

## Partners

BirdNET is a joint effort of partners from academia and industry.
Without these partnerships, this project would not have been possible.
Thank you!

![Logos of all partners](https://tuc.cloud/index.php/s/KSdWfX5CnSRpRgQ/download/box_logos.png)
