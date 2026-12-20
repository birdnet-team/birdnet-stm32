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

Bird sound classifiers for the [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html) development board. The models run on the board's neural processing unit (NPU).

**[Documentation](https://birdnet-team.github.io/birdnet-stm32)**: setup, pre-trained models, training, conversion, evaluation and deployment.

<img src="docs/assets/stm32n6570-dk.jpg" alt="STM32N6570-DK board" style="width: 100%;" />

This repository holds:

- pre-trained INT8 models for up to 2,518 bird species, published as release assets;
- a training and conversion pipeline (Keras to INT8 TFLite) for your own species list;
- firmware that reads WAV files from an SD card, runs the model on the NPU and reports detections over UART;
- a [reference implementation](reference/) of the audio processing, in Python and C, for running the models on other devices.

## Pre-trained models

Each model takes 2.5 s of audio at 24 kHz. Download the bundle from its release page.

| Model | Release | Classes | Compute per chunk | INT8 size |
|---|---|---|---:|---:|
| **`BirdNET_Tiny_N6_GLOBAL_3K_V2.5_Raw`** | [v2.5](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.5) (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 69 ms | 7.9 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.4_Raw` | [v2.4](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | 1,007 bird species, 6 non-bird sounds | 62 ms | 5.6 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.3_Raw` | [v2.3](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | 1,007 bird species, 6 non-bird sounds | 91 ms | 13.2 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` | [v2.0](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | 1,007 bird species, 6 non-bird sounds | 53 ms | 2.1 MB |

- `_Raw` models take the waveform and run entirely on the NPU.
- `_Hybrid` models take a spectrogram that the firmware computes on the Cortex-M55 (33 ms of the 53 ms).
- 2.5 Raw has the most species, 2.4 Raw is the smallest raw model, and 2.3 Raw scores highest on the 1,007 species.
- 2.5 Raw scores lower than 2.4 Raw at the same threshold. Use a lower threshold.
- The engine and power-tool outputs of 2.5 Raw need a lower threshold than the other outputs.
- 2.5 Raw needs firmware 2.5.0 or later.

[Pre-trained Models](https://birdnet-team.github.io/birdnet-stm32/pretrained-models/) lists the bundle contents, all earlier models and the full benchmark tables. [CHANGELOG.md](CHANGELOG.md) has the history of each release.

### Benchmark

Scores on [WABAD](https://zenodo.org/records/14191524), a public passive acoustic monitoring benchmark with 61 sites on six continents. All scores are from the INT8 model that gets flashed, on 2.5 s windows at a 1.25 s hop, pooled over all sites.

| Model | WABAD species | Event recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|
| 2.5 Raw | 671 | 0.445 | 0.296 | 0.459 |
| 2.5 Raw, the species of 2.4 | 437 | 0.477 | 0.348 | 0.494 |
| 2.4 Raw | 437 | 0.519 | 0.341 | 0.492 |
| 2.3 Raw | 434 | 0.547 | 0.362 | 0.510 |
| 2.0 Hybrid | 434 | 0.183 | 0.209 | 0.303 |

![WABAD precision-recall curves by region for 2.3 Raw, 2.4 Raw, 2.5 Raw, BirdNET+ V3.0 Release and BirdNET V2.4](docs/assets/wabad_pr_by_region.png)

Precision against recall over every window-species decision, on the 434 species
every plotted model covers; the BirdNET Tiny models in INT8 as flashed, the
teacher and BirdNET V2.4 in float.

Compute times are measured on an STM32N6570-DK for one chunk, with CPU and NPU at 400 MHz, excluding the audio read.

### Run a model on the board

1. Install the toolchain (ST Edge AI Core 4.1, STM32CubeProgrammer, STM32CubeIDE, ARM GNU toolchain), copy `config.example.json` to `config.json` and fill in the tool paths. See the [deployment guide](https://birdnet-team.github.io/birdnet-stm32/deployment/).
2. Format an SD card as FAT32, create an `audio/` directory at its root and copy 16-bit PCM `.wav` files into it. The sample rate must match `sample_rate` in `_model_config.json`; other files are skipped.
3. Insert the card, connect the board over USB and run:

   ```bash
   BUNDLE=~/Downloads/<bundle>

   python -m birdnet_stm32 board-test \
     --model_path    "$BUNDLE"/*_INT8.tflite \
     --model_config  "$BUNDLE"/*_model_config.json \
     --labels        "$BUNDLE"/*_labels.txt
   ```

The command compiles the model for the NPU, flashes the board, runs inference on the first chunk of every WAV file on the card and prints the top predictions.

### Bundle files

| File | Use it for |
|---|---|
| `<basename>_INT8.tflite` | The model you flash |
| `<basename>_model_config.json` | Input, frontend and class contract; drives the firmware configuration |
| `<basename>_labels.txt` | Ordered output labels |
| `<basename>_FP32.keras` | Host inference, fine-tuning, re-conversion |
| `<basename>_original_FP32.keras` | The trained checkpoint before the post-training steps, for retraining |
| `<basename>_FP32.onnx` | Host and interchange inference |
| `<basename>_model_card.md` | Contract, provenance, measured accuracy and on-board timing |

The TFLite model, config and labels are one contract. Keep them together and do not mix files across bundles. Models are licensed under the [Apache License 2.0](LICENSE-MODELS.md).

## Run a model on another device

[`reference/`](reference/) specifies the audio processing a model needs (windows, normalization, the hybrid STFT, logits, pooling) in one Python file without dependencies on this package, and the same frontend in portable C. It ships test vectors for every released model, so a port can be checked stage by stage:

```bash
python reference/birdnet_tiny_reference.py --bundle <bundle-dir> --audio recording.wav --explain
python reference/birdnet_tiny_reference.py --bundle <bundle-dir> \
    --check-vectors reference/vectors/<bundle>.json
```

See [Reference Implementation](https://birdnet-team.github.io/birdnet-stm32/inference/).

## Train your own model

```bash
# Install
git clone https://github.com/birdnet-team/birdnet-stm32.git
cd birdnet-stm32
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Train (defaults: raw frontend, 2.5 s chunks at 24 kHz)
python -m birdnet_stm32 train \
  --data_path_train data/train

# Convert to INT8 TFLite
python -m birdnet_stm32 convert \
  --checkpoint_path checkpoints/best_model.keras \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_train data/train

# Evaluate
python -m birdnet_stm32 evaluate \
  --model_path checkpoints/best_model_quantized.tflite \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_test data/test --pooling lme

# Deploy to the STM32N6570-DK (requires config.json; see config.example.json)
python -m birdnet_stm32 deploy

# Run the firmware on the board (requires an SD card with test audio)
python -m birdnet_stm32 board-test
```

Training data is one folder of `.wav` files per class. Guides:

| Step | Guide |
|---|---|
| Prepare data | [Dataset Preparation](https://birdnet-team.github.io/birdnet-stm32/dataset/) |
| Train | [Training](https://birdnet-team.github.io/birdnet-stm32/training/) |
| Quantize | [Model Conversion](https://birdnet-team.github.io/birdnet-stm32/conversion/) |
| Score | [Evaluation](https://birdnet-team.github.io/birdnet-stm32/evaluation/) |
| Flash and test | [Deployment](https://birdnet-team.github.io/birdnet-stm32/deployment/) and [Firmware](https://birdnet-team.github.io/birdnet-stm32/firmware/) |

## License

- **Source code**: [MIT License](LICENSE.md)
- **Model artifacts** (checkpoints, `.tflite`/`.onnx` exports, labels, model config): [Apache License 2.0](LICENSE-MODELS.md)
- **Third-party firmware sources**: STMicroelectronics (BSD-3-Clause) and ChaN's FatFs retain their original licenses; see [firmware/THIRD_PARTY_LICENSES.md](firmware/THIRD_PARTY_LICENSES.md).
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

See [CONTRIBUTING.md](CONTRIBUTING.md).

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
