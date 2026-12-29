# BirdNET Edge

<p align="center">
  <img src="birdnet-logo.png" alt="BirdNET Edge logo" width="250"><br>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/code-MIT-green.svg" alt="Code license: MIT"></a>
  <a href="LICENSE-MODELS.md"><img src="https://img.shields.io/badge/models-Apache--2.0-green.svg" alt="Model license: Apache 2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?logo=python&logoColor=white" alt="Python 3.12+"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/test.yml"><img src="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/test.yml/badge.svg?branch=master" alt="Tests"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/lint.yml"><img src="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/lint.yml/badge.svg?branch=master" alt="Lint"></a>
  <a href="https://birdnet-team.github.io/birdnet-stm32"><img src="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/docs.yml/badge.svg?branch=master" alt="Documentation build"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/releases/latest"><img src="https://img.shields.io/github/v/release/birdnet-team/birdnet-stm32?display_name=tag&sort=semver" alt="Latest release"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/releases/latest"><img src="https://img.shields.io/badge/bird%20species-2%2C518-orange.svg" alt="Latest release: 2,518 bird species"></a>
</p>

BirdNET Edge is a family of compact bird sound classifiers for devices in the field: recorders and sensors with a microcontroller and a neural processing unit (NPU), or single-board computers like the Raspberry Pi. The current model covers 2,518 bird species, 295 other animal species and six non-bird sounds in one 8 MB INT8 file. On an STM32N6 microcontroller it takes 69 ms for 2.5 s of audio, without a server or a network connection.

This repository holds the pre-trained models, complete firmware for the STM32N6, the reference platform on which every release is tested, reference code for porting to other devices, and the training and conversion pipeline. The same files also run on a PC, which is the quickest way to try them.

## How it works

![BirdNET Edge architecture: raw audio, Gabor filterbank frontend, EfficientNet-B0 backbone and dense head in INT8, float32 input and logits](docs/assets/header.png)

- **Input:** raw 24 kHz audio, one window at a time. The spectrogram is computed inside the network, so the device only has to divide the window by its peak.
- **Frontend:** a Gabor filterbank with 128 bands, applied at two gains so that quiet calls keep their resolution in INT8, followed by a learned band mix and compression.
- **Backbone:** EfficientNet-B0 with ReLU6, without squeeze-and-excite and with bounded residuals, which keeps the INT8 loss small. Its output is a 1,280-dimensional embedding.
- **Head:** one dense layer. Its outputs are independent logits, so it can be cut to any species list without retraining, or exchanged on its own.

<sub>The figure shows real tensors of one window from [WABAD](https://zenodo.org/records/14191524), site BIAL. [Model](https://birdnet-team.github.io/birdnet-stm32/dev/model/) and [Audio Frontends](https://birdnet-team.github.io/birdnet-stm32/dev/audio-frontends/) have the details.</sub>

## Where it runs

| Platform | Status | Guide |
|---|---|---|
| STM32N6570-DK | Measured, firmware included | [Board Quick Start](https://birdnet-team.github.io/birdnet-stm32/platforms/stm32n6/) |
| Raspberry Pi 4 and 5 (64-bit) | Untested; the runtime supports them | [Raspberry Pi and PC](https://birdnet-team.github.io/birdnet-stm32/platforms/pc-raspberry-pi/) |
| Arm Ethos-U55, U65, U85 | Compiles, not run | [Coral and Ethos-U](https://birdnet-team.github.io/birdnet-stm32/platforms/coral-ethos-u/) |
| Coral Edge TPU | Compiles in two parts, not run | [Coral and Ethos-U](https://birdnet-team.github.io/birdnet-stm32/platforms/coral-ethos-u/) |
| PC (Linux) | Measured | [Raspberry Pi and PC](https://birdnet-team.github.io/birdnet-stm32/platforms/pc-raspberry-pi/) |
| Mac, Windows | Untested; the runtime supports them | [Raspberry Pi and PC](https://birdnet-team.github.io/birdnet-stm32/platforms/pc-raspberry-pi/) |
| Other devices | Reference code and test vectors | [Port to Another Device](https://birdnet-team.github.io/birdnet-stm32/porting/) |

## Try it

The same INT8 file runs on a 64-bit Raspberry Pi, a PC or a Mac, with Python 3.12 or later:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install https://github.com/birdnet-team/birdnet-stm32/archive/refs/heads/master.zip

curl -LO https://github.com/birdnet-team/birdnet-stm32/releases/download/v2.6/BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw.zip
unzip BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw.zip -d model

python -m birdnet_stm32 detect recording.wav --bundle model/
```

```text
recording.wav (60.0 s)
    start       end  score  species
     0.00      2.50  0.951  Common Chiffchaff (Phylloscopus collybita)
     0.00      2.50  0.636  Common Blackbird (Turdus merula)
     0.00      2.50  0.558  Song Thrush (Turdus philomelos)
```

Folders, CSV files and a microphone work too: [Run on Audio](https://birdnet-team.github.io/birdnet-stm32/detect/).

## Benchmark

![WABAD precision-recall curves of BirdNET+ V3.0, BirdNET Tiny 2.6, Perch 2.0 and BirdNET V2.4](docs/assets/wabad_pr.png)

![WABAD AP against GMAC per second of audio](docs/assets/wabad_ap_vs_compute.png)

Scores on [WABAD](https://zenodo.org/records/14191524), a public benchmark with 61 sites on six continents, for the 665 species all four models cover. BirdNET Tiny 2.6 is this project's model in INT8, the others are float. [Benchmarks](https://birdnet-team.github.io/birdnet-stm32/benchmarks/) has the details.

## Models

| Model | Classes | INT8 size | STM32N6 | PC, one core |
|---|---|---:|---:|---:|
| **[2.6 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6)** (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 8.0 MB | 69 ms | 16 ms |
| [2.6 Raw, regional](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6) | 300 bird species of one of eight regions, up to 36 others | 4.7 MB | 59 ms | 16 ms |
| [2.4 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | 1,007 bird species, 6 non-bird sounds | 5.6 MB | 62 ms | 16 ms |
| [2.3 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | 1,007 bird species, 6 non-bird sounds | 13.2 MB | 91 ms | 27 ms |
| [2.0 Hybrid](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | 1,007 bird species, 6 non-bird sounds | 2.1 MB | 53 ms | 4 ms |

Times are for one 2.5 s chunk, on the STM32N6570-DK at 400 MHz and on an AMD Ryzen 7 3800X. [Models](https://birdnet-team.github.io/birdnet-stm32/pretrained-models/) has all releases, the bundle contents and the precisions; [CHANGELOG.md](CHANGELOG.md) has the history.

## Your own species or your own model

[`select-classes`](https://birdnet-team.github.io/birdnet-stm32/species-lists/) cuts a model down to the species of a place or to your own list, without training.

To train a model, put the audio into one folder per class, clone the repository, install it with `pip install -e ".[train]"` and run:

```bash
python -m birdnet_stm32 train --data_path_train data/train
python -m birdnet_stm32 convert --checkpoint_path checkpoints/best_model.keras \
  --model_config checkpoints/best_model_model_config.json --data_path_train data/train
```

See [Train a Model](https://birdnet-team.github.io/birdnet-stm32/train/).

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
