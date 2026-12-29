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

![How BirdNET Edge works: 2.5 s of sound pass a learned frontend, an EfficientNet-B0 backbone and a classifier in INT8 and give a score per species](docs/assets/header.png)

<sub>Recording: site BIAL of [WABAD](https://zenodo.org/records/14191524).</sub>

Small bird sound models for devices without a server. The same INT8 file runs on a PC and on the neural processing unit (NPU) of an STM32N6 microcontroller, the reference platform with complete firmware and a board test for every release. The Raspberry Pi and other NPUs are supported by the tools but not tested yet.

![WABAD precision-recall curves of BirdNET+ V3.0, BirdNET Tiny 2.6, Perch 2.0 and BirdNET V2.4](docs/assets/wabad_pr.png)

![WABAD AP against GMAC per second of audio](docs/assets/wabad_ap_vs_compute.png)

Scores on [WABAD](https://zenodo.org/records/14191524), a public benchmark with 61 sites on six continents, for the 665 species all four models cover. BirdNET Tiny 2.6 is this project's model in INT8, the others are float. [Benchmarks](https://birdnet-team.github.io/birdnet-stm32/benchmarks/) has the details.

## Run it

On a PC, a Mac or a 64-bit Raspberry Pi, with Python 3.12 or later:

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

## Models

| Model | Classes | INT8 size | PC, one core | STM32N6 |
|---|---|---:|---:|---:|
| **[2.6 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6)** (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 8.0 MB | 16 ms | 69 ms |
| [2.6 Raw, regional](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6) | 300 bird species of one of eight regions, up to 36 others | 4.7 MB | 16 ms | 59 ms |
| [2.4 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | 1,007 bird species, 6 non-bird sounds | 5.6 MB | 16 ms | 62 ms |
| [2.3 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | 1,007 bird species, 6 non-bird sounds | 13.2 MB | 27 ms | 91 ms |
| [2.0 Hybrid](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | 1,007 bird species, 6 non-bird sounds | 2.1 MB | 4 ms | 53 ms |

Times are for one 2.5 s chunk, on an AMD Ryzen 7 3800X and on the STM32N6570-DK at 400 MHz. [Models](https://birdnet-team.github.io/birdnet-stm32/pretrained-models/) has all releases, the bundle contents and the precisions; [CHANGELOG.md](CHANGELOG.md) has the history.

## Where it runs

| Platform | Status | Guide |
|---|---|---|
| PC (Linux) | Measured | [PC and Raspberry Pi](https://birdnet-team.github.io/birdnet-stm32/platforms/pc-raspberry-pi/) |
| Mac, Windows, Raspberry Pi 4 and 5 | Untested; the runtime supports them | [PC and Raspberry Pi](https://birdnet-team.github.io/birdnet-stm32/platforms/pc-raspberry-pi/) |
| STM32N6570-DK | Measured, firmware included | [Board Quick Start](https://birdnet-team.github.io/birdnet-stm32/platforms/stm32n6/) |
| Arm Ethos-U55, U65, U85 | Compiles, not run | [Coral and Ethos-U](https://birdnet-team.github.io/birdnet-stm32/platforms/coral-ethos-u/) |
| Coral Edge TPU | Compiles in two parts, not run | [Coral and Ethos-U](https://birdnet-team.github.io/birdnet-stm32/platforms/coral-ethos-u/) |
| Other devices | Reference code and test vectors | [Port to Another Device](https://birdnet-team.github.io/birdnet-stm32/porting/) |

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
