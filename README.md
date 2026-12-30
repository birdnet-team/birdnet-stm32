# BirdNET Edge

<p align="center">
  <img src="birdnet-logo.png" alt="BirdNET Edge logo" width="250"><br>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/code-MIT-green.svg" alt="Code license: MIT"></a>
  <a href="LICENSE-MODELS.md"><img src="https://img.shields.io/badge/models-Apache--2.0-green.svg" alt="Model license: Apache 2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/test.yml"><img src="https://github.com/birdnet-team/birdnet-stm32/actions/workflows/test.yml/badge.svg?branch=master" alt="Tests"></a>
  <a href="https://github.com/birdnet-team/birdnet-stm32/releases/latest"><img src="https://img.shields.io/github/v/release/birdnet-team/birdnet-stm32?display_name=tag&sort=semver" alt="Latest release"></a>
  <a href="docs/pretrained-models.md"><img src="https://img.shields.io/badge/bird%20species-2%2C518-orange.svg" alt="Latest release: 2,518 bird species"></a>
</p>

BirdNET Edge is a family of compact bird sound classifiers for devices in the field: single-board computers, and recorders and sensors with a microcontroller and a neural processing unit (NPU). The current model covers 2,518 bird species, 295 other animal species and six non-bird sounds in one 8 MB INT8 file, and runs without a server or a network connection.

This repository holds the pre-trained models, the code to run, train and convert them, and guides for each platform.

## How it works

![BirdNET Edge architecture: raw audio, Gabor filterbank frontend, EfficientNet-B0 backbone and dense head in INT8, float32 input and logits](docs/assets/header.png)

The input is raw 24 kHz audio. The spectrogram is computed inside the network, by a fixed Gabor filterbank with learned smoothing, band mix and compression. An EfficientNet-B0 adapted to INT8 turns it into an embedding, and one dense layer gives an independent score per species. Details: [Model](docs/dev/model.md), [Audio Frontends](docs/dev/audio-frontends.md).

## Try it

On a 64-bit Raspberry Pi, a Mac or a PC, with Python 3.11 or later:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install https://github.com/birdnet-team/birdnet-stm32/archive/refs/heads/master.zip

curl -LO https://github.com/birdnet-team/birdnet-stm32/releases/download/v2.6/BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw.zip
unzip BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw.zip -d model

python -m birdnet_edge detect recording.wav --bundle model/
```

## Documentation

| Task | Page |
|---|---|
| Choose a platform: Raspberry Pi, STM32N6, Coral, Ethos-U, PC | [Platforms](docs/platforms/index.md) |
| Choose a model | [Models](docs/pretrained-models.md), [Benchmarks](docs/benchmarks.md) |
| Find species in recordings or from a microphone | [Run on Audio](docs/detect.md) |
| Cut a model to a place or a species list, without training | [Species Lists and Places](docs/species-lists.md) |
| Train a model on your own data | [Train a Model](docs/train.md) |
| Port a model to another device | [Port to Another Device](docs/porting.md) |
| Contribute | [Contributing](CONTRIBUTING.md) |

The same pages are at [birdnet-team.github.io/birdnet-stm32](https://birdnet-team.github.io/birdnet-stm32/). The history of the releases is in the [changelog](CHANGELOG.md).

## Benchmark

![WABAD precision-recall curves of BirdNET+ V3.0, BirdNET Tiny 2.6, Perch 2.0 and BirdNET V2.4](docs/assets/wabad_pr.png)

![WABAD AP against GMAC per second of audio](docs/assets/wabad_ap_vs_compute.png)

Scores on [WABAD](https://zenodo.org/records/14191524), 61 sites on six continents, for the 665 species all four models cover. BirdNET Tiny 2.6 is this project's model in INT8, the others are float. All scores: [Benchmarks](docs/benchmarks.md).

## License

The code is under the [MIT License](LICENSE.md), the models are under the [Apache License 2.0](LICENSE-MODELS.md). [License](docs/license.md) covers third-party parts.

## Acceptable use

BirdNET is built to support biodiversity research and conservation. [ACCEPTABLE_USE.md](ACCEPTABLE_USE.md) says how the code and models are meant to be used, which uses are unacceptable, and how to name derived work.

## Citation

```bibtex
@software{kahl2026birdnetedge,
  title={BirdNET Edge: A quantization-friendly audio classification pipeline for bioacoustics on edge devices},
  author={Kahl, Stefan and Marshall, Isabella and Chaopricha, Patrick T. and Aceto, Jordan and Klinck, Holger},
  year={2026},
  url={https://github.com/birdnet-team/birdnet-stm32}
}
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), the [Code of Conduct](CODE_OF_CONDUCT.md) and the [Security Policy](SECURITY.md).

## Funding

Our work in the Cornell K. Lisa Yang Center for Conservation Bioacoustics is made possible by the generosity of K. Lisa Yang to advance innovative conservation technologies to inspire and inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research, Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment, Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German Federal Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche Bundesstiftung Umwelt (project 39263/01) and the European Social Fund.

## Partners

BirdNET is a joint effort of partners from academia and industry.
Without these partnerships, this project would not have been possible.
Thank you!

![Logos of all partners](https://tuc.cloud/index.php/s/KSdWfX5CnSRpRgQ/download/box_logos.png)
