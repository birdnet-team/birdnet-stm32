# BirdNET Edge

BirdNET Edge is a family of compact bird sound classifiers for devices in the
field: single-board computers, and recorders and sensors with a microcontroller
and a neural processing unit (NPU). The current model covers 2,518 bird species,
295 other animal species and six non-bird sounds in one 8 MB INT8 file, and runs
without a server or a network connection.

![BirdNET Edge architecture: raw audio, Gabor filterbank frontend, EfficientNet-B0 backbone and dense head in INT8, float32 input and logits](assets/header.png)

*Recording: site BIAL of [WABAD](https://zenodo.org/records/14191524).*

## Where to start

| Task | Page |
|---|---|
| Try a model on a Raspberry Pi, a Mac or a PC | [Quick Start](getting-started.md) |
| Choose a platform: Raspberry Pi, STM32N6, Coral, Ethos-U, PC | [Platforms](platforms/index.md) |
| Choose a model | [Models](pretrained-models.md), [Benchmarks](benchmarks.md) |
| Find species in recordings or from a microphone | [Run on Audio](detect.md) |
| Cut a model to a place or a species list | [Species Lists and Places](species-lists.md) |
| Train a model on your own data | [Train a Model](train.md) |
| Port a model to another device | [Port to Another Device](porting.md) |
