# BirdNET Edge

BirdNET Edge is a family of compact bird sound classifiers for devices in the
field: recorders and sensors with a microcontroller and a neural processing
unit (NPU), or single-board computers like the Raspberry Pi. The current model
covers 2,518 bird species, 295 other animal species and six non-bird sounds in
one 8 MB INT8 file. On an STM32N6 microcontroller it takes 69 ms for 2.5 s of
audio, without a server or a network connection.

The STM32N6 is the reference platform, with firmware in this repository and a
board test for every release. The same files also run on a PC, which is the
quickest way to try them.

![BirdNET Edge architecture: raw audio, Gabor filterbank frontend, EfficientNet-B0 backbone and dense head in INT8, float32 input and logits](assets/header.png)

*Recording: site BIAL of [WABAD](https://zenodo.org/records/14191524).*

## Where to start

| Task | Page |
|---|---|
| Run a model on the STM32N6570-DK board | [Board Quick Start](platforms/stm32n6/index.md) |
| Run a model on another device | [Platforms](platforms/index.md), [Port to Another Device](porting.md) |
| Find birds in recordings on a Raspberry Pi, a PC or a Mac | [Quick Start](getting-started.md) |
| Choose a model | [Models](pretrained-models.md), [Benchmarks](benchmarks.md) |
| Cut a model for a place or a species list | [Species Lists and Places](species-lists.md) |
| Train a model on your own data | [Train a Model](train.md) |

## Models

Each model takes 2.5 s of audio at 24 kHz.

| Model | Classes | INT8 size | STM32N6 | PC, one core |
|---|---|---:|---:|---:|
| **[2.6 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6)** (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 8.0 MB | 69 ms | 16 ms |
| [2.6 Raw, regional](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6) | 300 bird species of one of eight regions, up to 36 others | 4.7 MB | 59 ms | 16 ms |
| [2.4 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | 1,007 bird species, 6 non-bird sounds | 5.6 MB | 62 ms | 16 ms |
| [2.3 Raw](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | 1,007 bird species, 6 non-bird sounds | 13.2 MB | 91 ms | 27 ms |
| [2.0 Hybrid](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | 1,007 bird species, 6 non-bird sounds | 2.1 MB | 53 ms | 4 ms |

Times are for one 2.5 s chunk; [Benchmarks](benchmarks.md#cost-on-the-device)
has the conditions.

## Features

- Three audio frontends: `raw` (waveform into a filterbank inside the model, default),
  `hybrid` (linear STFT into a learned mel mixer) and `librosa` (precomputed
  mel).
- Three backbones: N6-B0 (`efficientnet_b0_n6`, default), a wider N6-B0
  (`efficientnet_b0_n6w`) and a DS-CNN (`dscnn`). See
  [Training](training.md#model-architecture).
- Post-training quantization to INT8 with float32 input and output, and
  optional quantization-aware fine-tuning (`--qat`).
- Evaluation with ROC-AUC, cmAP, F1, per-species AP, DET curves and HTML
  reports.
- Firmware for the STM32N6570-DK that supports all three frontends.

## Project layout

```
birdnet_stm32/      # Python package
  cli/              # CLI subcommands
  detection.py      # Runs a converted model on audio, without TensorFlow
  models/           # Backbones, frontend, magnitude scaling, profiler
  audio/            # Audio I/O, spectrogram, augmentation
  training/         # Trainer, QAT, distillation losses, linear probing
  conversion/       # Quantization, validation, ONNX export
  evaluation/       # Metrics, pooling, reporting
  deploy/           # stedgeai wrappers, N6 loader
firmware/           # C firmware for the STM32N6570-DK
reference/          # Reference implementation of the audio processing
docs/               # This documentation
```

All commands use one entry point:

```bash
python -m birdnet_stm32 {detect,select-classes,train,finetune-head,equalize,convert,evaluate,measure-operational,deploy,board-test}
```
