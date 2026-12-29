# BirdNET-STM32

Bird sound classifiers for the
[STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html)
development board. The models run on the board's neural processing unit (NPU).

```mermaid
flowchart LR
    A["Train\nKeras model"] --> B["Quantize\nINT8 TFLite"] --> C["Deploy\nSTM32N6 NPU"]
```

## Pre-trained models

Each model takes 2.5 s of audio at 24 kHz.

| Model | Classes | Compute per chunk | INT8 size |
|---|---|---:|---:|
| **2.6 Raw** (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 69 ms | 8.0 MB |
| 2.4 Raw | 1,007 bird species, 6 non-bird sounds | 62 ms | 5.6 MB |
| 2.3 Raw | 1,007 bird species, 6 non-bird sounds | 91 ms | 13.2 MB |
| 2.0 Hybrid | 1,007 bird species, 6 non-bird sounds | 53 ms | 2.1 MB |

Raw models run entirely on the NPU. The hybrid model takes a spectrogram that
the firmware computes on the Cortex-M55.

[Pre-trained Models](pretrained-models.md) has the download links, the bundle
contents, the benchmark results and the steps to run a model on the board.

## Train your own model

```bash
# Clone and install
git clone https://github.com/birdnet-team/birdnet-stm32.git
cd birdnet-stm32
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Train (defaults: raw frontend, 2.5 s chunks at 24 kHz)
python -m birdnet_stm32 train --data_path_train data/train

# Convert to INT8 TFLite
python -m birdnet_stm32 convert \
  --checkpoint_path checkpoints/best_model.keras \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_train data/train

# Evaluate
python -m birdnet_stm32 evaluate \
  --model_path checkpoints/best_model_quantized.tflite \
  --model_config checkpoints/best_model_model_config.json \
  --data_path_test data/test
```

| Step | Guide |
|---|---|
| Install | [Getting Started](getting-started.md) |
| Prepare data | [Dataset Preparation](dataset.md) |
| Train | [Training](training.md) |
| Quantize | [Model Conversion](conversion.md) |
| Score | [Evaluation](evaluation.md) |
| Flash and test | [Deployment](deployment.md), [Firmware](firmware/index.md) |
| Run on another device | [Reference Implementation](inference.md) |

## Features

- Three audio frontends: `raw` (waveform into a learned filterbank, default),
  `hybrid` (linear STFT into a learned mel mixer) and `librosa` (precomputed
  mel). The firmware supports all three.
- Three backbones: N6-B0 (`efficientnet_b0_n6`, default), a wider N6-B0
  (`efficientnet_b0_n6w`) and a DS-CNN (`dscnn`). See
  [Training](training.md#model-architecture).
- Post-training quantization to INT8 with float32 input and output, and
  optional quantization-aware fine-tuning (`--qat`).
- Evaluation with ROC-AUC, cmAP, F1, per-species AP, DET curves and HTML
  reports.
- Deployment from the CLI: compile with `stedgeai`, flash over serial, validate
  on the board.

## Project layout

```
birdnet_stm32/      # Python package
  cli/              # CLI subcommands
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
python -m birdnet_stm32 {train,finetune-head,equalize,convert,select-classes,evaluate,measure-operational,deploy,board-test}
```
