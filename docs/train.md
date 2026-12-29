# Train a Model

A model is trained in Keras, converted to INT8 TFLite and scored on a test set.
It then runs with [`detect`](detect.md) and on every
[platform](platforms/index.md).

```mermaid
flowchart LR
    A["Dataset\none folder per class"] --> B["train\nKeras model"] --> C["convert\nINT8 TFLite"] --> D["evaluate\nmetrics"]
```

## Install

| Requirement | Version |
|---|---|
| Python | 3.12+ |
| TensorFlow | 2.21+, installed by the `train` extra (with CUDA for GPU training) |
| OS | Ubuntu 22.04+ (other Linux distributions should work) |

```bash
git clone https://github.com/birdnet-team/birdnet-stm32.git
cd birdnet-stm32
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[train]"
```

The base install has no TensorFlow; the extras add what a task needs:

| Extra | For |
|---|---|
| `train` | `train`, `finetune-head`, `equalize`, `convert`, `select-classes`, `evaluate`, `measure-operational` |
| `microphone` | `detect --microphone` |
| `deploy` | `board-test` |
| `release` | `convert --export_onnx`; includes `train` |
| `dev` | Tests and linting; includes `train` |
| `docs` | Building this documentation |
| `all` | Everything above |

## Workflow

Put the audio into one folder per class, as described in
[Dataset Preparation](dataset.md):

```
data/
├── train/<species_name>/*.wav
└── test/<species_name>/*.wav
```

```bash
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
  --data_path_test data/test --pooling lme

# Run it
python -m birdnet_stm32 detect recording.wav \
  --model_path checkpoints/best_model_quantized.tflite
```

| Step | Guide |
|---|---|
| Prepare data | [Dataset Preparation](dataset.md) |
| Train | [Training](training.md) |
| Quantize | [Model Conversion](conversion.md) |
| Score | [Evaluation](evaluation.md) |
| Flash to a board | [STM32N6 deployment](platforms/stm32n6/deployment.md) |

A model that is meant for an NPU has to respect the limits of the chip. For the
STM32N6, see [Limits of the Chip](platforms/stm32n6/limits.md).
