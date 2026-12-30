# Architecture

## Pipeline overview

```mermaid
flowchart TD
    A["Audio (.wav)\npeak-normalized"] --> B["Audio Frontend\nin the model"]
    B -->|"[B, H, W, 1]"| C["Magnitude Scaling\npwl / none"]
    C -->|"[B, H, W, 1]"| D["Backbone\nN6-B0"]
    D -->|"[B, H', W', C]"| E["Global Avg Pool\nDropout → Dense"]
    E -->|"[B, num_classes]"| F["Predictions"]
```

## Component boundaries

| Component | Module | Responsibility |
|---|---|---|
| Audio I/O | `birdnet_edge.audio.io` | Load, resample, chunk WAV files |
| Frontend layer | `birdnet_edge.models.frontend` | In-graph frontend: filterbank, envelope, magnitude curve |
| Model builder | `birdnet_edge.models.builder` | Frontend, backbone (N6-B0) and head |
| Data pipeline | `birdnet_edge.data.dataset` | File discovery, upsampling, tf.data generation |
| Training | `birdnet_edge.training.trainer` | Training loop, LR schedule, callbacks |
| Conversion | `birdnet_edge.conversion.quantize` | PTQ, representative dataset, TFLite export |
| Input lengths | `birdnet_edge.models.any_length`, `birdnet_edge.conversion.input_length` | Pooling by length for training and export, INT8 at a chosen length, any-length FP16 and ONNX |
| Sampling rates | `birdnet_edge.models.sampling_rate`, `birdnet_edge.conversion.sampling_rate` | The filters for another rate, FP16 with a signature per rate |
| Validation | `birdnet_edge.conversion.validate` | Keras vs. TFLite output comparison |
| Evaluation | `birdnet_edge.evaluation` | Pooling, metrics (ROC-AUC, cmAP, F1), reporting |
| Deployment | `birdnet_edge.deploy` | Config resolution, stedgeai/n6_loader wrappers |

## Data flow

### Training

```mermaid
flowchart LR
    A["WAV files"] --> B["load_file_paths\n+ class cap"]
    B --> C["data.generator\nbatches"]
    C --> D["AudioFrontendLayer"]
    D --> E["Backbone + head\nsigmoid"]
    E --> F["Cosine LR decay\n+ early stopping"]
    F --> G[".keras checkpoint"]
```

### Inference

```mermaid
flowchart LR
    A["Audio file"] --> B["Chunk into\nfixed-length segments"]
    B --> C["Model\nfrontend + backbone + head"]
    C --> D["Pool chunk scores\navg / max / LME"]
    D --> E["Compute metrics\nvs. ground truth"]
```

### Deployment

```mermaid
flowchart LR
    A[".tflite model"] --> B["stedgeai generate\nN6-optimized binary"]
    B --> C["n6_loader.py\nserial flash"]
    C --> D["stedgeai validate\non-device inference"]
```

## Design

- **Float32 I/O**: only internal weights and activations are quantized. The
  model quantizes its input itself.
- **PWL magnitude scaling**: no log ops and no running statistics, so it
  quantizes cleanly.
- **One model from the waveform**: the whole pipeline, filterbank included, is one
  model on the NPU, so the only preprocessing to reproduce on the device is the
  peak normalization; see [INT8 quality](int8-parity-plan.md).
- **Channel alignment to 8**: the STM32N6 NPU vectorizes in groups of 8. Misaligned
  channels waste compute cycles or fail compilation.

## Project layout

```
birdnet_edge/      # Python package
  cli/              # CLI subcommands
  detection.py      # Runs a converted model on audio, without TensorFlow
  models/           # Backbones, frontend, magnitude scaling, profiler
  audio/            # Audio I/O, activity, augmentation, Opus
  training/         # Trainer, QAT, distillation losses, linear probing
  conversion/       # Quantization, validation, ONNX export
  evaluation/       # Metrics, pooling, reporting
  deploy/           # stedgeai wrappers, STM32N6 loader
firmware/           # C firmware for the STM32N6570-DK
reference/          # Reference implementation of the audio processing
docs/               # This documentation
```

All commands use one entry point:

```bash
python -m birdnet_edge {detect,select-classes,train,finetune-head,equalize,convert,evaluate,measure-operational,deploy,board-test}
```
