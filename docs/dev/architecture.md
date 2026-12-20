# Architecture

## Pipeline overview

```mermaid
flowchart TD
    A["Audio (.wav)"] --> B["Audio Frontend\nlibrosa / hybrid / raw"]
    B -->|"[B, H, W, 1]"| C["Magnitude Scaling\npwl / none"]
    C -->|"[B, H, W, 1]"| D["Backbone\nN6-B0 or DS-CNN"]
    D -->|"[B, H', W', C]"| E["Global Avg Pool\nDropout → Dense"]
    E -->|"[B, num_classes]"| F["Predictions"]
```

## Component boundaries

| Component | Module | Responsibility |
|---|---|---|
| Audio I/O | `birdnet_stm32.audio.io` | Load, resample, chunk WAV files |
| Spectrogram | `birdnet_stm32.audio.spectrogram` | Compute mel spectrograms (librosa path) |
| Frontend layer | `birdnet_stm32.models.frontend` | In-graph frontend (hybrid/raw modes + mag scaling) |
| Model builder | `birdnet_stm32.models.dscnn` | Backbone construction (N6-B0, DS-CNN) |
| Data pipeline | `birdnet_stm32.data.dataset` | File discovery, upsampling, tf.data generation |
| Training | `birdnet_stm32.training.trainer` | Training loop, LR schedule, callbacks |
| Conversion | `birdnet_stm32.conversion.quantize` | PTQ, representative dataset, TFLite export |
| Validation | `birdnet_stm32.conversion.validate` | Keras vs. TFLite output comparison |
| Evaluation | `birdnet_stm32.evaluation` | Pooling, metrics (ROC-AUC, cmAP, F1), reporting |
| Deployment | `birdnet_stm32.deploy` | Config resolution, stedgeai/n6_loader wrappers |

## Data flow

### Training

```mermaid
flowchart LR
    A["WAV files"] --> B["load_file_paths\n+ class cap"]
    B --> C["data.generator\nbatches"]
    C --> D["AudioFrontendLayer\nhybrid / raw"]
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
- **Raw as default frontend**: the whole pipeline, filterbank included, is one
  model on the NPU, so there is no preprocessing to reproduce on the device.
  `hybrid` keeps the STFT outside the graph (host, or the Cortex-M55); see
  [INT8 quality](int8-parity-plan.md).
- **Channel alignment to 8**: the N6 NPU vectorizes in groups of 8. Misaligned
  channels waste compute cycles or fail compilation.
