# Adding a Backbone

A backbone is a function that takes the frontend's output `[B, mel_bins,
spec_width, 1]` and returns a feature map. `birdnet_edge/models/efficientnet.py`
is the reference implementation; `build_model()` in
`birdnet_edge/models/builder.py` puts the frontend, the backbone and the head
together.

## Steps

### 1. Write the backbone

Create `birdnet_edge/models/your_backbone.py`:

```python
"""Your backbone for BirdNET Edge."""

import tensorflow as tf
from tensorflow.keras import layers


def your_backbone(x: tf.Tensor, embeddings_size: int) -> tf.Tensor:
    """Feature map [B, F', T', embeddings_size] from the frontend output.

    Args:
        x: Frontend output [B, F, T, 1].
        embeddings_size: Channels of the last conv, the pooled embedding.
    """
    # ... your architecture ...
    return x
```

### 2. Wire it into the builder

There is no model registry. Add the backbone's name to `BACKBONES` in
`birdnet_edge/models/builder.py`, call it from `build_model()` and add the name
to `_VALID_BACKBONES` in `birdnet_edge/training/config.py`. `--backbone` takes it
from there, and `ModelConfig` stores the choice. `build_model()` adds global
average pooling (`gap`), dropout and the sigmoid head (`pred`), which the
embedding loss, the head fine-tune and the split into backbone and classifier
look up by name.

### 3. STM32N6 compatibility constraints

Your model **must** satisfy these constraints:

| Constraint | Requirement |
|---|---|
| Chip limits | Operators, channel counts, strides and memory as in [Limits of the Chip](../platforms/stm32n6/limits.md) |
| Output activation | Use `sigmoid` (not `softmax`) for multi-label classification |
| No FakeQuant ops | Model must be standard Keras — no QAT artifacts |

### 4. Add the model profiler check

Run `birdnet_edge/models/profiler.py` on your model to verify:

```python
from birdnet_edge.models.builder import build_model
from birdnet_edge.models.profiler import profile_model, check_n6_compatibility

model = build_model(
    num_mels=128,
    spec_width=448,
    sample_rate=24000,
    chunk_duration=2.5,
    embeddings_size=1280,
    num_classes=100,
    backbone="your_backbone",
)
profile_model(model)  # Per-layer MACs, params, activation memory
check_n6_compatibility(model)  # Flags unsupported ops
```

### 5. Add tests

Add to `tests/test_builder.py`:

- Shape test: output is `[B, num_classes]`
- Channel alignment test: all conv layers have channels divisible by 8
- Quantization smoke test: model converts to TFLite without errors

### 6. Update documentation

- Add a section to `docs/dev/model.md`
- Update the backbone table in `docs/training.md`

## Patterns to follow

- Support residual connections when stride=1 and channels match
- Prefer simple NPU-supported activations such as ReLU or ReLU6; verify the
  generated graph because an upper clip can become a software `MINIMUM` epoch
- Add `BatchNormalization` after every convolution
