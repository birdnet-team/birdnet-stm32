# Model

`--backbone` selects one of three backbones, all built in
`birdnet_stm32/models/dscnn.py`:

| Backbone | Description |
|---|---|
| `efficientnet_b0_n6` (default) | N6-B0: EfficientNet-B0 with ReLU6, no squeeze-and-excite and a bounded residual stream (ReLU6 after each projection and residual add) |
| `efficientnet_b0_n6w` | N6-B0 with expansion 4 in stages 2–4 and the residual stream doubled in stages 4–6 |
| `dscnn` | Depthwise-separable CNN with four stages, described below |

Sizes and on-board times are in [Training](../training.md#model-architecture).

## DS-CNN architecture

The DS-CNN is a depthwise-separable convolutional network with 4 stages, in the
style of MobileNetV1, built by `build_dscnn_model()`.

### Block structure

Each depthwise-separable block (default):

```mermaid
flowchart TD
    X["Input"] --> DW["Depthwise Conv2D 3×3"]
    DW --> BN1["BatchNorm"]
    BN1 --> R1["ReLU6"]
    R1 --> PW["Pointwise Conv2D 1×1"]
    PW --> BN2["BatchNorm"]
    BN2 --> R2["ReLU6"]
    X -. "residual\n(stride=1, same channels)" .-> ADD["Add"]
    R2 --> ADD
    ADD --> Y["Output"]
```

When `stride=1` and input and output channels match, a residual skip connection
is added.

### Stage configuration

| Stage | Base output channels | Stride | Base repeats |
|---|---|---|---|
| Stem | 16 × alpha | (1, 2) | 1 |
| 1 | 32 × alpha | (2, 2) | 2 × depth_multiplier |
| 2 | 64 × alpha | (2, 2) | 3 × depth_multiplier |
| 3 | 128 × alpha | (2, 2) | 4 × depth_multiplier |
| 4 | 256 × alpha | (2, 2) | 2 × depth_multiplier |

All channel counts are rounded to the nearest multiple of 8 via
`_make_divisible(channels, 8)` (defined in `birdnet_stm32/models/blocks.py`).

The base widths (32, 64, 128, 256) can be replaced with `stage_widths`. When
the last stage's width equals `embeddings_size`, there is no separate 1 × 1
embedding convolution.

Depthwise kernels are 3 × 3. `dw_kernel_size=5` widens them in stages 2–4;
stage 1 carries the largest feature map and stays 3 × 3.

### Head

After the final stage:

1. **Pooling**: global average pooling over frequency and time.
2. **Dropout** (0.5)
3. **Dense** with sigmoid activation → `[B, num_classes]`

## Building blocks

All reusable building blocks live in `birdnet_stm32/models/blocks.py`:

- `_make_divisible(v, divisor)` — round channel counts to multiples of `divisor`

## Scaling knobs

### `alpha` (width multiplier)

Scales channel counts across all stages. Default 1.0.

| alpha | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Relative params |
|---|---|---|---|---|---|
| 0.25 | 8 | 16 | 32 | 64 | ~6% |
| 0.5 | 16 | 32 | 64 | 128 | ~25% |
| 1.0 | 32 | 64 | 128 | 256 | 100% |
| 1.5 | 48 | 96 | 192 | 384 | ~225% |

### `depth_multiplier` (block repeats)

Repeats each DS block within a stage. Default 1. Only the first block in each
stage uses stride 2; subsequent blocks use stride 1 with residual connections.

## Model profiler

Use `birdnet_stm32/models/profiler.py` to analyze a model before deployment:

- `profile_model(model)` — per-layer MACs, params, and activation memory
- `check_n6_compatibility(model)` — flags layers using ops outside the N6 NPU
  supported set

## N6 NPU constraints

Run `stedgeai analyze` on every architecture change. The constraints:

- **Channel alignment**: all channel counts must be multiples of 8 for NPU
  vectorization.
- **Supported ops**: Conv2D, DepthwiseConv2D, BatchNormalization, ReLU6,
  GlobalAveragePooling2D, Dense, Add, Multiply (SE), Reshape, Sigmoid.
  Verify exotic ops with `stedgeai analyze`.
- **Activation memory**: intermediate activations must fit in NPU SRAM. Large
  spatial dimensions or channel counts may exceed limits.
- **QAT checkpoints are plain models**: a `--qat` run saves a `.keras` file
  without FakeQuant ops, which converts like any other checkpoint.
