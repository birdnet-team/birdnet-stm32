# Model

The model is the [audio frontend](audio-frontends.md), a backbone and a
classifier head, built by `build_model()` in `birdnet_edge/models/builder.py`.
`--backbone` selects the backbone:

| Backbone | Description |
|---|---|
| `efficientnet_b0_n6` (default) | N6-B0: EfficientNet-B0 with ReLU6, no squeeze-and-excite and a bounded residual stream (ReLU6 after each projection and residual add) |
| `efficientnet_b0_n6w` | N6-B0 with expansion 4 in stages 2–4 and the residual stream doubled in stages 4–6 |

`--b0_blocks` replaces a backbone's stage table: one `e,k,r,c,s` entry per stage
(expansion, depthwise kernel, repeats, output channels, first stride).

Sizes and on-board times are in [Training](../training.md#model-architecture).

## Block structure

Each MBConv block of N6-B0:

```mermaid
flowchart TD
    X["Input"] --> EX["Conv2D 1×1 (expand)"]
    EX --> BN0["BatchNorm + ReLU6"]
    BN0 --> DW["Depthwise Conv2D k×k"]
    DW --> BN1["BatchNorm + ReLU6"]
    BN1 --> PW["Conv2D 1×1 (project)"]
    PW --> BN2["BatchNorm + ReLU6"]
    X -. "residual\n(stride=1, same channels)" .-> ADD["Add + ReLU6"]
    BN2 --> ADD
    ADD --> Y["Output"]
```

The expand convolution is skipped at expansion 1. The ReLU6 after the
projection and after the residual add keeps the residual stream in [0, 6], which
holds the INT8 grids of the stream tight.

## Head

After the top 1×1 convolution (`embeddings_size` channels):

1. **Pooling**: global average pooling over frequency and time (`gap`).
2. **Dropout** (`--dropout`)
3. **Dense** with sigmoid activation → `[B, num_classes]` (`pred`)

## Model profiler

Use `birdnet_edge/models/profiler.py` to analyze a model before deployment:

- `profile_model(model)` — per-layer MACs, params, and activation memory
- `check_n6_compatibility(model)` — flags layers using ops outside the N6 NPU
  supported set

## STM32N6 constraints

The supported operators, channel counts, strides and memory are in
[Limits of the Chip](../platforms/stm32n6/limits.md). A `--qat` run saves a plain `.keras`
file without FakeQuant ops, which converts like any other checkpoint.
