# Implementation Notes

## Backbones

The default backbone is N6-B0, an EfficientNet-B0 adapted for INT8 on the N6:
ReLU6 instead of SiLU, no squeeze-and-excite, and a bounded residual stream.
See [Model](model.md).

The DS-CNN backbone uses depthwise-separable convolutions:

- A depthwise-separable block uses about 8-9× fewer parameters than a standard
  convolution with the same receptive field.
- The STM32N6 NPU supports `DepthwiseConv2D` and pointwise `Conv2D` natively.
- Four stages with stride-2 downsampling give a 16× spatial reduction.

## PWL magnitude scaling

| Scaling | Quantization behavior | N6 compatibility | Notes |
|---|---|---|---|
| **PWL** (piecewise-linear) | Depthwise conv + ReLU only | Full | Default |
| **none** | Pass-through | Full | Baseline for comparisons |

PWL uses only operations that quantize cleanly to INT8, and its learned
breakpoints adapt to the dataset's dynamic range during training.

## Float32 I/O

Audio spectrograms are continuous-valued signals with meaningful precision at
small magnitudes. Quantizing model inputs to INT8 would:

1. **Destroy quiet details**: bird calls often have low-energy harmonics that
   fall below INT8 resolution.
2. **Waste quantization range**: spectrogram values are not uniformly
   distributed — most energy concentrates in a few frequency bands.
3. **Complicate preprocessing**: the STM32 firmware would need to quantize
   float STFT output to INT8 before feeding the NPU, adding complexity
   and latency.

The pipeline uses float32 inputs and outputs with INT8 internal weights and
activations.

## N6 NPU operators and channel alignment

See [Limits of the Chip](../platforms/stm32n6/limits.md).

## QAT implementation

The QAT implementation uses a native Keras 3 training graph rather than
TensorFlow Model Optimization Toolkit (tfmot), because:

1. **tfmot is incompatible with Keras 3**.
2. **tfmot injects FakeQuant ops** that may not be supported by the N6 NPU.
3. **The deployment graph stays clean**: the QAT graph applies differentiable
   per-channel kernel and per-tensor activation INT8 grids. Standard backbone
   variables are shared; separately cloned custom-frontend weights are synced
   into the clean model immediately before every checkpoint.

The simulation covers the quantized waveform input, fused outer-graph
activation boundaries, and the kernel and elementwise boundaries hidden inside
`AudioFrontendLayer` and `MagnitudeScalingLayer`. BatchNorm boundaries followed
by ReLU are not quantized twice because LiteRT folds those sequences into one
operator. Boundary discovery follows through Dropout and SpatialDropout layers,
which disappear during inference, so training-only regularization cannot create
a fake requantization boundary that is absent from the deployed graph.

The activation ranges come from the converter's exact deterministic,
class-stratified calibration manifest and preprocessing path. The untouched
float checkpoint is also loaded as a frozen teacher. Training adds per-output
Bernoulli KL divergence and both mean and worst-sample per-sample cosine
distance to the label loss. The default tail objective targets the worst 10%
of each batch. Background and low-confidence probabilities remain
calibrated while the lower parity tail is optimized directly; hard-label BCE
alone barely penalizes those errors.

Which epoch is kept is a separate decision from how the loss is weighted, and
the two can pull apart: the tail objective is a parity measure, so selecting on
it once parity is comfortable keeps the epoch that drifted furthest from the
float teacher. Selection therefore ignores the loss and scores the actual
converted INT8 model each epoch on exact file cMAP. See
[Selection and artifacts](quantization.md#selection-and-artifacts).

The saved `.keras` model contains only standard float32 weights — no FakeQuant
nodes. Standard PTQ then calibrates and quantizes the hardened deployment
graph; held-out parity and task-level accuracy remain mandatory gates.

See `birdnet_stm32/training/qat.py` for the implementation, and
`birdnet_stm32/training/distillation.py` for the teacher-consistency losses it
optimizes alongside the label loss.
