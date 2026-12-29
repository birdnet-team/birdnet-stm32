# Implementation Notes

## Backbones

The default backbone is N6-B0, an EfficientNet-B0 adapted for INT8 on the N6:
ReLU6 instead of SiLU, no squeeze-and-excite, and a bounded residual stream.
See [Model](model.md).

The blocks are inverted residuals: a pointwise expansion, a depthwise
convolution and a pointwise projection. The STM32N6 NPU supports
`DepthwiseConv2D` and pointwise `Conv2D` natively, and the five stride-2 steps
give a 32× spatial reduction.

## PWL magnitude scaling

The magnitude curve is piecewise linear (PWL): depthwise convolutions and ReLU
only, which map to the NPU in full. It uses only operations that quantize cleanly to INT8, and its learned
breakpoints adapt to the dataset's dynamic range during training.

## Float32 I/O

Audio is a continuous-valued signal with meaningful precision at small
magnitudes. Quantizing the waveform to INT8 outside the model would:

1. **Destroy quiet details**: bird calls often have low-energy harmonics that
   fall below INT8 resolution.
2. **Complicate preprocessing**: the firmware would need to quantize the
   waveform before feeding the NPU, adding complexity and latency.

The pipeline uses float32 inputs and outputs with INT8 internal weights and
activations.

## NPU operators and channel alignment

See [Limits of the Chip](../platforms/stm32n6/limits.md).

## QAT implementation

The QAT implementation uses a native Keras 3 training graph rather than
TensorFlow Model Optimization Toolkit (tfmot), because:

1. **tfmot is incompatible with Keras 3**.
2. **tfmot injects FakeQuant ops** that may not be supported by NPUs.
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

See `birdnet_edge/training/qat.py` for the implementation, and
`birdnet_edge/training/distillation.py` for the teacher-consistency losses it
optimizes alongside the label loss.
