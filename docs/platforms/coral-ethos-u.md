# Coral and Ethos-U

The 2.6 models were compiled for these accelerators and not run on them. There
are no times and no score comparisons from a device, and this repository has no
firmware for them. The audio processing around the model is specified in
[Input and Output Contract](../inference.md).

## Arm Ethos-U

Arm's Vela compiler (5.3.0) accepts `_INT8.tflite` of the full model and of the
regional models for Ethos-U55, U65 and U85.

```bash
pip install ethos-u-vela
vela <bundle>_INT8.tflite --accelerator-config ethos-u55-256 --output-dir vela/
```

| Ethos-U55-256, Vela's default memory settings | Full model | Regional model |
|---|---:|---:|
| SRAM | 1.7 MB | 1.7 MB |
| Flash | 6.2 MB | 3.8 MB |
| Operations on the CPU | 3 | 3 |

The three operations on the CPU are the quantization of the input, the
dequantization of the output and the float
[scaling per class](../conversion.md#output-step-per-class) after it. Pass the
system configuration and memory mode of your chip to Vela for valid figures.

## Coral Edge TPU

The Edge TPU compiler (14.1) rejects `_INT8.tflite` with "Model not quantized",
because of the float scaling at the output. It accepts
`_INT8_backbone.tflite`:

```bash
edgetpu_compiler <bundle>_INT8_backbone.tflite
```

105 of the 109 operations of the backbone run on the Edge TPU, and the weights
fit into its memory. `_INT8_classifier.tflite` then runs on the CPU and takes
the backbone's output, the embedding, as its input.

On a PC, the chain of the two files differs from the single file by 0.044
logits (root mean square). The largest difference in probability is 0.032, and
the top class is the same in 39 of 40 clips.

The last tagged release of the
[Edge TPU runtime](https://github.com/google-coral/libedgetpu/releases) is from
July 2021. Consider this before you buy hardware for a new project.
