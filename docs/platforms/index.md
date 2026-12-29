# Platforms

The models are standard TFLite files with float32 input and output. The STM32N6
is the reference platform: it has firmware in this repository, and every
release is tested on the board.

| Platform | File of the bundle | Status | Time per 2.5 s chunk (2.6 Raw) | Guide |
|---|---|---|---:|---|
| STM32N6570-DK | `_INT8.tflite` | Measured, firmware included | 69 ms | [STM32N6](stm32n6/index.md) |
| Raspberry Pi 4, 5 and Zero 2 W, 64-bit | `_INT8.tflite` | Untested; the runtime has packages for it | | [Raspberry Pi and PC](pc-raspberry-pi.md) |
| Arm Ethos-U55, U65, U85 | `_INT8.tflite` | Compiles, not run | | [Coral and Ethos-U](coral-ethos-u.md#arm-ethos-u) |
| Coral Edge TPU | `_INT8_backbone.tflite`, classifier on the CPU | Compiles, not run | | [Coral and Ethos-U](coral-ethos-u.md#coral-edge-tpu) |
| PC, x86-64 Linux | `_INT8.tflite` | Measured | 16 ms on one core, 6 ms on four | [Raspberry Pi and PC](pc-raspberry-pi.md) |
| PC with Windows, Mac with Apple silicon | `_INT8.tflite` | Untested; the runtime has packages for both | | [Raspberry Pi and PC](pc-raspberry-pi.md) |
| Phones, browsers, GPUs | `_INT8.tflite` or `_FP32.onnx` | Untested | | [Port to Another Device](../porting.md) |

"Measured" means that the scores were compared with the
[test vectors](../porting.md#test-vectors) or, on the board, with the host, and
that the time was measured. "Compiles" means that the vendor's compiler accepts
the file.

The PC times are from an AMD Ryzen 7 3800X, the board times from the firmware's
400 MHz clock profile. [Models](../pretrained-models.md) has the times of the
other models.
