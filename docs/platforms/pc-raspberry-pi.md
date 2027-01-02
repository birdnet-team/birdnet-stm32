# Raspberry Pi and PC

[`detect`](../detect.md) runs the models on the CPU with
[LiteRT](https://ai.google.dev/edge/litert) (`ai-edge-litert`), the successor
of `tflite-runtime`. [Quick Start](../getting-started.md) has the installation.

| System | Runtime package | Status |
|---|---|---|
| Linux, x86-64 | yes | Measured |
| Linux, 64-bit Arm (Raspberry Pi OS 64-bit) | yes | Untested |
| macOS, Apple silicon | yes | Untested |
| Windows, x86-64 and Arm | yes | Untested |
| macOS, Intel; Linux, 32-bit Arm | no | Not supported |

`detect` takes the first runtime it finds: `ai_edge_litert`, `tflite_runtime`,
then TensorFlow.

## Raspberry Pi

The models have not been run on a Raspberry Pi yet, so there are no times. What
is known from the packages:

- A 64-bit system is needed. The runtime has no 32-bit packages.
- Python 3.11 or later is needed. Raspberry Pi OS based on Debian 12 has 3.11,
  the release based on Debian 13 has 3.13.
- `detect --microphone` needs the `microphone` extra and `libportaudio2`.

To check an installation, run the [test vectors](../porting.md#test-vectors)
and `detect` on a recording. A report with the board, the time that `detect`
prints and the result of the test vectors is welcome as a
[GitHub issue](https://github.com/birdnet-team/birdnet-stm32/issues).

## Memory

Measured on x86-64 Linux with one thread:

| Process | Memory |
|---|---:|
| Python, NumPy and the runtime with 2.6 Raw INT8 | 60 MB |
| The same with a regional model | 54 MB |
| `detect` on a 60 s recording | 164 MB |

An FP16 model needs more, and most with a signature for each
[sampling rate](../conversion.md#sampling-rate): the runtime unpacks the weights for every
rate when it loads the file. Memory that 2.6 Raw FP16 adds to Python and NumPy, for
2.5 s chunks:

| FP16 file | Memory |
|---|---:|
| For one rate | 66 MB |
| For six rates, used at 24 kHz | 232 MB |
| For six rates, used at all of them | 842 MB |

A board with 512 MB, such as the Raspberry Pi Zero 2 W, has room for that. It
needs the 64-bit system. The first Raspberry Pi Zero and Zero W are 32-bit
(ARMv6), and the runtime has no package for them.

## Times on a PC

Median of 40 runs after 5 warm-up runs, for one 2.5 s chunk, INT8, on an AMD
Ryzen 7 3800X with LiteRT 2.5.0.

| Model | One thread | Four threads |
|---|---:|---:|
| 2.6 Raw | 15.6 ms | 5.7 ms |
| 2.6 Raw, regional | 15.8 ms | 5.7 ms |
| 2.4 Raw | 15.6 ms | 5.7 ms |
| 2.3 Raw | 26.7 ms | 8.9 ms |
| 1.9 Raw | 5.4 ms | 2.2 ms |

A recording is scored in chunks that overlap by half, so one hour of audio has
2,879 chunks: about 45 s of computing on one core with 2.6 Raw.
