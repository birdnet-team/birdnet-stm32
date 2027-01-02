# License and Acceptable Use

BirdNET Edge has two licenses: one for the source code and one for the
trained models.

## Source code — MIT

Everything in the Python package, the CLI, and the project's own firmware
sources is licensed under the
[MIT License](https://github.com/birdnet-team/birdnet-stm32/blob/master/LICENSE.md).

## Model artifacts — Apache License 2.0

The trained model artifacts are licensed under the
[Apache License 2.0](https://github.com/birdnet-team/birdnet-stm32/blob/master/LICENSE-MODELS.md).
This covers the model files of a release bundle:

- FP32 Keras checkpoints
- Converted `.tflite` and `.onnx` exports
- Ordered label files
- Model configuration JSON

Every release bundle carries a copy of `LICENSE-MODELS.md` and
`ACCEPTABLE_USE.md` alongside the models.

## Third-party firmware sources

The `firmware/` directory vendors source files from STMicroelectronics
(BSD-3-Clause) and ChaN's FatFs, which retain their original licenses. See
`firmware/THIRD_PARTY_LICENSES.md`. ST's toolchain (ST Edge AI Core / `stedgeai`) is
licensed separately by STMicroelectronics.

## Acceptable use

The
[BirdNET Acceptable Use Policy](https://github.com/birdnet-team/birdnet-stm32/blob/master/ACCEPTABLE_USE.md)
describes how the code and models are meant to be used. BirdNET supports
biodiversity research, conservation, education, and citizen science. It should
not be used to facilitate poaching, to locate sensitive species for
harmful purposes, as part of weapons or military targeting systems, or for
covert surveillance of people.

The policy is guidance from the project, not an additional condition on either
license. Forks and derivative applications should also pick a distinct name
rather than reusing BirdNET branding in a way that implies endorsement.

Report misuse or ethical concerns to `ccb-birdnet@cornell.edu`.
