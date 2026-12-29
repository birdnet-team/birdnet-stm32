# Board Quick Start

The [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html)
is the reference platform. The models run on its neural processing unit (NPU),
and the firmware in this repository reads WAV files from an SD card and reports
detections over UART. Every release is tested on this board.

![STM32N6570-DK board](../../assets/stm32n6570-dk.jpg)

## Run a model on the board

1. Clone the repository and install it with the `deploy` extra. Python 3.12 or
   later is required.

    ```bash
    git clone https://github.com/birdnet-team/birdnet-stm32.git
    cd birdnet-stm32
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[deploy]"
    ```

    The [comparison with the host](deployment.md#host-x-board-parity) also needs
    the `train` extra.

2. Install the toolchain (ST Edge AI Core, STM32CubeProgrammer, STM32CubeIDE,
   ARM GNU toolchain), copy `config.example.json` to `config.json` and fill in
   the tool paths. See [Toolchain and Deployment](deployment.md).

3. Format an SD card as FAT32, create an `audio/` directory at its root and copy
   16-bit PCM `.wav` files into it. The sample rate must match `sample_rate` in
   `_model_config.json`; other files are skipped.

4. Download and unpack a [bundle](../../pretrained-models.md), insert the card,
   connect the board over USB and run:

    ```bash
    # The globs pick the files out of the extracted bundle.
    BUNDLE=~/Downloads/<bundle>

    python -m birdnet_edge board-test \
      --model_path    "$BUNDLE"/*_INT8.tflite \
      --model_config  "$BUNDLE"/*_model_config.json \
      --labels        "$BUNDLE"/*_labels.txt
    ```

`board-test` compiles the model with `stedgeai`, flashes the board over serial,
runs inference on the first chunk of every WAV file on the card and prints the
top predictions. Add `--save_results results.csv` to save them.

2.5 Raw and 2.6 Raw need this repository at version 2.5.0 or later. Raw models run entirely on
the NPU; for hybrid models, the firmware computes the spectrogram on the
Cortex-M55. [Benchmarks](../../benchmarks.md#cost-on-the-device) has the times
of every model.

## Validating on the device

Bundles do not include validation inputs. To run `stedgeai validate` on a
downloaded model, supply your own audio (see
[Validate on-device](deployment.md#step-6-validate-on-device)) or run
[conversion](../../conversion.md) locally, which writes a validation set.

## Guides

| Page | Content |
|---|---|
| [Toolchain and Deployment](deployment.md) | Installation of ST's tools, `deploy`, validation, `board-test` |
| [Firmware](firmware/index.md) | Hardware, build, configuration, source modules, UART protocol, troubleshooting |
| [Limits of the Chip](limits.md) | What a model must respect to run on the NPU, and to compute correctly on it |
