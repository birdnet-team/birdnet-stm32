# Toolchain and Deployment

This page covers the toolchain setup, the `deploy` command, on-device
validation and the board test. To run a downloaded model, set up the toolchain
(steps 1 to 3 and the configuration files in step 5), then go to
[Board test](#board-test).

## Prerequisites

| Tool | Version | Download |
|---|---|---|
| ST Edge AI Core | 4.1.0 (4.0.1 and X-CUBE-AI 10.2 also work) | [ST website](https://www.st.com/en/development-tools/stedgeai-core.html) |
| STM32CubeProgrammer | 2.20+ | [ST website](https://www.st.com/en/development-tools/stm32cubeprog.html) |
| STM32CubeIDE | 1.19+ | [ST website](https://www.st.com/en/development-tools/stm32cubeide.html) |
| ARM GNU Toolchain | 14.3+ | [ARM Developer](https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads) |

## Overview

`deploy` compiles the model, flashes the board and validates the result:

```mermaid
flowchart LR
    A[".tflite\nquantized model"] --> B["stedgeai generate\nN6-optimized binary"]
    B --> C["n6_loader.py\nserial flash to board"]
    C --> D["stedgeai validate\non-device inference"]
    D --> E["Validation report\ncosine sim + latency"]
```

![stm32_model_validation](https://github.com/user-attachments/assets/3dddfbd5-4c87-4e3c-ac59-6291545188af)

*(Image source: [STM32ai](https://stm32ai-cs.st.com/assets/embedded-docs/stneuralart_getting_started.html))*

## Step 1: Install ST Edge AI Core

ST Edge AI Core comes with an online installer. Download the Linux installer
from the
[ST Edge AI Core page](https://www.st.com/en/development-tools/stedgeai-core.html)
(a myST login is needed) and install the core plus its STM32 MCU/NPU component
without a GUI:

```bash
chmod +x stedgeai-linux-onlineinstaller
./stedgeai-linux-onlineinstaller --root ~/STEdgeAI \
  --accept-licenses --accept-obligations --default-answer --confirm-command \
  install stedgeai0401 stedgeai0401.stm32mcu
```

`stedgeai0401` is the component name of the 4.1 release line; run the installer
with `search stedgeai` to list what it offers. No root rights are needed. The
install lives in a version folder under the root:

```
~/STEdgeAI/4.1/                   # x_cube_ai_path in config.json
├── Utilities/
│   ├── linux/
│   │   └── stedgeai              # CLI tool
│   └── scripts/
│       └── N6_scripts/           # n6_loader.py and its config.json
├── Middlewares/                  # LL_ATON runtime, NPU drivers
└── Projects/
    └── STM32N6570-DK/
        └── Applications/
            ├── Drivers/          # HAL/BSP, shared by the projects
            └── NPU_Validation/   # project the firmware is overlaid onto
```

Point ST's flash loader at your STM32CubeIDE. Edit
`Utilities/scripts/N6_scripts/config.json` (keep a copy of ST's original):

```json
{
  "compiler_type": "gcc",
  "cubeide_path": "/path/to/stm32cubeide"
}
```

!!! note "Toolchain versions"
    The same commands work with X-CUBE-AI 10.2 and ST Edge AI Core 4.0.1 and
    4.1.0; `board-test` and the firmware Makefile detect the layout of each.

    - With 4.x, `generate` and `validate` use `--enable-epoch-controller`,
      which lets the NPU run its epochs without the Cortex-M55 between them.
      With 10.2 the option is left off.
    - One step of `stedgeai` calls `arm-none-eabi-gcc` from your `PATH`. Put
      the 14.3 toolchain first (step 2). An older compiler prints
      `-mcpu=cortex-m55` errors there.
    - ST Edge AI Core 3.0 does not support the STM32N6.

## Step 2: Install ARM GNU Toolchain

```bash
wget https://developer.arm.com/-/media/Files/downloads/gnu/14.3.rel1/binrel/arm-gnu-toolchain-14.3.rel1-x86_64-arm-none-eabi.tar.xz
tar xf arm-gnu-toolchain-14.3.rel1-x86_64-arm-none-eabi.tar.xz
export PATH=$PWD/arm-gnu-toolchain-14.3.rel1-x86_64-arm-none-eabi/bin:$PATH
```

Verify:

```bash
arm-none-eabi-gcc --version
```

## Step 3: Install STM32CubeProgrammer

Download and run the installer:

```bash
./SetupSTM32CubeProgrammer-2.20.0.linux
```

Add to PATH and configure permissions:

```bash
export PATH=$PATH:/path/to/STM32Cube/STM32CubeProgrammer/bin

sudo usermod -aG plugdev $USER
sudo usermod -aG dialout $USER

# Install udev rules
sudo cp /path/to/STM32CubeProgrammer/Drivers/rules/*.* /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Unplug and replug the board (or reboot) to apply the new rules.

Verify:

```bash
STM32_Programmer_CLI --list
```

## Step 4: Generate model files

Run `stedgeai` from `Utilities/linux` of the install:

```bash
./stedgeai generate \
  --model /path/to/checkpoints/my_model_quantized.tflite \
  --target stm32n6 \
  --st-neural-art \
  --enable-epoch-controller \
  --output /path/to/birdnet-stm32/validation/st_ai_output \
  --workspace /path/to/birdnet-stm32/validation/st_ai_ws \
  --verbose
```

!!! tip "Analyze first"
    `stedgeai analyze` reports size, memory and per-layer information without
    generating output files. Run it on a new model architecture; see
    [Limits of the Chip](limits.md).

The output includes `network_generate_report.txt` with model size and compute
requirements.

## Step 5: Configure and flash the board

### Set board to DEV mode

1. Disconnect the board from USB.
2. Set BOOT0 to right.
3. Set BOOT1 to left.
4. Set JP2 to position 1-2.
5. Reconnect the board.

![Set STM32N6570-DK to dev mode](https://community.st.com/t5/image/serverpage/image-id/108308iD2AD18EF06920D91/image-size/large/is-moderation-mode/true?v=v2&px=999)

*(Image source: [ST Community](https://community.st.com/t5/stm32-mcus/how-to-debug-stm32n6-using-stm32cubeide/ta-p/800547))*

### Create configuration files

Copy the example config and fill in your local paths:

```bash
cp config.example.json config.json
```

Edit `config.json` with your machine-local paths:

```json
{
  "compiler_type": "gcc",
  "cubeide_path": "/path/to/stm32cubeide",
  "x_cube_ai_path": "/path/to/STEdgeAI/4.1",
  "model_path": "checkpoints/best_model_quantized.tflite",
  "output_dir": "validation/st_ai_output",
  "workspace_dir": "validation/st_ai_ws",
  "n6_loader_config": "config_n6l.json"
}
```

Create `config_n6l.json` in the project root (required by ST's n6_loader):

```json
{
  "network.c": "/path/to/birdnet-stm32/validation/st_ai_output/network.c",
  "project_path": "/path/to/STEdgeAI/4.1/Projects/STM32N6570-DK/Applications/NPU_Validation",
  "project_build_conf": "N6-DK",
  "skip_external_flash_programming": false,
  "skip_ram_data_programming": false,
  "objcopy_binary_path": "/usr/bin/arm-none-eabi-objcopy"
}
```

!!! warning
    Both config files contain local paths and are listed in `.gitignore`. Do
    not commit them.

### Run the full deploy pipeline

The CLI reads all paths from `config.json` and runs generate → flash → validate:

```bash
python -m birdnet_stm32 deploy
```

You can override any path via CLI arguments:

```bash
python -m birdnet_stm32 deploy --x_cube_ai_path /path/to/STEdgeAI/4.1
```

Or via environment variables:

```bash
export X_CUBE_AI_PATH=/path/to/STEdgeAI/4.1
python -m birdnet_stm32 deploy
```

Priority order: CLI arguments > environment variables > `config.json` values.

Verify the board is connected:

```bash
ls /dev/ttyACM*
```

You may need serial port permissions:

```bash
sudo chmod a+rw /dev/ttyACM0
```

## Step 6: Validate on-device

The deploy command runs validation automatically. To run validation separately
with additional options (e.g., `--valinput` for specific test data):

```bash
/path/to/STEdgeAI/4.1/Utilities/linux/stedgeai validate \
  --model checkpoints/my_model_quantized.tflite \
  --target stm32n6 \
  --mode target \
  --enable-epoch-controller \
  --desc serial:921600 \
  --output /path/to/birdnet-stm32/validation/st_ai_output \
  --workspace /path/to/birdnet-stm32/validation/st_ai_ws \
  --valinput /path/to/checkpoints/my_model_quantized_validation_data.npz \
  --classifier \
  --verbose
```

The validation runs inference on the physical board and compares results to the
reference model. Results are saved to `network_validate_report.txt` in the
output directory.

`stedgeai validate` runs ST's validation firmware with the CPU at 800 MHz and the
NPU at 1 GHz, so it reports shorter inference times than the published ones,
which are measured at 400 MHz.

Read the cross-accuracy block in that report as well as the exit status:

```text
Output      acc      rmse          cos        tensor
X-cross #1  99.00%   0.000000000   1.000000   'conversion_72', ...
```

Check two values:

- `cos`: 1.000000 means the device reproduces the host. A model can flash, run
  and report plausible timings and still compute wrong values, so check this
  for every model.
- `mae`: cosine does not see a gain error or a constant offset. A correct INT8
  model stays under one output step (1/256 ≈ 0.0039). Use `mae`, not `l2r`,
  which reads high on sparse multi-label outputs.

To find the layer behind a mismatch, validate a partial model with
`--cut-output-layers N` (or `--cut-input-layers N`) and bisect on the first
node whose `cos` drops.

!!! warning "`n6_loader.py` hangs with ST's stock `NPU_Validation` app"
    `--mode target` needs ST's stock validation app on the board, and flashing
    it with `n6_loader.py` hangs at *"Loading internal memories & Running the
    program"*.

    ST's stock `Core/Src/main.c` calls `RISAF_Config()` before the NPU is
    clocked, which stalls the bus. Call `NPU_Config()` immediately before
    `RISAF_Config()` in that file (keep a backup; it is a vendor file). This
    project's firmware already does this.

    Two related problems:

    - `ST-LINK_gdbserver` reports *"Target unknown error 32"* if the probe has
      not been released after a CubeProgrammer session. Connect once with
      `STM32_Programmer_CLI -c port=SWD mode=UR`, wait a few seconds, then
      start the gdb server; retry if needed.
    - `pkill -f ST-LINK_gdbserver` kills the shell that runs it, because the
      pattern matches that shell's own command line. Kill by PID instead.

## Board test

`board-test` builds and flashes the firmware with your model. The firmware
reads WAV files from the SD card, applies the model's frontend, runs the model
on the NPU and sends the results over UART. All processing happens on the
board.

```bash
python -m birdnet_stm32 board-test --config config.json
```

### SD card preparation

1. Format a micro-SD card as FAT32.
2. Create an `audio/` directory at the root.
3. Copy mono or stereo 16-bit PCM `.wav` files into `audio/`. Each file should
   be at least as long as the model's chunk duration. The sample rate must
   match `sample_rate` in `_model_config.json`; other files are skipped.
4. Insert the card into the STM32N6570-DK slot.

### Board-test arguments

| Argument | Default | Description |
|---|---|---|
| `--model_path` | *(from config)* | Path to quantized `.tflite` model |
| `--model_config` | *(inferred)* | Path to `_model_config.json` |
| `--labels` | *(inferred)* | Path to `_labels.txt` |
| `--serial_port` | `/dev/ttyACM0` | Serial port for UART capture |
| `--top_k` | 5 | Top-K predictions per file |
| `--score_threshold` | 0.01 | Minimum score to display |
| `--config` | `config.json` | Deploy configuration JSON |
| `--timeout` | 300 | Max seconds to wait for firmware response |
| `--host_audio_dir` | None | Local copy of the SD card's `audio/` folder; enables the host x board parity check |
| `--parity_tolerance` | 0.05 | Top-1 tie margin and borderline margin around the detection threshold |
| `--detection_threshold` | 0.5 | Score at which a detection is reported; board and host must agree |
| `--save_results` | None | Save results summary to a CSV file (with host columns when parity is checked) |

### Host x board parity

Pass `--host_audio_dir` a local copy of the files on the SD card. The same
`.tflite` then runs on the host over the first chunk of each file, the chunk
the firmware reads, and every file is checked:

- The board's top-1 must be the host's top-1, or a label the host scores within
  `--parity_tolerance` of its own top-1 (reported as a tie).
- Board and host must make the same call at `--detection_threshold` (0.5),
  unless the host's score is within `--parity_tolerance` of it. Such a file
  passes and is flagged `borderline`.

Larger score differences that change neither are flagged `drift` and do not
fail.

The command prints a table per file and a `PARITY PASS` or `PARITY FAIL` line,
and exits nonzero on a failure. If a `manifest.csv` with `file` and
`true_species` columns sits in or beside the audio folder, it also counts
correct top-1 detections for board and host.

Use audio the model classifies confidently, one file per species, with the
vocalization in the first chunk. Background-only audio does not test the model:
a broken model also returns low scores on it.

## Firmware documentation

The [Firmware section](firmware/index.md) documents the hardware, the build,
the configuration, the source modules, the UART protocol and troubleshooting.

## Further reading

- [ST Edge AI CLI reference](https://stm32ai-cs.st.com/assets/embedded-docs/command_line_interface.html)
- [STM32N6 Getting Started guide](https://stm32ai-cs.st.com/assets/embedded-docs/stneuralart_getting_started.html)
- [STM32N6570-DK user manual (DM00570145)](https://www.st.com/resource/en/user_manual/dm00570145.pdf)
