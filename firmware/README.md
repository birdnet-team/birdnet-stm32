# Firmware

Bare-metal application for the STM32N6570-DK. It reads WAV files from an SD
card, peak-normalizes the first chunk of each, runs the model on the NPU and
prints the detections over UART.

- `Src/`, `Inc/`: application sources and board support from ST's NPU_Validation
  project; `app_config.h` and `app_labels.h` are generated.
- `Drivers/`: HAL SD driver, BSP SD driver, FatFs, and the part of CMSIS-DSP that
  the spectrogram of a hybrid model needs.
- `gen_app_config.py`, `Makefile`: header generator and compilation check;
  `THIRD_PARTY_LICENSES.md` lists the vendored components.

Documentation: [Firmware overview](../docs/platforms/stm32n6/firmware/index.md),
[building](../docs/platforms/stm32n6/firmware/building.md),
[configuration](../docs/platforms/stm32n6/firmware/configuration.md).
