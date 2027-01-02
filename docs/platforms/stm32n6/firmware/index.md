# Firmware Overview

The BirdNET Edge firmware is a bare-metal application for the
[STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html)
development board. It reads WAV files from an SD card, applies the model's
frontend, runs the model on the NPU and reports detections over UART.

Everything runs on the board: there is no host preprocessing, no streaming and
no RTOS. The firmware is the integration test for the pipeline from audio to
classification.

## At a Glance

| Property | Value |
|---|---|
| Language | C11 (ARM GCC 13+) |
| RTOS | None (bare-metal, single-threaded `while(1)` loop) |
| Board | STM32N6570-DK |
| CPU | Arm Cortex-M55 with Helium @ 400 MHz by default (800 MHz overdrive) |
| NPU | ST Neural-ART @ 400 MHz by default (1 GHz overdrive) |
| Build system | Overlay on ST's NPU_Validation Makefile |
| Flash method | GDB via `n6_loader.py` (part of ST Edge AI Core) |

## Processing Pipeline

```mermaid
flowchart LR
    SD["SD card<br/>WAV files"] --> WAV["wav_reader.c<br/>PCM16 → float32"]
    WAV --> NORM["Peak normalize"] --> NPU["NPU (LL_ATON)<br/>model inference"]
    NPU --> UART["UART output<br/>top-K predictions"]
```

For each `.wav` file on the SD card:

1. **Read**: parse the RIFF/WAVE header and load the first chunk as float32.
2. **Peak normalization**: divide the waveform by its largest absolute sample. The model computes its spectrogram itself, with a Gabor filterbank on the NPU.
   For a [hybrid model](../../../pretrained-models.md#hybrid-models), the firmware computes the spectrogram on the Cortex-M55 instead.
3. **NPU inference**: copy the waveform to the NPU input, run the model and read the class scores.
4. **Output**: print the top-K classes and the timing over UART.

## Timing

Per 2.5 s chunk at the default 400 MHz clock profile, without the SD card read.
[Benchmarks](../../../benchmarks.md#cost-on-the-device) lists every released
model.

| Stage | 2.6 Raw | 2.0 Hybrid | Notes |
|---|---:|---:|---|
| Spectrogram (Cortex-M55) | - | 33 ms | Hybrid models only |
| NPU inference | 69 ms | 20 ms | Model-dependent; includes the filterbank |
| **Total** | **69 ms** | **53 ms** | |

The SD card read depends on the card and the file length. A recorder
that streams from its microphone does not pay it.

## Source Layout

```
firmware/
├── Src/
│   ├── main.c           # Board init + processing loop
│   ├── wav_reader.c     # RIFF/WAVE parser, PCM16→float32
│   ├── audio_stft.c     # Spectrogram of a hybrid model
│   └── sd_handler.c     # BSP SD + FatFs mount/scan/write
├── Inc/
│   ├── app_config.h     # Audio params (patched at deploy time)
│   ├── app_labels.h     # Class names (auto-generated)
│   ├── wav_reader.h
│   ├── audio_stft.h
│   └── sd_handler.h
├── Drivers/
│   ├── HAL_SD/          # HAL SD card driver sources
│   ├── FatFs/           # FatFs R0.15 filesystem
│   ├── CMSIS-DSP/       # Fourier transform for audio_stft.c
│   └── stm32n6570_discovery_sd.*  # BSP SD driver
└── README.md            # Pointer to this section
```

## Next Steps

<div class="grid cards" markdown>

-   :material-chip:{ .lg .middle } **[Hardware](hardware.md)**

    The STM32N6570-DK board, Cortex-M55, NPU and memory map.

-   :material-wrench:{ .lg .middle } **[Building & Flashing](building.md)**

    How to build the firmware and flash it to the board.

-   :material-cog:{ .lg .middle } **[Configuration](configuration.md)**

    Adapt the firmware to your model and audio parameters.

-   :material-code-braces:{ .lg .middle } **[Source Modules](modules.md)**

    Reference for every C source file.

-   :material-serial-port:{ .lg .middle } **[UART Protocol](protocol.md)**

    Serial output format and host-side parsing.

-   :material-bug:{ .lg .middle } **[Troubleshooting](troubleshooting.md)**

    Common problems and how to debug them.

</div>
