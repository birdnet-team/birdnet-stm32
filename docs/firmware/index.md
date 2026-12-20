# Firmware Overview

The BirdNET-STM32 firmware is a bare-metal application for the
[STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html)
development board. It reads WAV files from an SD card, applies the model's
frontend, runs the model on the NPU and reports detections over UART.

Everything runs on the board: there is no host preprocessing, no streaming and
no RTOS. The firmware is the integration test for the pipeline from audio to
classification. 2.5 Raw needs firmware 2.5.0 or later.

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
    WAV --> |Hybrid / Precomputed| STFT["audio_stft.c<br/>Hann + CMSIS-DSP FFT"]
    WAV --> |Raw| NORM["Peak normalize"] --> NPU
    STFT --> |Precomputed| Mel["audio_mel.c<br/>Mel Filterbank"]
    STFT --> |Hybrid| NPU["NPU (LL_ATON)<br/>model inference"]
    Mel --> NPU
    NPU --> UART["UART output<br/>top-K predictions"]
```

For each `.wav` file on the SD card:

1. **Read**: parse the RIFF/WAVE header and load the first chunk as float32.
2. **Audio frontend**, depending on `APP_AUDIO_FRONTEND`:
   - **Hybrid**: 512-point STFT with centered frames and a periodic Hann window, as `librosa.stft` → `[256, frames]` magnitude spectrogram (Nyquist omitted), min-max normalized to [0, 1] like the host.
   - **Precomputed**: STFT followed by an explicitly mapped Mel filterbank → `[64, frames]`.
   - **Raw**: Peak-normalize the PCM waveform, then pass it to the in-model Gabor frontend.
3. **NPU inference**: copy the features to the NPU input, run the model and read the class scores.
4. **Output**: print the top-K classes and the timing over UART.

## Timing

Measured with the 1.5 models at the default 400 MHz clock profile, 24 kHz, one
2.5 s chunk per file. [Pre-trained Models](../pretrained-models.md#cost-on-the-device)
lists the times of every released model.

| Stage | Hybrid (256 × 384 input) | Raw | Notes |
|---|---|---|---|
| SD read | 59 ms | 59 ms | Depends on the card; a recorder streaming from its microphone does not pay it |
| STFT | 33 ms | **0 ms** | CMSIS-DSP Helium FFT; raw computes its filterbank on the NPU |
| NPU inference | 19 ms | 15 ms | Model-dependent |
| **Total** | **113 ms** | **75 ms** | |

## Source Layout

```
firmware/
├── Src/
│   ├── main.c           # Board init + processing loop
│   ├── wav_reader.c     # RIFF/WAVE parser, PCM16→float32
│   ├── audio_stft.c     # Hann-windowed STFT (CMSIS-DSP FFT)
│   ├── audio_mel.c      # Mel filterbank (precomputed frontend)
│   └── sd_handler.c     # BSP SD + FatFs mount/scan/write
├── Inc/
│   ├── app_config.h     # Audio params (patched at deploy time)
│   ├── app_labels.h     # Class names (auto-generated)
│   ├── wav_reader.h
│   ├── audio_stft.h
│   ├── audio_mel.h
│   └── sd_handler.h
├── Drivers/
│   ├── CMSIS-DSP/       # Vendored CMSIS-DSP subset: real FFT + magnitude (Helium)
│   ├── HAL_SD/          # HAL SD card driver sources
│   ├── FatFs/           # FatFs R0.15 filesystem
│   └── stm32n6570_discovery_sd.*  # BSP SD driver
└── README.md            # Standalone firmware reference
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
