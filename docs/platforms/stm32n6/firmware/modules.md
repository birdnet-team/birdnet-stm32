# Source Modules

Reference for the firmware application modules.

## `main.c` — Orchestrator

**Location:** `firmware/Src/main.c`

The entry point. Initializes the board, mounts the SD card, loops over WAV
files, peak-normalizes the first chunk of each, and coordinates NPU inference
and UART output.

### Sections

**Board init** — an 11-step sequence that must execute in order. See
[Building & Flashing — Init Sequence](building.md#init-sequence) for the full
table.

**UART redirect** — provides `__io_putchar()` which routes `printf()` output to
USART1 via HAL. The weak symbol in `syscalls.c` (from NPU_Validation) calls
this.

```c
int __io_putchar(int ch)
{
    HAL_UART_Transmit(&UartHandle, (uint8_t *)&ch, 1, HAL_MAX_DELAY);
    return ch;
}
```

**NPU inference** — `run_inference()` handles the CPU ↔ NPU data transfer:

1. Query input/output buffer addresses from LL_ATON.
2. `memcpy` `audio_buf`, the peak-normalized waveform, into the NPU input buffer.
3. `SCB_CleanDCache_by_Addr()` — flush CPU cache so the NPU sees fresh data.
4. `LL_ATON_RT_Main()` — run inference (blocking).
5. `SCB_InvalidateDCache_by_Addr()` — invalidate cache so the CPU sees NPU
   output.
6. `memcpy` scores out of the NPU output buffer.

Both copies are sized from each buffer's byte range, `offset_end -
offset_start`, never from `shape`: LL_ATON reports a `[1, 256, 256, 1]` input as
`{1, 256, 1, 256}`. `run_inference()` compares both sizes with the waveform
length and the class count and refuses to run on a mismatch.

**Top-K selection** — O(K×N) partial sort. Prints predictions with score
≥ `APP_SCORE_THRESHOLD`.

**Benchmark timing** — `HAL_GetTick()` (1 ms resolution) wraps each stage:
read, prep (the peak normalization, or the spectrogram of a hybrid model), NPU. Per-file `[BENCH]` lines and an aggregate summary at the end.

### Functions

| Function | Signature | Purpose |
|---|---|---|
| `main()` | `int main(void)` | Entry point: init + processing loop |
| `run_inference()` | `bool run_inference(const float *, float *)` | Copy the waveform to the NPU, run, copy scores back |
| `print_top_k()` | `void print_top_k(const char *, const float *, int)` | Print top-K over UART |
| `__io_putchar()` | `int __io_putchar(int)` | UART printf redirect |
| `aiValidationInit()` | `static void aiValidationInit(void)` | GDB breakpoint stub (**do not remove**) |
| `Error_Handler()` | `void Error_Handler(void)` | HAL error hook (infinite loop) |
| `assert_failed()` | `void assert_failed(uint8_t *, uint32_t)` | HAL assert hook (infinite loop) |

---

## `wav_reader.c` — WAV File Parser

**Location:** `firmware/Src/wav_reader.c`

Parses standard RIFF/WAVE files with PCM encoding.

### How It Works

1. Reads the 12-byte RIFF header and checks `"RIFF"` and `"WAVE"`.
2. Walks the sub-chunks up to `"data"`:
   - `fmt ` gives channels, sample rate and bits per sample. It must come before
     `data`.
   - `data` gives the offset and the byte count, at most up to the end of the file.
   - Other chunks are skipped. A size beyond the end of the file is an error.
3. Accepts PCM (tag 1) with 16 bits and 1 or 2 channels; `main.c` checks the
   sample rate.
4. Fills a `WavInfo` struct.

### `wav_read_chunk_f32()`

Reads a chunk of PCM16 audio from the file and converts to float32:

- Reads `num_samples × num_channels × 2` bytes via FatFs `f_read()`.
- Converts each `int16_t` sample to `float32` by dividing by 32768.
- Averages the two channels of a stereo file, as the host does.
- Zero-pads if the file is shorter than `num_samples`.
- Returns `false` when the card gives an error or fewer bytes than the file has.
  The file is then skipped and counted as an error. A card that is not ready
  1 s after a read (`SD_READY_TIMEOUT` in `sd_diskio_config.h`) gives an error.

### `peak_normalize()`

Divides the samples by their peak: `x / (max|x| + 1e-6)`.

### Data Structures

```c
typedef struct {
    uint16_t num_channels;      // 1 = mono, 2 = stereo
    uint32_t sample_rate;       // e.g. 24000
    uint16_t bits_per_sample;   // must be 16
    uint32_t data_size;         // PCM data size in bytes
    uint32_t num_samples;       // total samples (per channel)
    uint32_t data_offset;       // file offset to start of PCM data
} WavInfo;
```

### Limitations

- **16-bit PCM only** — no float32 WAV, A-law, mu-law, or ADPCM.
- **No resampling** — sample rate must match `APP_SAMPLE_RATE`.
- **First chunk only** — reads from the start of the file, not seeking to
  arbitrary positions.

---

## `audio_stft.c` — Spectrogram of a Hybrid Model

**Location:** `firmware/Src/audio_stft.c`

Built for [hybrid models](../../../pretrained-models.md#hybrid-models) only, together
with the subset of [CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP) in
`firmware/Drivers/CMSIS-DSP`. The firmware of any other model is the same with and
without these files in the repository.

| Function | Purpose |
|---|---|
| `stft_magnitude()` | Magnitudes of the Hann-windowed frames, `[256, 384]` for 2.0 Hybrid |
| `spec_sqrt_normalize()` | Square root, then scaling to 0 to 1 over the chunk |

[Input and Output Contract](../../../inference.md#hybrid-models) has the arithmetic.
`tests/test_firmware_stft.py` compares the C code with the host. The code and its
tables take about 9 KB of `AXISRAM1_S`, the buffers 398 KB, of which the spectrogram
has 384 KB.

---

## `sd_handler.c` — SD Card + FatFs

**Location:** `firmware/Src/sd_handler.c`

Manages the SD card via BSP_SD (SDMMC2) and FatFs filesystem.

### Functions

| Function | Purpose |
|---|---|
| `sd_mount()` | Init BSP SD, link FatFs diskio driver, mount filesystem |
| `sd_unmount()` | Unmount filesystem, de-init SD |
| `sd_scan_audio_dir(dir, list)` | Enumerate up to 512 `.wav` files in `dir` |
| `sd_write_header(path, classes, n)` | Write TSV header row to results file |
| `sd_append_result(path, name, scores, n)` | Append one TSV row with all class scores |

`main.c` uses the mount and scan functions only; predictions are reported over
UART.

### `sd_scan_audio_dir()`

Uses FatFs `f_opendir` / `f_readdir` to enumerate files:

- Non-recursive (flat directory only).
- Checks extension: `.wav` or `.WAV`.
- Stores full paths (`/audio/filename.wav`) in an `SdFileList` struct.
- Limited to `SD_MAX_FILES` (512) entries; a path longer than `SD_MAX_PATH - 1`
  (127) characters is skipped with a `[WARN]` line rather than cut.

### `sd_append_result()`

Writes scores as integer-formatted values because FatFs's `f_printf` doesn't
support `%f`. Scores are multiplied by 10,000 and written as integers (e.g.,
`9230` for 0.923).

### Data Structures

```c
#define SD_MAX_PATH  128
#define SD_MAX_FILES 512

typedef struct {
    char paths[SD_MAX_FILES][SD_MAX_PATH];
    uint32_t count;
} SdFileList;
```

!!! warning "Memory usage"
    `SdFileList` is ~128 KB. It's declared `static` in `main.c` to keep it off
    the stack.

---

## Board Support Files (NPU_Validation)

These files come from ST's NPU_Validation example project and are **not
modified** by the board-test workflow:

| File | Purpose |
|---|---|
| `misc_toolbox.c/h` | UART config, NPU config, RISAF config; `UartHandle` global |
| `mcu_cache.c/h` | CPU cache enable/clean/invalidate helpers |
| `npu_cache.c/h` | NPU-specific cache management |
| `system_clock_config.c` | Clock tree setup (HSI overdrive, PLL config) |
| `stm32n6xx_it.c` | Interrupt handlers (SysTick, HardFault, etc.) |
| `syscalls.c` | Newlib stubs (`_write`, `_read`, `_sbrk`) for printf/malloc |
| `sysmem.c` | Heap region definition |
| `startup_stm32n657xx.s` | Vector table, reset handler, initial stack pointer |

They handle clock trees, voltage rails, cache management and the NPU register
interface.
