/* SPDX-License-Identifier: Apache-2.0
 * The spectrogram that a hybrid model takes as its input, on the Cortex-M55 through CMSIS-DSP.
 *
 * Output layout: [fft_bins, spec_width, 1] in row-major (frequency, time, channel).
 *
 * This must compute what hybrid_input() in birdnet_edge/audio/hybrid.py computes on the host, or the
 * model sees another input on the device than it was trained and evaluated on.
 * tests/test_firmware_stft.py compiles this file natively and checks it against the host.
 *
 * The FFT and the magnitude are CMSIS-DSP's arm_rfft_fast_f32 and arm_cmplx_mag_f32, vectorized for
 * Helium when built with ARM_MATH_HELIUM (the firmware build does). Measured on the STM32N6570-DK at
 * 400 MHz, a 2.5 s window into 384 frames takes 33 ms.
 */

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")
#endif

#include "audio_stft.h"
#include "arm_math.h"
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* The output is frequency-major, so one frame's magnitudes land one row apart.
 * Collecting STFT_TILE frames first turns those scattered stores into runs of
 * STFT_TILE consecutive floats (one 32-byte cache line). */
#define STFT_TILE 8

/* ---- Hann window --------------------------------------------------------- */
/* Periodic: divided by the length, not by the length minus 1. */
static void hann_window(float *win, uint32_t length)
{
    for (uint32_t i = 0; i < length; i++)
        win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)length));
}

void stft_magnitude(const float *audio, uint32_t chunk_samples,
                    uint32_t hop_length, uint32_t spec_width, float *out)
{
    const uint32_t fft_length = STFT_LENGTH;
    const uint32_t fft_bins = STFT_ROWS;

    /* Static, not on the stack: together ~12 KB, most of the firmware's 16 KB
     * stack. The firmware calls this from one thread only. */
    static float window[STFT_LENGTH];
    static float frame[STFT_LENGTH];     /* windowed input; arm_rfft_fast_f32 overwrites it */
    static float spectrum[STFT_LENGTH];  /* packed real FFT output */
    static float mag[STFT_TILE][STFT_ROWS];
    static arm_rfft_fast_instance_f32 rfft;
    static int ready = 0;

    if (!ready) {
        /* The initialization for this one length: the general one links the tables of every length. */
        arm_rfft_fast_init_512_f32(&rfft);
        hann_window(window, fft_length);
        ready = 1;
    }

    for (uint32_t t0 = 0; t0 < spec_width; t0 += STFT_TILE) {
        uint32_t n = spec_width - t0 < STFT_TILE ? spec_width - t0 : STFT_TILE;
        for (uint32_t j = 0; j < n; j++) {
            /* Frame t is centered on sample t * hop, with zeros outside the chunk. */
            int32_t start = (int32_t)((t0 + j) * hop_length) - (int32_t)(fft_length / 2);
            if (start >= 0 && start + (int32_t)fft_length <= (int32_t)chunk_samples) {
                for (uint32_t i = 0; i < fft_length; i++)
                    frame[i] = audio[start + (int32_t)i] * window[i];
            } else {
                for (uint32_t i = 0; i < fft_length; i++) {
                    int32_t idx = start + (int32_t)i;
                    float sample = (idx >= 0 && idx < (int32_t)chunk_samples) ? audio[idx] : 0.0f;
                    frame[i] = sample * window[i];
                }
            }

            /* Packed output: [0] = DC real, [1] = Nyquist real,
             * [2k], [2k+1] = real, imag of bin k for k = 1 .. N/2 - 1. */
            arm_rfft_fast_f32(&rfft, frame, spectrum, 0);
            mag[j][0] = fabsf(spectrum[0]);
            /* Bins 1 .. STFT_ROWS - 1: without Nyquist. */
            arm_cmplx_mag_f32(spectrum + 2, mag[j] + 1, fft_bins - 1);
        }
        for (uint32_t f = 0; f < fft_bins; f++)
            for (uint32_t j = 0; j < n; j++)
                out[f * spec_width + t0 + j] = mag[j][f];
    }
}

void spec_sqrt_normalize(float *spec, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++)
        spec[i] = sqrtf(spec[i]);
    float lo = spec[0], hi = spec[0];
    for (uint32_t i = 1; i < count; i++) {
        if (spec[i] < lo) lo = spec[i];
        if (spec[i] > hi) hi = spec[i];
    }
    float scale = 1.0f / (hi - lo + 1e-10f);
    for (uint32_t i = 0; i < count; i++)
        spec[i] = (spec[i] - lo) * scale;
}
