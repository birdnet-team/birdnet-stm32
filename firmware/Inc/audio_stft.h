/* SPDX-License-Identifier: Apache-2.0
 * The spectrogram that a hybrid model takes as its input, through CMSIS-DSP (Helium on the Cortex-M55).
 * Built for hybrid models only.
 */

#ifndef AUDIO_STFT_H
#define AUDIO_STFT_H

#include <stdint.h>

/* FFT length and rows of the spectrogram: the Nyquist bin is dropped. */
#define STFT_LENGTH 512
#define STFT_ROWS   (STFT_LENGTH / 2)

/**
 * Compute the linear magnitude STFT of an audio chunk.
 *
 * Produces a spectrogram of shape [STFT_ROWS, spec_width] stored in
 * row-major order (frequency-major: row = frequency bin, col = time frame).
 *
 * Uses CMSIS-DSP's real FFT and a periodic Hann window, with frames centered on
 * t * hop_length and zero-padded at the edges, as hybrid_input() in
 * birdnet_edge/audio/hybrid.py feeds the model on the host.
 *
 * @param audio       Input: mono float32 samples, length >= chunk_samples.
 * @param chunk_samples  Number of input samples (e.g. sample_rate * duration).
 * @param hop_length  Hop between successive frames (156 in 2.0 Hybrid).
 * @param spec_width  Number of STFT frames to produce.
 * @param out         Output buffer: [STFT_ROWS x spec_width] floats.
 */
void stft_magnitude(const float *audio, uint32_t chunk_samples,
                    uint32_t hop_length, uint32_t spec_width, float *out);

/**
 * Turn magnitudes into the model's input in place: the square root, then scaled to 0 to 1 over the chunk,
 * (S - min) / (max - min + 1e-10).
 *
 * @param spec   Spectrogram buffer.
 * @param count  Number of values (rows x columns).
 */
void spec_sqrt_normalize(float *spec, uint32_t count);

#endif /* AUDIO_STFT_H */
