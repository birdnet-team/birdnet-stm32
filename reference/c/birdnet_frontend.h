/* SPDX-License-Identifier: MIT
 * BirdNET Edge — reference audio frontend in C.
 *
 * Everything a device has to compute before the model runs, as plain C99. It
 * mirrors reference/birdnet_edge_reference.py step for step; the numbers in the
 * step comments refer to the reference documentation.
 *
 *   window -> peak_normalize() -> model input [samples]
 *
 * The window length comes from the bundle's *_model_config.json:
 *   sample_rate, chunk_duration -> window length in samples
 */
#ifndef BIRDNET_FRONTEND_H
#define BIRDNET_FRONTEND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Step 2: start sample of window `index` for a recording of `num_samples`.
 * Windows are `size` samples long and step by `step`; the last window is
 * right-aligned to the end of the recording. Returns the number of windows,
 * and writes the start into *start when index < that number. A recording
 * shorter than one window gives one window starting at 0 (zero-pad it). */
uint32_t bn_window_start(uint32_t num_samples, uint32_t size, uint32_t step, uint32_t index, uint32_t *start);

/* Step 3: x /= (max|x| + 1e-6), in place. */
void bn_peak_normalize(float *x, uint32_t n);

#ifdef __cplusplus
}
#endif

#endif /* BIRDNET_FRONTEND_H */
