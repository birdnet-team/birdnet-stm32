/* SPDX-License-Identifier: MIT
 * BirdNET Edge — reference audio frontend in C. See birdnet_frontend.h.
 */

#include "birdnet_frontend.h"

#include <math.h>

uint32_t bn_window_start(uint32_t num_samples, uint32_t size, uint32_t step, uint32_t index, uint32_t *start)
{
    if (num_samples <= size) {
        if (index == 0 && start) *start = 0;
        return 1;
    }
    /* Regular starts 0, step, 2*step, ... while the window fits ... */
    uint32_t regular = (num_samples - size) / step + 1;
    /* ... then one more, right-aligned, if the regular ones stop short. */
    uint32_t last_end = (regular - 1) * step + size;
    uint32_t count = regular + (last_end < num_samples ? 1 : 0);
    if (index < count && start) *start = index < regular ? index * step : num_samples - size;
    return count;
}

void bn_peak_normalize(float *x, uint32_t n)
{
    float peak = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > peak) peak = a;
    }
    float scale = 1.0f / (peak + 1e-6f);
    for (uint32_t i = 0; i < n; i++) x[i] *= scale;
}
