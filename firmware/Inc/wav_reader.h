/* SPDX-License-Identifier: Apache-2.0
 * WAV file reader: parse RIFF/WAVE headers, read 16-bit PCM samples and peak-normalize them.
 */

#ifndef WAV_READER_H
#define WAV_READER_H

#include <stdint.h>
#include <stdbool.h>
#include "ff.h"   /* FatFs */

typedef struct {
    uint16_t num_channels;
    uint32_t sample_rate;
    uint16_t bits_per_sample;
    uint32_t data_size;        /* bytes of PCM data                         */
    uint32_t num_samples;      /* total samples (per channel)               */
    uint32_t data_offset;      /* byte offset of PCM data start in file     */
} WavInfo;

/**
 * Parse a WAV file header.
 *
 * Accepts 16-bit PCM with 1 or 2 channels and at least one sample. The "fmt "
 * chunk must come before "data". A "data" chunk that claims to be longer than
 * the file ends with the file.
 *
 * @param fp     Open FatFs file handle (must be readable).
 * @param info   Output: parsed header fields.
 * @return true on success, false for any other file and on a read error.
 */
bool wav_parse_header(FIL *fp, WavInfo *info);

/**
 * Read PCM samples from an open WAV file as mono float32 in [-1, 1).
 *
 * Averages the two channels of a stereo file, as the host does. Starts at
 * `sample_offset`; samples past the end of the file are 0.
 *
 * @param fp             Open FatFs file.
 * @param info           Parsed WAV header.
 * @param sample_offset  First sample index to read (per channel).
 * @param num_samples    Number of float32 samples to produce.
 * @param out            Output buffer (num_samples floats, must be allocated).
 * @return false when the card returns an error or fewer bytes than the file
 *         has; `out` is then not usable.
 */
bool wav_read_chunk_f32(FIL *fp, const WavInfo *info,
                        uint32_t sample_offset, uint32_t num_samples,
                        float *out);

/**
 * Divide the samples by their peak: x / (max|x| + 1e-6).
 */
void peak_normalize(float *audio, uint32_t num_samples);

#endif /* WAV_READER_H */
