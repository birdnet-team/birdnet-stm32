/* SPDX-License-Identifier: Apache-2.0
 * WAV file reader: parse RIFF/WAVE headers, read 16-bit PCM samples and peak-normalize them.
 */

#include "wav_reader.h"
#include <math.h>
#include <string.h>

/* ---- RIFF chunk IDs ------------------------------------------------------ */
#define RIFF_ID  0x46464952U  /* "RIFF" little-endian */
#define WAVE_ID  0x45564157U  /* "WAVE"               */
#define FMT_ID   0x20746D66U  /* "fmt "               */
#define DATA_ID  0x61746164U  /* "data"               */

/* PCM format tag */
#define WAVE_FORMAT_PCM  1

static bool read_exact(FIL *fp, void *buffer, UINT size)
{
    UINT br;
    return f_read(fp, buffer, size, &br) == FR_OK && br == size;
}

bool wav_parse_header(FIL *fp, WavInfo *info)
{
    uint32_t riff[3];
    if (!read_exact(fp, riff, sizeof(riff)) || riff[0] != RIFF_ID || riff[2] != WAVE_ID)
        return false;

    /* Walk the sub-chunks up to "data". Every step moves forward in the file. */
    bool got_fmt = false;
    for (;;) {
        uint32_t head[2];  /* ID and size */
        if (!read_exact(fp, head, sizeof(head)))
            return false;
        uint32_t pos = (uint32_t)f_tell(fp);
        uint32_t left = (uint32_t)f_size(fp) - pos;
        uint32_t size = head[1];

        if (head[0] == DATA_ID) {
            if (!got_fmt)
                return false;
            /* A recorder that lost power leaves a size beyond the end of the file. */
            info->data_size   = size < left ? size : left;
            info->data_offset = pos;
            info->num_samples = info->data_size / (2U * info->num_channels);
            return info->num_samples > 0;
        }
        if (size > left)
            return false;
        if (head[0] == FMT_ID) {
            uint8_t fmt[16];
            uint16_t audio_format;
            if (size < sizeof(fmt) || !read_exact(fp, fmt, sizeof(fmt)))
                return false;
            memcpy(&audio_format,          &fmt[0],  2);
            memcpy(&info->num_channels,    &fmt[2],  2);
            memcpy(&info->sample_rate,     &fmt[4],  4);
            memcpy(&info->bits_per_sample, &fmt[14], 2);
            if (audio_format != WAVE_FORMAT_PCM || info->bits_per_sample != 16 ||
                info->num_channels < 1 || info->num_channels > 2)
                return false;
            got_fmt = true;
        }
        /* The next chunk starts at an even offset. */
        if (size < left)
            size += size & 1U;
        if (f_lseek(fp, pos + size) != FR_OK)
            return false;
    }
}

bool wav_read_chunk_f32(FIL *fp, const WavInfo *info,
                        uint32_t sample_offset, uint32_t num_samples,
                        float *out)
{
    enum { BLOCK = 256 };  /* small enough for the stack */
    int16_t pcm[BLOCK * 2];
    uint32_t channels = info->num_channels;
    uint32_t available = sample_offset < info->num_samples ? info->num_samples - sample_offset : 0;
    uint32_t to_read = available < num_samples ? available : num_samples;

    if (to_read > 0 && f_lseek(fp, info->data_offset + sample_offset * channels * 2U) != FR_OK)
        return false;
    for (uint32_t i = 0; i < to_read; i += BLOCK) {
        uint32_t n = to_read - i < BLOCK ? to_read - i : BLOCK;
        if (!read_exact(fp, pcm, (UINT)(n * channels * 2U)))
            return false;
        for (uint32_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (uint32_t c = 0; c < channels; c++)
                sum += (float)pcm[j * channels + c];
            out[i + j] = sum / (32768.0f * (float)channels);
        }
    }
    for (uint32_t i = to_read; i < num_samples; i++)
        out[i] = 0.0f;
    return true;
}

void peak_normalize(float *audio, uint32_t num_samples)
{
    float peak = 0.0f;

    for (uint32_t i = 0; i < num_samples; i++) {
        float magnitude = fabsf(audio[i]);
        if (magnitude > peak)
            peak = magnitude;
    }

    /* The input normalization of training, calibration and evaluation. */
    float scale = peak + 1.0e-6f;
    for (uint32_t i = 0; i < num_samples; i++)
        audio[i] /= scale;
}
