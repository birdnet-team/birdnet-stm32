"""The firmware's WAV reader and peak normalization, compiled for the host with sanitizers and compared with the host's."""

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from birdnet_edge.audio.io import load_audio_file, peak_normalize

FIRMWARE = Path(__file__).resolve().parents[1] / "firmware"
SR = 24000
N = 1000  # samples the program asks for

FATFS = """
#pragma once
#include <stdio.h>
#include <stdint.h>
typedef unsigned int UINT; typedef uint32_t FSIZE_t; typedef int FRESULT;
typedef struct { FILE *f; FSIZE_t pos, size; long budget; } FIL;
#define FR_OK 0
#define f_tell(p) ((p)->pos)
#define f_size(p) ((p)->size)
static inline FRESULT f_read(FIL *p, void *b, UINT n, UINT *br) {
    static int calls;
    if (++calls > 100000) { printf("endless\\n"); _Exit(3); }
    if (p->budget >= 0 && (long)(p->pos + n) > p->budget) n = 0;  /* a card that stops answering */
    *br = (UINT)fread(b, 1, n, p->f); p->pos += *br; return FR_OK;
}
static inline FRESULT f_lseek(FIL *p, FSIZE_t o) { fseek(p->f, (long)o, SEEK_SET); p->pos = o; return FR_OK; }
"""
MAIN = """
#include <stdlib.h>
#include "wav_reader.h"
int main(int argc, char **argv) {
    FIL fp = {fopen(argv[1], "rb"), 0, 0, atol(argv[2])};
    fseek(fp.f, 0, SEEK_END); fp.size = (FSIZE_t)ftell(fp.f); rewind(fp.f);
    uint32_t offset = (uint32_t)atol(argv[3]), n = (uint32_t)atol(argv[4]);
    WavInfo info = {0};
    if (!wav_parse_header(&fp, &info)) { printf("rejected\\n"); return 0; }
    static float out[4000];
    if (n > 4000) return 1;
    if (!wav_read_chunk_f32(&fp, &info, offset, n, out)) { printf("read error\\n"); return 0; }
    printf("%lu %lu\\n", (unsigned long)info.sample_rate, (unsigned long)info.num_samples);
    for (uint32_t i = 0; i < n; i++) printf("%.9g ", out[i]);
    peak_normalize(out, n);
    printf("\\n");
    for (uint32_t i = 0; i < n; i++) printf("%.9g ", out[i]);
    return 0;
}
"""


@pytest.fixture(scope="module")
def read(tmp_path_factory):
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.skip("no native C compiler")
    build = tmp_path_factory.mktemp("wav")
    (build / "ff.h").write_text(FATFS)
    (build / "main.c").write_text(MAIN)
    flags = ["-g", "-Wall", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{build}"]
    sources = [str(build / "main.c"), str(FIRMWARE / "Src" / "wav_reader.c")]
    program = str(build / "wav")
    subprocess.run([compiler, *flags, f"-I{FIRMWARE / 'Inc'}", "-o", program, *sources, "-lm"], check=True)

    def read(path, budget=-1, offset=0, n=N):
        """``rejected``, ``read error``, or the samples before and after the normalization."""
        args = [program, str(path), str(budget), str(offset), str(n)]
        run = subprocess.run(args, capture_output=True, text=True, timeout=20)
        assert run.returncode == 0, run.stdout[-200:] + run.stderr[:2000]
        lines = run.stdout.splitlines()
        return lines[0] if len(lines) == 1 else tuple(np.array(line.split(), np.float32) for line in lines[1:])

    return read


def signal(n=3000, seed=0):
    return 0.6 * np.random.default_rng(seed).uniform(-1, 1, n)


def wav(path, chunks):
    body = b"WAVE" + b"".join(name + struct.pack("<I", size) + data for name, size, data in chunks)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def fmt(channels=1, bits=16, tag=1):
    align = channels * bits // 8
    return b"fmt ", 16, struct.pack("<HHIIHH", tag, channels, SR, SR * align, align, bits)


PCM = (signal(500) * 32767).astype("<i2").tobytes()
DATA = (b"data", len(PCM), PCM)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("length", [600, 3000])
def test_samples_equal_those_of_the_host(read, tmp_path, channels, length):
    x = np.stack([signal(length, k) for k in range(channels)], axis=1)
    x[:, -1] *= 0.3
    sf.write(tmp_path / "x.wav", x, SR, subtype="PCM_16")
    raw, normalized = read(tmp_path / "x.wav")
    want = sf.read(tmp_path / "x.wav", dtype="float32", always_2d=True)[0].mean(axis=1)[:N]
    np.testing.assert_allclose(raw[: len(want)], want, atol=1e-7)
    assert not raw[len(want) :].any()
    np.testing.assert_allclose(normalized, peak_normalize(raw), atol=1e-6)
    chunk = load_audio_file(str(tmp_path / "x.wav"), sample_rate=SR, chunk_duration=N / SR)[0]
    np.testing.assert_allclose(normalized, peak_normalize(chunk), atol=1e-5)
    later, _ = read(tmp_path / "x.wav", offset=500)
    np.testing.assert_allclose(later[:100], want[500:600], atol=1e-7)


@pytest.mark.parametrize("subtype", ["PCM_24", "PCM_32", "PCM_U8", "FLOAT"])
def test_other_sample_formats_are_rejected(read, tmp_path, subtype):
    sf.write(tmp_path / "x.wav", signal(), SR, subtype=subtype)
    assert read(tmp_path / "x.wav") == "rejected"


@pytest.mark.parametrize(
    "chunks",
    [
        [fmt(channels=6), DATA],
        [fmt(channels=0), DATA],
        [fmt(bits=0), DATA],
        [DATA, fmt()],
        [(b"LIST", 0xFFFFFFF8, b""), fmt(), DATA],
        [(b"LIST", 0xFFFFFFFF, b""), fmt(), DATA],
        [(b"fmt ", 8, fmt()[2][:8]), DATA],
        [fmt()],
        [fmt(), (b"data", 0, b"")],
        [],
    ],
    ids=[
        "6-channels",
        "no-channel",
        "0-bits",
        "data-first",
        "wrapping-size",
        "huge-size",
        "short-fmt",
        "no-data",
        "empty-data",
        "empty",
    ],
)
def test_broken_headers_are_rejected(read, tmp_path, chunks):
    assert read(wav(tmp_path / "x.wav", chunks)) == "rejected"


def test_unknown_chunks_and_a_too_long_data_size(read, tmp_path):
    """An odd chunk is padded; the size of an unfinished recording is that of the file."""
    chunks = [(b"LIST", 5, b"hello\0"), fmt(), (b"fact", 4, b"\0" * 4), (b"data", 0xFFFFFFFF, PCM)]
    raw, _ = read(wav(tmp_path / "x.wav", chunks))
    np.testing.assert_allclose(raw[:500], np.frombuffer(PCM, "<i2") / 32768, atol=1e-7)
    assert not raw[500:].any()


@pytest.mark.parametrize("budget, want", [(700, "read error"), (30, "rejected")])
def test_a_card_that_stops_answering_is_an_error(read, tmp_path, budget, want):
    assert read(wav(tmp_path / "x.wav", [fmt(), DATA]), budget=budget) == want
