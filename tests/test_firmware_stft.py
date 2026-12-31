"""The firmware computes the spectrogram of a hybrid model as the host does.

If the two differ, the device runs the right model on the wrong input. Neither ``stedgeai validate``, which is fed host
inputs, nor timings would show it. The C sources are compiled natively, so this runs without a board.
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from birdnet_edge.audio.hybrid import FFT_LENGTH, ROWS, hybrid_input
from birdnet_edge.deploy.board_test import _load_gen_app_config, _patch_makefile

FIRMWARE = Path(__file__).resolve().parent.parent / "firmware"
CMSIS_DSP = FIRMWARE / "Drivers" / "CMSIS-DSP"
SAMPLES, WIDTH = 60_000, 384

HARNESS = r"""
#include <stdio.h>
#include "audio_stft.h"
static float audio[60000], spec[256 * 384];
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    if (argc != 3 || fread(audio, sizeof(float), 60000, f) != 60000) return 2;
    fclose(f);
    stft_magnitude(audio, 60000, 60000 / 384, 384, spec);
    spec_sqrt_normalize(spec, 256 * 384);
    f = fopen(argv[2], "wb");
    fwrite(spec, sizeof(float), 256 * 384, f);
    return fclose(f);
}
"""


@pytest.fixture(scope="module")
def firmware_spectrogram(tmp_path_factory):
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.skip("no native C compiler")
    work = tmp_path_factory.mktemp("stft")
    (work / "harness.c").write_text(HARNESS)
    sources = [work / "harness.c", FIRMWARE / "Src" / "audio_stft.c", *CMSIS_DSP.glob("Source/*/*.c")]
    includes = [FIRMWARE / "Inc", CMSIS_DSP / "Include", CMSIS_DSP / "PrivateInclude"]
    # __GNUC_PYTHON__ selects CMSIS-DSP's portable path, which needs no CMSIS-Core headers: the source that the
    # Cortex-M55 runs, without Helium.
    command = [compiler, "-O2", "-D__GNUC_PYTHON__", "-o", work / "harness", *sources, *(f"-I{i}" for i in includes)]
    subprocess.run([*map(str, command), "-lm"], check=True)

    def run(audio: np.ndarray) -> np.ndarray:
        audio.astype(np.float32).tofile(work / "in.bin")
        subprocess.run([str(work / "harness"), str(work / "in.bin"), str(work / "out.bin")], check=True)
        return np.fromfile(work / "out.bin", np.float32).reshape(ROWS, WIDTH, 1)

    return run


def _bird_like(seed: int) -> np.ndarray:
    """A few frequency-modulated whistles in noise, not peak-normalized."""
    rng = np.random.default_rng(seed)
    t = np.arange(SAMPLES) / 24_000
    audio = 0.02 * rng.standard_normal(SAMPLES)
    for _ in range(4):
        onset, length, f0 = rng.uniform(0, 2.0), rng.uniform(0.1, 0.4), rng.uniform(2000, 7000)
        envelope = np.exp(-0.5 * ((t - onset - length / 2) / (length / 4)) ** 2)
        audio += envelope * np.sin(2 * np.pi * f0 * t + 160 * np.sin(2 * np.pi * 5 * t))
    return (0.3 * audio / np.abs(audio).max()).astype(np.float32)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_firmware_spectrogram_matches_the_host(firmware_spectrogram, seed):
    audio = _bird_like(seed)
    # Well under one INT8 input step (1/255) everywhere.
    assert np.abs(hybrid_input(audio, WIDTH) - firmware_spectrogram(audio)).max() < 1e-3


def test_the_spectrogram_does_not_depend_on_the_level(firmware_spectrogram):
    audio = _bird_like(3)
    for spectrogram in (firmware_spectrogram, lambda a: hybrid_input(a, WIDTH)):
        assert np.abs(spectrogram(audio) - spectrogram(0.05 * audio)).max() < 1e-4


def test_silence_gives_zeros(firmware_spectrogram):
    silence = np.zeros(SAMPLES, np.float32)
    assert not hybrid_input(silence, WIDTH).any()
    assert not firmware_spectrogram(silence).any()


def test_only_a_hybrid_model_builds_the_spectrogram(tmp_path):
    config = {"sample_rate": 24000, "chunk_duration": 2.5, "spec_width": WIDTH}
    hybrid = {**config, "audio_frontend": "hybrid", "fft_length": FFT_LENGTH, "input_compression": "sqrt"}
    header = _load_gen_app_config().generate_app_config_h
    assert "APP_HYBRID" not in header(config, 5)
    assert "#define APP_HYBRID            1" in header(hybrid, 5)
    assert f"#define APP_SPEC_WIDTH        {WIDTH}" in header(hybrid, 5)
    with pytest.raises(ValueError, match="sqrt"):
        header({**hybrid, "input_compression": "none"}, 5)
    with pytest.raises(ValueError, match="librosa"):
        header({**config, "audio_frontend": "librosa"}, 5)

    makefile = tmp_path / "Makefile"
    for is_hybrid in (False, True):
        makefile.write_text("OBJECTS = $(C_SOURCES:.c=.o)\n")
        _patch_makefile(makefile, "Default", is_hybrid)
        text = makefile.read_text()
        assert ("arm_rfft_fast_f32.c" in text) == ("audio_stft.c" in text) == is_hybrid
