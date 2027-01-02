"""Host x board parity in the board test.

The board test exists to prove the device computes what the host computes, so
the comparison itself -- including the firmware's tie order -- is pinned here.
"""

import numpy as np
import pytest

from birdnet_edge.deploy.board_test import (
    HAL_SD_COMMENTED,
    _backup,
    _restore,
    compare_board_host,
    firmware_top_k,
    load_truth,
    parse_serial_output,
    patch_project,
    restore_project,
)

LABELS = ["a", "b", "c", "d"]


class TestFirmwareTopK:
    def test_orders_by_score_and_stops_below_threshold(self):
        assert firmware_top_k(np.array([0.1, 0.9, 0.005, 0.5]), 5, 0.01) == [1, 3, 0]

    def test_ties_go_to_the_lower_index_like_the_firmware(self):
        """Saturated INT8 outputs tie; numpy's argsort would not order them the same."""
        assert firmware_top_k(np.array([0.2, 0.996, 0.996, 0.996]), 3, 0.01) == [1, 2, 3]

    def test_respects_k(self):
        assert firmware_top_k(np.array([0.4, 0.3, 0.2, 0.1]), 2, 0.01) == [0, 1]


def _board(name, *detections):
    return {"file": name, "detections": [{"label": label, "score": score} for label, score in detections]}


def _compare(board, host, **kwargs):
    options = {"top_k": 3, "threshold": 0.01, "tolerance": 0.05}
    options.update(kwargs)
    return compare_board_host(board, host, LABELS, **options)


class TestCompareBoardHost:
    def test_same_top1_within_tolerance_passes(self):
        host = {"F1.WAV": np.array([0.9, 0.05, 0.02, 0.0])}
        parity = _compare([_board("F1.WAV", ("a", 0.898), ("b", 0.051))], host)
        assert parity["passed"] is True
        assert parity["rows"][0]["agreement"] == "match"
        assert parity["max_score_diff"] == pytest.approx(0.002, abs=1e-6)

    def test_a_different_top1_is_a_mismatch(self):
        host = {"F1.WAV": np.array([0.9, 0.05, 0.0, 0.0])}
        parity = _compare([_board("F1.WAV", ("b", 0.9))], host)
        assert parity["passed"] is False
        assert parity["rows"][0]["agreement"] == "mismatch"

    def test_a_near_tie_is_not_a_disagreement(self):
        """The host scores the board's pick within tolerance of its own top-1."""
        host = {"F1.WAV": np.array([0.60, 0.58, 0.0, 0.0])}
        parity = _compare([_board("F1.WAV", ("b", 0.61), ("a", 0.59))], host)
        assert parity["rows"][0]["agreement"] == "tie"
        assert parity["passed"] is True

    def test_nothing_against_a_barely_listed_score_is_a_tie(self):
        """One side lists nothing, the other a score just above the listing threshold."""
        host = {"F1.WAV": np.array([0.011, 0.0, 0.0, 0.0])}
        assert _compare([_board("F1.WAV")], host)["rows"][0]["agreement"] == "tie"
        host = {"F1.WAV": np.array([0.3, 0.0, 0.0, 0.0])}
        assert _compare([_board("F1.WAV")], host)["passed"] is False

    def test_drift_that_changes_no_detection_is_flagged_not_failed(self):
        host = {"F1.WAV": np.array([0.9, 0.0, 0.0, 0.0])}
        parity = _compare([_board("F1.WAV", ("a", 0.8))], host)
        assert parity["rows"][0]["flags"] == ["drift"]
        assert parity["passed"] is True

    def test_drift_across_the_threshold_fails(self):
        """Same top-1, but only the board reports it: a different detection."""
        host = {"F1.WAV": np.array([0.3, 0.0, 0.0, 0.0])}
        parity = _compare([_board("F1.WAV", ("a", 0.7))], host)
        assert parity["passed"] is False

    def test_a_flip_next_to_the_threshold_is_borderline(self):
        """The measured V12 case: board 0.527, host 0.473 at threshold 0.5."""
        host = {"F1.WAV": np.array([0.473, 0.0, 0.0, 0.0])}
        parity = _compare([_board("F1.WAV", ("a", 0.527))], host)
        assert parity["rows"][0]["flags"] == ["borderline", "drift"]
        assert parity["passed"] is True

    def test_the_old_broken_raw_model_fails(self):
        """The failure this test missed before: one constant answer for every file."""
        host = {
            "F1.WAV": np.array([0.99, 0.0, 0.0, 0.0]),
            "F2.WAV": np.array([0.0, 0.98, 0.0, 0.0]),
        }
        board = [_board("F1.WAV", ("d", 0.08)), _board("F2.WAV", ("d", 0.08))]
        parity = _compare(board, host)
        assert parity["passed"] is False
        assert parity["agreeing"] == 0

    def test_counts_correct_detections_against_truth(self):
        host = {"F1.WAV": np.array([0.9, 0.0, 0.0, 0.0]), "F2.WAV": np.array([0.0, 0.0, 0.8, 0.0])}
        board = [_board("F1.WAV", ("a", 0.9)), _board("F2.WAV", ("c", 0.8))]
        parity = _compare(board, host, truth={"F1.WAV": "a", "F2.WAV": "b"})
        assert parity["board_correct"] == 1
        assert parity["host_correct"] == 1
        assert parity["labelled_files"] == 2

    def test_unknown_board_label_is_an_error(self):
        with pytest.raises(ValueError, match="does not have"):
            _compare([_board("F1.WAV", ("zebra", 0.9))], {"F1.WAV": np.zeros(4)})


def test_a_file_the_firmware_skipped_fails_the_comparison():
    """It lists nothing for the file, and the host's best score is low enough for a tie."""
    lines = ["[1/2] A.WAV", "  [SKIP] Read error", "[2/2] B.WAV", "    [1] b: 90.0%", "=== DONE ==="]
    parsed = parse_serial_output([*lines, "Processed: 1 / 2 files (1 errors)"], LABELS)
    host = {"A.WAV": np.array([0.05, 0, 0, 0]), "B.WAV": np.array([0, 0.9, 0, 0])}
    parity = _compare(parsed["results"], host, errors=parsed["errors"])
    assert all(row["ok"] for row in parity["rows"]) and not parity["passed"]
    assert _compare(parsed["results"], host)["passed"]


def test_the_original_survives_a_killed_run(tmp_path):
    path = tmp_path / "hal_conf.h"
    path.write_text("original")
    for _ in range(2):  # the first run is killed before it restores the project
        backup = _backup(path)
        path.write_text("patched")
    _restore(backup)
    assert path.read_text() == "original" and not backup.exists()


def test_a_run_after_a_killed_one_restores_the_whole_project(tmp_path):
    """Files the board test adds, SD headers included, are gone after the next run; the project's own are as before."""
    project = tmp_path / "project"
    hal = project / "Drivers" / "STM32N6xx_HAL_Driver"
    files = {
        project / "Core" / "Src" / "main.c": "original",
        project / "Core" / "Inc" / "app_config.h": "original",
        project / "Core" / "Inc" / "stm32n6xx_hal_conf.h": HAL_SD_COMMENTED,
        project / "armgcc" / "Makefile": "OBJECTS = $(C_SOURCES:.c=.o)\n",
        hal / "Src" / "stm32n6xx_ll_sdmmc.c": "original",
        hal / "Inc" / "stm32n6xx_ll_sdmmc.h": "original",
        project / "Drivers" / "BSP" / "STM32N6570-DK" / "stm32n6570_discovery.c": "original",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    model = {"sample_rate": 24000, "chunk_duration": 2.5, "num_mels": 128, "spec_width": 448}
    hybrid = {**model, "audio_frontend": "hybrid", "fft_length": 512, "input_compression": "sqrt"}
    for config in (model, hybrid, model):  # the first two runs are killed before they restore the project
        backups = patch_project(project, config, 4, LABELS)
        assert (project / "Core" / "Src" / "wav_reader.c").exists() and (hal / "Inc" / "stm32n6xx_hal_sd.h").exists()
        assert (hal / "Inc" / "stm32n6xx_ll_sdmmc.h").read_text() == "original"  # the HAL keeps its own header
    restore_project(backups)
    assert {p: p.read_text() for p in project.rglob("*") if p.is_file()} == files


def test_load_truth_reads_the_sd_card_manifest(tmp_path):
    audio = tmp_path / "sdcard" / "audio"
    audio.mkdir(parents=True)
    (tmp_path / "sdcard" / "manifest.csv").write_text("file,true_species,host_top1\n01_ncxx.wav,cardinal,cardinal\n")
    assert load_truth(audio) == {"01_NCXX.WAV": "cardinal"}
    assert load_truth(tmp_path) == {}


def test_parses_the_firmware_output_format():
    lines = [
        "[1/2] 01_NCXX.WAV",
        "  [WAV] 24000 Hz, 16-bit, 1 ch, 60000 samples",
        "  [BENCH] read=40ms prep=0ms npu=12ms total=52ms",
        "  01_NCXX.WAV:",
        "    [1] northern_cardinal: 98.0%",
        "    [2] blue_jay: 1.2%",
        "[2/2] 02_BJXX.WAV",
        "  02_BJXX.WAV:",
        "    [1] blue_jay: 99.6%",
        "=== DONE ===",
        "Processed: 2 / 2 files (0 errors)",
    ]
    parsed = parse_serial_output(lines, [], top_k=5, threshold=0.01)
    assert [r["file"] for r in parsed["results"]] == ["01_NCXX.WAV", "02_BJXX.WAV"]
    assert parsed["results"][0]["detections"] == [
        {"label": "northern_cardinal", "score": pytest.approx(0.98)},
        {"label": "blue_jay", "score": pytest.approx(0.012)},
    ]
    assert parsed["processed"] == 2
