"""Tests for `detect`: the same scores as reference/, without TensorFlow, from files or a microphone."""

import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from birdnet_edge import __main__ as entry
from birdnet_edge import detection
from birdnet_edge.cli import detect

ROOT = Path(__file__).resolve().parent.parent
SIGNAL = ROOT / "reference" / "vectors" / "test_signal.wav"
# A bundle with the files of a release, written by tests/fixtures/make_edge_bundle.py. Its tests need no TensorFlow.
EDGE = ROOT / "tests" / "fixtures" / "edge_bundle"
LABELS = ["Parus major_Great Tit", "Engine_Engine", "Turdus merula_Eurasian Blackbird"]


@pytest.fixture(scope="module")
def reference():
    spec = importlib.util.spec_from_file_location("reference", ROOT / "reference" / "birdnet_edge_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """A bundle folder with a small untrained logit model."""
    tf = pytest.importorskip("tensorflow", reason="TensorFlow required to build the test model")
    tf.keras.utils.set_random_seed(3)
    x = inputs = tf.keras.Input((60000, 1), batch_size=1)
    x = tf.keras.layers.Reshape((-1, 96))(x)
    x = tf.keras.layers.Dense(8, activation="relu")(x)
    x = tf.keras.layers.GlobalMaxPooling1D()(x)
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(3)(x))
    folder = tmp_path_factory.mktemp("bundle")
    (folder / "Tiny_INT8.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    config = {
        "sample_rate": 24000,
        "chunk_duration": 2.5,
        "spec_width": 448,
        "output_activation": "logit",
        "num_classes": 3,
        "class_names": LABELS,
        "backbone": "efficientnet_b0_n6",
    }
    (folder / "Tiny_model_config.json").write_text(json.dumps(config))
    (folder / "Tiny_labels.txt").write_text("\n".join(LABELS) + "\n")
    return folder


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["birdnet-edge", "detect", *map(str, argv)])
    entry.main()


@pytest.mark.parametrize("rate", [24000, 44100])
def test_scores_match_the_reference(bundle, reference, tmp_path, rate):
    audio, _ = sf.read(str(SIGNAL), dtype="float32")
    path = tmp_path / "stereo.wav"
    sf.write(str(path), np.stack([audio, 0.5 * audio], axis=1), rate)
    expected = reference.run(bundle, path)
    detector = detection.Detector(detection.find_model(bundle))
    starts, scores = zip(*detector.score(detection.read_audio(path, 24000)), strict=True)
    assert list(starts) == reference.window_starts(len(expected["audio"]), 60000, 30000)
    np.testing.assert_allclose(np.stack(scores), expected["probabilities"], rtol=0, atol=0)


def test_a_folder_gives_a_table_and_a_csv(bundle, tmp_path, monkeypatch, capsys):
    audio, rate = sf.read(str(SIGNAL), dtype="float32")
    (tmp_path / "in" / "sub").mkdir(parents=True)
    sf.write(str(tmp_path / "in" / "long.wav"), audio, rate)
    sf.write(str(tmp_path / "in" / "sub" / "short.flac"), audio[:rate], rate)
    (tmp_path / "in" / "notes.txt").write_text("not audio")
    table = tmp_path / "out" / "found.csv"
    _run(monkeypatch, tmp_path / "in", "--bundle", bundle, "--threshold", 0, "--save_csv", table, "--threads", 1)
    rows = list(csv.DictReader(table.open(encoding="utf-8")))
    assert tuple(rows[0]) == detect.CSV_COLUMNS
    assert len(rows) == (4 + 1) * 3
    assert sorted({float(r["start"]) for r in rows if "long" in r["file"]}) == [0, 1.25, 2.5, 3.5]
    assert {r["end"] for r in rows if "short" in r["file"]} == {"1.000"}
    assert {(r["scientific_name"], r["common_name"]) for r in rows} == {tuple(x.split("_")) for x in LABELS}
    out = capsys.readouterr().out
    assert "Great Tit (Parus major)" in out
    assert "Detections: 15, files: 2, audio: 7.0 s" in out


def test_threshold_top_k_and_overlap(bundle, tmp_path, monkeypatch):
    table = tmp_path / "found.csv"
    paths = ["--model_path", bundle / "Tiny_INT8.tflite", "--save_csv", table]
    _run(monkeypatch, SIGNAL, *paths, "--threshold", 0, "--top_k", 1, "--overlap", 0)
    best = list(csv.DictReader(table.open(encoding="utf-8")))
    assert [float(r["start"]) for r in best] == [0, 2.5, 3.5]
    _run(monkeypatch, SIGNAL, *paths, "--threshold", 1)
    assert list(csv.DictReader(table.open(encoding="utf-8"))) == []


def test_unreadable_files_are_skipped_and_reported(bundle, tmp_path, monkeypatch, capsys):
    (tmp_path / "broken.wav").write_text("no audio")
    with pytest.raises(SystemExit) as stop:
        _run(monkeypatch, tmp_path / "broken.wav", SIGNAL, "--bundle", bundle)
    assert stop.value.code == 1
    captured = capsys.readouterr()
    assert "Skipped" in captured.err and "files: 1" in captured.out


@pytest.mark.parametrize(
    "options",
    [
        [SIGNAL],
        ["--bundle", "b"],
        [SIGNAL, "--microphone", "--bundle", "b"],
        [SIGNAL, "--bundle", "b", "--threshold", 2],
        [SIGNAL, "--bundle", "b", "--threads", 0],
        [SIGNAL, "--bundle", "does-not-exist"],
    ],
)
def test_wrong_options_are_refused(monkeypatch, options):
    with pytest.raises(SystemExit) as stop:
        _run(monkeypatch, *options)
    assert stop.value.code not in (0, None)


def test_an_overlap_as_long_as_the_window_is_refused(bundle, monkeypatch):
    with pytest.raises(SystemExit, match="--overlap"):
        _run(monkeypatch, SIGNAL, "--bundle", bundle, "--overlap", 2.5)


def test_the_microphone_gives_the_windows_of_a_recording(bundle, tmp_path, monkeypatch):
    """A stand-in for sounddevice plays the test signal; Ctrl+C at its end stops the command."""
    audio, rate = sf.read(str(SIGNAL), dtype="float32")

    class InputStream:
        def __init__(self, device, samplerate, channels, dtype):
            assert (device, samplerate, channels, dtype) == (2, rate, 1, "float32")
            self.position = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, frames):
            if self.position + frames > len(audio):
                raise KeyboardInterrupt
            self.position += frames
            return audio[self.position - frames : self.position, None], False

    fake = types.SimpleNamespace(InputStream=InputStream, query_devices=lambda *_: {"default_samplerate": float(rate)})
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    live, file = tmp_path / "live.csv", tmp_path / "file.csv"
    options = ["--bundle", bundle, "--threshold", 0]
    _run(monkeypatch, "--microphone", 2, *options, "--save_csv", live)
    _run(monkeypatch, SIGNAL, *options, "--save_csv", file)
    heard, read = (list(csv.DictReader(p.open(encoding="utf-8"))) for p in (live, file))
    assert len(heard) == 3 * 3  # the file adds a right-aligned last window
    assert [{**r, "file": ""} for r in heard] == [{**r, "file": ""} for r in read[: len(heard)]]


def test_model_files_are_found_next_to_the_model(tmp_path):
    for name in ("a_INT8.tflite", "a_model_config.json", "a_labels.txt", "b_quantized.tflite", "b_model_config.json"):
        (tmp_path / name).touch()
    files = detection.find_model(bundle=tmp_path)
    assert (files.config.name, files.labels.name) == ("a_model_config.json", "a_labels.txt")
    with pytest.raises(FileNotFoundError, match="b_quantized_labels.txt"):
        detection.find_model(model=tmp_path / "b_quantized.tflite")
    with pytest.raises(FileNotFoundError, match=tmp_path.name):
        detection.find_model(bundle=tmp_path.parent)
    (tmp_path / "c_INT8.tflite").touch()
    with pytest.raises(ValueError, match="2 INT8 models"):
        detection.find_model(bundle=tmp_path)


def test_the_precision_picks_the_model_of_a_bundle(tmp_path):
    for name in ("a_INT8.tflite", "a_INT8_backbone.tflite", "a_model_config.json", "a_labels.txt"):
        (tmp_path / name).touch()
    assert detection.find_model(tmp_path).model.name == "a_INT8.tflite"
    with pytest.raises(FileNotFoundError, match="it has a_INT8.tflite"):
        detection.find_model(tmp_path, precision="fp32")
    for name in ("a_FP16.tflite", "a_FP32.tflite"):
        (tmp_path / name).touch()
    for precision, token in {"auto": "INT8", "int8": "INT8", "fp16": "FP16", "fp32": "FP32"}.items():
        files = detection.find_model(tmp_path, precision=precision)
        assert (files.model.name, files.config.name) == (f"a_{token}.tflite", "a_model_config.json")


def test_the_command_prints_the_model_it_runs(bundle, tmp_path, monkeypatch, capsys):
    folder = tmp_path / "bundle"
    shutil.copytree(bundle, folder)
    shutil.copy(folder / "Tiny_INT8.tflite", folder / "Tiny_FP16.tflite")
    for options, name in (
        ([], "Tiny_INT8.tflite"),
        (["--precision", "fp16"], "Tiny_FP16.tflite"),
        (["--precision", "fp16", "--model_path", folder / "Tiny_INT8.tflite"], "Tiny_INT8.tflite"),
    ):
        _run(monkeypatch, SIGNAL, "--bundle", folder, *options)
        assert capsys.readouterr().out.splitlines()[0] == f"Model: {folder / name}"


def test_labels_split_into_scientific_and_common_name():
    assert detection.split_label("Parus major_Great Tit") == ("Parus major", "Great Tit")
    assert detection.split_label("Engine_Engine") == ("Engine", "Engine")
    assert detection.split_label("northern_cardinal") == ("", "northern cardinal")  # no scientific name


def test_the_small_runtime_comes_first(monkeypatch):
    for name in detection.RUNTIMES:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(RuntimeError, match="ai-edge-litert"):
        detection.load_runtime()
    for name in reversed(detection.RUNTIMES):
        fake = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name.partition(".")[0], types.ModuleType(name.partition(".")[0]))
        monkeypatch.setitem(sys.modules, name, fake)
        assert detection.load_runtime() is fake


def _python(code):
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)


def test_detect_imports_no_training_package():
    done = _python(
        "import sys, birdnet_edge.cli.detect\n"
        "print([m for m in ('tensorflow', 'keras', 'sklearn', 'matplotlib', 'pandas', 'tqdm') if m in sys.modules])"
    )
    assert done.stdout.strip() == "[]", done.stderr


@pytest.mark.parametrize(
    ("command", "module", "extra"),
    [
        ("train", "tensorflow", "train"),
        ("convert", "tensorflow", "train"),
        ("evaluate", "tensorflow", "train"),
        ("board-test", "serial", "deploy"),
    ],
)
def test_a_missing_extra_is_named_in_one_sentence(command, module, extra):
    done = _python(
        f"import sys; sys.modules[{module!r}] = None; sys.argv = ['birdnet-edge', {command!r}, '--help']\n"
        "from birdnet_edge.__main__ import main; main()"
    )
    assert done.returncode == 1
    lines = [line for line in done.stderr.splitlines() if line.startswith("Error")]
    assert lines == [
        f"Error: '{command}' needs the package '{module}'; install it with: pip install \"birdnet-edge[{extra}]\""
    ]
    assert "Traceback" not in done.stderr


def test_every_command_has_a_module():
    for command in entry.COMMANDS:
        assert (ROOT / "birdnet_edge" / "cli" / f"{command.replace('-', '_')}.py").is_file()


@pytest.mark.parametrize("rate", [24000, 44100, 48000, 22050, 96000])
@pytest.mark.parametrize("length", [0, 100, 24000, 55001, 100000])
def test_blocks_joined_equal_the_file_in_one_piece(tmp_path, rate, length):
    x = np.random.default_rng(0).uniform(-0.5, 0.5, (length, 2))
    sf.write(tmp_path / "x.wav", x, rate, subtype="FLOAT")
    whole = detection.fast_resample(sf.read(tmp_path / "x.wav", dtype="float32")[0].mean(axis=1), rate, 24000)
    for seconds in (0.1, 0.5, 60):
        blocks = list(detection.audio_blocks(tmp_path / "x.wav", 24000, seconds))
        assert len(blocks) > 3 or length < 55000 or seconds > 0.1
        np.testing.assert_array_equal(np.concatenate([np.zeros(0, np.float32), *blocks]), whole)


@pytest.mark.parametrize("samples", [0, 1000, 60000, 60001, 90000, 250000])
@pytest.mark.parametrize("overlap", [None, 0.0, 2.4])
def test_scores_do_not_depend_on_the_blocks(bundle, samples, overlap):
    detector = detection.Detector(detection.find_model(bundle))
    audio = np.random.default_rng(1).uniform(-1, 1, samples).astype(np.float32) * np.linspace(0.1, 1, samples)
    audio = audio.astype(np.float32)
    whole = list(detector.score(audio, overlap))
    starts = detection.chunk_start_samples(samples, 24000, 2.5, 1.25 if overlap is None else overlap)
    assert [start for start, _ in whole] == starts.tolist()
    for size in (7000, 60000, 100000):
        parts = list(detector.score((audio[i : i + size] for i in range(0, samples, size)), overlap))
        assert [start for start, _ in parts] == starts.tolist()
        for (_, a), (_, b) in zip(whole, parts, strict=True):
            np.testing.assert_array_equal(a, b)


def test_a_long_recording_is_read_in_blocks(bundle, tmp_path, monkeypatch):
    sf.write(tmp_path / "long.wav", np.random.default_rng(2).uniform(-0.5, 0.5, 200 * 48000), 48000)
    held = []
    resample = detection.fast_resample
    monkeypatch.setattr(detection, "fast_resample", lambda x, *rates: (held.append(len(x)), resample(x, *rates))[1])
    detector = detection.Detector(detection.find_model(bundle))
    args = types.SimpleNamespace(overlap=0.0, threshold=0.0, top_k=1)
    duration, found = detect.detect_file(detector, tmp_path / "long.wav", args)
    assert duration == 200 and len(found) == 80 and found[-1].end == 200
    assert len(held) == 4 and max(held) < 61 * 48000


@pytest.mark.parametrize(
    ("precision", "seconds", "name", "reason"),
    [
        ("auto", None, "a_INT8_3s", "INT8 is the default"),
        ("auto", 2.5, "a_INT8_2.5s", "INT8 model for this length"),
        ("auto", 5, "a_FP16", "no INT8 model for this length"),
        ("int8", None, "a_INT8_3s", ""),
        ("fp16", 3, "a_FP16", ""),
    ],
)
def test_the_length_picks_the_model_of_a_release(tmp_path, precision, seconds, name, reason):
    for file in ("INT8_3s.tflite", "INT8_2.5s.tflite", "INT8_2.5s_backbone.tflite", "FP16.tflite", "labels.txt"):
        (tmp_path / f"a_{file}").touch()
    for file in ("a_model_config.json", "a_INT8_3s_model_config.json"):
        (tmp_path / file).touch()
    files = detection.find_model(tmp_path, precision=precision, seconds=seconds)
    assert files.model.name == f"{name}.tflite" and files.labels.name == "a_labels.txt"
    assert files.config.name == ("a_INT8_3s_model_config.json" if name == "a_INT8_3s" else "a_model_config.json")
    assert reason in files.reason and bool(reason) == bool(files.reason)
    with pytest.raises(FileNotFoundError, match="no INT8 .tflite model for 5 s"):
        detection.find_model(tmp_path, precision="int8", seconds=5)
    (tmp_path / "a_INT8_3s.tflite").rename(tmp_path / "a_INT8_5s.tflite")
    with pytest.raises(ValueError, match="2 INT8 models .*--chunk_duration"):
        detection.find_model(tmp_path)


def test_files_for_another_rate_are_taken_only_without_one_for_the_trained_rate(tmp_path):
    for file in ("INT8_3s.tflite", "INT8_3s_48kHz.tflite", "FP16.tflite", "FP16_22.05kHz.tflite", "labels.txt"):
        (tmp_path / f"a_{file}").touch()
    for file in ("a_model_config.json", "a_INT8_3s_48kHz_model_config.json"):
        (tmp_path / file).touch()
    for precision, seconds, name in (("auto", None, "INT8_3s"), ("int8", 3, "INT8_3s"), ("fp16", None, "FP16")):
        assert detection.find_model(tmp_path, precision=precision, seconds=seconds).model.name == f"a_{name}.tflite"
    (tmp_path / "a_INT8_3s.tflite").unlink()
    files = detection.find_model(tmp_path, seconds=3)
    assert (files.model.name, files.labels.name) == ("a_INT8_3s_48kHz.tflite", "a_labels.txt")
    assert files.config.name == "a_INT8_3s_48kHz_model_config.json"
    assert detection.model_family("a_FP16_22.05kHz") == "a"


class TestEdgeBundle:
    """A bundle as released: INT8 for 3 s and 2.5 s, FP16 for any length."""

    @staticmethod
    def detector(seconds=None, precision="auto"):
        return detection.Detector(detection.find_model(EDGE, precision=precision, seconds=seconds), 1, seconds)

    @pytest.mark.parametrize("name", ["", "Tiny_INT8_3s.tflite", "Tiny_INT8_2.5s.tflite"])
    def test_scores_match_the_reference(self, reference, name):
        expected = reference.run(EDGE / name, SIGNAL)
        detector = self.detector(2.5 if "2.5" in name else None)
        assert expected["model"] == ("Tiny_INT8_2.5s.tflite" if "2.5" in name else "Tiny_INT8_3s.tflite")
        scores = np.stack([s for _, s in detector.score(detection.read_audio(SIGNAL, 8000))])
        np.testing.assert_array_equal(scores, expected["probabilities"])
        assert np.ptp(scores, axis=0).max() > 0.2

    def test_the_command_runs_every_file(self, monkeypatch, capsys, tmp_path):
        for options, name, seconds in (
            ([], "INT8_3s", 3),
            (["--chunk_duration", 2.5], "INT8_2.5s", 2.5),
            (["--precision", "fp16"], "FP16", 3),
            (["--chunk_duration", 5], "FP16", 2.5),
        ):
            table = tmp_path / "found.csv"
            _run(monkeypatch, SIGNAL, "--bundle", EDGE, "--threshold", 0, "--save_csv", table, *options)
            assert f"Model: {EDGE / f'Tiny_{name}.tflite'}" in capsys.readouterr().out
            rows = list(csv.DictReader(table.open(encoding="utf-8")))
            assert rows and {round(float(r["end"]) - float(r["start"]), 3) for r in rows} == {seconds}

    def test_a_long_chunk_gives_the_time_of_the_best_stretch(self):
        """Of every class by itself; the volume does not matter."""
        rng = np.random.default_rng(2)
        audio = np.sin(np.cumsum(np.repeat(rng.uniform(0.2, 2.5, 24), 2000))) * np.repeat(rng.uniform(0, 1, 24), 2000)
        audio = audio.astype(np.float32)
        long = self.detector(6)
        found = {d.common_name: d for d in long.detect(0.1 * audio, 10.0, 16.0, threshold=0)}
        assert len(found) == 3 and all(d.end - d.start == pytest.approx(2.5) for d in found.values())
        np.testing.assert_allclose(long.score_window(audio), long.score_window(0.1 * audio), atol=1e-3)
        stretches, first = (long._interpreter.get_tensor(i) for i in long._outputs[1:3])
        assert first[0] == 0 and first[-1] <= len(audio) - 20000 and len(stretches) == len(first) > 2
        for name, d in found.items():
            column = [detection.split_label(x)[1] for x in LABELS].index(name)
            assert d.start == pytest.approx(10 + first[stretches[:, column].argmax()] / 8000)
        assert len({d.start for d in found.values()}) > 1

    def test_a_short_recording_is_not_padded(self):
        audio = detection.read_audio(SIGNAL, 8000)
        ((start, window),) = self.detector(10).windows(audio)
        assert start == 0 and len(window) == len(audio)
        ((_, window),) = self.detector(10).windows(audio[:4000])
        assert len(window) == 1.25 * 8000
        ((_, window),) = self.detector(3).windows(audio[:4000])
        assert len(window) == 3 * 8000
        one = self.detector(10)
        np.testing.assert_array_equal(one.score_window(audio), self.detector(6).score_window(audio))

    @pytest.mark.parametrize(
        ("name", "seconds", "message"),
        [
            ("Tiny_INT8_3s.tflite", 2.5, "takes 3 s of audio, not 2.5 s"),
            ("Tiny_FP16.tflite", 1, "shortest input .* is 1.25 s"),
        ],
    )
    def test_a_length_the_file_does_not_take_is_refused(self, name, seconds, message):
        with pytest.raises(ValueError, match=message):
            detection.Detector(detection.find_model(model=EDGE / name), 1, seconds)

    def test_the_config_of_another_length_is_refused(self):
        files = detection.find_model(model=EDGE / "Tiny_INT8_3s.tflite", config=EDGE / "Tiny_model_config.json")
        with pytest.raises(ValueError, match="takes 3 s of audio, but Tiny_model_config.json says 2.5 s"):
            detection.Detector(files)

    @pytest.mark.parametrize(
        ("rate", "taken"), [(8000, 8000), (24000, 24000), (44100, 24000), (4000, 8000), (16000, 24000), (15999, 8000)]
    )
    def test_the_nearest_rate_of_the_file_is_taken(self, rate, taken):
        detector = self.detector(precision="fp16")
        assert (detector.sample_rate, detector.sample_rates) == (8000, (8000, 24000))
        assert detector.set_sample_rate(rate) == detector.sample_rate == taken
        assert detector.window_samples == 3 * taken

    def test_a_file_for_one_rate_stays_at_it(self):
        assert self.detector().set_sample_rate(24000) == 8000

    def test_a_rate_of_the_file_gives_the_scores_of_the_resampled_recording(self):
        audio = detection.read_audio(SIGNAL, 8000)[: 6 * 8000 - 100]
        high = detection.fast_resample(audio, 8000, 24000)
        detector = self.detector(6, "fp16")
        want = detector.detect(audio, 0, 6, threshold=0)
        starts = detector._interpreter.get_tensor(detector._outputs[2]) / 8000
        detector.set_sample_rate(24000)
        got = detector.detect(high, 0, 6, threshold=0)
        assert [d.common_name for d in got] == [d.common_name for d in want]
        np.testing.assert_allclose([d.score for d in got], [d.score for d in want], atol=0.05)
        assert all(np.abs(starts - d.start).min() < 1e-3 and d.end - d.start == pytest.approx(2.5) for d in got)

    def test_the_command_does_not_resample_a_rate_of_the_file(self, monkeypatch, tmp_path):
        rates = []
        resample = detection.fast_resample
        monkeypatch.setattr(detection, "fast_resample", lambda x, *r: (rates.append(r), resample(x, *r))[1])
        sf.write(tmp_path / "a.wav", detection.read_audio(SIGNAL, 48000), 48000)
        rates.clear()
        _run(monkeypatch, SIGNAL, tmp_path / "a.wav", "--bundle", EDGE, "--precision", "fp16")
        assert rates == [(24000, 24000), (48000, 24000)]

    def test_the_overlap_grows_to_1_5_s(self):
        assert [self.detector(s).default_overlap for s in (2.5, 3, 5, 10)] == [1.25, 1.5, 1.5, 1.5]
