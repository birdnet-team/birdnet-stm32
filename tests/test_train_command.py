"""The ``train`` command itself, from its arguments to the files it writes, on a small synthetic dataset."""

import ctypes.util
import json
import os
import shutil

import numpy as np
import pytest
import soundfile as sf

tf = pytest.importorskip("tensorflow", reason="TensorFlow required to train")

from birdnet_edge.cli import train
from birdnet_edge.conversion.equalize import normalize_exposure_bank
from birdnet_edge.conversion.quantize import representative_data_gen
from birdnet_edge.models.runners import load_keras_model

SR = 24000
MODEL = [
    "--b0_blocks",
    "1,3,1,8,1/2,3,1,16,2",
    "--num_mels",
    "64",
    "--spec_width",
    "128",
    "--embeddings_size",
    "32",
    "--batch_size",
    "4",
]


def write_data(root, n, seed=0, classes=("a", "b", "c", "noise")):
    """``n`` recordings of 3 s per class: a tone of the class in noise."""
    rng, t = np.random.default_rng(seed), np.arange(3 * SR) / SR
    for k, name in enumerate(classes):
        (root / name).mkdir(parents=True)
        for i in range(n):
            tone = (
                0.0 if name == "noise" else 0.4 * np.sin(2 * np.pi * 1500 * (k + 1) * t) * (np.sin(6 * np.pi * t) > 0)
            )
            sf.write(root / name / f"{name}_{seed}_{i}.wav", tone + 0.02 * rng.standard_normal(len(t)), SR)
    return root


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run ``train`` on ``data/train`` and ``data/val`` in this process; later options win."""
    write_data(tmp_path / "data" / "train", 7)
    write_data(tmp_path / "data" / "val", 2, seed=5, classes=("a", "b", "c"))
    for name in ("TF_DETERMINISTIC_OPS", "PYTHONHASHSEED"):  # set by the command
        monkeypatch.setenv(name, os.environ.get(name, "0"))

    def run(checkpoint, *options):
        data = tmp_path / "data"
        argv = ["--data_path_train", data / "train", "--data_path_val", data / "val", "--checkpoint_path", checkpoint]
        monkeypatch.setattr("sys.argv", ["train", *map(str, argv), *MODEL, *map(str, options)])
        train.main()

    return run


def test_first_start_with_resume_second_start_and_new_run_from_a_checkpoint(run, tmp_path, capsys):
    first, second = tmp_path / "one" / "m.keras", tmp_path / "two" / "m.keras"
    # A start script that always passes --resume: its first start is a complete new run.
    (tmp_path / "others.txt").write_text("c\n")
    run(first, "--epochs", 1, "--num_workers", 0, "--resume", "--non_bird_classes", tmp_path / "others.txt")
    assert "starting a new run" in capsys.readouterr().out
    model = load_keras_model(str(first))
    config = json.loads((tmp_path / "one" / "m_model_config.json").read_text())
    assert config["class_names"] == ["a", "b", "c"] and config["class_is_bird"] == [True, True, False]
    files = sorted(map(str, (tmp_path / "data" / "train").glob("*/*.wav")))
    windows = [item[0] for item in representative_data_gen(files, config, num_samples=len(files))]
    assert normalize_exposure_bank(model, windows)["exposure_norm_range"] == pytest.approx([1.0, 1.0], abs=1e-3)
    assert json.loads((tmp_path / "one" / "m_train_options.json").read_text())["epochs"] == 1

    # Another run does not replace it.
    content = first.read_bytes()
    with pytest.raises(SystemExit, match="already holds a run"):
        run(first, "--epochs", 1)
    assert first.read_bytes() == content

    # A new run from its weights takes the dropout rates of its own options.
    with pytest.raises(SystemExit):
        run(second, "--init_checkpoint", first, "--epochs", 2)
    built = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "train_model", lambda model, *_, **__: built.append(model))
        options = ("--epochs", 3, "--num_workers", 0, "--dropout", 0.1, "--drop_connect", 0)
        run(second, "--init_checkpoint", first, *options)
    assert built[0].get_layer("dropout").rate == 0.1
    assert json.loads((tmp_path / "two" / "m_model_config.json").read_text())["dropout_rate"] == 0.1
    x = np.random.default_rng(0).uniform(-1, 1, (2, int(2.5 * SR), 1)).astype(np.float32)
    trained = load_keras_model(str(first))
    np.testing.assert_allclose(built[0](x, training=False), trained(x, training=False), atol=1e-6)


def test_a_recording_in_both_folders_is_refused(run, tmp_path):
    data = tmp_path / "data"
    shutil.copy(data / "train" / "a" / "a_0_0.wav", data / "val" / "b" / "a_0_0.wav")
    with pytest.raises(ValueError, match="overlap"):
        run(tmp_path / "m.keras", "--epochs", 1)
    # The same name with another content is another recording.
    shutil.copy(data / "train" / "a" / "a_0_1.wav", data / "val" / "b" / "a_0_0.wav")
    train_files, val_files = ([str(p) for p in (data / part).glob("*/*.wav")] for part in ("train", "val"))
    train.refuse_overlap(train_files, val_files)


# --- a run with every loader option, stopped and resumed ------------------------------------------------------------

BIRDS = {"a": 12, "b": 12, "c": 2}  # recordings; "c" is below the class floor
WINDOWS = np.array([0.0, 1.25, 2.5, 3.5])  # teacher windows of a 6.5 s recording
LOUD, FAINT = 0.9, 0.05  # teacher scores of another bird: one that counts as present, one that does not


@pytest.fixture
def full(tmp_path, monkeypatch):
    """Data, teacher cache, and a ``train`` that records every training batch before it reaches the model."""
    rng, rate, rows, ids = np.random.default_rng(0), 8000, [], []
    t = np.arange(int(6.5 * rate)) / rate
    for part, counts in (("train", {**BIRDS, "noise": 4}), ("val", {"a": 2, "b": 2, "c": 1})):
        for k, (name, n) in enumerate(counts.items()):
            (tmp_path / part / name).mkdir(parents=True)
            for i in range(n):
                tone = 0.0 if name == "noise" else 0.3 * np.sin(2 * np.pi * 700 * (k + 1) * t)
                stem = f"{part}_{name}_{i}"
                sf.write(tmp_path / part / name / f"{stem}.wav", tone + 0.05 * rng.standard_normal(len(t)), rate)
                if part == "train":
                    ids.append(stem)
                    # The labeled bird, once per recording and window; "b" in the background of every "a".
                    own = np.round(0.5 + 0.004 * (len(rows) + np.arange(len(WINDOWS))), 3)
                    scores = np.full((len(WINDOWS), 3), FAINT)
                    if name != "noise":
                        scores[:, k] = own
                    if name == "a":
                        scores[:, 1] = LOUD
                    rows.extend(scores)
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "mapped.npy", np.array(rows, np.float16))
    np.save(cache / "emb.npy", rng.random((len(rows), 8)).astype(np.float16))
    np.save(cache / "starts.npy", np.tile(WINDOWS, len(ids)).astype(np.float32))
    offsets = np.arange(len(ids)) * len(WINDOWS)
    np.savez(cache / "index.npz", sample_id=ids, row_offset=offsets, n_windows=np.full(len(ids), len(WINDOWS)))
    meta = {"classes": list(BIRDS), "teacher_mask": [True] * 3, "teacher_window_s": 3.0}
    (cache / "meta.json").write_text(json.dumps(meta))
    for name in ("TF_DETERMINISTIC_OPS", "PYTHONHASHSEED"):
        monkeypatch.setenv(name, os.environ.get(name, "0"))

    from birdnet_edge.audio import opus
    from birdnet_edge.models import frontend

    seen = {"batches": [], "opus": [], "masks": [], "loader": []}

    def record(x, y, emb, valid):
        seen["batches"].append((x.copy(), y.copy(), valid.copy()))
        return np.float32(0)

    def spied_loader(paths, classes, **kwargs):
        data = load_dataset(paths, classes, **kwargs)
        if not kwargs.get("teacher_embeddings"):
            return data  # validation
        seen["loader"].append(kwargs)

        def tap(x, labels):
            zero = tf.numpy_function(record, [x, *labels[:3]], tf.float32)
            with tf.control_dependencies([zero]):
                return tf.identity(x), labels

        return data.map(tap)

    def spied_opus(x, rate, share):
        seen["opus"].append(share)
        return opus_batch(x, rate, share)

    def spied_masks(spec, *widths):
        seen["masks"].append(widths)
        return spec_augment(spec, *widths)

    load_dataset, opus_batch, spec_augment = train.load_dataset, opus.opus_batch, frontend.spec_augment_tf
    monkeypatch.setattr(train, "load_dataset", spied_loader)
    monkeypatch.setattr(opus, "opus_batch", spied_opus)
    monkeypatch.setattr(frontend, "spec_augment_tf", spied_masks)
    paths = ["--data_path_train", tmp_path / "train", "--data_path_val", tmp_path / "val"]
    options = [*paths, "--checkpoint_path", tmp_path / "run" / "m.keras", "--teacher_cache", cache, *FULL.split()]

    def run(*more):
        for record in seen.values():
            record.clear()
        monkeypatch.setattr("sys.argv", ["train", *map(str, [*options, *more])])
        train.main()
        return seen

    return tmp_path / "run", run


FULL = (
    "--b0_blocks 1,3,1,8,1/4,3,1,16,2/4,3,1,24,2/4,3,1,32,2 --num_mels 32 --sample_rate 8000 --spec_width 128 "
    "--embeddings_size 32 --batch_size 4 --num_workers 2 --learning_rate 0.05 --warmup_epochs 0 --epochs 3 "
    "--class_cap_per_epoch 8 --class_floor_per_epoch 6 --embedding_gain_cap 1.02 --opus_share 0.3 "
    "--mixup_probability 0.25 --audio_rounding 1.0 --input_lengths 1.25:0.25,2.5:0.5,5:0.25 --resume"
)


def check_batches(seen):
    """Targets, rounding and mixing of the batches as the model gets them; returns the unmixed rows of each class."""
    counts = dict.fromkeys("abc", 0)
    for x, y, valid in seen["batches"]:
        rows = len(y) // len(x)
        assert x.shape[1] in (10000, 20000, 40000) and (rows > 1) == (x.shape[1] == 40000)
        for wave in x[:, :, 0]:  # on the INT8 input grid, whose largest value is 127 or -128 steps
            levels = wave / np.abs(wave).max()
            assert min(np.abs(levels * n - np.round(levels * n)).max() for n in (127, 128)) < 0.01
        y, valid = y.reshape(len(x), rows, 3), valid.reshape(len(x), rows)
        assert ((valid == 0).all(axis=1) | (valid == 1).all(axis=1)).all()
        assert (valid[:, 0] == 0).sum() == 1  # a quarter of the batch is mixed and has no teacher embedding
        for target in y[valid[:, 0] == 1]:
            # The label counts once and in full: 0.5 + 0.5 * teacher score, which is 0.5 or more.
            full = target[:, 0].max() > 0.7, target[:, 2].max() > 0.7
            if full[0]:
                counts["a"] += 1
                np.testing.assert_array_equal(target[:, 1], 1.0)  # the loud bird in the background
                np.testing.assert_allclose(target[:, 2], FAINT / 2, atol=1e-3)
            elif full[1]:
                counts["c"] += 1
                np.testing.assert_allclose(target[:, :2], FAINT / 2, atol=1e-3)
            elif target[:, 1].max() > 0.7:
                counts["b"] += 1
                np.testing.assert_allclose(target[:, [0, 2]], FAINT / 2, atol=1e-3)
            else:
                np.testing.assert_allclose(target, FAINT / 2, atol=1e-3)
    return counts


@pytest.mark.skipif(ctypes.util.find_library("opus") is None, reason="libopus not installed")
@pytest.mark.parametrize("workers", [2, 0])
def test_a_run_with_every_loader_option_stops_and_resumes(full, monkeypatch, capsys, workers):
    folder, start = full

    def run():
        return start("--num_workers", workers)

    steps = 7  # 8 of "a", 8 of "b", 2 recordings of "c" three times and 4 of noise, in batches of 4

    def stop(callback, epoch, logs=None):
        if epoch == 1:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(train.HostMemoryGuard, "on_epoch_begin", stop, raising=False)
        seen = run()
    out = capsys.readouterr().out
    assert "starting a new run" in out and "[loader] epoch=1 files without audio: 0" in out
    assert min(check_batches(seen).values()) > 0
    assert "class cap 8, floor 6: 26 draws from 30 training files" in out
    assert {k: seen["loader"][0]["class_draw"][k] for k in ("cap", "floor")} == {"cap": 8, "floor": 6}
    assert set(seen["opus"]) == {0.3} and seen["masks"][0] == (8, 25)
    assert seen["loader"][0]["start_batch"] == 0
    state = json.loads((folder / "m_train_state.json").read_text())
    assert (state["epoch"], state["last_epoch"], state["scored"]) == (1, 1, True)
    options = json.loads((folder / "m_train_options.json").read_text())
    assert options["input_lengths"] == [[1.25, 0.25], [2.5, 0.5], [5.0, 0.25]] and options["audio_rounding"] == [1.0]

    seen = run()
    out = capsys.readouterr().out
    assert "resuming from epoch 1" in out and "Restored the optimizer state" in out
    check_batches(seen)
    assert seen["loader"][0]["start_batch"] == steps and seen["masks"][0] == (8, 25)
    rows = (folder / "m_history.csv").read_text().splitlines()[1:]
    assert [int(row.split(",")[0]) for row in rows] == [1, 2, 3]
    with np.load(folder / "m_last_optimizer.npz") as z:
        assert int(z["epoch"]) == 3
        assert 3 * steps in [int(z[k]) for k in z.files if k != "epoch" and z[k].shape == ()]  # all steps so far
    model = load_keras_model(str(folder / "m_last.keras"))
    gain = model.get_layer("top_bn").gamma.numpy()
    assert 1.0 < gain.max() <= 1.02 + 1e-6  # without the cap it grows further at this rate
    assert (folder / "m_labels.txt").read_text().split() == list(BIRDS)
