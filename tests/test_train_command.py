"""The ``train`` command itself, from its arguments to the files it writes, on a small synthetic dataset."""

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
    run(first, "--epochs", 1, "--num_workers", 0, "--resume")
    assert "starting a new run" in capsys.readouterr().out
    model = load_keras_model(str(first))
    config = json.loads((tmp_path / "one" / "m_model_config.json").read_text())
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
