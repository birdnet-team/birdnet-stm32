"""Tests for a teacher cache that extends another one and for clips with a labeled part."""

import json

import numpy as np
import pytest
import soundfile as sf

from birdnet_edge.data import worker
from birdnet_edge.data.generator import _worker_config
from birdnet_edge.data.teacher import MASKED, TeacherTargets, labeled_starts

SR = 24000
GRID = [i * 1.25 for i in range(7)]  # a 10 s clip


def write(root, classes, recordings, first_row=0, index_only=None, final=False, **meta):
    """A cache directory; ``recordings`` maps sample id -> (starts, scores)."""
    root.mkdir(parents=True)
    ids, offsets, counts, starts, rows = [], [], [], [], []
    for sid, (s, m) in recordings.items():
        ids.append(sid), offsets.append(first_row + len(rows)), counts.append(len(s))
        starts += list(s)
        rows += list(m)
    for sid, (offset, n) in (index_only or {}).items():
        ids.append(sid), offsets.append(offset), counts.append(n)
    np.save(root / "mapped.npy", np.asarray(rows, np.float16))
    np.save(root / "emb.npy", np.arange(len(rows) * 2, dtype=np.float16).reshape(-1, 2))
    np.save(root / "starts.npy", np.asarray(starts, np.float32))
    np.save(root / "final.npy", np.full(len(rows), final))
    np.savez(root / "index.npz", sample_id=np.array(ids), row_offset=np.array(offsets), n_windows=np.array(counts))
    (root / "meta.json").write_text(
        json.dumps({"classes": classes, "teacher_mask": [True] * len(classes), "teacher_window_s": 3.0, **meta})
    )
    return root


@pytest.fixture
def addon(tmp_path):
    write(
        tmp_path / "old",
        ["a", "b"],
        {"focal": ([0.0, 0.5], [[0.9, 0.0], [0.7, 0.1]]), "dropped": ([0.0], [[0.5, 0.5]])},
    )
    clip = [[0.0, 0.0, 0.0]] * 2 + [[0.0, MASKED, 1.0]] * 2 + [[0.0, 0.0, 0.0]] * 3
    root = write(
        tmp_path / "new", ["a", "b", "c"], {"clip": (GRID, clip)}, first_row=3, index_only={"focal": (0, 2)}, final=True,
        base="../old", base_new="base_new.npy", n_base=3,
    )  # fmt: skip
    np.save(root / "base_new.npy", np.asarray([[0.2], [0.4], [0.6]], np.float16))
    np.savez(root / "label_parts.npz", sample_id=np.array(["clip"]), start_s=np.array([3.75]), length_s=np.array([3.0]))
    return root


class TestAddOnCache:
    def test_old_rows_get_the_appended_columns(self, addon):
        t = TeacherTargets(addon, ["a", "b", "c"], embeddings=True)
        scores, final = t.lookup_final("focal", 1.0, 2.5)
        np.testing.assert_allclose(scores, [0.7, 0.1, 0.4], atol=1e-3)
        assert not final
        np.testing.assert_allclose(t.embedding("focal", 1.0, 2.5), [2, 3])
        assert t.embedding_dim == 2

    def test_new_rows_come_from_the_add_on(self, addon):
        t = TeacherTargets(addon, ["a", "b", "c"], embeddings=True)
        scores, final = t.lookup_final("clip", 4.0, 2.5)
        np.testing.assert_allclose(scores, [0, MASKED, 1])
        assert final
        np.testing.assert_allclose(t.embedding("clip", 4.0, 2.5), [6, 7])

    def test_recordings_out_of_the_new_index_are_gone(self, addon):
        assert "dropped" not in TeacherTargets(addon, ["a", "b", "c"])

    def test_base_classes_must_come_first(self, addon):
        meta = json.loads((addon / "meta.json").read_text())
        (addon / "meta.json").write_text(json.dumps({**meta, "classes": ["b", "a", "c"]}))
        with pytest.raises(ValueError, match="not the first"):
            TeacherTargets(addon, ["b", "a", "c"])


class TestLabeledPart:
    @pytest.mark.parametrize("chunk", [1.25, 2.0, 2.5, 3.0, 5.0, 7.0, 10.0])
    @pytest.mark.parametrize("part", [0.0, 3.75, 7.0])
    def test_draws_stay_on_the_part(self, chunk, part):
        s = labeled_starts(10.0, chunk, part, 3.0, 500, np.random.default_rng(0))
        assert (s >= 0).all() and (s <= 10 - chunk + 1e-9).all()
        inside = np.minimum(s + chunk, part + 3) - np.maximum(s, part)
        assert (inside >= min(chunk, 3.0) - 1e-9).all()

    def test_a_clip_shorter_than_the_chunk_starts_at_zero(self):
        assert (labeled_starts(2.0, 5.0, 0.0, 2.0, 4) == 0).all()

    @pytest.mark.parametrize("chunk, stretches", [(1.25, [0.0]), (2.5, None), (5.0, [0.0, 1.25, 2.5])])
    def test_worker_draws_on_the_part(self, addon, tmp_path, chunk, stretches, monkeypatch):
        (tmp_path / "c").mkdir()
        x = np.full(10 * SR, 0.1, np.float32)
        x[int(3.75 * SR) : int(6.75 * SR)] = 0.8  # only the labeled part is loud
        sf.write(tmp_path / "c" / "clip.wav", x, SR)
        cfg, _ = _worker_config(
            ["a", "b", "c"], 2, sample_rate=SR, chunk_duration=2.5, random_offset=True,
            crop_policy="teacher", teacher_cache=addon, teacher_weight=0.5,
        )  # fmt: skip
        for name in ("_worker_cfg", "_teacher", "_aux"):
            monkeypatch.setattr(worker, name, getattr(worker, name))
        worker._init_worker(cfg)
        for _ in range(20):
            length = (chunk, int(chunk * SR), stretches) if stretches else None
            chunks = worker._process_file(str(tmp_path / "c" / "clip.wav"), length)
            assert len(chunks) == 2
            for sample, target in chunks:
                assert sample.shape == (int(chunk * SR), 1)
                assert (sample > 0.5).sum() >= min(chunk, 3.0) * SR - 2
                assert target.shape == ((len(stretches), 3) if stretches else (3,))
                if chunk > 1.25:
                    assert target[..., 2].max() == 1.0

    @pytest.mark.parametrize("policy", ["teacher", "energy"])
    @pytest.mark.parametrize("clip_s, part", [(10, 7.0), (40, 0.0), (40, 18.0), (40, 37.0)])
    @pytest.mark.parametrize("chunk, length", [(1.25, None), (2.5, None), (2.5, (1.25, int(1.25 * SR), [0.0]))])
    def test_the_loaded_window_holds_the_part(self, tmp_path, policy, clip_s, part, chunk, length, monkeypatch):
        """Also when the clip is longer than a window of a few chunks, or than ``max_duration``."""
        starts = np.arange(0, clip_s - 2.9, 1.25)
        cache = write(tmp_path / "cache", ["c"], {"clip": (starts, [[1.0]] * len(starts))}, final=True)
        np.savez(cache / "label_parts.npz", sample_id=np.array(["clip"]), start_s=[part], length_s=[3.0])
        (tmp_path / "c").mkdir()
        x = np.random.default_rng(0).uniform(-0.01, 0.01, clip_s * SR).astype(np.float32)
        x[int(part * SR) : int((part + 3) * SR)] += 0.8  # the only call
        x[:: SR // 2] = 0.9  # clicks everywhere, so energy alone does not find it
        sf.write(tmp_path / "c" / "clip.wav", x, SR)
        cfg, _ = _worker_config(
            ["c"], 1, sample_rate=SR, chunk_duration=chunk, max_duration=20, random_offset=True,
            crop_policy=policy, teacher_cache=cache, teacher_weight=0.5,
        )  # fmt: skip
        for name in ("_worker_cfg", "_teacher", "_aux"):
            monkeypatch.setattr(worker, name, getattr(worker, name))
        worker._init_worker(cfg)
        seconds = length[0] if length else chunk
        for _ in range(20):
            ((sample, target),) = worker._process_file(str(tmp_path / "c" / "clip.wav"), length)
            assert target.max() == 1.0
            assert (sample > 0.5).sum() >= min(seconds, 3.0) * SR * 0.99


@pytest.mark.parametrize("length", [None, (5.0, 5 * SR, [0.0, 1.25, 2.5])])
def test_the_teacher_is_read_at_the_position_of_the_chunk_in_the_file(tmp_path, monkeypatch, length):
    """A long recording is loaded from a random offset; the sample values tell where the chunk was cut."""
    seconds = 40
    starts = np.arange(0, seconds - 2.9, 1.25)
    scores = np.linspace(0.05, 0.25, len(starts))[np.random.default_rng(0).permutation(len(starts))]
    cache = write(tmp_path / "cache", ["c", "other"], {"rec": (starts, [[1.0, v] for v in scores])})
    (tmp_path / "c").mkdir()
    ramp = np.arange(1, seconds * SR + 1) / (seconds * SR)
    sf.write(tmp_path / "c" / "rec.wav", ramp, SR, subtype="DOUBLE")
    cfg, _ = _worker_config(
        ["c", "other"], 1, sample_rate=SR, chunk_duration=2.5, random_offset=True, crop_policy="teacher",
        teacher_cache=cache, teacher_weight=1.0, teacher_embeddings=True,
    )  # fmt: skip
    for name in ("_worker_cfg", "_teacher", "_aux"):
        monkeypatch.setattr(worker, name, getattr(worker, name))
    worker._init_worker(cfg)
    np.random.seed(0)
    positions = []
    for _ in range(30):
        ((sample, target, vector, valid),) = worker._process_file(str(tmp_path / "c" / "rec.wav"), length)
        x = sample[:, 0].astype(float)
        start = x[0] * (len(x) - 1) / (x[-1] - x[0]) / SR
        positions.append(start)
        for i, offset in enumerate(length[2] if length else [0.0]):
            row = np.abs(starts + 1.5 - (start + offset + 1.25)).argmin()
            np.testing.assert_allclose(np.atleast_2d(target)[i, 1], scores[row], atol=1e-3)
            assert np.atleast_2d(vector)[i, 0] == 2 * row and np.atleast_1d(valid)[i] == 1
    assert np.ptp(positions) > 20


def test_the_teacher_ranks_the_chunks_at_their_position_in_the_file(tmp_path, monkeypatch):
    seconds, call = 20, 8.75
    starts = np.arange(0, seconds - 2.9, 1.25)
    cache = write(tmp_path / "cache", ["c"], {"rec": (starts, [[0.9 if s == call else 0.1] for s in starts])})
    (tmp_path / "c").mkdir()
    ramp = np.arange(1, seconds * SR + 1) / (seconds * SR)
    sf.write(tmp_path / "c" / "rec.wav", ramp, SR, subtype="DOUBLE")
    cfg, _ = _worker_config(
        ["c"], 1, sample_rate=SR, chunk_duration=2.5, random_offset=True, crop_policy="teacher",
        teacher_cache=cache, teacher_weight=1.0,
    )  # fmt: skip
    for name in ("_worker_cfg", "_teacher", "_aux"):
        monkeypatch.setattr(worker, name, getattr(worker, name))
    worker._init_worker(cfg)
    np.random.seed(0)
    # A random 10 s of the 20 s are loaded, and nearly all of them hold the window with the call.
    targets = [worker._process_file(str(tmp_path / "c" / "rec.wav"))[0][1][0] for _ in range(60)]
    assert np.mean(np.array(targets) > 0.8) > 0.75
