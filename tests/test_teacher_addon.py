"""Tests for a teacher cache that extends another one, chunks longer than its window, and clips with a labeled part."""

import json

import numpy as np
import pytest
import soundfile as sf

from birdnet_stm32.data import worker
from birdnet_stm32.data.generator import _worker_config
from birdnet_stm32.data.teacher import MASKED, TeacherTargets, labeled_starts, merge_rows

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


class TestLongChunks:
    def test_unknown_and_absent_is_unknown_and_present_wins(self):
        rows = np.array([[MASKED, MASKED, 0.0, 0.01], [0.0, 1.0, 0.4, 0.0]], np.float32)
        np.testing.assert_allclose(merge_rows(rows), [MASKED, 1.0, 0.4, 0.01])

    def test_windows_that_are_not_finite_are_left_out(self):
        assert merge_rows(np.array([[np.nan, 0.0]])) is None
        np.testing.assert_allclose(merge_rows(np.array([[np.nan, 0.9], [0.1, 0.2]])), [0.1, 0.2])

    def test_a_long_chunk_takes_all_windows_inside(self, addon):
        t = TeacherTargets(addon, ["a", "b", "c"], embeddings=True)
        np.testing.assert_allclose(t.lookup("clip", 0.0, 10.0), [0, MASKED, 1])
        np.testing.assert_allclose(t.lookup("clip", 5.0, 5.0), [0, 0, 0])  # windows at 5.0, 6.25 and 7.5
        np.testing.assert_allclose(t.embedding("clip", 0.0, 10.0), [6, 7])  # the mean of all seven

    @pytest.mark.parametrize("length", [5.0, 7.0, 10.0])
    def test_a_long_chunk_is_covered_to_a_quarter_second(self, addon, length):
        t = TeacherTargets(addon, ["a", "b", "c"])
        for start in np.linspace(0, 10 - length, 21):
            _, rows = t._rows("clip", start, length)
            s = [GRID[r] for r in rows]
            assert min(s) <= start + 0.2501 and max(s) + 3 >= start + length - 0.2501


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

    @pytest.mark.parametrize("chunk", [2.5, 5.0])
    def test_worker_draws_on_the_part(self, addon, tmp_path, chunk, monkeypatch):
        (tmp_path / "c").mkdir()
        x = np.full(10 * SR, 0.1, np.float32)
        x[int(3.75 * SR) : int(6.75 * SR)] = 0.8  # only the labeled part is loud
        sf.write(tmp_path / "c" / "clip.wav", x, SR)
        cfg, _ = _worker_config(
            ["a", "b", "c"], "raw", 256, 64, 2, sample_rate=SR, chunk_duration=chunk, random_offset=True,
            crop_policy="teacher", teacher_cache=addon, teacher_weight=0.5,
        )  # fmt: skip
        for name in ("_worker_cfg", "_teacher", "_aux"):
            monkeypatch.setattr(worker, name, getattr(worker, name))
        worker._init_worker(cfg)
        for _ in range(20):
            chunks = worker._process_file(str(tmp_path / "c" / "clip.wav"))
            assert len(chunks) == 2
            for sample, target in chunks:
                assert sample.shape == (int(chunk * SR), 1)
                assert (sample > 0.5).sum() >= min(chunk, 3.0) * SR - 2
                assert target[2] == 1.0
