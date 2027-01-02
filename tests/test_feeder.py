"""Tests for the feeder process that assembles training batches in shared memory."""

import os
import random
import time

import numpy as np
import pytest
import soundfile as sf

from birdnet_edge.data.feeder import BatchFeeder, _create_worker_pool, _terminate_worker_pool, chunk_layout
from birdnet_edge.data.generator import _worker_config, load_dataset

SR = 8000
CD = 1.0


def _one_file_per_class(tmp_path, n_classes=6):
    classes = [f"class_{i}" for i in range(n_classes)]
    rng = np.random.default_rng(0)
    paths = []
    for cls in classes:
        (tmp_path / cls).mkdir()
        path = tmp_path / cls / "rec.wav"
        sf.write(str(path), (rng.standard_normal(int(SR * CD)) * 0.3).astype(np.float32), SR)
        paths.append(str(path))
    return paths, classes


def _feeder(paths, classes, batch_size, **overrides):
    worker_cfg, sample_shape = _worker_config(classes, 1, sample_rate=SR, chunk_duration=CD)
    stream_kwargs = dict(
        file_paths=paths,
        worker_cfg=worker_cfg,
        num_workers=2,
        batch_size=batch_size,
        reservoir_high=64,
        reservoir_low=32,
        max_inflight_files=64,
        file_task_timeout_s=0.0,
    )
    stream_kwargs.update(overrides)
    return BatchFeeder(stream_kwargs, chunk_layout(sample_shape, len(classes)), seed=0, batches_ahead=2)


class TestBatchFeeder:
    def test_each_batch_is_one_pass_over_the_files(self, tmp_path):
        paths, classes = _one_file_per_class(tmp_path)
        feeder = _feeder(paths, classes, batch_size=len(paths))
        try:
            for _ in range(5):  # more batches than may be out at once: cells are recycled
                x, y = feeder.next()
                assert x.shape == (len(paths), int(SR * CD), 1)
                np.testing.assert_array_equal(y.sum(axis=0), np.ones(len(classes)))
                np.testing.assert_array_equal(y.sum(axis=1), np.ones(len(paths)))
        finally:
            feeder.close()

    def test_a_lost_folder_stops_the_run(self, tmp_path):
        paths, classes = _one_file_per_class(tmp_path)
        many = [p for p in paths for _ in range(20)]
        os.remove(paths[2])
        feeder = _feeder(many, classes, batch_size=4)
        try:
            with pytest.raises(RuntimeError, match="gave no audio, more than 1%.*class_2/rec.wav"):
                for _ in range(40):
                    feeder.next()
        finally:
            feeder.close()

    def test_a_stalled_file_costs_no_other_file(self, tmp_path):
        """A named pipe never answers: it is given up, and the files behind it in the queue are still trained."""
        (tmp_path / "a").mkdir()
        paths = []
        for i in range(150):
            paths.append(str(tmp_path / "a" / f"{i}.wav"))
            sf.write(paths[-1], np.r_[1.0, (i + 1) / 1000, np.zeros(SR - 2)], SR, subtype="FLOAT")
        os.mkfifo(tmp_path / "a" / "pipe.wav")
        feeder = _feeder(
            [*paths, str(tmp_path / "a" / "pipe.wav")], ["a"], batch_size=10, num_workers=1, file_task_timeout_s=2.0
        )
        control: dict = {}
        try:
            seen = [round(float(v) * 1000) for _ in range(15) for v in feeder.next(control)[0][:, 1, 0]]
            assert sorted(seen) == list(range(1, 151))
            assert control["stalled_files"] == (1, [str(tmp_path / "a" / "pipe.wav")])
            assert control["failed_files"][0] == 1
        finally:
            feeder.close()

    def test_close_stops_the_process_and_frees_shared_memory(self, tmp_path):
        paths, classes = _one_file_per_class(tmp_path)
        feeder = _feeder(paths, classes, batch_size=4)
        feeder.next()
        name = feeder.shm.name
        assert os.path.exists(f"/dev/shm/{name}")
        feeder.close()
        feeder.close()  # idempotent
        assert not feeder.proc.is_alive()
        assert not os.path.exists(f"/dev/shm/{name}")

    def test_feeder_errors_reach_the_trainer(self, tmp_path):
        paths, classes = _one_file_per_class(tmp_path)
        feeder = _feeder(paths, classes, batch_size=4, file_task_timeout_s="broken")  # breaks the stream
        try:
            with pytest.raises(RuntimeError, match="feeder process failed"):
                feeder.next()
        finally:
            feeder.close()

    def test_a_killed_feeder_raises_instead_of_hanging(self, tmp_path):
        paths, classes = _one_file_per_class(tmp_path)
        feeder = _feeder(paths, classes, batch_size=4)
        try:
            feeder.next()
            feeder.proc.kill()
            feeder.proc.join(5)
            with pytest.raises(RuntimeError, match="exited"):
                for _ in range(10):  # slots already filled are still delivered
                    feeder.next()
        finally:
            feeder.close()

    def test_batches_queued_before_a_kill_are_delivered(self, tmp_path):
        # Deterministic version of the race above: wait until the feeder has queued batches,
        # then kill it. Returning a slot to the dead feeder must not raise BrokenPipeError.
        paths, classes = _one_file_per_class(tmp_path)
        feeder = _feeder(paths, classes, batch_size=4)
        try:
            feeder.next()
            deadline = time.monotonic() + 30
            while not feeder.ready.poll() and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(1.0)  # let the feeder fill its remaining slots
            assert feeder.ready.poll(), "the feeder queued no batch to test with"
            feeder.proc.kill()
            feeder.proc.join(5)
            delivered = 0
            with pytest.raises(RuntimeError, match="exited"):
                for _ in range(50):
                    feeder.next()
                    delivered += 1
            assert delivered >= 1
        finally:
            feeder.close()

    def test_failed_files_reach_the_control_dict(self, tmp_path):
        paths, classes = _one_file_per_class(tmp_path)
        bad = tmp_path / "class_0" / "broken.wav"
        bad.write_bytes(b"not audio")
        many = [p for p in paths for _ in range(20)]
        feeder = _feeder([str(bad), *many], classes, batch_size=len(many))  # 1 of 121 is below the limit
        control = {"max_inflight_files": 40}
        try:
            for _ in range(4):
                feeder.next(control)
            count, last = control["failed_files"]
            assert count >= 3 and set(last) == {str(bad)}  # once per pass
            assert feeder.inflight.value == 40
        finally:
            feeder.close()


def _numbered_files(tmp_path):
    """40 files of a large class and 8 of a small one; the second sample of each holds its number, from 1."""
    paths = []
    for cls, n in (("large", 40), ("small", 8)):
        (tmp_path / cls).mkdir()
        for i in range(n):
            paths.append(str(tmp_path / cls / f"{i}.wav"))
            sf.write(paths[-1], np.r_[1.0, len(paths) / 1000, np.zeros(SR - 2)], SR, subtype="FLOAT")
    return paths


def _batches(paths, n, **kwargs):
    kwargs = {"num_workers": 0, "sample_rate": SR, "chunk_duration": CD, "mixup_alpha": 0.0, "seed": 7, **kwargs}
    return [x.numpy() for x, _ in load_dataset(paths, ["large", "small"], batch_size=4, **kwargs).take(n)]


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("cap", [0, 8])
def test_a_resumed_run_draws_the_files_of_an_uninterrupted_one(tmp_path, workers, cap):
    paths = _numbered_files(tmp_path)
    size = (16 if cap else 48) // 4  # batches per pass

    def passes(n, **kwargs):
        numbers = [round(float(v) * 1000) for x in _batches(paths, n, **kwargs) for v in x[:, 1, 0]]
        return [sorted(numbers[i : i + 4 * size]) for i in range(0, len(numbers), 4 * size)]

    kwargs = {"num_workers": workers, "class_draw": {"cap": cap} if cap else None}
    whole = passes(6 * size, **kwargs)
    assert set(sum(whole[:5], [])) == set(range(1, 49))
    assert passes(4 * size, start_batch=2 * size, **kwargs) == whole[2:]
    (half,) = passes(size // 2, start_batch=size + size // 2, **kwargs)
    assert set(half) < set(whole[1])


def test_a_resumed_run_with_input_lengths_draws_the_same_files(tmp_path, monkeypatch):
    from birdnet_edge.data import feeder
    from birdnet_edge.training.input_lengths import InputLength

    paths = _numbered_files(tmp_path)
    process, drawn = feeder._process_length_into, []
    monkeypatch.setattr(feeder, "_process_length_into", lambda path, *a: (drawn.append(path), process(path, *a))[1])
    lengths = [InputLength(0.5, SR // 2, 0.5, [0.0]), InputLength(1.0, SR, 0.5, [0.0])]
    orders = []
    for start, n in ((0, 48), (22, 20)):
        drawn.clear()
        shapes = [
            x.shape[1] for x in _batches(paths, n, input_lengths=lengths, class_draw={"cap": 8}, start_batch=start)
        ]
        assert set(shapes) == {SR // 2, SR}
        orders.append(list(drawn))
    assert orders[1][:80] == orders[0][4 * 22 :][:80]


@pytest.mark.parametrize("lengths", [False, True])
def test_two_loaders_in_one_process_keep_their_own_settings(tmp_path, lengths):
    """Without workers, training goes on with its own files, chunk length and arena while validation runs."""
    from birdnet_edge.training.input_lengths import InputLength

    paths = _numbered_files(tmp_path)
    options = {"batch_size": 4, "num_workers": 0, "sample_rate": SR, "mixup_alpha": 0.0, "seed": 7}
    more = {"class_draw": {"cap": 8}}  # 4 batches per pass, each pass with other files of the large class
    if lengths:
        more["input_lengths"] = [InputLength(1.0, SR, 1.0, [0.0])]

    def files(validate):
        random.seed(0)
        training = iter(load_dataset(paths, ["large", "small"], chunk_duration=CD, **more, **options))
        numbers = []
        for step in range(20):
            x, y = next(training)
            assert x.shape == (4, SR, 1)
            numbers.append([round(float(v) * 1000) for v in x[:, 1, 0]])
            np.testing.assert_array_equal(y.numpy().argmax(axis=1), np.array(numbers[-1]) > 40)
            if validate and step % 4 == 3:
                validation = load_dataset(paths, ["small", "large", "other"], chunk_duration=CD / 2, **options)
                for x, y in validation.take(4):
                    assert x.shape == (4, SR // 2, 1) and y.shape == (4, 3)
        return np.array(numbers).reshape(5, -1)

    alone, beside = files(validate=False), files(validate=True)
    if not lengths:  # the order within a pass depends on when validation draws from the shared random state
        alone, beside = np.sort(alone, axis=1), np.sort(beside, axis=1)
        assert set(alone.ravel()) == set(range(1, 49))
    np.testing.assert_array_equal(beside, alone)


def _first_draw(_):
    time.sleep(0.05)
    return os.getpid(), float(np.random.uniform())


def test_every_worker_draws_its_own_random_numbers():
    def first_draws(seed):
        random.seed(seed)
        pool = _create_worker_pool(3, {"classes": ["a"]})
        try:
            draws = {}
            for pid, value in pool.map(_first_draw, range(12), chunksize=1):
                draws.setdefault(pid, value)
            return set(draws.values())
        finally:
            _terminate_worker_pool(pool)

    first = first_draws(1)
    assert len(first) == 3
    assert first != first_draws(2)


def test_load_dataset_matches_in_process_batches(tmp_path):
    """The feeder path delivers the same batch structure and label contract as the serial one."""
    paths, classes = _one_file_per_class(tmp_path)
    common = dict(
        batch_size=len(paths),
        sample_rate=SR,
        chunk_duration=CD,
        mixup_alpha=0.0,
        mixup_probability=0.0,
    )
    for workers in (0, 2):
        it = iter(load_dataset(paths, classes, num_workers=workers, **common))
        for _ in range(3):
            x, y = next(it)
            assert x.shape == (len(paths), int(SR * CD), 1)
            np.testing.assert_array_equal(y.numpy().sum(axis=0), np.ones(len(classes)))
        del it


_HANGUP_CHILD = """
import os, sys, time
import numpy as np, soundfile as sf
from birdnet_edge.data.feeder import BatchFeeder, chunk_layout
from birdnet_edge.data.generator import _worker_config

if __name__ == "__main__":
    root = sys.argv[1] + "/audio/a"
    os.makedirs(root)
    paths = []
    for i in range(4):
        path = f"{root}/c{i}.wav"
        sf.write(path, np.random.default_rng(i).standard_normal(8000).astype(np.float32) * 0.3, 8000)
        paths.append(path)
    classes = ["a"]
    cfg, shape = _worker_config(classes, 1, sample_rate=8000, chunk_duration=1.0)
    kw = dict(file_paths=paths, worker_cfg=cfg, num_workers=2, batch_size=2, reservoir_high=8, reservoir_low=4,
              max_inflight_files=32, file_task_timeout_s=0.0)
    feeder = BatchFeeder(kw, chunk_layout(shape, 1), seed=0)
    feeder.next()
    print(feeder.shm.name, flush=True)
    time.sleep(60)
"""


def test_a_hang_up_does_not_leak_the_arena(tmp_path):
    """A closing screen hangs up trainer, feeder and resource tracker at once; the arena must still go."""
    import select
    import signal
    import subprocess
    import sys
    import time

    script = tmp_path / "child.py"
    script.write_text(_HANGUP_CHILD)
    child = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    try:
        ready, _, _ = select.select([child.stdout], [], [], 180)
        assert ready, "the child never produced a batch"
        name = child.stdout.readline().strip()
        assert name and os.path.exists(f"/dev/shm/{name}")
        os.killpg(child.pid, signal.SIGHUP)
        deadline = time.monotonic() + 30
        while os.path.exists(f"/dev/shm/{name}") and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not os.path.exists(f"/dev/shm/{name}")
    finally:
        child.kill()
        child.wait()
