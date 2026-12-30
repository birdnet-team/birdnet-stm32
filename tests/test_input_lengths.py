"""Tests for training on several input lengths: the network, the loader and the options."""

import json
import random
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for model tests")

from test_builder import tiny_model

from birdnet_edge.data.feeder import LengthPlan
from birdnet_edge.data.generator import load_dataset, mixup_batch
from birdnet_edge.models.any_length import MapGeometry, StretchPooling, any_length_network, stretch_frames
from birdnet_edge.training.input_lengths import (
    InputLength,
    InputLengthModel,
    parse_input_lengths,
    plan_input_lengths,
)
from birdnet_edge.training.masked_loss import masked_bce

SR = 8000
CLASSES = ["bird", "call", "unknown"]
LENGTHS = "1.25:0.2,2.5:0.3,3:0.2,5:0.2,10:0.1"


def model_at(chunk_duration=2.5, spec_width=128, rate=SR, **kwargs):
    """A tiny model with a hop of 150 samples at 8 kHz: 128 frames fill 2.5 s, 160 frames 3 s.

    Untrained, it gives 0.5 for every input. Its batch norm statistics are therefore those of its own activations and
    its final layer is scaled up, so that its scores differ between inputs and stretches.
    """
    m = tiny_model(sample_rate=rate, chunk_duration=chunk_duration, spec_width=spec_width, **kwargs)
    for layer in m.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.momentum = 0.0
    for _ in range(2 * len(m.layers)):
        m(audio(chunk_duration, 8, seed=1, rate=rate), training=True)
    for layer in m.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.momentum = 0.99
    head = m.get_layer("pred")
    spread = np.std(
        tf.keras.Model(m.inputs, m.get_layer("gap").output)(audio(chunk_duration, 8, rate=rate)), axis=0
    ).mean()
    head.kernel.assign(head.kernel / spread)
    return m


def assert_varied(scores):
    """The scores differ from row to row, so a comparison with them can fail."""
    ordered = np.sort(np.asarray(scores).reshape(-1, np.shape(scores)[-1]), axis=0)
    assert np.diff(ordered, axis=0).max(axis=1).min() > 1e-3 and np.std(ordered, axis=0).min() > 0.02


@pytest.fixture(scope="module")
def model():
    tf.keras.utils.set_random_seed(0)
    return model_at()


def audio(seconds, n=3, seed=0, rate=SR):
    """Noise in bursts of random loudness and color, peak-normalized."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, int(seconds * rate)))
    burst = rng.uniform(0, 1, (n, x.shape[1] // 2000 + 1)) ** 4
    x *= np.repeat(burst, 2000, axis=1)[:, : x.shape[1]]
    x += np.sin(np.cumsum(np.repeat(rng.uniform(0.2, 2.5, burst.shape), 2000, axis=1), axis=1))[:, : x.shape[1]] * 0.3
    x = x[:, :, None].astype(np.float32)
    return x / np.abs(x).max(axis=1, keepdims=True)


class TestParse:
    def test_pairs(self):
        assert parse_input_lengths("1.25:0.1,2.5:0.9") == [(1.25, 0.1), (2.5, 0.9)]

    @pytest.mark.parametrize("spec", ["2.5", "2.5:0.5", "2.5:0.5,2.5:0.5", "0:0.5,2:0.5", "2:-1,3:2", "a:1", ""])
    def test_errors(self, spec):
        with pytest.raises(ValueError):
            parse_input_lengths(spec)


class TestNetwork:
    def test_equals_the_model_at_the_chunk_length(self, model):
        scores, embedding = any_length_network(model)(audio(2.5), training=False)
        assert_varied(scores)
        pooled = tf.keras.Model(model.inputs, model.get_layer("gap").output)
        np.testing.assert_allclose(scores, model(audio(2.5), training=False), atol=1e-6)
        np.testing.assert_allclose(embedding, pooled(audio(2.5), training=False), atol=1e-6)

    def test_equals_a_fixed_model_at_3_s(self, model):
        fixed = model_at(3, 160)
        assert fixed.get_layer("audio_frontend").geom.hop == model.get_layer("audio_frontend").geom.hop
        fixed.set_weights(model.get_weights())
        scores, _ = any_length_network(model)(audio(3), training=False)
        assert_varied(scores)
        np.testing.assert_allclose(scores, fixed(audio(3), training=False), atol=1e-6)

    @pytest.mark.parametrize("seconds", [5, 7, 10])
    def test_scores_every_stretch_of_a_long_input(self, model, seconds):
        geometry, x = MapGeometry.of(model), audio(seconds)
        network = any_length_network(model)
        width = geometry.frames(x.shape[1])
        last = width - geometry.stretch
        first = [f for f in range(0, last, geometry.step) if f == 0 or last - f >= 4] + [last]
        assert len(geometry.stretch_starts(x.shape[1])) == len(first)
        # The feature map from the shared layers, pooled by hand.
        feature_map = tf.keras.Model(network.inputs, network.get_layer("stretch_pooling").input)(x, training=False)
        head = model.get_layer("pred")
        want = np.stack(
            [head(tf.reduce_mean(feature_map[:, :, f : f + geometry.stretch], axis=[1, 2])) for f in first], 1
        )
        scores, embedding = network(x, training=False)
        assert_varied(want)
        np.testing.assert_allclose(scores, want.reshape(-1, 3), atol=1e-6)
        assert embedding.shape == (len(x) * len(first), 32)

    def test_starts_are_the_audio_of_the_stretches(self):
        """A stretch of a long input scores about like the chunk cut there (the borders of the convolutions differ)."""
        tf.keras.utils.set_random_seed(0)
        model = tiny_model(sample_rate=SR, chunk_duration=2.5, spec_width=128)  # linear in its input, near enough
        t = np.arange(10 * SR) / SR
        x = np.where((t > 6) & (t < 6.4), np.sin(2 * np.pi * 900 * t), 1e-3 * np.sin(2 * np.pi * 300 * t))
        geometry = MapGeometry.of(model)
        network = any_length_network(model)
        pooled = tf.keras.Model(model.inputs, model.get_layer("gap").output)
        starts = geometry.stretch_starts(len(x))
        assert starts[0] == 0.0 and starts[-1] == pytest.approx(7.5, abs=0.1)
        assert np.diff(starts[:-1]) == pytest.approx(1.2, abs=0.1)
        quiet = np.asarray(pooled(x[None, : int(2.5 * SR), None].astype(np.float32), training=False))[0]
        rows = np.asarray(network(x[None, :, None].astype(np.float32), training=False)[1])
        loud = np.abs(rows - quiet).max(axis=1) > 0.1 * np.abs(rows - quiet).max()
        overlap = [min(s + 2.5, 6.4) - max(s, 6.0) for s in starts]
        assert all(is_loud for is_loud, o in zip(loud, overlap, strict=True) if o > 0.3)
        assert not any(is_loud for is_loud, o in zip(loud, overlap, strict=True) if o < -0.3)
        assert 0 < sum(o > 0.3 for o in overlap) < sum(o < -0.3 for o in overlap) + 2

    def test_up_to_3_s_one_mean(self, model):
        geometry = MapGeometry.of(model)
        assert [len(geometry.stretch_starts(int(s * SR))) for s in (1.25, 2, 2.5, 3)] == [1, 1, 1, 1]
        assert len(geometry.stretch_starts(4 * SR)) > 1

    @pytest.mark.parametrize(
        "width, first",
        [
            (7, [0]), (14, [0]), (17, [0]), (18, [0, 4]), (28, [0, 7, 14]), (29, [0, 7, 15]), (31, [0, 7, 17]),
            (32, [0, 7, 14, 18]), (37, [0, 7, 14, 23]), (40, [0, 7, 14, 21, 26]), (58, [0, 7, 14, 21, 28, 35, 44]),
        ],
    )  # fmt: skip
    def test_the_last_stretch_replaces_one_that_starts_close_to_it(self, width, first):
        """The feature map of the released design: 14 frames per chunk, one mean up to 17."""
        starts, size = stretch_frames(width, 14, 7, 17)
        assert starts.numpy().tolist() == first and int(size) == (14 if len(first) > 1 else width)
        pooled = StretchPooling(14, 7, 17)(tf.reshape(tf.range(float(width)), [1, 1, width, 1]))
        np.testing.assert_allclose(pooled[:, 0], [f + (int(size) - 1) / 2 for f in first], rtol=1e-6)

    def test_the_saved_model_keeps_its_length(self, tmp_path):
        from birdnet_edge.models.runners import load_keras_model

        tf.keras.utils.set_random_seed(1)
        m = model_at()
        any_length_network(m)
        m.save(tmp_path / "m.keras")
        loaded = load_keras_model(str(tmp_path / "m.keras"))
        assert loaded.input_shape == (None, int(2.5 * SR), 1)
        assert_varied(m(audio(2.5), training=False))
        np.testing.assert_allclose(loaded(audio(2.5), training=False), m(audio(2.5), training=False), atol=1e-6)

    def test_frames_that_do_not_fill_the_chunk_are_refused(self):
        with pytest.raises(ValueError, match="do not fill a chunk"):
            any_length_network(tiny_model(sample_rate=SR, chunk_duration=2.5, spec_width=100))


# --- loader ---------------------------------------------------------------------------------------------------------

GRID = np.arange(0, 27.1, 1.25)  # teacher windows of a 30 s recording
CALL = (14.0, 15.0)


def recording(root, name="bird", seconds=30.0, sid="rec"):
    """A recording whose samples grow linearly with time, so that a chunk tells where it was cut."""
    (root / name).mkdir(parents=True, exist_ok=True)
    n = int(seconds * SR)
    sf.write(root / name / f"{sid}.wav", (np.arange(1, n + 1) / n).astype(np.float32), SR, subtype="FLOAT")
    return str(root / name / f"{sid}.wav")


def start_of(chunk):
    """The first sample of a chunk of :func:`recording`, in seconds."""
    first, last = float(chunk[0, 0]), float(chunk[-1, 0])
    return (first * (len(chunk) - 1) / (last - first) - 1) / SR


@pytest.fixture
def cache(tmp_path):
    """Final targets: 'call' is present in the windows that hold it, 'unknown' is masked in the last ones."""
    rows = np.zeros((len(GRID), 3), np.float16)
    rows[:, 1] = (CALL[1] > GRID) & (CALL[0] < GRID + 3)
    rows[GRID >= 20, 2] = -1
    root = tmp_path / "cache"
    root.mkdir()
    np.save(root / "mapped.npy", rows)
    np.save(root / "starts.npy", GRID.astype(np.float32))
    np.save(root / "emb.npy", np.stack([np.arange(len(GRID)), np.ones(len(GRID))], 1).astype(np.float16))
    np.save(root / "final.npy", np.ones(len(GRID), bool))
    np.savez(root / "index.npz", sample_id=np.array(["rec"]), row_offset=[0], n_windows=[len(GRID)])
    meta = {"classes": CLASSES, "teacher_mask": [True] * 3, "teacher_window_s": 3.0}
    (root / "meta.json").write_text(json.dumps(meta))
    return root


def dataset(paths, classes, lengths, batch_size=2, num_workers=0, **kwargs):
    kwargs = {"mixup_alpha": 0.0, "sample_rate": SR, "chunk_duration": 2.5, "random_offset": True, **kwargs}
    return load_dataset(paths, classes, batch_size=batch_size, num_workers=num_workers, input_lengths=lengths, **kwargs)


class TestLoader:
    def test_every_stretch_has_the_target_of_its_position(self, model, tmp_path, cache):
        lengths = plan_input_lengths(parse_input_lengths(LENGTHS), model)
        np.random.seed(0), random.seed(0)
        ds = dataset(
            [recording(tmp_path)], CLASSES, lengths, teacher_cache=cache, teacher_weight=0.5, teacher_embeddings=True,
            crop_policy="energy",
        )  # fmt: skip
        by_samples = {p.samples: p for p in lengths}
        seen, positions, checked = set(), set(), {"call": 0, "none": 0, "masked": 0}
        for x, (y, emb, valid) in ds.take(120):
            length = by_samples[x.shape[1]]
            n, s = len(x), len(length.starts)
            assert y.shape == (n * s, 3) and emb.shape == (n * s, 2) and valid.shape == (n * s,)
            seen.add(length.seconds)
            for i in range(n):
                start = start_of(x[i].numpy())
                positions.add(round(start, 2))
                for j, offset in enumerate(length.starts):
                    row = y[i * s + j].numpy()
                    span = 2.5 if s > 1 else length.seconds
                    begin = start + offset
                    nearest = np.abs(GRID + 1.5 - (begin + span / 2)).argmin()
                    assert emb[i * s + j, 0] == nearest and valid[i * s + j] == 1
                    if begin < CALL[0] - 0.1 and begin + span > CALL[1] + 0.1:  # holds the whole call
                        assert row[1] == 1.0
                        checked["call"] += 1
                    if begin > CALL[1] + 1.1 or begin + span < CALL[0] - 1.1:  # well clear of it
                        assert row[1] == 0.0
                        checked["none"] += 1
                    if begin + span / 2 > 22.2:
                        assert row[2] == -1.0
                        checked["masked"] += 1
                    elif begin + span / 2 < 20.8:
                        assert row[2] == 0.0
        assert seen == {1.25, 2.5, 3.0, 5.0, 10.0}
        assert len(positions) > 50 and min(checked.values()) > 10

    @pytest.mark.parametrize("seconds", [2.5, 10.0])
    def test_the_label_counts_where_the_teacher_hears_it_best(self, model, tmp_path, cache, seconds):
        """Call at 14 to 15 s and a weaker one at 20 s: one stretch has the label, the others the teacher's score."""
        lengths = plan_input_lengths([(seconds, 1.0)], model)
        rows = np.zeros((len(GRID), 3), np.float16)
        rows[:, 0] = np.where((GRID < 15) & (GRID + 3 > 14), 0.9, np.where((GRID < 21) & (GRID + 3 > 20), 0.4, 0.05))
        rows[:, 2] = 0.05  # named by the sidecar, never heard
        np.save(cache / "mapped.npy", rows)
        np.save(cache / "final.npy", np.zeros(len(GRID), bool))
        meta = json.loads((cache / "meta.json").read_text())
        (cache / "meta.json").write_text(json.dumps({**meta, "teacher_mask": [True, False, True]}))
        ds = dataset(
            [recording(tmp_path)], CLASSES, lengths, teacher_cache=cache, teacher_weight=0.5, teacher_embeddings=True,
            teacher_background=True, crop_policy="energy", label_sidecar={"rec": ((1, 2), ())},
        )  # fmt: skip
        n, held = len(lengths[0].starts), 0
        for _, (y, emb, _) in ds.take(60):
            y, heard = y.numpy().reshape(2, n, 3), emb.numpy()[:, 0].reshape(2, n).astype(int)
            for target, windows in zip(y, heard, strict=True):
                scores = rows[windows, 0].astype(np.float32)
                best = int(np.argmax(scores))
                want = np.where(scores >= 0.8, 1.0, np.where(scores >= 0.3, scores, 0.5 * scores))
                want[best] = 0.5 + 0.5 * scores[best]
                np.testing.assert_allclose(target[:, 0], want, atol=1e-6)
                np.testing.assert_array_equal(target[:, 1], 1.0)  # the teacher does not know this one
                np.testing.assert_allclose(target[:, 2], [0.525] + [0.025] * (n - 1), atol=1e-4)
                held += scores.max() > 0.8
        assert held > 10

    def test_a_stretch_without_a_teacher_window_is_masked(self, model, tmp_path, cache):
        lengths = plan_input_lengths([(10.0, 1.0)], model)
        meta = json.loads((cache / "meta.json").read_text())
        (cache / "meta.json").write_text(json.dumps({**meta, "teacher_mask": [True, False, True]}))
        ds = dataset(
            [recording(tmp_path, seconds=60.0)], CLASSES, lengths, teacher_cache=cache, teacher_weight=0.5,
            teacher_embeddings=True, crop_policy="energy",
        )  # fmt: skip
        found = 0
        for x, (y, _emb, valid) in ds.take(20):
            for i in range(len(x)):
                for j, offset in enumerate(lengths[0].starts):
                    if start_of(x[i].numpy()) + offset > 31:
                        k = i * len(lengths[0].starts) + j
                        np.testing.assert_array_equal(y[k], [-1, 0, -1])
                        assert valid[k] == 0
                        found += 1
        assert found

    @pytest.mark.parametrize("name, want", [("noise", [0, 0, 0]), ("bird", [1, 0, 0])])
    def test_a_recording_out_of_the_cache_keeps_its_label(self, model, tmp_path, cache, name, want):
        lengths = plan_input_lengths([(2.5, 0.5), (10.0, 0.5)], model)
        ds = dataset(
            [recording(tmp_path, name, sid="other")], CLASSES, lengths, teacher_cache=cache, teacher_weight=0.5,
            teacher_embeddings=True, teacher_background=True, crop_policy="teacher",
        )  # fmt: skip
        rows = set()
        for x, (y, _emb, valid) in ds.take(20):
            np.testing.assert_array_equal(y, np.tile(want, (len(y), 1)))
            assert not valid.numpy().any()
            rows.add(len(y) // len(x))
        assert rows == {len(p.starts) for p in lengths}

    def test_mixup_mixes_every_stretch_on_its_own(self):
        labels = np.zeros((6, 4, 5), np.float32)
        for i in range(5):
            labels[i, i % 4, i] = 1.0  # class i sounds in stretch i % 4 of sample i only
        labels[:, 2, 4] = -1.0  # unknown in stretch 2 of every sample
        samples = np.eye(6, dtype=np.float32)[:, :, None]
        for seed in range(20):
            tf.random.set_seed(seed)
            x, y, mixed = mixup_batch(tf.constant(samples), tf.constant(labels), alpha=1.0, probability=1.0)
            x, y = x.numpy()[:, :, 0], y.numpy()
            assert mixed.numpy().all()
            for i in range(6):
                sources = np.flatnonzero(x[i] > 1e-6)
                want = labels[sources].max(axis=0)
                np.testing.assert_array_equal(y[i, [0, 1, 3]], want[[0, 1, 3]])
                np.testing.assert_array_equal(y[i, 2, 4], -1.0)
        labels[0, 2, 4] = 1.0  # present in one source: known in its mixes
        _, y, _ = mixup_batch(tf.constant(samples), tf.constant(labels), alpha=1.0, probability=1.0)
        assert y.numpy()[0, 2, 4] == 1.0

    def test_cooccurrence_reads_the_label_anywhere_in_the_sample(self):
        labels = np.zeros((4, 3, 2), np.float32)
        labels[:2, 0, 0] = labels[2:, 2, 1] = 1.0
        x, _, _ = mixup_batch(tf.eye(4), tf.constant(labels), 1.0, 1.0, cooccurrence=tf.eye(2))
        assert np.abs(x.numpy()[:2, 2:]).max() == 0 and np.abs(x.numpy()[2:, :2]).max() == 0

    def test_mixed_batches_drop_the_embedding_of_every_stretch(self, model, tmp_path, cache):
        lengths = plan_input_lengths([(5.0, 1.0)], model)
        ds = dataset(
            [recording(tmp_path)], CLASSES, lengths, teacher_cache=cache, teacher_weight=0.5, teacher_embeddings=True,
            crop_policy="energy", batch_size=4, mixup_alpha=0.2, mixup_probability=0.5,
        )  # fmt: skip
        for _, (_, _, valid) in ds.take(3):
            rows = valid.numpy().reshape(4, -1)
            assert sorted(rows.sum(axis=1)) == [0, 0, rows.shape[1], rows.shape[1]]

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_short_recordings_go_to_short_batches(self, model, tmp_path, num_workers):
        """No padding, one length per batch, and the classes keep their shares."""
        paths = [recording(tmp_path, "short", 2.0, f"s{i}") for i in range(8)]
        paths += [recording(tmp_path, "long", 6.0, f"l{i}") for i in range(8)]
        lengths = plan_input_lengths([(2.0, 0.7), (5.0, 0.3)], model)
        random.seed(0)
        batches = list(dataset(paths, ["short", "long"], lengths, 4, num_workers).take(100))
        counts, used = np.zeros(2), []
        for x, y in batches:
            s = len(y) // len(x)
            y = y.numpy().reshape(len(x), s, 2)[:, 0]
            counts += y.sum(axis=0)
            used.append(x.shape[1] / SR)
            assert (x.numpy()[:, -1, 0] > 0.99).all()  # the ramp rises to the end: nothing was padded
            if used[-1] == 5.0:
                assert y[:, 0].sum() == 0
        assert 0.15 < np.mean(np.array(used) == 5.0) < 0.45
        assert counts / counts.sum() == pytest.approx([0.5, 0.5], abs=0.04)

    def test_the_lengths_repeat_with_the_seed(self, model, tmp_path):
        paths = [recording(tmp_path, seconds=12.0, sid=f"r{i}") for i in range(4)]
        lengths = plan_input_lengths(parse_input_lengths(LENGTHS), model)

        def run(seed, num_workers):
            random.seed(seed)
            return [x.shape[1] for x, _ in dataset(paths, ["bird"], lengths, 2, num_workers).take(30)]

        assert run(1, 0) == run(1, 0) != run(2, 0)
        assert run(1, 2) == run(1, 2)

    def test_a_recording_too_short_for_every_length_is_replaced_from_its_class(self, model, tmp_path):
        paths = [recording(tmp_path, "a", 1.0, "tiny"), recording(tmp_path, "a", 4.0, "a")]
        paths += [recording(tmp_path, "b", 4.0, f"b{i}") for i in range(2)]
        lengths = plan_input_lengths([(2.0, 0.5), (3.0, 0.5)], model)
        random.seed(0)
        counts = sum(y.numpy().sum(axis=0) for _, y in dataset(paths, ["a", "b"], lengths, 2).take(100))
        assert counts / counts.sum() == pytest.approx([0.5, 0.5], abs=0.1)

    def test_a_length_no_recording_has_is_an_error(self, model, tmp_path):
        lengths = plan_input_lengths([(2.0, 0.5), (5.0, 0.5)], model)
        ds = dataset([recording(tmp_path, seconds=3.0)], CLASSES, lengths)
        with pytest.raises(Exception, match="long enough for an input length of 5 s"):
            list(ds.take(50))


class TestLengthPlan:
    def test_shares_and_order(self):
        plan = LengthPlan([0.75, 0.25], 4, 5, random.Random(0))
        used = []
        for cell in range(8000):
            order = plan.order()
            while order is None:
                used.append(plan.batches[0])
                assert len(plan.next_batch()) == 4
                order = plan.order()
            assert sorted(order) == [0, 1]
            plan.submitted(order[0], 1)
            assert plan.arrived(order[0], order[0], 1, [cell])
        assert np.mean(used) == pytest.approx(0.25, abs=0.03)
        assert plan.buffered() <= 5 * 4

    def test_chunks_without_a_planned_batch_wait_up_to_a_limit(self):
        plan = LengthPlan([0.001, 0.999], 2, 2, random.Random(0))
        assert plan.batches.count(0) == 0
        taken = []
        for cell in range(8):
            plan.submitted(1, 1)
            taken.append(plan.arrived(1, 0, 1, [cell]))
        assert taken == [True] * 4 + [False] * 4
        assert plan.buffered() == 4 and plan.pending == [0, 0]


# --- training -------------------------------------------------------------------------------------------------------


class TestTraining:
    @pytest.mark.parametrize("embeddings", [False, True])
    def test_fit_traces_one_graph_for_all_lengths(self, tmp_path, cache, embeddings):
        from birdnet_edge.training.embedding_distillation import EmbeddingDistilledModel

        tf.keras.utils.set_random_seed(0)
        student = model_at()
        network = any_length_network(student)
        lengths = plan_input_lengths(parse_input_lengths(LENGTHS), student)
        kwargs = dict(teacher_cache=cache, teacher_weight=0.5, teacher_embeddings=embeddings, crop_policy="teacher")
        ds = dataset([recording(tmp_path)], CLASSES, lengths, mixup_alpha=0.2, mixup_probability=0.5, **kwargs)
        wrapped = (
            EmbeddingDistilledModel(student, 2, 0.1, network=network)
            if embeddings
            else InputLengthModel(student, network)
        )
        traces = []
        step = wrapped.train_step
        wrapped.train_step = lambda data: (traces.append(1), step(data))[1]
        wrapped.compile(optimizer="adam", loss=masked_bce)
        before = student.get_layer("pred").kernel.numpy().copy()
        wrapped.fit(ds, epochs=1, steps_per_epoch=1, verbose=0)
        after_one_step = len(traces)
        history = wrapped.fit(ds, epochs=1, steps_per_epoch=30, verbose=0)
        assert np.isfinite(history.history["loss"][0])
        assert len(traces) <= after_one_step + 1  # not one per length; Keras 3.16 traces again in every fit
        assert np.abs(student.get_layer("pred").kernel.numpy() - before).max() > 0
        assert wrapped(audio(2.5), training=False).shape == (3, 3)

    def test_a_bad_batch_leaves_the_weights_finite(self):
        tf.keras.utils.set_random_seed(0)
        student = model_at()
        wrapped = InputLengthModel(student, any_length_network(student))
        wrapped.compile(optimizer="adam", loss=masked_bce)
        x, y = audio(5.0, 2), np.full((4, 3), 0.5, np.float32)
        broken, unlabeled = x.copy(), np.full_like(y, np.nan)
        broken[0, 100] = np.nan
        wrapped.train_step((tf.constant(broken), tf.constant(y)))
        assert (int(wrapped.repaired_inputs), int(wrapped.dropped_updates)) == (1, 0)
        head = student.get_layer("pred").kernel.numpy()
        loss = wrapped.train_step((tf.constant(x), tf.constant(unlabeled)))["loss"]
        assert int(wrapped.dropped_updates) == 1 and np.isfinite(loss)
        assert all(np.isfinite(w).all() for w in student.get_weights())
        assert np.abs(student.get_layer("pred").kernel.numpy() - head).max() < 0.01

    def test_a_batch_weighs_the_same_whatever_its_length(self, model):
        """The loss is the mean over the rows, so eight times the rows give the same loss."""
        y, p = np.random.default_rng(0).random((2, 4, 3)).astype(np.float32)
        wrapped = InputLengthModel(model, any_length_network(model))
        wrapped.compile(optimizer="adam", loss=masked_bce)
        one, eight = (float(wrapped.compute_loss(y=np.repeat(y, n, 0), y_pred=np.repeat(p, n, 0))) for n in (1, 8))
        assert one == pytest.approx(eight, rel=1e-6)

    def test_validation_at_3_s(self, tmp_path):
        from birdnet_edge.evaluation.metrics import evaluate
        from birdnet_edge.training.validation import LengthCmap

        rng = np.random.default_rng(0)
        paths = []
        for name in ("a", "b", "c"):
            (tmp_path / name).mkdir()
            for i in range(2):
                paths.append(str(tmp_path / name / f"{i}.wav"))
                sf.write(paths[-1], rng.uniform(-0.5, 0.5, 5 * SR).astype(np.float32), SR)
        tf.keras.utils.set_random_seed(0)
        student, fixed = model_at(), model_at(3, 160)
        fixed.set_weights(student.get_weights())
        callback = LengthCmap(paths, ["a", "b", "c"], {"sample_rate": SR, "chunk_duration": 2.5}, 3.0)
        callback.set_model(InputLengthModel(student, any_length_network(student)))
        logs = {}
        callback.on_epoch_end(0, logs)
        cfg = {"sample_rate": SR, "chunk_duration": 3.0}
        want = callback.score(callback.keras_runner(fixed))
        assert logs == {"val_cmap_3s": pytest.approx(want, abs=1e-6)}
        assert evaluate(callback.keras_runner(fixed), paths, ["a", "b", "c"], cfg, overlap=1.5)


class TestOptions:
    @staticmethod
    def args(*argv):
        from birdnet_edge.cli.train import get_args

        with mock.patch("sys.argv", ["train", "--data_path_train", "d", *argv]):
            return get_args()

    def test_off_by_default(self):
        args = self.args()
        assert (args.input_lengths, args.validation_3s) == (None, False)

    def test_values(self):
        assert self.args("--input_lengths", "2:0.5,3:0.5").input_lengths == [(2.0, 0.5), (3.0, 0.5)]

    @pytest.mark.parametrize(
        "argv",
        [
            ["--input_lengths", "2:0.5"],
            ["--input_lengths", "2:0.5,90:0.5"],
            ["--input_lengths", "2:1", "--qat"],
            ["--validation_3s", "--qat"],
        ],
    )
    def test_errors(self, argv):
        with pytest.raises(SystemExit):
            self.args(*argv)


def test_plan_lists_the_stretches(model):
    plan = plan_input_lengths([(2.5, 0.9), (5.0, 0.1)], model)
    assert plan[0] == InputLength(2.5, 20000, 0.9, [0.0])
    assert plan[1].samples == 40000 and len(plan[1].starts) > 1
    with pytest.raises(ValueError, match="too short"):
        plan_input_lengths([(0.1, 1.0)], model)
