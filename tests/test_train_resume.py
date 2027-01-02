"""Resume after a stopped run: last checkpoint every epoch, best value carried over, rewind without a last checkpoint.

2026-11-09: the host-memory guard stopped a 50-epoch run five epochs after its best-only checkpoint; resuming needed a
hand rewind of the train state and the history. The trainer therefore always saves the best and the last checkpoint, so
a failed run can resume.
"""

import csv
import json
import os

import numpy as np
import pytest
import tensorflow as tf

from birdnet_edge.training.trainer import load_for_resume, train_model
from birdnet_edge.training.validation import FileCmap


def _rows(path):
    with open(path, newline="") as f:
        return [r for r in csv.reader(f)][1:]


def _small_model():
    """A few layers on vectors: these tests train many times."""
    x = inputs = tf.keras.Input((6,))
    x = tf.keras.layers.Dense(8)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    outputs = tf.keras.layers.Dense(3, activation="sigmoid", dtype="float32", name="pred")(tf.keras.layers.ReLU()(x))
    return tf.keras.Model(inputs, outputs)


def _train(path, epochs, resume=False, seed=None, callbacks=None, wrapper=None):
    if seed is not None:
        tf.keras.utils.set_random_seed(seed)
    x = np.random.default_rng(0).normal(size=(8, 6)).astype(np.float32)
    y = np.eye(3, dtype=np.float32)[np.arange(8) % 3]
    data = tf.data.Dataset.from_tensors((x, y)).repeat()
    return train_model(
        _small_model(),
        data,
        data,
        epochs=epochs,
        steps_per_epoch=2,
        val_steps=1,
        checkpoint_path=path,
        resume=resume,
        warmup_epochs=0,
        extra_callbacks=callbacks,
        training_wrapper=wrapper,
    )


def test_every_epoch_writes_the_last_checkpoint_and_the_state(tmp_path):
    path = str(tmp_path / "m.keras")
    _train(path, epochs=3)
    state = json.loads((tmp_path / "m_train_state.json").read_text())
    assert os.path.isfile(path) and os.path.isfile(tmp_path / "m_last.keras")
    assert state["epoch"] == state["last_epoch"] == 3
    assert 1 <= state["best_epoch"] <= 3 and isinstance(state["best"], float)


def test_resume_continues_from_the_last_epoch(tmp_path):
    path = str(tmp_path / "m.keras")
    _train(path, epochs=3)
    history = _train(path, epochs=5, resume=True)
    assert history.epoch == [3, 4]
    assert json.loads((tmp_path / "m_train_state.json").read_text())["epoch"] == 5
    assert [int(r[0]) for r in _rows(tmp_path / "m_history.csv")] == [1, 2, 3, 4, 5]


def test_resume_without_a_last_checkpoint_rewinds_to_the_best_epoch(tmp_path):
    path = str(tmp_path / "m.keras")
    _train(path, epochs=4)
    state = json.loads((tmp_path / "m_train_state.json").read_text())
    state.update(best_epoch=2)  # as if epochs 3-4 never improved on epoch 2
    (tmp_path / "m_train_state.json").write_text(json.dumps(state))
    os.remove(tmp_path / "m_last.keras")
    history = _train(path, epochs=4, resume=True)
    assert history.epoch == [2, 3]
    assert [int(r[0]) for r in _rows(tmp_path / "m_history.csv")] == [1, 2, 3, 4]
    assert os.path.isfile(str(tmp_path / "m_history.csv") + ".ep4_rewound")


class WithHead(tf.keras.Model):
    """A training wrapper with a head of its own, which no checkpoint holds."""

    def __init__(self, student):
        super().__init__(inputs=student.inputs, outputs=student.outputs)
        self.head = tf.keras.layers.Dense(2, name="extra_head", dtype="float32")
        self.head.build((None, student.output_shape[-1]))

    def train_step(self, data):
        x, y = data
        with tf.GradientTape() as tape:
            pred = self(x, training=True)
            loss = self.compute_loss(x=x, y=y, y_pred=pred) + tf.reduce_mean((self.head(pred) - 1) ** 2)
            scaled = self.optimizer.scale_loss(loss)
        gradients = tape.gradient(scaled, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights, strict=True))
        return self.compute_metrics(x, y, pred)


@pytest.mark.parametrize("policy, wrapped", [("float32", False), ("mixed_float16", True)])
def test_a_stop_and_a_resume_end_at_the_weights_of_an_uninterrupted_run(tmp_path, policy, wrapped):
    """The optimizer, the learning rate and a training-only head go on where they were."""
    before = tf.keras.mixed_precision.global_policy()
    tf.keras.mixed_precision.set_global_policy(policy)
    heads = []

    def wrapper(student):
        model = WithHead(student)
        heads.append(model.head)
        return model

    wrapper = wrapper if wrapped else None
    try:
        whole, parts, old = (str(tmp_path / f"{name}.keras") for name in ("whole", "parts", "old"))
        _train(whole, epochs=6, seed=1, wrapper=wrapper)
        for path in (parts, old):
            _stop_after(path, 3, epochs=6, wrapper=wrapper)
        os.remove(tmp_path / "old_last_optimizer.npz")  # a run of an older version
        for path in (parts, old):
            _train(path, epochs=6, resume=True, seed=2, wrapper=wrapper)
    finally:
        tf.keras.mixed_precision.set_global_policy(before)

    def weights(path):
        return load_for_resume(path.replace(".keras", "_last.keras")).get_weights()

    def distance(path):
        return max(np.abs(a - b).max() for a, b in zip(weights(whole), weights(path), strict=True))

    assert distance(parts) < 1e-6 < 1e-4 < distance(old)
    if wrapped:
        np.testing.assert_allclose(heads[3].kernel, heads[0].kernel, atol=1e-6)


def _stop_after(path, epoch, epochs, **kwargs):
    class Stop(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, e, logs=None):
            if e == epoch:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _train(path, epochs=epochs, seed=1, callbacks=[Stop()], **kwargs)


def test_an_unreadable_optimizer_file_does_not_stop_a_resume(tmp_path):
    path = str(tmp_path / "m.keras")
    _train(path, epochs=2)
    (tmp_path / "m_last_optimizer.npz").write_bytes(b"cut off")
    assert _train(path, epochs=3, resume=True).epoch == [2]


def test_resume_without_a_checkpoint_is_an_error_here(tmp_path):
    with pytest.raises(FileNotFoundError):
        _train(str(tmp_path / "m.keras"), epochs=2, resume=True)


def test_a_validation_error_keeps_the_epoch_and_the_resume_scores_it(tmp_path):
    class Flaky(FileCmap):
        """Scores 0.1 per epoch; fails once, after ``fail_at``."""

        def __init__(self, fail_at=None):
            tf.keras.callbacks.Callback.__init__(self)
            self.fail_at = fail_at

        def on_epoch_end(self, epoch, logs=None):
            if epoch + 1 == self.fail_at:
                raise RuntimeError("Validation could not read 1 of 9 files")
            logs["val_cmap"] = 0.1 * (epoch + 1)

    path = str(tmp_path / "m.keras")
    with pytest.raises(RuntimeError, match="could not read"):
        _train(path, epochs=3, callbacks=[Flaky(fail_at=3)])
    state = json.loads((tmp_path / "m_train_state.json").read_text())
    assert (state["epoch"], state["last_epoch"], state["best_epoch"], state["scored"]) == (3, 3, 2, False)
    kept = load_for_resume(str(tmp_path / "m_last.keras")).get_weights()

    _train(path, epochs=3, resume=True, callbacks=[Flaky()])  # nothing left to train, but the best epoch is the third
    state = json.loads((tmp_path / "m_train_state.json").read_text())
    assert (state["epoch"], state["best_epoch"], state["scored"]) == (3, 3, True)
    for a, b in zip(kept, load_for_resume(path).get_weights(), strict=True):
        np.testing.assert_array_equal(a, b)
    rows = _rows(tmp_path / "m_history.csv")
    assert [int(r[0]) for r in rows] == [1, 2, 3] and len({len(r) for r in rows}) == 1
