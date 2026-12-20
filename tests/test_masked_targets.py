"""Targets with unknown classes (-1): the loss, the metrics, mixup, final teacher rows and the NaN guard."""

import numpy as np
import pytest
import tensorflow as tf
from test_teacher_targets import CD, CLASSES, write_cache

from birdnet_stm32.data.generator import mixup_batch
from birdnet_stm32.data.teacher import MASKED, TeacherTargets
from birdnet_stm32.training.distillation import bernoulli_kl
from birdnet_stm32.training.embedding_distillation import finite_audio
from birdnet_stm32.training.masked_loss import ClippedAUC, masked_bce


class TestMaskedBce:
    def test_equals_keras_bce_without_masked_classes(self):
        rng = np.random.default_rng(0)
        y = (rng.random((6, 5)) > 0.7).astype(np.float32)
        p = rng.random((6, 5)).astype(np.float32)
        expected = tf.keras.losses.binary_crossentropy(y, p).numpy()
        np.testing.assert_allclose(masked_bce(y, p).numpy(), expected, rtol=1e-4)

    def test_a_masked_class_adds_no_loss_and_no_gradient(self):
        y = tf.constant([[1.0, MASKED, 0.0]])
        p = tf.Variable([[0.6, 0.9, 0.2]])
        with tf.GradientTape() as tape:
            loss = masked_bce(y, p)
        expected = -(np.log(0.6) + np.log(0.8)) / 3  # the mean still runs over all three classes
        assert float(loss[0]) == pytest.approx(expected, rel=1e-5)
        assert tape.gradient(loss, p).numpy()[0, 1] == 0.0

    def test_auc_reads_a_masked_target_as_absent(self):
        metric = ClippedAUC(curve="ROC", multi_label=True, num_labels=2)
        metric.update_state([[1.0, MASKED], [0.0, 1.0]], [[0.9, 0.1], [0.1, 0.8]])
        assert float(metric.result()) == pytest.approx(1.0)


class TestMixupKeepsUnknown:
    def mixed(self, labels):
        tf.random.set_seed(1)
        labels = np.asarray(labels, dtype=np.float32)
        samples = np.zeros((len(labels), 8), np.float32)
        _, lab, m = mixup_batch(tf.constant(samples), tf.constant(labels), alpha=0.5, probability=1.0)
        assert m.numpy().sum() == len(labels)
        return lab.numpy()

    def test_unknown_in_every_source_stays_unknown(self):
        lab = self.mixed([[MASKED, 0.0, 1.0]] * 6)
        np.testing.assert_array_equal(lab, [[MASKED, 0.0, 1.0]] * 6)

    def test_unknown_never_turns_into_absent_and_a_present_source_wins(self):
        lab = self.mixed([[1.0, 0.0], [MASKED, 0.0]] * 4)
        assert set(np.unique(lab[:, 0])) <= {1.0, MASKED}
        assert (lab[:, 1] == 0.0).all()

    def test_without_unknown_targets_nothing_is_masked(self):
        assert (self.mixed(np.eye(6)) >= 0).all()


class TestFinalRows:
    def cache(self, tmp_path):
        root = write_cache(
            tmp_path / "c",
            recordings={"rec1": ([0.0, 2.5], [[0.9, 0.0, 0.0], [1.0, -1.0, 0.0]])},
        )
        np.save(root / "final.npy", np.array([False, True]))
        return TeacherTargets(root, CLASSES)

    def test_lookup_final_flags_the_marked_rows(self, tmp_path):
        t = self.cache(tmp_path)
        scores, final = t.lookup_final("rec1", 0.0, CD)
        assert not final and scores[0] == pytest.approx(0.9, abs=1e-3)
        scores, final = t.lookup_final("rec1", 2.8, CD)
        assert final
        np.testing.assert_allclose(scores, [1.0, MASKED, 0.0])

    def test_unknown_recording(self, tmp_path):
        assert self.cache(tmp_path).lookup_final("missing", 0.0, CD) == (None, False)

    def test_row_count_must_match(self, tmp_path):
        root = write_cache(tmp_path / "c")
        np.save(root / "final.npy", np.array([True]))
        with pytest.raises(ValueError, match="final.npy"):
            TeacherTargets(root, CLASSES)


class TestPartialTeacher:
    def test_kl_covers_the_first_classes_of_the_student(self):
        teacher = tf.constant([[0.2, 0.7]])
        student = tf.constant([[0.2, 0.7, 0.99]])
        assert float(bernoulli_kl(teacher, student)) == pytest.approx(0.0, abs=1e-6)
        assert float(bernoulli_kl(teacher, tf.constant([[0.6, 0.7, 0.0]]))) > 0.05


class TestFiniteAudio:
    def test_clean_audio_passes_unchanged(self):
        x = tf.constant([[0.5, -1.0, 0.0]])
        y, bad = finite_audio(x)
        np.testing.assert_array_equal(y.numpy(), x.numpy())
        assert not bool(bad)

    def test_non_finite_and_out_of_range_samples_are_repaired(self):
        y, bad = finite_audio(tf.constant([[np.nan, np.inf, 100.0, 0.25]]))
        np.testing.assert_array_equal(y.numpy(), [[0.0, 0.0, 8.0, 0.25]])
        assert bool(bad)
