"""Unit tests for evaluation metrics."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for metrics tests")

from birdnet_edge.evaluation.metrics import evaluate


class FakeRunner:
    """Fake model runner that returns fixed predictions, one row per chunk in order.

    Chunks from several files may share a batch, so rows are assigned per sample,
    not per call.
    """

    def __init__(self, scores: np.ndarray):
        self.scores = scores
        self._idx = 0

    def predict(self, x_batch: np.ndarray) -> np.ndarray:
        rows = (self._idx + np.arange(x_batch.shape[0])) % len(self.scores)
        self._idx += x_batch.shape[0]
        return self.scores[rows].astype(np.float32)


class TestEvaluateMetrics:
    """Tests for the evaluate function using synthetic data."""

    @pytest.fixture
    def eval_setup(self, tmp_path):
        """Create a minimal dataset and config for evaluation."""
        import soundfile as sf

        sr = 22050
        duration = 3.0
        classes = ["bird_a", "bird_b"]
        files = []
        for cls in classes:
            cls_dir = tmp_path / cls
            cls_dir.mkdir()
            for i in range(3):
                path = cls_dir / f"sample_{i}.wav"
                audio = np.random.default_rng(i).standard_normal(int(sr * duration)).astype(np.float32)
                sf.write(str(path), audio, sr)
                files.append(str(path))

        cfg = {
            "sample_rate": sr,
            "chunk_duration": int(duration),
        }
        return files, classes, cfg

    def test_perfect_predictions(self, eval_setup):
        """Perfect predictions should yield high metrics."""
        files, classes, cfg = eval_setup
        # bird_a files get [1,0], bird_b files get [0,1]
        scores = np.array([[0.95, 0.05], [0.05, 0.95]], dtype=np.float32)
        runner = FakeRunner(scores)
        metrics, per_file, y_true, y_scores = evaluate(
            runner,
            files,
            classes,
            cfg,
            pooling="avg",
            batch_size=64,
        )
        assert "roc-auc" in metrics
        assert "f1" in metrics
        assert "cmAP" in metrics
        assert metrics["f1"] > 0.0
        assert len(per_file) == len(files)
        assert metrics["total_files"] == len(files)
        assert y_true.shape[0] == len(files)
        assert y_scores.shape[0] == len(files)

    def test_metrics_keys(self, eval_setup):
        """All expected metric keys should be present."""
        files, classes, cfg = eval_setup
        scores = np.array([[0.5, 0.5]], dtype=np.float32)
        runner = FakeRunner(scores)
        metrics, _, _, _ = evaluate(runner, files, classes, cfg, pooling="avg")
        for key in ("total_files", "roc-auc", "f1", "precision", "recall", "cmAP", "mAP", "ap_per_class"):
            assert key in metrics, f"Missing metric key: {key}"

    def test_noise_folder_is_evaluated_as_all_zero(self, tmp_path):
        """Noise files must contribute all-zero targets to false-positive metrics."""
        import soundfile as sf

        noise_dir = tmp_path / "noise"
        noise_dir.mkdir()
        path = noise_dir / "sample.wav"
        sf.write(path, np.zeros(22050 * 3, dtype=np.float32), 22050)
        cfg = {
            "sample_rate": 22050,
            "chunk_duration": 3,
        }
        runner = FakeRunner(np.array([[0.7, 0.2]], dtype=np.float32))
        _metrics, per_file, y_true, _y_scores = evaluate(runner, [str(path)], ["bird_a", "bird_b"], cfg)
        assert len(per_file) == 1
        assert np.all(y_true == 0)

    def test_classes_without_test_files_and_unreadable_files(self, eval_setup, tmp_path):
        """cmAP counts an absent class as 0; the mean over the present ones and the skipped files are reported too."""
        files, classes, cfg = eval_setup
        broken = tmp_path / "bird_b" / "broken.wav"
        broken.write_bytes(b"no audio")
        scores = np.array([[0.9, 0.1, 0.0, 0.0]], np.float32)
        metrics, per_file, _, _ = evaluate(
            FakeRunner(scores), [*files[:3], str(broken)], [*classes, "bird_c", "bird_d"], cfg
        )
        assert (metrics["cmAP"], metrics["cmAP_present_classes"]) == (0.25, 1.0)
        assert metrics["classes_with_positives"] == 1
        assert metrics["skipped_files"] == [str(broken)] and len(per_file) == metrics["total_files"] == 3

    def test_no_valid_files_raises(self, tmp_path):
        """Evaluate with no matching files should raise RuntimeError."""
        cfg = {
            "sample_rate": 22050,
            "chunk_duration": 3,
        }
        runner = FakeRunner(np.array([[0.5, 0.5]]))
        with pytest.raises(RuntimeError, match="No valid test samples"):
            evaluate(runner, [], ["a", "b"], cfg, pooling="avg")

    def test_the_command_names_unreadable_files_and_fails(self, eval_setup, tmp_path, monkeypatch, capsys):
        from birdnet_edge.cli import evaluate as command
        from birdnet_edge.training.config import ModelConfig

        _, classes, cfg = eval_setup
        (tmp_path / "bird_b" / "broken.wav").write_bytes(b"no audio")
        ModelConfig(**cfg, class_names=classes, num_classes=2).save(tmp_path / "m_model_config.json")
        monkeypatch.setattr(
            command, "load_model_runner", lambda *_, **__: FakeRunner(np.array([[0.9, 0.1]], np.float32))
        )
        argv = ["evaluate", "--model_path", str(tmp_path / "m.tflite"), "--data_path_test", str(tmp_path)]
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as stop:
            command.main()
        out = capsys.readouterr().out
        assert stop.value.code == 1 and "1 of 7 files could not be read" in out and "broken.wav" in out
        assert "cmAP_present_classes: " in out and "classes_with_positives: 2" in out
