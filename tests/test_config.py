"""Unit tests for deployment configuration resolution."""

import json

import pytest

from birdnet_edge.deploy.config import DeployConfig, resolve_deploy_config
from birdnet_edge.training.config import ModelConfig


class TestDeployConfig:
    """Tests for DeployConfig dataclass."""

    def test_derived_paths(self):
        """stedgeai and n6_loader paths should be derived from x_cube_ai_path."""
        cfg = DeployConfig(x_cube_ai_path="/opt/X-CUBE-AI.10.2.0")
        assert "stedgeai" in cfg.stedgeai_path
        assert "n6_loader" in cfg.n6_loader_script

    def test_empty_x_cube(self):
        """Empty x_cube_ai_path should leave derived paths empty."""
        cfg = DeployConfig()
        assert cfg.stedgeai_path == ""
        assert cfg.n6_loader_script == ""


class TestResolveDeployConfig:
    """Tests for resolve_deploy_config."""

    def test_cli_overrides_env(self, monkeypatch):
        """CLI arguments should override environment variables."""
        monkeypatch.setenv("X_CUBE_AI_PATH", "/env/path")
        cfg = resolve_deploy_config(cli_args={"x_cube_ai_path": "/cli/path"}, config_path="/nonexistent")
        assert cfg.x_cube_ai_path == "/cli/path"

    def test_env_overrides_file(self, monkeypatch, tmp_path):
        """Environment variables should override config file values."""
        import json

        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({"x_cube_ai_path": "/file/path"}))
        monkeypatch.setenv("X_CUBE_AI_PATH", "/env/path")
        cfg = resolve_deploy_config(config_path=str(config_file))
        assert cfg.x_cube_ai_path == "/env/path"

    def test_defaults(self):
        """Without any source, defaults should be used."""
        cfg = resolve_deploy_config(config_path="/nonexistent")
        assert cfg.model_path == "checkpoints/best_model_INT8_2.5s.tflite"


CONFIG_2_6 = {
    "sample_rate": 24000,
    "num_mels": 128,
    "spec_width": 448,
    "fft_length": 512,
    "chunk_duration": 2.5,
    "hop_length": 133,
    "audio_frontend": "raw",
    "mag_scale": "pwl",
    "input_compression": "none",
    "raw_magnitude": "l1",
    "raw_overlap": 2,
    "raw_bank": "fused",
    "raw_exposure_gain": 16.0,
    "raw_exposure_mode": "compress",
    "output_activation": "logit",
    "embeddings_size": 1280,
    "alpha": 1.5,
    "depth_multiplier": 1,
    "head_pooling": "gap",
    "dw_kernel_size": 5,
    "stage_widths": [32, 86, 342, 683],
    "backbone": "efficientnet_b0_n6",
    "b0_blocks": [],
    "attention_stages": [],
    "dropout_rate": 0.0,
    "frontend_trainable": False,
    "num_classes": 3,
    "class_names": ["a", "b", "c"],
    "class_logit_max": [],
}


class TestModelConfig:
    """Tests for ModelConfig dataclass."""

    def test_defaults(self):
        """The defaults are the release model."""
        cfg = ModelConfig()
        assert (cfg.sample_rate, cfg.num_mels, cfg.spec_width, cfg.chunk_duration) == (24000, 128, 448, 2.5)
        assert cfg.backbone == "efficientnet_b0_n6"
        assert cfg.num_classes == 0
        assert cfg.class_names == []

    def test_round_trip_json(self, tmp_path):
        """Save and load should produce identical config."""
        cfg = ModelConfig(sample_rate=16000, num_classes=3, class_names=["a", "b", "c"], backbone="efficientnet_b0_n6w")
        path = tmp_path / "cfg.json"
        cfg.save(path)
        loaded = ModelConfig.load(path)
        assert loaded == cfg

    def test_to_dict(self):
        """to_dict should return a plain dict."""
        cfg = ModelConfig(num_classes=2, class_names=["x", "y"])
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["num_classes"] == 2
        assert d["class_names"] == ["x", "y"]

    def test_the_saved_config_has_no_fixed_design_fields(self):
        keys = set(ModelConfig().to_dict())
        assert not keys & {"audio_frontend", "fft_length", "mag_scale", "alpha", "stage_widths", "raw_bank"}

    def test_loads_a_2_6_config(self, tmp_path):
        """The config of a 2.6 bundle loads; the fields that are fixed now are checked and dropped."""
        path = tmp_path / "cfg.json"
        path.write_text(json.dumps(CONFIG_2_6))
        cfg = ModelConfig.load(path)
        assert cfg.spec_width == 448 and cfg.output_activation == "logit" and cfg.dropout_rate == 0.0
        assert cfg.class_names == ["a", "b", "c"]
        assert "audio_frontend" not in cfg.to_dict()

    @pytest.mark.parametrize(
        "change",
        [
            {"audio_frontend": "hybrid"},
            {"audio_frontend": "hybrid", "input_compression": "log"},
            {"audio_frontend": "hybrid", "input_compression": "sqrt", "fft_length": 1024},
            {"audio_frontend": "librosa"},
            {"backbone": "resnet"},
            {"raw_bank": "pair"},
            {"raw_exposure_gain": 1.0},
            {"raw_exposure_mode": "channels"},
            {"raw_magnitude": "alpha_max"},
            {"input_compression": "sqrt"},
            {"mag_scale": "none"},
        ],
    )
    def test_refuses_what_this_version_does_not_run(self, change):
        with pytest.raises(ValueError, match="release 2.6"):
            ModelConfig.from_dict({**CONFIG_2_6, **change})

    def test_loads_the_configs_up_to_2_1(self, tmp_path):
        """They have no backbone, which was the DS-CNN then, and may lack fields of the frontend, which had other values."""
        old = {k: v for k, v in CONFIG_2_6.items() if k not in ("backbone", "b0_blocks", "class_logit_max")}
        cfg = ModelConfig.from_dict(old)
        assert (cfg.backbone, cfg.audio_frontend) == ("dscnn", "raw")
        cfg.save(tmp_path / "cfg.json")
        assert ModelConfig.load(tmp_path / "cfg.json") == cfg
        for missing in ("raw_exposure_gain", "raw_magnitude", "audio_frontend"):  # 1.6 Raw, 1.4 Raw, 1.0
            with pytest.raises(ValueError, match="release 2.6"):
                ModelConfig.from_dict({k: v for k, v in old.items() if k != missing})

    def test_a_hybrid_config_keeps_its_input(self, tmp_path):
        spectrogram = {"audio_frontend": "hybrid", "fft_length": 512, "input_compression": "sqrt"}
        neutral = {"raw_magnitude": "alpha_max", "raw_bank": "pair", "raw_exposure_gain": 1.0}
        cfg = ModelConfig.from_dict({**CONFIG_2_6, **neutral, **spectrogram, "spec_width": 384})
        assert cfg.to_dict().items() >= spectrogram.items()
        cfg.save(tmp_path / "cfg.json")
        assert ModelConfig.load(tmp_path / "cfg.json") == cfg
        with pytest.raises(SystemExit, match="equalize does not take hybrid models"):
            cfg.require_waveform("equalize")

    def test_from_dict_ignores_unknown_keys(self):
        data = {**CONFIG_2_6, "unknown_key": True}
        assert ModelConfig.from_dict(data).sample_rate == 24000

    def test_validation_bad_sample_rate(self):
        """Negative sample_rate should raise ValueError."""
        with pytest.raises(ValueError, match="sample_rate"):
            ModelConfig(sample_rate=-1)

    def test_validation_class_names_mismatch(self):
        """class_names length != num_classes should raise ValueError."""
        with pytest.raises(ValueError, match="class_names"):
            ModelConfig(num_classes=2, class_names=["a"])

    @pytest.mark.parametrize("name, values", [("class_is_bird", [True]), ("class_logit_max", [6.0])])
    def test_validation_values_per_class(self, name, values):
        with pytest.raises(ValueError, match=name):
            ModelConfig(num_classes=2, class_names=["a", "b"], **{name: values})

    def test_validation_backbone(self):
        with pytest.raises(ValueError, match="backbone"):
            ModelConfig(backbone="resnet")
