"""N6-B0 stage tables, through the builder, the config and the CLI."""

import pytest
import tensorflow as tf
from test_builder import small_model

from birdnet_edge.models.efficientnet import parse_blocks
from birdnet_edge.training.config import ModelConfig

HALF = "1,3,1,16,1/6,3,1,24,2/6,5,1,40,2/6,3,2,80,2/6,5,2,112,1/6,5,2,192,2/6,3,1,320,1"  # B0 at half depth


class TestParseBlocks:
    def test_reads_a_table(self):
        blocks = parse_blocks(HALF)
        assert len(blocks) == 7 and blocks[3] == (6, 3, 2, 80, 2)

    @pytest.mark.parametrize("spec", ["", "6,3,2,24", "6,4,2,24,2", "6,3,2,24,3", "6,3,0,24,2", "a,3,2,24,2"])
    def test_rejects_bad_stages(self, spec):
        with pytest.raises(ValueError):
            parse_blocks(spec)


class TestStageTable:
    def test_replaces_the_backbone_table(self):
        model = small_model(backbone="efficientnet_b0_n6", b0_blocks=parse_blocks(HALF))
        adds = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Add)]
        assert len(adds) == 3  # 10 blocks; only the second blocks of stages 4-6 keep their shape
        assert model.get_layer("block4b_project_conv").filters == 80
        assert "block4c_project_conv" not in {layer.name for layer in model.layers}


class TestConfigAndFlags:
    def test_config_records_and_checks_them(self, tmp_path):
        cfg = ModelConfig(backbone="efficientnet_b0_n6", b0_blocks=[list(b) for b in parse_blocks(HALF)])
        cfg.save(tmp_path / "c.json")
        back = ModelConfig.load(tmp_path / "c.json")
        assert back.b0_blocks[3] == [6, 3, 2, 80, 2]
        assert back.backbone == "efficientnet_b0_n6"
        with pytest.raises(ValueError):
            ModelConfig(backbone="efficientnet_b0_n6", b0_blocks=[[6, 3, 2, 80]])

    def _args(self, monkeypatch, tmp_path, *extra):
        import sys

        from birdnet_edge.cli import train

        monkeypatch.setattr(sys, "argv", ["train", "--data_path_train", str(tmp_path), *extra])
        return train.get_args()

    def test_train_flags(self, monkeypatch, tmp_path):
        args = self._args(monkeypatch, tmp_path, "--backbone", "efficientnet_b0_n6", "--b0_blocks", HALF)
        assert args.b0_blocks[0] == [1, 3, 1, 16, 1]
        assert self._args(monkeypatch, tmp_path).b0_blocks == []
        for extra in (["--b0_blocks", "6,3,2"], ["--backbone", "dscnn"]):
            with pytest.raises(SystemExit):
                self._args(monkeypatch, tmp_path, *extra)
