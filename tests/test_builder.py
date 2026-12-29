"""Tests for the model builder and the N6-B0 backbones."""

import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow required for model tests")

from birdnet_edge.models.builder import BACKBONES, build_model


def small_model(**kwargs):
    """A small model on a 2 s window at 16 kHz."""
    return build_model(
        num_mels=64,
        spec_width=256,
        sample_rate=16000,
        chunk_duration=2,
        embeddings_size=64,
        num_classes=5,
        **kwargs,
    )


TINY_BLOCKS = ((1, 3, 1, 8, 1), (4, 3, 1, 16, 2), (4, 3, 1, 24, 2), (4, 3, 1, 32, 2), (4, 3, 1, 48, 2))


def tiny_model(
    num_mels=32,
    spec_width=64,
    sample_rate=16000,
    chunk_duration=2,
    embeddings_size=32,
    num_classes=3,
    dropout_rate=0.0,
    **kwargs,
):
    """A model small enough to train and convert in a test."""
    kwargs.setdefault("b0_blocks", TINY_BLOCKS)
    return build_model(
        num_mels=num_mels,
        spec_width=spec_width,
        sample_rate=sample_rate,
        chunk_duration=chunk_duration,
        embeddings_size=embeddings_size,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        **kwargs,
    )


class TestBuildModel:
    def test_builds_on_the_waveform(self):
        model = small_model()
        assert model.input_shape == (None, 32000, 1)
        assert model.output_shape == (None, 5)
        assert model.get_layer("audio_frontend").output.shape[1:] == (64, 256, 1)

    def test_exceeds_n6_limit(self):
        with pytest.raises(ValueError, match="STM32N6 constraint"):
            build_model(
                num_mels=64,
                spec_width=256,
                sample_rate=22050,
                chunk_duration=3,
                embeddings_size=128,
                num_classes=10,
            )

    def test_sigmoid_head(self):
        model = small_model()
        assert model.get_layer("pred").get_config()["activation"] == "sigmoid"

    def test_backbones(self):
        assert BACKBONES == ("efficientnet_b0_n6", "efficientnet_b0_n6w")

    def test_rejects_unknown_backbone(self):
        with pytest.raises(ValueError, match="backbone"):
            small_model(backbone="dscnn")

    def test_channel_alignment(self):
        """All conv layers should have channels as multiples of 8."""
        model = small_model()
        for layer in model.layers:
            if hasattr(layer, "filters") and layer.filters is not None:
                assert layer.filters % 8 == 0, f"{layer.name} has {layer.filters} filters (not aligned to 8)"


class TestEfficientNetBackbone:
    """N6-B0: EfficientNet-B0 with ReLU6, no squeeze-and-excite and a bounded residual stream."""

    def test_builds_with_gap_and_pred(self):
        model = small_model(backbone="efficientnet_b0_n6")
        assert isinstance(model.get_layer("gap"), tf.keras.layers.GlobalAveragePooling2D)
        assert model.get_layer("gap").output.shape[-1] == 64  # the top conv emits embeddings_size channels
        names = {layer.name for layer in model.layers}
        assert {"block7a_project_conv", "top_conv", "block2b_project_relu", "block2b_add_relu"} <= names
        assert not any("_se_" in name for name in names)

    def test_block_table_strides_and_residuals(self):
        model = small_model(backbone="efficientnet_b0_n6")
        adds = [layer.name for layer in model.layers if isinstance(layer, tf.keras.layers.Add)]
        # 16 blocks, of which the first of each stage changes shape: 16 - 7 residual adds.
        assert len(adds) == 9
        top = model.get_layer("top_conv").output.shape
        stem_in = model.get_layer("stem_conv").input.shape
        assert top[1] == -(-stem_in[1] // 32) and top[2] == -(-stem_in[2] // 32)

    def test_relu6_only(self):
        model = small_model(backbone="efficientnet_b0_n6")
        backbone_relus = [
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.layers.ReLU) and not layer.name.startswith("audio_frontend")
        ]
        assert backbone_relus and all(float(layer.max_value) == 6.0 for layer in backbone_relus)
        assert not any(isinstance(layer, tf.keras.layers.Activation) and layer.name != "pred" for layer in model.layers)

    def test_wide_variant_widens_the_residual_stream(self):
        narrow, wide = small_model(backbone="efficientnet_b0_n6"), small_model(backbone="efficientnet_b0_n6w")
        assert wide.get_layer("block4a_project_conv").filters == 160  # x2 of B0's 80
        assert wide.get_layer("block2a_expand_conv").filters == 16 * 4  # expansion 4 in stage 2
        assert narrow.get_layer("block4a_project_conv").filters == 80
