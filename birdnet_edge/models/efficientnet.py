"""N6-B0: an EfficientNet-B0 backbone for INT8 on the STM32N6.

EfficientNet-B0's inverted-residual MBConv blocks (Tan & Le 2019) behind the
audio frontend, with the three changes that make B0 survive INT8 on the
Neural-ART NPU: ReLU6 instead of SiLU, no squeeze-and-excite, and a bounded
residual stream (ReLU6 after each projection and residual add, so the stream
stays in [0, 6]). B0 as published lost 14% of its WABAD AP to post-training
quantization.

The block table and stochastic depth follow B0 at width and depth 1.0. The top
1x1 conv emits ``embeddings_size`` channels (1280), pooled by the ``gap`` layer
of the model builder, where the embedding loss and the head fine-tune find it.

The stage table can be any table (``parse_blocks``).
"""

import tensorflow as tf
from tensorflow.keras import layers

# (expand ratio, depthwise kernel, repeats, output channels, first stride)
B0_BLOCKS = (
    (1, 3, 1, 16, 1),
    (6, 3, 2, 24, 2),
    (6, 5, 2, 40, 2),
    (6, 3, 3, 80, 2),
    (6, 5, 3, 112, 1),
    (6, 5, 4, 192, 2),
    (6, 3, 1, 320, 1),
)
# N6-B0 with wider bottlenecks (from the PCA of the 2.2 run: the residual stream needed 92-96% of
# its channels for 99% of the variance, the expansions of stages 2-3 about half, stage 7 and the top conv 84% and 69%):
# expansion 4 in stages 2-4, residual stream x2 in stages 4-6 (80 -> 160, 112 -> 224, 192 -> 384).
B0_WIDE_BLOCKS = (
    (1, 3, 1, 16, 1),
    (4, 3, 2, 24, 2),
    (4, 5, 2, 40, 2),
    (4, 3, 3, 160, 2),
    (6, 5, 3, 224, 1),
    (6, 5, 4, 384, 2),
    (6, 3, 1, 320, 1),
)
DROP_CONNECT_RATE = 0.2


def parse_blocks(spec: str) -> tuple[tuple[int, int, int, int, int], ...]:
    """A stage table from ``"e,k,r,c,s/e,k,r,c,s/..."`` (expand, kernel, repeats, channels, first stride per stage).

    Raises:
        ValueError: On a stage that is not five positive integers, an even kernel, or a stride other than 1 or 2
            (larger strides fall back to the Cortex-M55 on the STM32N6).
    """
    blocks = []
    for stage in spec.replace(" ", "").split("/"):
        try:
            values = tuple(int(v) for v in stage.split(","))
        except ValueError as exc:
            raise ValueError(f"stage '{stage}' is not five integers") from exc
        if len(values) != 5 or min(values) < 1:
            raise ValueError(
                f"stage '{stage}' must be five positive integers (expand, kernel, repeats, channels, stride)"
            )
        if values[1] % 2 == 0 or values[4] not in (1, 2):
            raise ValueError(f"stage '{stage}': the kernel must be odd and the stride 1 or 2")
        blocks.append(values)
    if not blocks:
        raise ValueError("empty stage table")
    return tuple(blocks)


def _relu6(name: str) -> layers.Layer:
    return layers.ReLU(max_value=6, name=name)


def mbconv_block(
    x: tf.Tensor,
    out_ch: int,
    expand: int,
    kernel: int,
    stride: int,
    drop_rate: float,
    name: str,
) -> tf.Tensor:
    """MBConv without squeeze-and-excite: 1x1 expand, k x k depthwise, 1x1 project, bounded residual.

    Args:
        x: Input tensor [B, F, T, C].
        out_ch: Output channels of the projection.
        expand: Expansion ratio of the hidden width (1 skips the expand conv).
        kernel: Square depthwise kernel size.
        stride: Depthwise stride on both axes.
        drop_rate: Stochastic-depth rate on the residual branch.
        name: Base name for layers.

    Returns:
        Output tensor [B, F', T', out_ch].
    """
    in_ch = int(x.shape[-1])
    y = x
    if expand != 1:
        y = layers.Conv2D(in_ch * expand, 1, padding="same", use_bias=False, name=f"{name}_expand_conv")(y)
        y = layers.BatchNormalization(name=f"{name}_expand_bn")(y)
        y = _relu6(f"{name}_expand_act")(y)
    y = layers.DepthwiseConv2D(kernel, strides=stride, padding="same", use_bias=False, name=f"{name}_dw")(y)
    y = layers.BatchNormalization(name=f"{name}_dw_bn")(y)
    y = _relu6(f"{name}_dw_act")(y)
    y = layers.Conv2D(out_ch, 1, padding="same", use_bias=False, name=f"{name}_project_conv")(y)
    y = layers.BatchNormalization(name=f"{name}_project_bn")(y)
    # B0's linear bottleneck is unbounded, and its outliers set coarse per-tensor INT8 grids.
    y = _relu6(f"{name}_project_relu")(y)
    if stride == 1 and in_ch == out_ch:
        if drop_rate > 0:
            y = layers.Dropout(drop_rate, noise_shape=(None, 1, 1, 1), name=f"{name}_drop")(y)
        y = layers.Add(name=f"{name}_add")([x, y])
        y = _relu6(f"{name}_add_relu")(y)
    return y


def efficientnet_b0_backbone(
    x: tf.Tensor,
    embeddings_size: int,
    blocks: tuple = B0_BLOCKS,
    drop_connect: float = DROP_CONNECT_RATE,
) -> tf.Tensor:
    """N6-B0 stem, the MBConv stages and the top conv on a frontend's [B, F, T, C] output.

    Args:
        x: Frontend output.
        embeddings_size: Channels of the top 1x1 conv (the pooled embedding).
        blocks: The stage table, (expand, kernel, repeats, output channels, first stride) per stage; B0's by default.
        drop_connect: Stochastic-depth rate of the last block; it rises linearly from 0 over the blocks.

    Returns:
        Feature map [B, F/32, T/32, embeddings_size] (for B0's four stride-2 stages after the stem).

    """
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = _relu6("stem_act")(x)

    total = sum(reps for _, _, reps, _, _ in blocks)
    done = 0
    for si, (expand, kernel, reps, out_ch, stride) in enumerate(blocks, start=1):
        for bi in range(reps):
            x = mbconv_block(
                x,
                out_ch,
                expand=expand,
                kernel=kernel,
                stride=stride if bi == 0 else 1,
                drop_rate=drop_connect * done / total,
                name=f"block{si}{chr(ord('a') + bi)}",
            )
            done += 1

    x = layers.Conv2D(int(embeddings_size), 1, padding="same", use_bias=False, name="top_conv")(x)
    x = layers.BatchNormalization(name="top_bn")(x)
    return _relu6("top_act")(x)
