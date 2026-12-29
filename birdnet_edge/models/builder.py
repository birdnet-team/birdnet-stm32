"""Model builder: the audio frontend, an EfficientNet backbone and the classifier head.

The model is

- an :class:`~birdnet_edge.models.frontend.AudioFrontendLayer` on the waveform,
- N6-B0 (``efficientnet_b0_n6``) or its wide variant (``efficientnet_b0_n6w``),
  whose top 1x1 conv has ``embeddings_size`` channels,
- global average pooling (the layer ``gap``), dropout and a dense sigmoid head
  (the layer ``pred``).
"""

import tensorflow as tf
from tensorflow.keras import layers

from birdnet_edge.models.efficientnet import B0_BLOCKS, B0_WIDE_BLOCKS, DROP_CONNECT_RATE, efficientnet_b0_backbone
from birdnet_edge.models.frontend import AudioFrontendLayer

# 'efficientnet_b0_n6': EfficientNet-B0 with ReLU6, no squeeze-and-excite and a bounded residual stream
# (models/efficientnet.py); 'efficientnet_b0_n6w' the same with wider bottlenecks.
BACKBONES = ("efficientnet_b0_n6", "efficientnet_b0_n6w")
_STAGE_TABLES = {"efficientnet_b0_n6": B0_BLOCKS, "efficientnet_b0_n6w": B0_WIDE_BLOCKS}


def build_model(
    num_mels: int,
    spec_width: int,
    sample_rate: int,
    chunk_duration: float,
    embeddings_size: int,
    num_classes: int,
    backbone: str = "efficientnet_b0_n6",
    b0_blocks: tuple | list | None = None,
    dropout_rate: float = 0.5,
    drop_connect: float = DROP_CONNECT_RATE,
) -> tf.keras.Model:
    """Build the uncompiled model: waveform in, one sigmoid score per class out.

    Args:
        num_mels: Number of frontend bands.
        spec_width: Frontend frames (the spectrogram width).
        sample_rate: Sampling rate (Hz).
        chunk_duration: Chunk duration (seconds).
        embeddings_size: Channels of the backbone's top conv (the pooled embedding).
        num_classes: Number of output classes.
        backbone: One of ``BACKBONES``.
        b0_blocks: Stage table replacing the backbone's own, (expand, kernel, repeats,
            channels, first stride) per stage (``efficientnet.parse_blocks``).
        dropout_rate: Dropout rate before the classifier head.
        drop_connect: Stochastic-depth rate of the backbone's last block.

    Returns:
        Uncompiled Keras model on ``[B, sample_rate * chunk_duration, 1]``.

    Raises:
        ValueError: If the chunk is 65,536 samples or longer (the STM32N6 input limit), or on an
            unknown backbone.
    """
    if backbone not in BACKBONES:
        raise ValueError(f"backbone '{backbone}' not in {BACKBONES}")
    samples = int(sample_rate * chunk_duration)
    if samples >= (1 << 16):
        raise ValueError(
            f"STM32N6 constraint: input length (sample_rate*chunk_duration={samples}) must be < 65536.\n"
            f"Use --sample_rate 16000 or --chunk_duration 2."
        )

    inputs = tf.keras.Input(shape=(samples, 1), name="raw_audio_input")
    x = AudioFrontendLayer(
        mel_bins=num_mels,
        spec_width=spec_width,
        sample_rate=sample_rate,
        chunk_duration=chunk_duration,
        name="audio_frontend",
    )(inputs)
    blocks = tuple(tuple(int(v) for v in b) for b in b0_blocks) if b0_blocks else _STAGE_TABLES[backbone]
    x = efficientnet_b0_backbone(x, embeddings_size, blocks=blocks, drop_connect=drop_connect)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    # Keep the head in float32: under a mixed_float16 policy a float16 sigmoid
    # saturates well before the loss does, which stalls training.
    outputs = layers.Dense(num_classes, activation="sigmoid", name="pred", dtype="float32")(x)
    return tf.keras.models.Model(inputs, outputs, name="birdnet_edge")
