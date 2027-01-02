"""Write ``tests/fixtures/edge_bundle``: a bundle of a tiny untrained model, for the tests that run without TensorFlow.

    python tests/fixtures/make_edge_bundle.py

It has the files of a release: INT8 for 3 s and 2.5 s, FP16 for any length at 8 and 24 kHz, one config per input length and the labels.
"""

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_builder import tiny_model  # noqa: E402

from birdnet_edge.audio.io import peak_normalize  # noqa: E402
from birdnet_edge.conversion.input_length import fixed_length_model  # noqa: E402
from birdnet_edge.conversion.pwl_split import split_pwl  # noqa: E402
from birdnet_edge.conversion.quantize import convert_to_tflite  # noqa: E402
from birdnet_edge.conversion.sampling_rate import convert_sampling_rates  # noqa: E402
from birdnet_edge.training.config import ModelConfig  # noqa: E402

RATE = 8000
LABELS = ["Parus major_Great Tit", "Engine_Engine", "Turdus merula_Eurasian Blackbird"]


def recording(seconds: float, seed: int) -> np.ndarray:
    """Tones of random pitch and loudness over weak noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    pitch = np.repeat(rng.uniform(0.2, 2.5, n // 2000 + 1), 2000)[:n]
    loudness = np.repeat(rng.uniform(0, 1, n // 2000 + 1) ** 4, 2000)[:n]
    return (loudness * np.sin(np.cumsum(pitch)) + rng.normal(0, 0.01, n)).astype(np.float32)


def main() -> None:
    """Build, convert and write the bundle."""
    folder = Path(__file__).parent / "edge_bundle"
    folder.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(0)
    model = tiny_model(sample_rate=RATE, chunk_duration=2.5, spec_width=128, num_mels=16)
    # Its own statistics and a wider final layer, so that the scores differ between recordings.
    batch = peak_normalize(np.stack([recording(2.5, i) for i in range(16)]))[..., None]
    norms = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
    for layer in norms:
        layer.momentum = 0.0
    for _ in range(2 * len(model.layers)):
        model(batch, training=True)
    embedding = tf.keras.Model(model.inputs, model.get_layer("gap").output)(batch).numpy()
    head = model.get_layer("pred")
    kernel = head.kernel.numpy() * 2 / embedding.std(axis=0).mean()
    head.set_weights([kernel, -(embedding @ kernel).mean(axis=0)])
    head.activation = tf.keras.activations.linear

    config = ModelConfig(
        sample_rate=RATE,
        num_mels=16,
        spec_width=128,
        embeddings_size=32,
        output_activation="logit",
        num_classes=3,
        class_names=LABELS,
    )
    config.save(folder / "Tiny_model_config.json")
    (folder / "Tiny_labels.txt").write_text("\n".join(LABELS) + "\n")
    (folder / "Tiny_FP16.tflite").write_bytes(convert_sampling_rates(model, (RATE, 24000)))
    for seconds in (2.5, 3.0):
        samples = [[peak_normalize(recording(seconds, 100 + i))[None, :, None]] for i in range(32)]
        path = folder / f"Tiny_INT8_{seconds:g}s.tflite"
        convert_to_tflite(split_pwl(fixed_length_model(model, seconds)), lambda s=samples: s, str(path))
    at_3_s = {**config.to_dict(), "chunk_duration": 3.0, "spec_width": 160}
    (folder / "Tiny_INT8_3s_model_config.json").write_text(json.dumps(at_3_s, indent=2) + "\n")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})


if __name__ == "__main__":
    main()
