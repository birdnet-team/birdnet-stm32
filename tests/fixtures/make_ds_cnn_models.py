"""Write ``tests/fixtures/ds_cnn``: two small models as releases up to 2.1 have them, and their scores.

It needs the code of release 2.6 (tag ``v2.6``), which builds DS-CNN and hybrid models. In a checkout of it:

    PYTHONPATH=. python <this repository>/tests/fixtures/make_ds_cnn_models.py
"""

import json
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from birdnet_stm32.evaluation.metrics import make_chunks_for_file
from birdnet_stm32.models.dscnn import build_dscnn_model
from birdnet_stm32.training.config import ModelConfig

HERE = Path(__file__).resolve().parent
SIGNAL = HERE.parent.parent / "reference" / "vectors" / "test_signal.wav"
WAVEFORM = {"raw_magnitude": "l1", "raw_bank": "fused", "raw_exposure_gain": 16.0, "raw_exposure_mode": "compress"}
SPECTROGRAM = {"raw_magnitude": "alpha_max", "raw_bank": "pair", "raw_exposure_gain": 1.0}
DESIGNS = {
    "raw": {"audio_frontend": "raw", "spec_width": 448, **WAVEFORM},
    "hybrid": {"audio_frontend": "hybrid", "spec_width": 384, **SPECTROGRAM},
}


def save_compressed(model: tf.keras.Model, path: Path) -> None:
    """Save a model and compress the file, which Keras leaves uncompressed."""
    model.save(path)
    with zipfile.ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            archive.writestr(name, data)


def main() -> None:
    """Build, save and score both models."""
    folder = HERE / "ds_cnn"
    folder.mkdir(exist_ok=True)
    scores = {}
    for name, design in DESIGNS.items():
        tf.keras.utils.set_random_seed(1)
        compression = "sqrt" if name == "hybrid" else "none"
        shared = dict(num_mels=16, embeddings_size=16, alpha=0.25, dw_kernel_size=5, stage_widths=[32, 64, 64, 64])
        model = build_dscnn_model(sample_rate=24000, chunk_duration=2.5, num_classes=3, **shared, **design)
        read = {"sample_rate": 24000, "chunk_duration": 2.5, "num_mels": 16, "input_compression": compression, **design}
        inputs = np.stack(make_chunks_for_file(str(SIGNAL), read, name, "pwl", 512, 1.25))
        # Weights as of a trained model: every tensor differs from its initial value, and the statistics fit the input.
        model.set_weights([w * np.random.uniform(0.7, 1.3, w.shape) for w in model.get_weights()])
        for _ in range(500):
            model(inputs, training=True)
        model.get_layer("pred").set_weights([w * 5 for w in model.get_layer("pred").get_weights()])
        save_compressed(model, folder / f"{name}.keras")
        config = ModelConfig(
            sample_rate=24000,
            chunk_duration=2.5,
            hop_length=60000 // design["spec_width"],
            input_compression=compression,
            num_classes=3,
            class_names=["a", "b", "c"],
            **shared,
            **design,
        ).to_dict()
        for key in ("backbone", "b0_blocks", "attention_stages", "class_logit_max"):  # added after 2.1
            del config[key]
        (folder / f"{name}_model_config.json").write_text(json.dumps(config, indent=2) + "\n")
        scores[name] = np.round(model(inputs, training=False).numpy().astype(float), 7).tolist()
    (folder / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")


if __name__ == "__main__":
    main()
