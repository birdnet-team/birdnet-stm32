---
description: "Use when modifying audio ingestion, data generator pipelines, and augmentations."
applyTo: "birdnet_edge/audio/**/*.py"
---

# Audio Processing Conventions

When working in `birdnet_edge/audio/`, strictly observe these rules:

## Resampling
- Always `fast_resample(waveform, orig_sr, target_sr)` or specify sampling rates strictly.
- Always assume normalized [-1.0, 1.0] `float32` arrays for internal python operations.
- Avoid passing integers to downstream `tf.keras.layers`.

## Signal Processing & Shape Rules
- The model takes the peak-normalized waveform and computes its spectrogram itself; the data pipeline does no spectrogram work.
- The input is limited to fewer than 65536 samples on STM32N6 (e.g., 24000Hz * 2s = 48000). Avoid going above.

## Dtypes & Scaling Constraints
- `tf.float32` must be used throughout the network build until PTQ (quantization) converts internals to `tf.int8`.
- Model I/O remains `tf.float32`. Do not force inputs to be integer values in the Python data pipeline before feeding `model.predict`.
- The magnitude curve is piecewise linear (`pwl`) because it quantizes well. Avoid a log (`db`) curve as it produces poor INT8 ranges.