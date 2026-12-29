# Adding a Frontend

Audio frontends are defined in `birdnet_edge/models/frontend.py`. Each
frontend transforms a specific input representation (waveform, STFT, mel
spectrogram, etc.) into a fixed-size tensor for the backbone.

## Steps

### 1. Register the frontend name

Add the canonical name to `VALID_FRONTENDS` in `frontend.py`:

```python
VALID_FRONTENDS = ("librosa", "hybrid", "raw", "your_frontend")
```

### 2. Implement the frontend branch

In the `AudioFrontendLayer.call()` method, add a branch for your frontend:

```python
elif self.mode == "your_frontend":
    x = self._your_frontend_ops(inputs)
```

Keep the implementation as a sequence of standard Keras layers (Conv2D,
DepthwiseConv2D, BatchNormalization, ReLU6, etc.) so it runs on the NPU.

### 3. Define the input shape

In `AudioFrontendLayer.build()` or the model builder, specify the expected
input shape for your frontend. The model builder in `dscnn.py` uses this to
construct the correct `Input` layer.

### 4. Add magnitude scaling support

If your frontend produces a spectrogram-like output, apply the
`MagnitudeScalingLayer` after your frontend's feature extraction:

```python
x = self.mag_layer(x)  # PWL or none
```

### 5. Update the data pipeline

Add preprocessing in `birdnet_edge/data/generator.py` and, when appropriate,
the reusable feature implementation in `birdnet_edge/audio/spectrogram.py`.
The data generator must produce inputs in the exact shape the model expects.

### 6. STM32N6 compatibility checklist

Before merging, verify:

- [ ] The [checklist for the STM32N6](../platforms/stm32n6/limits.md#checklist-for-a-new-model-or-frontend) passes
- [ ] Cosine similarity > 0.95 after PTQ

### 7. Add tests

Create `tests/test_frontend_your_frontend.py` with:

- Output shape test for known input dimensions
- Magnitude scaling integration test
- Round-trip test: build model → export TFLite → run inference

### 8. Update documentation

- Add a section to `docs/dev/audio-frontends.md`
- Update the frontend list in `docs/index.md` and `docs/training.md`
- Update the mermaid diagram in `docs/dev/architecture.md`
