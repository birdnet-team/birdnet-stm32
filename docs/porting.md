# Port to Another Device

A device needs a runtime for one of the model files and the audio processing
around it. [Input and Output Contract](inference.md) specifies that processing.
This page has the code to start from and the test vectors to check a port with.

[Platforms](platforms/index.md) lists what has been run or compiled so far. For
another input length, [convert](conversion.md#input-length) the `_FP32.keras` file.

## Which file to take

| Target | File |
|---|---|
| CPU with TensorFlow Lite or LiteRT | `_INT8.tflite` |
| NPU with a compiler for INT8 TFLite | `_INT8.tflite`; if the compiler rejects the float scaling at the output, `_INT8_backbone.tflite` with `_INT8_classifier.tflite` on the CPU, or a file [converted](conversion.md#arguments) with `--single_output_step` |
| ONNX Runtime, or a compiler that quantizes by itself | `_FP32.onnx` |

## Reference code

The
[`reference/`](https://github.com/birdnet-team/birdnet-stm32/tree/master/reference)
directory holds:

- [`birdnet_edge_reference.py`](https://github.com/birdnet-team/birdnet-stm32/blob/master/reference/birdnet_edge_reference.py):
  the specification in one file. It needs NumPy, SoundFile, SciPy for
  resampling and a LiteRT, TensorFlow Lite or TensorFlow runtime, and nothing
  from this package.
- [`c/`](https://github.com/birdnet-team/birdnet-stm32/tree/master/reference/c):
  the windows and the peak normalization in portable C.
- [`vectors/`](https://github.com/birdnet-team/birdnet-stm32/tree/master/reference/vectors):
  a synthetic test recording and the value of every intermediate stage on it,
  for each released raw bundle from 1.7 on and for 2.0 Hybrid. The C code has no
  hybrid input; `firmware/Src/audio_stft.c` has it, for CMSIS-DSP.

```bash
# Run a bundle on a recording; --explain prints each stage's shape and range
python reference/birdnet_edge_reference.py --bundle <bundle-dir> --audio recording.wav --explain

# Keep every intermediate as .npy, to compare with your own
python reference/birdnet_edge_reference.py --bundle <bundle-dir> --audio recording.wav --dump stages/

# The C frontend: build on a host, run on the test signal, check every stage
make -C reference/c
reference/c/frontend_cli reference/vectors/test_signal.wav 2.5 > stages.jsonl
python reference/birdnet_edge_reference.py \
    --check-vectors reference/vectors/BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw.json --stages stages.jsonl
```

## Test vectors

```bash
# Check an implementation stage by stage against the recorded test vectors
python reference/birdnet_edge_reference.py --bundle <bundle-dir> \
    --check-vectors reference/vectors/<bundle>.json
```

`reference/vectors/test_signal.wav` is a 6 s synthetic recording (24 kHz, mono,
PCM16) with a sparse whistle, a frequency sweep and one loud transient.
`reference/vectors/<bundle>.json` records every chunk's stages:

| Key | Stage |
|---|---|
| `window` | the cut chunk of audio |
| `model_input` | the tensor the model is fed |
| `model_output` | the model's raw outputs (logits) |

Each input stage is summarized as its shape, sum, minimum, maximum and first
eight values in row-major order; `model_output` holds every value. `pooled`
holds the recording's pooled probabilities.

A frontend port that prints its stages as JSON lines in this format, as
`reference/c/frontend_cli` does, is checked with `--check-vectors <vectors>
--stages <file>` without a model or a runtime.

A correct port agrees to about 1e-4 relative on every input stage and within
one or two INT8 output steps on the model output; detections at 0.5 match
exactly. `--check-vectors` applies these tolerances.

Two tests keep the pieces in step: `tests/test_reference_implementation.py`
checks that the reference and the training package build identical model
inputs, and `tests/test_reference_c.py` that `reference/c` reproduces the
recorded vectors.

## Common mistakes

- normalizing a whole file instead of each chunk,
- dividing by the chunk's mean instead of its largest absolute sample,
- cutting the last chunk short instead of right-aligning it.

Compare on audio that the model recognizes. On background audio a broken port
and a correct one both return low scores.

## Agreement of the reference and the package

The reference script and this package's evaluation path agree on field audio.
Over 60 chunks of a 10-minute recording:

| | Difference |
|---|---|
| median score difference | 0.00000 |
| mean | 0.00055 |
| worst single chunk | 0.051 |
| same detections at 0.5 | 100% |
