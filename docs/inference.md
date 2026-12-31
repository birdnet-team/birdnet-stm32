# Input and Output Contract

A released bundle is a TFLite model plus the constants needed to feed it. This
page specifies every step between an audio file and a detection.

[`detect`](detect.md) does all of this. Read on if you write your own program
or firmware; [Port to Another Device](porting.md) has the reference code and the
test vectors.

## The pipeline

| # | Step |
|---|---|
| 1 | Read audio as mono float32 at the model's sample rate; PCM16 is scaled by 1/32768 |
| 2 | Cut into chunks: `chunk_duration` long, half that as hop |
| 3 | Divide each chunk by its peak |
| 4 | Run the model, one chunk at a time |
| 5 | Apply the sigmoid if the bundle emits logits |
| 6 | Pool chunks into per-file scores (max) and threshold |

Step 1 averages the channels and resamples with a polyphase filter, as in
training. Any good band-limited resampler stays within the tolerances of the
test vectors.

Every constant comes from the model's `*_model_config.json`: `sample_rate`,
`chunk_duration` and `output_activation`. Class order comes from
`*_labels.txt`. Read them from the bundle; they can differ between bundles. A
bundle with INT8 files of several input lengths has a config for each: the one
with the name of the file, or else the one without precision and length.

The model computes its spectrogram inside the network, so the caller only
normalizes the waveform. The one exception is a [hybrid model](#hybrid-models).

## Chunks

A chunk is `chunk_duration` seconds long (2.5 s in every released bundle).
Chunks step by half that (1.25 s), so a call on a chunk boundary is whole in the
next chunk.

The last chunk is right-aligned to the end of the recording, not zero-padded.
A recording shorter than one chunk is zero-padded once, at the end. Six
seconds of audio give chunks starting at 0, 1.25, 2.5 and 3.5 s.

## Normalization

Divide each chunk by its own largest absolute sample, `x / (max|x| + 1e-6)`.
Normalize per chunk, not per file.

## Hybrid models

2.0 Hybrid takes a spectrogram instead of the normalized waveform. Its config says
`"audio_frontend": "hybrid"` and gives `fft_length` (512) and `spec_width` (384
frames). In place of step 3, for each chunk:

1. The hop is the length of the chunk divided by `spec_width`, rounded down: 156
   samples.
2. Put 256 zeros on both sides of the chunk. Frame `t` is the 512 samples from
   `156 t` on.
3. Multiply each frame by the periodic Hann window, `0.5 - 0.5 cos(2πn / 512)`.
4. Take the magnitudes of its Fourier transform, without scaling, for the bins 0 to
   255. The bin at 12 kHz is dropped.
5. Take the square root of every value.
6. Scale the chunk to 0 to 1: `(S - min) / (max - min + 1e-10)`.

The input tensor is `[1, 256, 384, 1]`: bins, then frames. The peak normalization is
not needed. `hybrid_input()` in `reference/birdnet_edge_reference.py` is this
computation, and `firmware/Src/audio_stft.c` has it in C.

## Model output

The INT8 models take and return float32; quantization is internal. The output
is one value per class, in the order of `*_labels.txt`.

Check `output_activation` in the config:

| Value | Output | What to do |
|---|---|---|
| `logit` | Logits | Apply `1 / (1 + exp(-x))`, or compare logits against `log(t / (1 - t))` |
| `sigmoid` or absent | Probabilities in [0, 1] | Use them as they are |

Thresholding logits is exact, since the sigmoid is monotonic: a threshold of
0.5 becomes 0.0, and 0.25 becomes −1.0986.

## Any-length files

`_FP16.tflite` and `_FP32.onnx` as [`convert`](conversion.md#input-length) writes
them take inputs of any length from about 1.25 s. They divide the input by its
peak themselves, so step 3 is not needed; an input that is already normalized
gives the same scores.

The TFLite file takes one input at a time, `[1, samples, 1]` in float32. Set the
length before the call:

```python
from ai_edge_litert.interpreter import Interpreter

model = Interpreter("my_model_FP16.tflite")
audio_in = model.get_input_details()[0]["index"]
model.resize_tensor_input(audio_in, [1, len(chunk), 1])
model.allocate_tensors()
model.set_tensor(audio_in, chunk.reshape(1, -1, 1))
model.invoke()
scores, stretch_scores, stretch_starts = (model.get_tensor(d["index"]) for d in model.get_output_details())
```

| Output | Shape | Content |
|---|---|---|
| `scores` | `[1, classes]` | The result: the best score of every class |
| `stretch_scores` | `[stretches, classes]` | The score of every class in every stretch |
| `stretch_starts` | `[stretches]` | First sample of every stretch, INT32 |

An input up to 3 s is one stretch. A longer one is scored in stretches of 2.5 s,
about one every 1.2 s, the last one at the end. `scores` is all that is needed
unless the time of a call within the chunk matters. The ONNX file has `scores`
alone and takes batches.

## Sampling rates

`_FP16.tflite` has one TFLite signature for each of these rates. A call without a
signature, as above, takes 24 kHz.

| Rate of the input | Signature | Sound that the model hears |
|---|---|---|
| 16,000 Hz | `sample_rate_16000` | up to 8 kHz |
| 22,050 Hz | `sample_rate_22050` | up to 11 kHz |
| 24,000 Hz | `sample_rate_24000` | up to 12 kHz |
| 32,000 Hz | `sample_rate_32000` | up to 12 kHz |
| 44,100 Hz | `sample_rate_44100` | up to 12 kHz |
| 48,000 Hz | `sample_rate_48000` | up to 12 kHz |

```python
model = Interpreter("my_model_FP16.tflite")
run = model.get_signature_runner("sample_rate_48000")
scores = run(audio=chunk.reshape(1, -1, 1))["scores"]  # chunk: float32 at 48 kHz, any length
```

The runner sets the input length by itself. It returns the three outputs above by
name; `stretch_starts` counts samples at the rate of the signature.

Everything above 12 kHz is discarded at every rate. The model cannot detect the rate of
its input: with the wrong signature it gives wrong scores and no error. Resample audio at
any other rate to one of the six. An INT8 or ONNX file takes one rate, `sample_rate` in
its config; [`convert --sample_rate`](conversion.md#sampling-rate) makes one for another.

## From chunks to detections

Pool each class over the chunks of a recording with max, as in the
evaluation of these models. Then apply the detection threshold.

0.5 is the reported operating point. A lower threshold finds more calls at
lower precision; [Benchmarks](benchmarks.md) has the recall at 0.25 and 0.5.
`detect` reports each chunk by itself instead of pooling them, so a detection
keeps its time.
