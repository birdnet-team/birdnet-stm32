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

Every constant comes from the bundle's `*_model_config.json`: `sample_rate`,
`chunk_duration` and `output_activation`. Class order comes from
`*_labels.txt`. Read them from the bundle; they can differ between bundles.

The model computes its spectrogram inside the network, so the caller only
normalizes the waveform.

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

## From chunks to detections

Pool each class over the chunks of a recording with max, as in the
evaluation of these models. Then apply the detection threshold.

0.5 is the reported operating point. A lower threshold finds more calls at
lower precision; [Benchmarks](benchmarks.md) has the recall at 0.25 and 0.5.
`detect` reports each chunk by itself instead of pooling them, so a detection
keeps its time.
