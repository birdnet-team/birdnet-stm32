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
| 2 | Cut into windows: `chunk_duration` long, half that as hop |
| 3 | `raw`: divide each window by its peak. `hybrid`: magnitude STFT, compress, min-max normalize |
| 4 | Run the model, one window at a time |
| 5 | Apply the sigmoid if the bundle emits logits |
| 6 | Pool windows into per-file scores (max) and threshold |

Step 1 averages the channels and resamples with a polyphase filter, as in
training. Any good band-limited resampler stays within the tolerances of the
test vectors.

Every constant comes from the bundle's `*_model_config.json`: `sample_rate`,
`chunk_duration`, `audio_frontend`, `fft_length`, `spec_width`,
`input_compression`, and `output_activation`. Class order comes from
`*_labels.txt`. Read them from the bundle; they can differ between bundles.

The two frontends differ only in step 3. A `raw` model computes its spectrogram
inside the network, so the caller only normalizes the waveform. A `hybrid`
model needs a magnitude STFT computed outside the network.

## Windows

Windows are `chunk_duration` seconds long (2.5 s in every released bundle) and
step by half that (1.25 s), so a call on a window boundary is whole in the next
window.

The last window is right-aligned to the end of the recording, not zero-padded.
A recording shorter than one window is zero-padded once, at the end. Six
seconds of audio give windows starting at 0, 1.25, 2.5 and 3.5 s.

## Normalization

- **`raw`:** divide each window by its own largest absolute sample,
  `x / (max|x| + 1e-6)`. Normalize per window, not per file.
- **`hybrid`:** no peak normalization is needed. The spectrogram is min-max
  normalized to [0, 1] in step 3, which removes the recording gain.

## The hybrid spectrogram

Specified in detail in [Spectrogram Input](dev/spectrogram-input.md). Each of
these six details changes the model's input:

1. **The hop follows from the frame count**: `hop = samples // spec_width`. For
   2.5 s at 24 kHz into 384 frames, that is 156 samples.
2. **The STFT is centered.** Zero-pad the window by `fft_length / 2` on both
   sides first, so frame *i* is centered on sample *i · hop*, not started there.
3. **A periodic Hann window**, `0.5 − 0.5 cos(2πn / N)`: SciPy's and librosa's
   `sym=False`.
4. **Drop the Nyquist bin.** An `fft_length` of 512 gives 256 rows. The FFT is
   unscaled.
5. **Compress** per `input_compression`: `sqrt` in every released hybrid bundle.
6. **Min-max normalize** the window's whole spectrogram to [0, 1]:
   `(S − min) / (max − min + 1e-10)`.

The result is `[fft_length // 2, spec_width, 1]` float32, frequency-major:
`[256, 384, 1]` for the released hybrid bundles.

## Model output

The INT8 models take and return float32; quantization is internal. The output
is one value per class, in the order of `*_labels.txt`.

Check `output_activation` in the config:

| Value | Output | What to do |
|---|---|---|
| `logit` (every model from 1.5 on) | Logits | Apply `1 / (1 + exp(-x))`, or compare logits against `log(t / (1 - t))` |
| `sigmoid` or absent (1.0 to 1.4) | Probabilities in [0, 1] | Use them as they are |

Thresholding logits is exact, since the sigmoid is monotonic: a threshold of
0.5 becomes 0.0, and 0.25 becomes −1.0986.

## From windows to detections

Pool each class over the windows of a recording with max, as in the
evaluation of these models. Then apply the detection threshold.

0.5 is the reported operating point. A lower threshold finds more calls at
lower precision; [Benchmarks](benchmarks.md) has the recall at 0.25 and 0.5.
`detect` reports each window by itself instead of pooling them, so a detection
keeps its time.
