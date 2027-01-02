# Models

Trained and converted models are published as GitHub release assets. Each model
takes 2.5 s of audio at 24 kHz.

| Model | Release | Classes | INT8 size | PC, one core | STM32N6 |
|---|---|---|---:|---:|---:|
| **`BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw`** | [v2.6](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6) (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 8.0 MB | 16 ms | 69 ms |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.4_Raw` | [v2.4](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | 1,007 bird species, 6 non-bird sounds | 5.6 MB | 16 ms | 62 ms |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.3_Raw` | [v2.3](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | 1,007 bird species, 6 non-bird sounds | 13.2 MB | 27 ms | 91 ms |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` | [v2.0](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | 1,007 bird species, 6 non-bird sounds | 2.1 MB | 4 ms | 53 ms |
| `BirdNET_Tiny_N6_USNE_90_V1.9_Raw` | [v1.9](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v1.9) | 90 bird species of the northeastern United States, 6 non-bird sounds | 1.2 MB | 5 ms | 22 ms |

Times are for one 2.5 s chunk; [Benchmarks](benchmarks.md#cost-on-the-device)
has the conditions. The `N6` in the names stands for the STM32N6; the files run
on other [platforms](platforms/index.md) as well.

Which one to use:

- **2.6 Raw** has the most species and the best ranking of all releases.
- **2.4 Raw** is the smallest global raw model.
- **2.3 Raw** finds slightly more calls at a threshold of 0.5 on the 1,007
  species, at a higher compute cost.
- **2.0 Hybrid** is the fastest global model on a PC. Its input is a
  [spectrogram](#hybrid-models), which costs time on a microcontroller.
- **1.9 Raw** covers 90 species of the northeastern United States.

Notes for 2.6 Raw:

- Its engine and power-tool outputs need a lower threshold than the other
  outputs.
- Its first 1,013 outputs are the outputs of 2.0 to 2.4 in the same order.

The [changelog](https://github.com/birdnet-team/birdnet-stm32/blob/master/CHANGELOG.md)
describes every release.

## What runs with this version

| Model | `detect`, `evaluate`, `select-classes` | `convert` from the `.keras` file | STM32N6 |
|---|---|---|---|
| 2.0 to 2.6 Raw | yes | INT8, FP16 and ONNX, any [length](conversion.md#input-length) and [rate](conversion.md#sampling-rate) | yes |
| 2.6 regional | yes | no `.keras` file | yes |
| 2.0 Hybrid | yes | INT8, FP16 and ONNX for 2.5 s at 24 kHz | yes |
| 1.x | not supported | not supported | not supported |

The scores are those of release 2.6 of the repository. For a 1.x model, and to
train a model with the network of 2.0 and 2.1 or with the hybrid input, use that
release.

### Hybrid models

A raw model takes audio and computes its spectrogram itself. A hybrid model takes
a spectrogram: the program or the device computes a Fourier transform before each
run. The config of a hybrid model says `"audio_frontend": "hybrid"`.

- `detect`, `evaluate`, `convert` and the firmware compute the spectrogram. Nothing
  changes in how you call them. Your own program has to compute it as in
  [Hybrid models](inference.md#hybrid-models).
- The input is always 2.5 s at 24 kHz. `--chunk_duration` and `--sample_rate` do not
  apply.
- `finetune-head`, `equalize` and `train`, with and without `--qat`, do not take
  hybrid models.

## Regional models

`BirdNET_Tiny_N6_REGIONAL_V2.6_Raw.zip` on the page of release
[v2.6](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6) holds
eight smaller models, one folder each: Guatemala, Europe, North America, Central
America and the Caribbean, South America, Africa, Asia, Oceania. Each has 300
birds (Guatemala 301), up to 36 other outputs and 4.7 MB. A chunk takes 16 ms on
one PC core and 59 ms on the STM32N6.

For other places or your own list, use
[`select-classes`](species-lists.md).

## Precision

Every file name carries the precision of the stored computation.

| Precision | File | For |
|---|---|---|
| INT8 | `_INT8.tflite` | NPUs, small devices and PCs; float32 audio input and float32 output |
| FP32 | `_FP32.keras`, `_FP32.onnx` | Retraining, conversion for other runtimes, other tools |

## What's in a bundle

Every file in a bundle shares one basename,
`BirdNET_Tiny_N6_<REGION>_<SPECIES>_V<VERSION>_<FRONTEND>`. The species count
covers bird species only and is rounded to thousands from 1,000 on (`1K`, `3K`).
The exact output list is `_labels.txt`.

| File | Use it for |
|---|---|
| `<basename>_INT8.tflite` | The model to run on a device or a PC |
| `<basename>_model_config.json` | Input, frontend and class contract |
| `<basename>_labels.txt` | Ordered output labels |
| `<basename>_FP32.keras` | Host inference, fine-tuning, conversion for [another input length](conversion.md#input-length) |
| `<basename>_original_FP32.keras` | The trained checkpoint before the post-training steps, for retraining |
| `<basename>_FP32.onnx` | Host and interchange inference |
| `<basename>_model_card.md` | Contract, provenance, measured accuracy and on-board timing |
| `LICENSE-MODELS.md`, `ACCEPTABLE_USE.md` | See [License & Acceptable Use](license.md) |

Labels in 2.x bundles read `<scientific name>_<common name>`, as in BirdNET:
`Cardinalis cardinalis_Northern Cardinal`, `Canis familiaris_Domestic Dog`.
Non-bird outputs that are not a species repeat their name (`Engine_Engine`).
1.x bundles use lowercase machine names (`northern_cardinal`).

A bundle whose model was exported split also carries the two halves:

| File | Use it for |
|---|---|
| `<basename>_INT8_backbone.tflite` | Audio to embeddings |
| `<basename>_INT8_classifier.tflite` | Embeddings to scores, in the order of `_labels.txt` |

Chaining the two reproduces `_INT8.tflite`. With the split, a change of the
species list ships as a new classifier without resending the backbone; see
[Updating the head against a flashed backbone](conversion.md#updating-the-head-against-a-flashed-backbone).
Some [accelerators](platforms/coral-ethos-u.md#coral-edge-tpu) take the backbone
only.

!!! warning "The model, config, and labels are one contract"
    The TFLite model, `_model_config.json` and `_labels.txt` describe a single
    trained model. Keep them together and do not mix files across bundles or
    versions: the frontend parameters and the output order will not match.

## Benchmark results

<a id="the-global-benchmark-20"></a>

The scores of every release on the public WABAD benchmark, the precision-recall
curves and the compute cost are on the [Benchmarks](benchmarks.md)
page.

## Running a bundle

[Run on Audio](detect.md) covers PCs and small computers,
[Board Quick Start](platforms/stm32n6/index.md) the STM32N6570-DK.
