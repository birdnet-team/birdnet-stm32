# Pre-trained Models

Trained and converted models are published as GitHub release assets. Each model
takes 2.5 s of audio at 24 kHz.

| Model | Release | Classes | Compute per chunk | INT8 size |
|---|---|---|---:|---:|
| **`BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw`** | [v2.6](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.6) (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 69 ms | 8.0 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.4_Raw` | [v2.4](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | 1,007 bird species, 6 non-bird sounds | 62 ms | 5.6 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.3_Raw` | [v2.3](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | 1,007 bird species, 6 non-bird sounds | 91 ms | 13.2 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` | [v2.0](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | 1,007 bird species, 6 non-bird sounds | 53 ms | 2.1 MB |
| `BirdNET_Tiny_N6_USNE_90_V1.9_Raw` | [v1.9](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v1.9) | 90 bird species of the northeastern United States, 6 non-bird sounds | 22 ms | 1.2 MB |

Which one to use:

- **2.6 Raw** has the most species and the best ranking of all releases.
- **2.4 Raw** is the smallest global raw model.
- **2.3 Raw** finds slightly more calls at a threshold of 0.5 on the 1,007
  species, at a higher compute cost.
- **2.0 Hybrid** is the hybrid model. It takes a spectrogram that the firmware
  computes on the Cortex-M55; raw models take the waveform and run entirely on
  the NPU.
- **1.9 Raw** covers 90 species of the northeastern United States.

Notes for 2.6 Raw:

- It replaces 2.5 Raw: same outputs in the same order, same speed, higher
  scores.
- Its engine and power-tool outputs need a lower threshold than the other
  outputs.
- It needs firmware 2.5.0 or later.
- Its first 1,013 outputs are the outputs of 2.0 to 2.4 in the same order.

Smaller models for one region are in `BirdNET_Tiny_N6_REGIONAL_V2.6_Raw.zip` on
the same release page: Guatemala, Europe, North America, Central America and the
Caribbean, South America, Africa, Asia, Oceania. Each has 300 birds (Guatemala
301), up to 36 other outputs, 59 ms of compute per chunk and 4.7 MB. For other places or
your own list, use
[`select-classes`](conversion.md#smaller-models-for-a-place-or-a-species-list).

The [changelog](https://github.com/birdnet-team/birdnet-stm32/blob/master/CHANGELOG.md)
describes every release.

## What's in a bundle

Every file in a bundle shares one basename,
`BirdNET_Tiny_N6_<REGION>_<SPECIES>_V<VERSION>_<FRONTEND>`. The species count
covers bird species only and is rounded to thousands from 1,000 on (`1K`, `3K`).
The exact output list is `_labels.txt`.

| File | Use it for |
|---|---|
| `<basename>_INT8.tflite` | The model you flash to the STM32N6 |
| `<basename>_model_config.json` | Input, frontend and class contract; drives the firmware configuration |
| `<basename>_labels.txt` | Ordered output labels |
| `<basename>_FP32.keras` | Host inference, fine-tuning, re-conversion |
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

Chaining the two reproduces `_INT8.tflite`. The firmware runs a single network,
so `_INT8.tflite` is the file you flash. The split lets a species-list change
ship as a new classifier without resending the backbone; see
[Updating the head against a flashed backbone](conversion.md#updating-the-head-against-a-flashed-backbone).

!!! warning "The model, config, and labels are one contract"
    The TFLite model, `_model_config.json` and `_labels.txt` describe a single
    trained model. Keep them together and do not mix files across bundles or
    versions: the frontend parameters and the output order will not match.

## Benchmark results

<a id="the-global-benchmark-20"></a>

The scores of every release on the public WABAD benchmark, the precision-recall
curves and the compute cost on the device are on the [Benchmarks](benchmarks.md)
page.

## Running a bundle on the board

1. Install the toolchain and create `config.json`. See
   [Deployment](deployment.md).
2. Prepare an SD card with test audio. See
   [SD card preparation](deployment.md#sd-card-preparation). The sample rate of
   the WAV files must match `sample_rate` in `_model_config.json`; other files
   are skipped.
3. Compile, flash and run:

    ```bash
    # The globs pick the files out of the extracted bundle.
    BUNDLE=~/Downloads/<bundle>

    python -m birdnet_stm32 board-test \
      --model_path    "$BUNDLE"/*_INT8.tflite \
      --model_config  "$BUNDLE"/*_model_config.json \
      --labels        "$BUNDLE"/*_labels.txt
    ```

`board-test` compiles the model with `stedgeai`, flashes the board over serial,
runs inference on the first chunk of every WAV file on the SD card and prints
the top predictions. Add `--save_results results.csv` to save them.

## Validating on device

Bundles do not include validation inputs. To run `stedgeai validate` on a
downloaded model, supply your own audio (see
[Deployment](deployment.md#step-6-validate-on-device)) or run
[conversion](conversion.md) locally, which writes a validation set.
