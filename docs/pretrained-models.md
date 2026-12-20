# Pre-trained Models

Trained and converted models are published as GitHub release assets. Each model
takes 2.5 s of audio at 24 kHz.

| Model | Release | Classes | Compute per chunk | INT8 size |
|---|---|---|---:|---:|
| **`BirdNET_Tiny_N6_GLOBAL_3K_V2.5_Raw`** | [v2.5](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.5) (latest) | 2,518 bird species, 295 other animal species, 6 non-bird sounds | 69 ms | 7.9 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.4_Raw` | [v2.4](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.4) | 1,007 bird species, 6 non-bird sounds | 62 ms | 5.6 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.3_Raw` | [v2.3](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.3) | 1,007 bird species, 6 non-bird sounds | 91 ms | 13.2 MB |
| `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` | [v2.0](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v2.0) | 1,007 bird species, 6 non-bird sounds | 53 ms | 2.1 MB |
| `BirdNET_Tiny_N6_USNE_90_V1.9_Raw` | [v1.9](https://github.com/birdnet-team/birdnet-stm32/releases/tag/v1.9) | 90 bird species of the northeastern United States, 6 non-bird sounds | 22 ms | 1.2 MB |

Which one to use:

- **2.5 Raw** has the most species.
- **2.4 Raw** is the smallest global raw model.
- **2.3 Raw** scores highest on the 1,007 species.
- **2.0 Hybrid** is the hybrid model. It takes a spectrogram that the firmware
  computes on the Cortex-M55; raw models take the waveform and run entirely on
  the NPU.
- **1.9 Raw** covers 90 species of the northeastern United States.

Notes for 2.5 Raw:

- It scores lower than 2.4 Raw at the same threshold. Use a lower threshold.
- Its engine and power-tool outputs need a lower threshold than the other
  outputs.
- It needs firmware 2.5.0 or later.
- Its first 1,013 outputs are the outputs of 2.0 to 2.4 in the same order.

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

The models are scored on **WABAD**
([Zenodo 14191524](https://zenodo.org/records/14191524)), a public passive
acoustic monitoring benchmark. Every score is from the INT8 model that gets
flashed, on 2.5 s windows at a 1.25 s hop, pooled over all sites.

| Metric | Meaning |
|---|---|
| Event recall | Share of annotated calls whose overlapping window scored above the threshold |
| Macro recall | Event recall averaged over species |
| Window cMAP | Average precision per species, averaged over species |
| Window AUPRC | One precision-recall curve over every window-species decision |

<a id="the-global-benchmark-20"></a>

### Global models (2.x)

All 61 WABAD sites on six continents. Each model is scored on the WABAD species
inside its output list.

| Model | Species | Calls | Event recall @0.25 | @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`..._3K_V2.5_Raw_INT8`** | 671 | 70,706 | 0.508 | 0.445 | 0.280 | 0.296 | 0.459 |
| **`..._3K_V2.5_Raw_INT8`**, the species of 2.4 | 437 | 59,652 | 0.544 | 0.477 | 0.358 | 0.348 | 0.494 |
| `..._1K_V2.4_Raw_INT8` | 437 | 59,652 | 0.581 | 0.519 | 0.394 | 0.341 | 0.492 |
| `..._1K_V2.3_Raw_INT8` | 434 | 59,418 | 0.616 | 0.547 | 0.424 | 0.362 | 0.510 |
| `..._1K_V2.2_Raw_INT8` | 434 | 59,418 | 0.499 | 0.401 | 0.329 | 0.309 | 0.445 |
| `..._1K_V2.1_Raw_INT8` | 434 | 59,418 | 0.355 | 0.274 | 0.220 | 0.241 | 0.356 |
| `..._1K_V2.0_Hybrid_INT8` | 434 | 59,418 | 0.269 | 0.183 | 0.134 | 0.209 | 0.303 |
| `..._1K_V2.0_Raw_INT8` | 434 | 59,418 | 0.244 | 0.165 | 0.120 | 0.190 | 0.282 |
| BirdNET+ V3.0 preview 3.1 (float, 135 M parameters) | 434 | 59,418 | 0.695 | 0.545 | 0.450 | 0.459 | 0.597 |

The last row is a server model, listed for scale. It does not run on this
hardware.

By region, event recall @0.5 / window AUPRC. The 2.5 column is scored on the
species of 2.4. The 2.4 and 2.5 columns use the current annotation mapping
(59,652 calls, 437 species); the call and species counts shown are those of the
earlier one (59,418 calls, 434 species).

| Region | Calls | Species | v2.0 Hybrid | v2.3 Raw | v2.4 Raw | v2.5 Raw |
|---|---:|---:|---|---|---|---|
| Europe | 29,344 | 163 | 0.250 / 0.404 | 0.597 / 0.574 | 0.563 / 0.556 | 0.520 / 0.543 |
| North America | 6,319 | 74 | 0.249 / 0.447 | 0.624 / 0.621 | 0.564 / 0.580 | 0.528 / 0.574 |
| South America | 7,594 | 96 | 0.172 / 0.242 | 0.531 / 0.449 | 0.495 / 0.413 | 0.455 / 0.428 |
| Central America & Caribbean | 6,627 | 88 | 0.059 / 0.232 | 0.488 / 0.513 | 0.477 / 0.499 | 0.393 / 0.506 |
| Oceania & Pacific | 5,517 | 15 | 0.024 / 0.615 | 0.516 / 0.732 | 0.546 / 0.713 | 0.537 / 0.718 |
| Asia | 2,152 | 24 | 0.017 / 0.205 | 0.154 / 0.332 | 0.160 / 0.332 | 0.138 / 0.336 |
| Africa | 1,865 | 25 | 0.060 / 0.292 | 0.318 / 0.382 | 0.284 / 0.430 | 0.254 / 0.419 |

![WABAD precision-recall curves by region for 2.3 Raw, 2.4 Raw, 2.5 Raw, BirdNET+ V3.0 Release and BirdNET V2.4](assets/wabad_pr_by_region.png)

The same comparison as curves: precision against recall over every
window-species decision, on the 434 species every plotted model covers, with the
BirdNET Tiny models in INT8 as flashed and the two BirdNET references in float.
Central and South America share the Neotropics panel, and Asia shares one with
Oceania and the Pacific.

### Non-bird outputs

Scored on 10,043 clips from sites held out of training: 3,475 with one of the
six sounds, 6,568 without.

| Output | Clips | v2.4 Raw AP | v2.5 Raw AP | v2.5 recall @0.5 |
|---|---:|---:|---:|---:|
| Human | 550 | 0.552 | 0.614 | 0.355 |
| Engine | 755 | 0.327 | 0.435 | 0.121 |
| Power tools | 1,526 | 0.303 | 0.577 | 0.117 |
| Siren | 78 | 0.809 | 0.856 | 0.795 |
| Gun | 497 | 0.570 | 0.743 | 0.539 |
| Dog | 69 | 0.430 | 0.460 | 0.304 |

Use a lower threshold than 0.5 for the engine and power-tool outputs.

### Northeastern United States (1.x)

Five northeastern WABAD sites (MABI, CB, SD, NL, FEU) with 3,794 annotated
calls. Each model is scored on the 44 species inside the 90-species output list.

| Model | Event recall @0.25 | @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|---:|
| **`..._90_V1.9_Raw_INT8`** | 0.441 | 0.370 | 0.369 | 0.351 | 0.430 |
| `..._90_V1.8_Raw_INT8` | 0.438 | 0.348 | 0.314 | 0.329 | 0.421 |
| `..._90_V1.8_Hybrid_INT8` | 0.464 | 0.361 | 0.339 | 0.376 | 0.461 |
| `..._90_V1.7_Raw_INT8` | 0.414 | 0.325 | 0.286 | 0.325 | 0.414 |
| `..._90_V1.7_Hybrid_INT8` | 0.464 | 0.361 | 0.339 | 0.376 | 0.461 |
| `..._90_V1.6_Raw_INT8` | 0.343 | 0.255 | 0.219 | 0.269 | 0.352 |
| `..._90_V1.6_Hybrid_INT8` | 0.464 | 0.361 | 0.339 | 0.376 | 0.461 |
| `..._90_V1.5_Raw_INT8` | 0.344 | 0.248 | 0.218 | 0.258 | 0.342 |
| `..._90_V1.5_Hybrid_INT8` | 0.464 | 0.361 | 0.339 | 0.376 | 0.461 |
| `..._90_V1.4_Raw_INT8` | 0.228 | 0.154 | 0.131 | 0.204 | 0.250 |
| `..._90_V1.4_Hybrid_INT8` | 0.284 | 0.185 | 0.160 | 0.285 | 0.335 |
| `..._90_V1.3_Raw_INT8` | 0.220 | 0.137 | 0.107 | 0.183 | 0.246 |
| `..._90_V1.3_Hybrid_INT8` | 0.205 | 0.112 | 0.074 | 0.208 | 0.276 |
| `..._90_V1.2_INT8` | 0.225 | 0.133 | 0.107 | 0.168 | 0.240 |
| `..._90_V1.1_INT8` | 0.213 | 0.122 | 0.096 | 0.167 | 0.224 |
| `..._1K_V2.1_Raw_INT8` | 0.338 | 0.268 | 0.279 | 0.361 | 0.422 |
| `..._1K_V2.0_Hybrid_INT8` | 0.249 | 0.164 | 0.181 | 0.355 | 0.377 |
| `..._1K_V2.0_Raw_INT8` | 0.205 | 0.142 | 0.160 | 0.313 | 0.328 |
| BirdNET+ V3.0 preview 3.1 (float) | 0.766 | 0.656 | 0.607 | 0.517 | 0.617 |

The 1.5 to 1.8 Hybrid bundles hold the same INT8 model.

Per site, event recall @0.5 / window AUPRC:

| Site | Calls | Species | v1.9 Raw | v1.8 Hybrid |
|---|---:|---:|---|---|
| MABI (Vermont) | 584 | 22 | 0.639 / 0.678 | 0.632 / 0.690 |
| CB | 730 | 21 | 0.400 / 0.418 | 0.319 / 0.393 |
| SD | 237 | 9 | 0.257 / 0.501 | 0.321 / 0.564 |
| NL | 170 | 6 | 0.406 / 0.430 | 0.424 / 0.484 |
| FEU (boreal) | 2,073 | 18 | 0.294 / 0.556 | 0.300 / 0.581 |

## Cost on the device

Measured on an STM32N6570-DK with CPU, NPU and buses at 400 MHz (the firmware's
clock profile, no overdrive), for one 2.5 s chunk. Software epochs (sw) run on
the Cortex-M55.

| Model | Parameters | MACs | NPU | Frontend (M55) | Compute per chunk | NPU epochs |
|---|---:|---:|---:|---:|---:|---:|
| **`..._3K_V2.5_Raw_INT8`** | 7,190,499 | 541.59 M | 69 ms | 0 ms | 69 ms | 82 (2 sw) |
| `..._1K_V2.4_Raw_INT8` | 4,877,013 | 539.27 M | 62 ms | 0 ms | 62 ms | 82 (2 sw) |
| `..._1K_V2.3_Raw_INT8` | 12,149,045 | 1,194.83 M | 91 ms | 0 ms | 91 ms | 82 (2 sw) |
| `..._1K_V2.2_Raw_INT8` | 4,877,013 | 539.27 M | 62 ms | 0 ms | 62 ms | 82 (2 sw) |
| `..._1K_V2.1_Raw_INT8` | 3,701,957 | 392.11 M | 32 ms | 0 ms | 32 ms | 49 (2 sw) |
| `..._1K_V2.0_Hybrid_INT8` | 1,882,021 | 105.76 M | 20 ms | 33 ms | 53 ms | 36 (2 sw) |
| `..._1K_V2.0_Raw_INT8` | 1,939,685 | 152.91 M | 22 ms | 0 ms | 22 ms | 49 (2 sw) |
| `..._90_V1.9_Raw_INT8` | 1,006,256 | 151.97 M | 22 ms | 0 ms | 22 ms | 51 (3 sw) |
| `..._90_V1.8_Raw_INT8` | 1,003,860 | 151.97 M | 22 ms | 0 ms | 22 ms | 51 (3 sw) |
| `..._90_V1.8_Hybrid_INT8` | 946,196 | 104.83 M | 19 ms | 33 ms | 52 ms | 40 (4 sw) |
| `..._90_V1.7_Raw_INT8` | 1,012,052 | 134.88 M | 21 ms | 0 ms | 21 ms | 54 (3 sw) |
| `..._90_V1.7_Hybrid_INT8` | 946,196 | 104.83 M | 19 ms | 33 ms | 52 ms | 40 (4 sw) |
| `..._90_V1.6_Raw_INT8` | 987,156 | 81.25 M | 16 ms | 0 ms | 16 ms | 52 (3 sw) |
| `..._90_V1.6_Hybrid_INT8` | 946,196 | 104.83 M | 19 ms | 33 ms | 52 ms | 40 (4 sw) |
| `..._90_V1.5_Raw_INT8` | 987,156 | 81.25 M | 15 ms | 0 ms | 15 ms | 53 (3 sw) |
| `..._90_V1.5_Hybrid_INT8` | 946,196 | 104.83 M | 19 ms | 33 ms | 52 ms | 40 (4 sw) |
| `..._90_V1.4_Raw_INT8` | 987,156 | 81.34 M | 15 ms | 0 ms | 15 ms | 58 (3 sw) |
| `..._90_V1.4_Hybrid_INT8` | 946,196 | 104.83 M | 19 ms | 33 ms | 52 ms | 40 (4 sw) |

- Compute per chunk excludes reading the audio. The board test also reports
  59 ms of SD-card read per chunk; a recorder that reads from a microphone does
  not pay it.
- The weights are read from external flash. The activations of 2.2 to 2.5 Raw
  take 1,751 kB of NPU RAM and no CPU RAM.
- The 2.0 Hybrid build uses 1,034,348 of the 1,048,576 bytes of application
  SRAM (see [Hardware](firmware/hardware.md#application-buffers)).
- `stedgeai validate` runs ST's validation firmware with the CPU at 800 MHz and
  the NPU at 1 GHz, so it reports shorter inference times than this table.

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
