# Benchmarks

The models are scored on **WABAD**
([Zenodo 14191524](https://zenodo.org/records/14191524)), a public passive
acoustic monitoring benchmark. Every score is from the INT8 model in the
bundle, on 2.5 s chunks at a 1.25 s hop, pooled over all sites. Window cMAP and window AUPRC score one chunk at a time.

| Metric | Meaning |
|---|---|
| Event recall | Share of annotated calls whose overlapping chunk scored above the threshold |
| Macro recall | Event recall averaged over species |
| Window cMAP | Average precision per species, averaged over species |
| Window AUPRC | One precision-recall curve over every chunk-species decision |

## Against other models

![WABAD precision-recall curves of BirdNET+ V3.0, BirdNET Tiny 2.6, Perch 2.0 and BirdNET V2.4](assets/wabad_pr.png)

Precision against recall over every chunk-species decision, on the 665 species
all four models cover. BirdNET Tiny 2.6 is the 2.6 Raw model, scored in INT8. The
others are scored in float.

| Model | GMAC per second of audio | Window AUPRC |
|---|---:|---:|
| BirdNET+ V3.0 | 1.382 | 0.590 |
| **BirdNET Tiny 2.6** | 0.217 | **0.503** |
| Perch 2.0 | 1.458 | 0.376 |
| BirdNET V2.4 | 0.135 | 0.284 |

![WABAD AP against GMAC per second of audio](assets/wabad_ap_vs_compute.png)

By region:

![WABAD precision-recall curves by region](assets/wabad_pr_by_region.png)

2.6 lacks about 400 of the species annotated in WABAD, most of them in South
America, Africa and Asia. They are not part of these scores.

## Global models (2.x)

All 61 WABAD sites on six continents. Each model is scored on the WABAD species
inside its output list.

| Model | Species | Calls | Event recall @0.25 | @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`..._3K_V2.6_Raw_INT8`** | 671 | 70,706 | 0.569 | 0.496 | 0.330 | 0.335 | 0.501 |
| **`..._3K_V2.6_Raw_INT8`**, the species of 2.4 | 437 | 59,652 | 0.596 | 0.520 | 0.397 | 0.381 | 0.529 |
| `..._3K_V2.5_Raw_INT8` | 671 | 70,706 | 0.508 | 0.445 | 0.280 | 0.296 | 0.459 |
| `..._3K_V2.5_Raw_INT8`, the species of 2.4 | 437 | 59,652 | 0.544 | 0.477 | 0.358 | 0.348 | 0.494 |
| `..._1K_V2.4_Raw_INT8` | 437 | 59,652 | 0.581 | 0.519 | 0.394 | 0.341 | 0.492 |
| `..._1K_V2.3_Raw_INT8` | 434 | 59,418 | 0.616 | 0.547 | 0.424 | 0.362 | 0.510 |
| `..._1K_V2.2_Raw_INT8` | 434 | 59,418 | 0.499 | 0.401 | 0.329 | 0.309 | 0.445 |
| `..._1K_V2.1_Raw_INT8` | 434 | 59,418 | 0.355 | 0.274 | 0.220 | 0.241 | 0.356 |
| `..._1K_V2.0_Hybrid_INT8` | 434 | 59,418 | 0.269 | 0.183 | 0.134 | 0.209 | 0.303 |
| `..._1K_V2.0_Raw_INT8` | 434 | 59,418 | 0.244 | 0.165 | 0.120 | 0.190 | 0.282 |

By region, event recall @0.5 / window AUPRC. The 2.5 and 2.6 columns are scored
on the species of 2.4. The 2.4 to 2.6 columns use the current annotation mapping
(59,652 calls, 437 species); the call and species counts shown are those of the
earlier one (59,418 calls, 434 species).

| Region | Calls | Species | v2.0 Hybrid | v2.3 Raw | v2.4 Raw | v2.5 Raw | v2.6 Raw |
|---|---:|---:|---|---|---|---|---|
| Europe | 29,344 | 163 | 0.250 / 0.404 | 0.597 / 0.574 | 0.563 / 0.556 | 0.520 / 0.543 | 0.556 / 0.575 |
| North America | 6,319 | 74 | 0.249 / 0.447 | 0.624 / 0.621 | 0.564 / 0.580 | 0.528 / 0.574 | 0.590 / 0.624 |
| South America | 7,594 | 96 | 0.172 / 0.242 | 0.531 / 0.449 | 0.495 / 0.413 | 0.455 / 0.428 | 0.503 / 0.472 |
| Central America & Caribbean | 6,627 | 88 | 0.059 / 0.232 | 0.488 / 0.513 | 0.477 / 0.499 | 0.393 / 0.506 | 0.478 / 0.556 |
| Oceania & Pacific | 5,517 | 15 | 0.024 / 0.615 | 0.516 / 0.732 | 0.546 / 0.713 | 0.537 / 0.718 | 0.554 / 0.739 |
| Asia | 2,152 | 24 | 0.017 / 0.205 | 0.154 / 0.332 | 0.160 / 0.332 | 0.138 / 0.336 | 0.182 / 0.370 |
| Africa | 1,865 | 25 | 0.060 / 0.292 | 0.318 / 0.382 | 0.284 / 0.430 | 0.254 / 0.419 | 0.261 / 0.423 |

## Regional models

2.6 Raw also comes as eight smaller models, each cut to 300 birds and up to 36
other outputs of one region. Their scores are identical to the full model's, but
species from elsewhere cannot raise false alarms. Scored at the region's WABAD
sites: positives are the calls of the annotated species in the list, and every
bird output of the model can raise a false alarm.

| Region | Birds | WABAD species in the list | Window AUPRC, full model | Window AUPRC, regional model |
|---|---:|---:|---:|---:|
| Guatemala | 301 | 34 of 34 | 0.478 | 0.507 |
| Europe | 300 | 150 of 181 | 0.545 | 0.571 |
| North America | 300 | 71 of 84 | 0.517 | 0.532 |
| Central America & Caribbean | 300 | 79 of 122 | 0.470 | 0.533 |
| South America | 300 | 130 of 198 | 0.419 | 0.456 |
| Africa | 300 | 77 of 94 | 0.216 | 0.330 |

The WABAD sites in Asia and Oceania hold too few species of the regional lists
(14 and 1) for a score. A list of 300 birds covers a continent only in part; for
one place, cut a model with
[`select-classes`](species-lists.md).

## Non-bird outputs

Scored on 10,043 clips from sites held out of training: 3,475 with one of the
six sounds, 6,568 without.

| Output | Clips | v2.4 Raw AP | v2.5 Raw AP | v2.6 Raw AP | v2.6 recall @0.5 |
|---|---:|---:|---:|---:|---:|
| Human | 550 | 0.552 | 0.614 | 0.646 | 0.440 |
| Engine | 755 | 0.327 | 0.435 | 0.467 | 0.158 |
| Power tools | 1,526 | 0.303 | 0.577 | 0.756 | 0.389 |
| Siren | 78 | 0.809 | 0.856 | 0.800 | 0.821 |
| Gun | 497 | 0.570 | 0.743 | 0.851 | 0.602 |
| Dog | 69 | 0.430 | 0.460 | 0.420 | 0.275 |

Use a lower threshold than 0.5 for the engine and power-tool outputs.

## Northeastern United States (1.x)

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

## Compute cost

<a id="cost-on-the-device"></a>

For one 2.5 s chunk, without reading the audio.

- **PC**: AMD Ryzen 7 3800X, one thread, INT8 with LiteRT 2.5.0, median of 40
  runs after 5 warm-up runs, including the hybrid models' spectrogram.
- **STM32N6**: STM32N6570-DK with CPU, NPU and buses at 400 MHz (the firmware's
  clock profile, no overdrive). The total is the sum of the NPU time and the
  hybrid models' spectrogram on the Cortex-M55. Software epochs (sw) run on the
  Cortex-M55.

| Model | Parameters | MACs | PC, one core | STM32N6, total | NPU | Spectrogram (M55) | NPU epochs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`..._3K_V2.6_Raw_INT8`** | 7,190,499 | 541.59 M | 15.6 ms | 69 ms | 69 ms | 0 ms | 83 (3 sw) |
| 2.6 Raw regional models | 4,009,776 | 538.40 M | 15.8 ms | 59 ms | 59 ms | 0 ms | 83 (3 sw) |
| `..._3K_V2.5_Raw_INT8` | 7,190,499 | 541.59 M | 15.7 ms | 69 ms | 69 ms | 0 ms | 82 (2 sw) |
| `..._1K_V2.4_Raw_INT8` | 4,877,013 | 539.27 M | 15.6 ms | 62 ms | 62 ms | 0 ms | 82 (2 sw) |
| `..._1K_V2.3_Raw_INT8` | 12,149,045 | 1,194.83 M | 26.7 ms | 91 ms | 91 ms | 0 ms | 82 (2 sw) |
| `..._1K_V2.2_Raw_INT8` | 4,877,013 | 539.27 M | 15.6 ms | 62 ms | 62 ms | 0 ms | 82 (2 sw) |
| `..._1K_V2.1_Raw_INT8` | 3,701,957 | 392.11 M | 9.6 ms | 32 ms | 32 ms | 0 ms | 49 (2 sw) |
| `..._1K_V2.0_Hybrid_INT8` | 1,882,021 | 105.76 M | 3.8 ms | 53 ms | 20 ms | 33 ms | 36 (2 sw) |
| `..._1K_V2.0_Raw_INT8` | 1,939,685 | 152.91 M | 5.4 ms | 22 ms | 22 ms | 0 ms | 49 (2 sw) |
| `..._90_V1.9_Raw_INT8` | 1,006,256 | 151.97 M | 5.4 ms | 22 ms | 22 ms | 0 ms | 51 (3 sw) |
| `..._90_V1.8_Raw_INT8` | 1,003,860 | 151.97 M | 5.4 ms | 22 ms | 22 ms | 0 ms | 51 (3 sw) |
| `..._90_V1.8_Hybrid_INT8` | 946,196 | 104.83 M | 3.7 ms | 52 ms | 19 ms | 33 ms | 40 (4 sw) |
| `..._90_V1.7_Raw_INT8` | 1,012,052 | 134.88 M | 4.7 ms | 21 ms | 21 ms | 0 ms | 54 (3 sw) |
| `..._90_V1.7_Hybrid_INT8` | 946,196 | 104.83 M | 3.7 ms | 52 ms | 19 ms | 33 ms | 40 (4 sw) |
| `..._90_V1.6_Raw_INT8` | 987,156 | 81.25 M | 2.7 ms | 16 ms | 16 ms | 0 ms | 52 (3 sw) |
| `..._90_V1.6_Hybrid_INT8` | 946,196 | 104.83 M | 3.7 ms | 52 ms | 19 ms | 33 ms | 40 (4 sw) |
| `..._90_V1.5_Raw_INT8` | 987,156 | 81.25 M | 2.8 ms | 15 ms | 15 ms | 0 ms | 53 (3 sw) |
| `..._90_V1.5_Hybrid_INT8` | 946,196 | 104.83 M | 3.8 ms | 52 ms | 19 ms | 33 ms | 40 (4 sw) |
| `..._90_V1.4_Raw_INT8` | 987,156 | 81.34 M | 2.8 ms | 15 ms | 15 ms | 0 ms | 58 (3 sw) |
| `..._90_V1.4_Hybrid_INT8` | 946,196 | 104.83 M | 3.7 ms | 52 ms | 19 ms | 33 ms | 40 (4 sw) |

[Limits of the Chip](platforms/stm32n6/limits.md#memory) has the memory use on
the STM32N6, [Platforms](platforms/index.md) the state of other devices.
