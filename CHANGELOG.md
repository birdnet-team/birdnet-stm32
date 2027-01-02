# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking

- **The project is called BirdNET Edge.** The Python package is `birdnet_edge`
  and the distribution `birdnet-edge`. Run commands as
  `python -m birdnet_edge <command>`; there is no alias for the old name.
  Published models and their file names keep their names.
- The base install has no TensorFlow. To train, convert or evaluate, install the
  `train` extra: `pip install -e ".[train]"`. `dev`, `release` and `all` include
  it. A command that needs a missing extra names it. The extra excludes NumPy
  2.6, with which TensorFlow up to 2.22.1 fails to import.
- The scripts `train.py`, `convert.py` and `test.py` in the repository root are
  removed. Use `python -m birdnet_edge train`, `convert` and `evaluate`.

- **`train` has one frontend and one network family.** The model takes the
  peak-normalized waveform and computes its spectrogram itself, and the backbone is
  N6-B0 (`efficientnet_b0_n6`) or its wide variant (`efficientnet_b0_n6w`). To train
  a model with another frontend or network, use release 2.6 of the repository.
- **Every released 2.x model runs, 1.x models are not supported.** `detect`,
  `evaluate`, `convert`, `select-classes`, `deploy`, `board-test` and the reference
  script take 2.0 to 2.6, with the scores of release 2.6. That includes 2.0 Hybrid,
  whose input is a spectrogram, and the DS-CNN network of 2.0 and 2.1. See
  [What runs with this version](docs/pretrained-models.md#what-runs-with-this-version).
  Not for hybrid models: other input lengths and sampling rates, `finetune-head`,
  `equalize` and `train`. Models with the `librosa` frontend, a one-exposure or `pair`
  filterbank, the `alpha_max` envelope, a channel split of the filterbank or channel
  attention are refused with a message that names release 2.6.
- `train` lost `--audio_frontend`, `--fft_length`, `--mag_scale`, `--input_compression`,
  `--alpha`, `--depth_multiplier`, `--dw_kernel_size`, `--stage_widths`,
  `--attention_stages` and `--raw_exposure_gain`. The frontend has no options and
  its design is fixed: `|re| + |im|` envelope, fused bank of two exposures at
  gain 16, tap split, piecewise-linear magnitude curve.
- The model config has the fields `sample_rate`, `num_mels`, `spec_width`,
  `chunk_duration`, `output_activation`, `embeddings_size`, `backbone`,
  `b0_blocks`, `dropout_rate` and the class fields. Converted models no longer record
  `mag_scale`, `alpha`, `stage_widths` and the other fixed fields; `audio_frontend`,
  `fft_length` and `input_compression` are in the config of a hybrid model only.
- Python: `birdnet_edge.models.dscnn.build_dscnn_model` is
  `birdnet_edge.models.builder.build_model`; `birdnet_edge.audio.stft`,
  `birdnet_edge.audio.spectrogram` and `birdnet_edge.models.blocks` are removed,
  and `equalize_raw_frontend` is `equalize_frontend`. `equalize --stages` has no
  `fb` stage: the bank is normalized in training.
- The firmware has no mel filterbank, and its STFT with CMSIS-DSP is built for a
  hybrid model only. The `[BENCH]` line reports `prep` (the peak normalization, or the
  spectrogram of a hybrid model) where it reported `stft`, and the `board-test` JSON has
  `prep_ms` and `avg_prep_ms`.
- `reference/c` holds the windows and the peak normalization only. The
  reference vectors of the 1.x Hybrid bundles and of 1.5 and 1.6 Raw (one exposure)
  are removed.
- The `librosa` test dependency is removed. The pages Spectrogram Input and
  Adding a Frontend are removed; Audio Frontends describes the one frontend.

### Added

- `detect` runs a model on recordings, folders or a microphone and prints the
  detections, optionally as CSV. It needs no TensorFlow, and the scores of raw
  models equal those of `reference/`. See [Run on Audio](docs/detect.md).
- Documentation for other platforms: [Platforms](docs/platforms/index.md) with
  what is measured, compiled only and untested, memory use, and times on a PC for
  every model from 1.4 on in
  [Benchmarks](docs/benchmarks.md#cost-on-the-device).
- `convert --chunk_duration` sets the input length of the INT8 model, with its own
  calibration, parity check and config. Up to 3 s the model pools the whole input;
  above, it returns the maximum over stretches of 2.5 s, as in training. See
  [Input length](docs/conversion.md#input-length).
- `convert --export_fp16` writes an FP16 TFLite model for any input length. It
  normalizes the input itself and returns one list of scores, and also the scores and
  the start of every stretch. See
  [Any-length files](docs/inference.md#any-length-files).
- Input at other sampling rates than 24 kHz, without resampling. The filters of the first
  layer are computed for the rate and all other weights stay. Everything above 12 kHz is
  discarded at every rate. See [Sampling rate](docs/conversion.md#sampling-rate).
  - `convert --sample_rate` writes the INT8, FP16 and ONNX files for one rate, with the rate
    at the end of their names. `convert` without it writes the same INT8 file as before.
  - `convert --export_fp16` gives the FP16 file a signature for each of 16, 22.05, 24, 32,
    44.1 and 48 kHz. A call without a signature takes 24 kHz and gives the same scores as a
    file for 24 kHz alone. The file of 2.6 Raw grows from 14.4 to 22.4 MB.
  - `detect` runs an FP16 file at the rate of the recording, or at the nearest of its rates.
  - Measured with 2.6 Raw on 300 clips recorded at 44.1 or 48 kHz, in 1,800 chunks of
    2.5 s. Both columns of a row have the same audio, once at its rate and once resampled
    to 24 kHz. A detection is a score of at least 0.5; the difference is that of the class
    that differs most in a chunk. The rows for 44.1 and 48 kHz have the 804 and 996 chunks
    recorded at that rate, the others all chunks, resampled from the recording.

    | Rate | FP16: kept / added | Median / 95th percentile | INT8: kept / added | Median / 95th percentile |
    |---|---:|---:|---:|---:|
    | 16 kHz | 0.998 / 0.000 | 0.001 / 0.015 | 0.949 / 0.056 | 0.037 / 0.232 |
    | 22.05 kHz | 0.998 / 0.001 | 0.001 / 0.012 | 0.957 / 0.056 | 0.025 / 0.171 |
    | 32 kHz | 0.997 / 0.002 | 0.001 / 0.014 | 0.957 / 0.029 | 0.024 / 0.166 |
    | 44.1 kHz | 0.995 / 0.003 | 0.001 / 0.022 | 0.960 / 0.037 | 0.026 / 0.182 |
    | 48 kHz | 0.997 / 0.004 | 0.001 / 0.018 | 0.956 / 0.051 | 0.024 / 0.158 |

    A rate below 24 kHz also loses the sound above half the rate. Against the recording at
    24 kHz, FP16 keeps 0.929 of the detections at 16 kHz and 0.955 at 22.05 kHz; audio
    resampled from these rates to 24 kHz keeps 0.929 and 0.956.

    The rest in FP16 comes from the peak that the input is divided by, which includes sound
    above 12 kHz. INT8 differs more because every change of the input is rounded
    differently: the other peak alone, at 24 kHz, keeps 0.969 and adds 0.027. INT8 agrees
    with FP16 equally well at every rate (0.911 to 0.933 of the detections kept; 0.919 at
    24 kHz).
- `convert` warns of an INT8 file with 65,536 input samples or more, which the STM32N6 does
  not take.
- `convert --single_output_step` leaves out the float multiplication after the output,
  which the Edge TPU compiler rejects.
- `detect --chunk_duration` picks the INT8 file of that length, or the FP16 file. In a
  chunk above 3 s, the FP16 file gives the time of the stretch where a species scored
  highest. `detect` prints which file it took and why.
- `select-classes` works on INT8 models of every input length and on the any-length
  FP16 model.
- Python 3.11 is supported.
- `train --input_lengths`: trains on several input lengths, one per batch. Inputs
  above 3 s are scored in 2.5 s stretches, each with the teacher target of its own
  position; the label of the recording counts in the stretch where the teacher hears
  it best. See [Input lengths](docs/training.md#input-lengths).
- `train --validation_3s`: also scores validation on 3 s windows after every epoch.
- The model config can mark the classes that are not birds (`class_is_bird`), which
  `train --non_bird_classes` writes. `select-classes` always keeps them. Without the
  mark it goes by the labels, where an animal with a common name of its own looks like a
  bird.
- `train --learned_filterbank`: trains the center frequency and the bandwidth of every
  filter of the frontend, from the mel spacing. The model has the same size and cost
  as with fixed filters. The bands per frequency range are printed, and their centers
  and bandwidths written to a JSON file, after every epoch. See
  [Learned filterbank](docs/training.md#learned-filterbank).
- `train --audio_rounding`: rounds a share of the training inputs to the 8-bit grid
  of the converted model's input, optionally with weak noise before the rounding.

### Changed

- `--class_floor_per_epoch` repeats the files of a small class up to 6 times per
  epoch, not 3. Species with few training files gain, the others keep their scores.
- The documentation has sections for using a model, for training one and for each
  platform. The pages on deployment and firmware are under
  [`docs/platforms/stm32n6/`](docs/platforms/stm32n6/index.md); their old
  addresses redirect.
- `reference/birdnet_edge_reference.py` (formerly `birdnet_tiny_reference.py`) runs
  on `ai-edge-litert`, which it tries before `tflite-runtime` and TensorFlow.
- A teacher cache can have a second part with more recordings and classes, so it can
  grow without being rewritten. It can also name the part of a clip that its human
  labels belong to; training chunks are drawn there.
- `train` accepts a `--chunk_duration` of 65,536 samples or more, which the STM32N6
  does not take; it prints a warning.
- `train` refuses validation files that are also training files (same name and
  content), a `--checkpoint_path` that already holds a run (unless `--resume` is
  given), and `--init_checkpoint` with 2 epochs or fewer, which selected no
  checkpoint.
- `train` writes its options to `<checkpoint>_train_options.json`.
- `convert` fails a model whose probabilities differ too much from those of the float
  model: mean cosine similarity below 0.85 or fifth percentile below 0.40
  (`--min_cosine_sim`, `--min_cosine_p05`; they were 0.95 and 0.90 on the output
  itself). On logits the similarity is above 0.95 for any two recordings, so a model
  with a constant output passed. See
  [Validation metrics](docs/conversion.md#validation-metrics).
- `convert` names its files by precision and input length:
  `<checkpoint>_INT8_2.5s.tflite` where it wrote `<checkpoint>_quantized.tflite`. The
  Keras model without the final sigmoid is `<checkpoint>_FP32.keras`, written after the
  validation. Files with the old names still run.
- Models from 2.7 on are named `BirdNET_Edge_<REGION>_<COUNT>_V<X.Y>`, without the
  frontend token.
- The ONNX export takes any input length and normalizes its input itself. It is
  compared with the Keras model at six lengths.
- `convert` takes a Keras model that already emits logits, such as the `_FP32.keras`
  file of a bundle.
- `deploy` and `board-test` refuse a model with 65,536 input samples or more, or
  without a fixed input length.
- `convert` needs `--data_path_train`.
  `--random_calibration` calibrates on noise instead, for tests of the toolchain.
- `train --qat` and `finetune-head` read the class cap, the class floor, the field
  table and the teacher options as `train` does; `finetune-head` has
  `--class_floor_per_epoch`. `train --qat` and `--linear_probe` name the given options
  that have no effect.
- `evaluate` also reports the mean AP over the classes that have test files
  (`cmAP_present_classes`) and names the files it could not read; it then ends with
  exit code 1.
- `detect` reads recordings in blocks of about 60 s, so its memory use does not depend
  on their length. The scores are the same.
- The firmware averages the channels of a stereo file, as the host does. It took the
  first one. This change and those to its WAV reader below are untested on a board.

### Fixed

- `train` stops when more than 1% of the files of a pass give no audio, and prints
  their number every epoch. A lost disk took its species out of the training without
  a message, and a loader without any readable file waited forever.
- A file that never answers no longer costs the files behind it in the queue. Its
  time counts from the moment a worker takes it.
- `--resume` goes on with the files that the stopped run had not drawn. The rotation
  through large classes started again at every resume. It also restores the optimizer
  state and the weights of the training-only heads, from
  `<checkpoint>_last_optimizer.npz`; a run without that file resumes as before.
- `--resume` without a checkpoint is a complete new run. It skipped the normalization
  of the filterbank.
- The weights of an epoch are saved before its validation, and a resumed run repeats a
  validation that failed.
- Loader workers draw different random numbers. All of them had the same crop offsets
  in the same order.
- A chunk is drawn on the labeled part of its clip with `--crop_policy energy` too, and
  in clips longer than `--max_duration`.
- Chunks are peak-normalized after the Opus round trip, as inference normalizes its
  input. A chunk that loses more than 90% of its energy stays uncoded.
- A class above the per-epoch cap repeats no file in the pass where its rotation starts
  again.
- `--init_checkpoint` applies `--dropout` and `--drop_connect`, and trains in mixed
  precision on a GPU. It kept the rates of the loaded model and ran in float32.
- QAT trains against the targets of float training. A species that the recording does
  not name got half the teacher's score where `train` uses the score itself or 1.
- `convert` no longer writes over the checkpoint when `--output_path` has its name, and
  creates the output folder first. A mistyped `--data_path_train` is an error; it
  calibrated on noise and passed.
- With `--num_workers 0`, training keeps its own chunks after the first validation. The
  validation loader replaced its settings and its buffer, so every later epoch repeated
  old chunks. `--input_lengths` works without workers.
- `finetune-head` writes the config with the fields of this version. It copied the fields
  of 2.6 from an older config.
- The configs that `convert` writes keep `class_logit_max`, so the `_FP32.keras` file of
  a bundle converts with an output step per class. `select-classes` cuts the values with
  the classes.
- `finetune-head` refuses an embedding cache of another model, teacher cache or label
  sidecar. It reused the embeddings of the first model in the same output folder.
- The firmware's WAV reader accepts 16-bit PCM with one or two channels only and checks
  every size in the header. Files with more channels overflowed the stack, 24-bit
  files were read as noise, and a wrong chunk size could loop forever. A read error
  counts as an error; it gave zeros and a normal result.
- `board-test` fails when the firmware skipped a file, and keeps the original project
  files when a run was killed before it restored them.
- The firmware skips a file when the SD card is not ready again 1 s after a read. It
  waited without a limit, so a card that was pulled out stopped the board. This change is
  untested on a board.
- `board-test` removes the files it added to the ST project, also those of an earlier run
  that was killed. The next run took them for files of the project.
- `select-classes` keeps every output whose label repeats one name, such as
  `Cicada barbara_Cicada barbara`.

## [2.6.0] - 2026-12-29

Two assets ship: `BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw`, which replaces 2.5 Raw with
the same 2,819 outputs in the same order, the same speed (69 ms on the NPU per
2.5 s chunk) and higher scores, and `BirdNET_Tiny_N6_REGIONAL_V2.6_Raw`, eight
models cut from it for one region each (336 outputs, 59 ms, 4.7 MB). 2.4 Raw stays
available as the smallest global raw model, 2.3 Raw for its recall at 0.5 and
`BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` (release v2.0) as the hybrid model.

### Model performance

Scored on all 61 [WABAD](https://zenodo.org/records/14191524) sites on six
continents, on the INT8 model that gets flashed:

| Model | Species | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC | NPU time |
|---|---:|---:|---:|---:|---:|---:|
| v2.3 Raw | 434 | **0.547** | **0.424** | 0.362 | 0.510 | 91 ms |
| v2.4 Raw | 437 | 0.519 | 0.394 | 0.341 | 0.492 | **62 ms** |
| v2.5 Raw, the species of 2.4 | 437 | 0.477 | 0.358 | 0.348 | 0.494 | 69 ms |
| **v2.6 Raw**, the species of 2.4 | 437 | 0.520 | 0.397 | **0.381** | **0.529** | 69 ms |
| v2.5 Raw, all its species | 671 | 0.445 | 0.280 | 0.296 | 0.459 | 69 ms |
| **v2.6 Raw**, all its species | 671 | 0.496 | 0.330 | 0.335 | 0.501 | 69 ms |

The window AUPRC rises in every region but Africa, where it is level with 2.5 and
below 2.4 (0.423 against 0.430). The mean AP of the six non-bird outputs is 0.657
(2.5 Raw: 0.614): gun, power tools, human and engine improve, siren and dog fall.
Per region, per output and for the regional models: [Benchmarks](docs/benchmarks.md).

**The model:** the 2.5 Raw model, trained 30 epochs at a learning rate of 1.2e-3
instead of 2e-4, without dropout and stochastic depth, with the teacher-embedding
loss at a tenth of its weight and without online distillation. Dataset v0.8.1 has
the files of v0.8.0; an epoch draws at most 60,000 labeled clips of one soundscape
dataset and 30,000 clips without a positive label. Then the classifier refit with
`finetune-head`, `equalize`, four epochs of quantization-aware training (INT8
validation cMAP 0.698 -> 0.700) and the scaling of the embedding's outlier
channels. 7.19 M parameters, 8.0 MB as INT8, 542 M MACs. It passed the release
gates: Keras/TFLite parity (cosine 0.989; logits far below zero are cut at the
low end of the new output range), ONNX validation, INT8 catalog cMAP 0.740
against 0.751 float before the head fine-tune on the 1,013 classes the catalog
test covers (gate: at most 0.05 below), STM32N6 compilation (83 epochs, 3 in software;
1,751 kB of NPU activation memory, none in CPU RAM), on-target validation (cos
0.9999; 41.4 ms per inference on ST's validation firmware at 800 MHz CPU and
1 GHz NPU) and a 25-file board test (25/25 agree with the host).

### Added

- `select-classes`: cuts an INT8 model down to a species list, to the most likely
  species of a place (BirdNET+ Geomodel), or to a list filled up with the latter.
  Every kept score stays identical.
- `equalize` stage `embedding`: scales channels of the pooled embedding that
  peak above 4 times the median channel down, and their weights in the final
  layer up.
- An output step per class for INT8 logit models. `finetune-head` records each
  class's highest training logit in the model config, `convert` turns it into a
  scale per class behind the dequantization.
- `train --embedding_gain_cap`: bounds the gain of the batch norm in front of the
  embedding. Training prints the gain spread after every epoch and warns when a
  few channels outgrow the rest.
- `train --field_set_cap` and `--field_empty_cap`: rotating per-epoch caps for the
  clips of one field dataset and for field clips without a positive label.
- `train --drop_connect`: the stochastic-depth rate of the EfficientNet backbones.
- [Benchmarks](docs/benchmarks.md): the scores, curves and device costs of all
  releases on one page, with BirdNET+ V3.0, Perch 2.0 and BirdNET V2.4 for
  comparison.

### Changed

- `board-test`: a file on which one side lists nothing and the other a score just
  above the listing threshold counts as a tie.
- Opus round trips call libopus in the process instead of starting `ffmpeg`:
  29.5 instead of 99.2 ms of CPU time per window. Training with 10% of the
  windows coded takes 32.7 instead of 38.5 ms per step. `libopus0` replaces
  `ffmpeg` as the requirement.
- Mixup blends only the rows it mixes.
- Chunks with the same teacher score are drawn at random; before, the first one
  was always taken.

### Fixed

- A frontend band whose compressor output starts above the split point got a gain
  so large that XNNPACK rejected the INT8 model, which then ran on the slow
  reference kernels. The split point has a floor of 0.01.

## [2.5.0] - 2026-12-20

One model ships: `BirdNET_Tiny_N6_GLOBAL_3K_V2.5_Raw`, the 2.4 Raw model with
2,819 outputs instead of 1,013: 2,518 bird species, 295 other animal species
(143 amphibians, 106 mammals, 41 insects, 4 reptiles, 1 fish) and the six
non-bird sounds. The first 1,013 outputs are those of 2.0 to 2.4 in the same
order. It runs at 69 ms on the NPU per 2.5 s chunk (2.4 Raw: 62 ms) and takes
7.9 MB (5.6 MB). 2.4 Raw stays available as the smaller model and 2.3 Raw as
the most accurate one on the 1,007 species; `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid`
(release v2.0) stays the hybrid model.

### Model performance

Scored on all 61 [WABAD](https://zenodo.org/records/14191524) sites on six
continents, on the INT8 model that gets flashed. 2.5 Raw covers 671 WABAD
species with 70,706 annotated calls; 2.4 Raw covers 437 with 59,652:

| Model | Species | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC | NPU time |
|---|---:|---:|---:|---:|---:|---:|
| v2.3 Raw | 434 | **0.547** | **0.424** | **0.362** | **0.510** | 91 ms |
| v2.4 Raw | 437 | 0.519 | 0.394 | 0.341 | 0.492 | **62 ms** |
| **v2.5 Raw**, the species of 2.4 | 437 | 0.477 | 0.358 | 0.348 | 0.494 | 69 ms |
| **v2.5 Raw**, all its species | 671 | 0.445 | 0.280 | 0.296 | 0.459 | 69 ms |

(The v2.3 row is on 59,418 calls and 434 species, as published.)

On the species 2.4 covers, 2.5 has the same AUPRC and lower scores: at
threshold 0.5 it finds 8% fewer calls, fewer in every region, and at 0.25 it
finds 0.544 of them. Lower the threshold when moving from 2.4 to 2.5. The 234
added WABAD species score lower than the first 437 (window AUPRC 0.307, cMAP
0.199; 71 reach a class AP of 0.3). The six non-bird outputs improve: on 10,043
clips from sites held out of training their mean AP is 0.614 against 0.498 for
2.4 Raw, and of the clips without any of the six sounds 2.1% raise a non-bird
output to 0.5 (2.4 Raw: 7.2%). Per region and per output:
[Pre-trained Models](docs/pretrained-models.md#the-global-benchmark-20).

**The model:** the 2.4 Raw model (two-exposure learned filterbank at 128
bands into N6-B0) with a 2,819-output classifier, trained 30 epochs on dataset
v0.8.0 with soft labels from the BirdNET+ V3.0 Global 12K release, a
distillation term from a larger model of the first 1,013 classes, and an Opus
round trip on 10% of the windows. v0.8.0 adds the recordings of the new
species, soundscape segments with human annotations and more examples of the
non-bird sounds. Then the classifier refit with `finetune-head` and four epochs
of quantization-aware training (INT8 validation cMAP 0.629 -> 0.632). The INT8
model keeps 97.2% of the float WABAD AUPRC (0.494 against 0.508). 7.19 M
parameters, 7.9 MB as INT8, 542 M MACs. It passed the release gates:
Keras/TFLite parity (cosine 0.9997), ONNX validation, INT8 catalog cMAP
0.739 against 0.741 float before QAT on the 1,013 classes the catalog test
covers (gate: at most 0.05 below), STM32N6 compilation (82 epochs, 2 in
software; 1,751 kB of NPU activation memory, none in CPU RAM), on-target
validation (cos 0.9999; 41.3 ms per inference on ST's validation firmware at
800 MHz CPU and 1 GHz NPU) and a 25-file board test (25/25 agree with the host
on the top species; the largest difference of a near-threshold score is 0.08).

### Added

- Final targets in a teacher cache (`final.npy`): marked rows are complete
  target vectors, used without the folder label. A value of -1 marks a class
  whose presence is unknown; the loss, mixup, the training metrics and
  `finetune-head` leave such entries out. For soundscape segments with
  incomplete annotations.
- `train --opus_share`: a share of the training windows goes through a libopus
  round trip with random encoder settings (needs `ffmpeg`). A `--distill_from`
  model scores the uncoded window.
- `train --class_floor_per_epoch`: a class below the floor repeats its files,
  newly cropped, up to the floor and at most 3 times its count.
- `train --distill_from` accepts a model with fewer outputs: it scores the
  student's first classes and only those take the distillation term.

### Fixed

- The firmware keeps its class-sized buffers in static memory. As locals they
  took 8 bytes per class of a 16 kB stack: with 2,819 classes the firmware
  faulted before its first print.
- Training repairs non-finite input samples and drops the update of a step
  whose loss is not finite. One such batch left NaN in the batch-norm
  statistics and in every later validation pass.
- `train` and QAT accept a validation set without files for some classes;
  their AP counts as 0.
- Compute times of 2.2, 2.3 and 2.4 Raw in the README and the docs: 62 ms, 91 ms and 62 ms per 2.5 s chunk in
  the firmware's 400 MHz clock profile, as the board test measures them. The 35 ms and 62 ms published for 2.2 and
  2.3 were inference times on ST's validation firmware, which runs the CPU at 800 MHz and the NPU at 1 GHz. The
  2.2.0 and 2.3.0 entries below are left as they were written. Accuracy figures are not affected.

### Changed

- `train` defaults to the 2.4 backbone, `efficientnet_b0_n6` (N6-B0: 4.9 M
  parameters, 62 ms per chunk). 2.3's wider `efficientnet_b0_n6w` stays
  available with `--backbone efficientnet_b0_n6w`.

## [2.4.0] - 2026-11-25

One model ships: `BirdNET_Tiny_N6_GLOBAL_1K_V2.4_Raw`, the same 1,007 bird
species and six non-bird outputs as 2.0 to 2.3, on the N6-B0 backbone of 2.2,
trained on dataset v0.6.0 with the BirdNET+ V3.0 Global 12K release as its
teacher. It is the small and fast model: 62 ms on the NPU per 2.5 s chunk and
5.6 MB, against 91 ms and 13.2 MB for 2.3 Raw. It finds 29% more annotated calls
on WABAD than 2.2 Raw at the same cost and 5% fewer than 2.3 Raw, which stays
available as the most accurate model. 2.4 ships no hybrid model:
`BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` (release v2.0) stays the hybrid model.

### Model performance

Scored on all 61 [WABAD](https://zenodo.org/records/14191524) sites on six
continents, on the INT8 model that gets flashed (2.4 Raw on the current
annotation mapping: 59,652 annotated calls, 437 species inside the output list;
the earlier rows on 59,418 calls and 434 species):

| Model | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC | NPU time |
|---|---:|---:|---:|---:|---:|
| v2.2 Raw | 0.401 | 0.329 | 0.309 | 0.445 | 62 ms |
| v2.3 Raw | **0.547** | **0.424** | **0.362** | **0.510** | 91 ms |
| **v2.4 Raw** | 0.519 | 0.394 | 0.341 | 0.492 | **62 ms** |

On the 434 species both cover, the window AUPRC is 0.493 against 0.510 for 2.3
Raw. Against 2.3, 2.4 finds more calls in Oceania and the Pacific and in Asia
and fewer elsewhere (-2% in Central America and the Caribbean to -11% in
Africa). Per region and per site:
[Pre-trained Models](docs/pretrained-models.md#the-global-benchmark-20).

**The model:** the 2.0 Raw frontend (two-exposure learned filterbank, 448
frames per 2.5 s) at 128 bands, into N6-B0 (`--backbone efficientnet_b0_n6`),
trained on dataset v0.6.0, which adds recordings for the species with the least
data, with soft labels from the BirdNET+ V3.0 Global 12K release. Then the
classifier refit with `finetune-head` and four epochs of quantization-aware
training (INT8 validation cMAP 0.785 -> 0.794). The INT8 model keeps 98.0% of
the float WABAD AUPRC (0.492 against 0.502). 4.88 M parameters, 5.6 MB as INT8,
539 M MACs. It passed the release gates: Keras/TFLite parity, ONNX validation,
INT8 catalog cMAP 0.741 against 0.747 float before QAT (gate: at most 0.05
below), STM32N6 compilation (82 epochs, 2 in software; 1,751 kB of NPU
activation memory, none in CPU RAM), on-target validation (cos 0.9999; 34.6 ms
per inference on ST's validation firmware at 800 MHz CPU and 1 GHz NPU) and a
25-file board test (25/25 agree with the host on the top species; the largest
difference of a near-threshold score is 0.34).

### Added

- `train --distill_from MODEL.keras [--distill_weight 1.0]`: online distillation
  from a larger trained model. The model runs frozen on every training batch
  and a Bernoulli KL divergence to its class probabilities joins the loss; it
  combines with the teacher-embedding loss and never reaches the checkpoint.
  For training smaller, faster models from a released one.
- `train --b0_blocks` replaces the EfficientNet backbone's stage table
  (`expand,kernel,repeats,channels,stride` per stage), and
  `train --attention_stages` puts a channel-attention block (EdgeNeXt's
  transposed attention) after chosen stages. Both are recorded in the model
  config. They carry the 2.5 size study; on the STM32N6570-DK (ST's validation
  firmware, 800 MHz CPU and 1 GHz NPU), untrained, N6-B0 runs 20 ms at half width and 24 ms at half depth, and attention after
  stages 3, 5 and 7 adds 11 ms. INT8 conversion gives the right-hand operand
  of every batched matmul a zero point of 0: XNNPACK, TFLite's default CPU
  delegate, ignores that zero point and shifted every attention output by
  several INT8 steps (the STM32N6 and TFLite's built-in kernel are unaffected).

## [2.3.0] - 2026-10-22

One model ships: `BirdNET_Tiny_N6_GLOBAL_1K_V2.3_Raw`, the same 1,007 bird
species and six non-bird outputs as 2.0 to 2.2, trained on dataset v0.5.0. It
finds 36% more annotated calls on WABAD than 2.2 Raw, more in every region
(+27% in Europe and North America to +138% in Oceania and the Pacific), and runs
entirely on the NPU at 62 ms per 2.5 s chunk. 2.3 ships no hybrid model:
`BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` (release v2.0) stays the hybrid model.

### Model performance

Scored on all 61 [WABAD](https://zenodo.org/records/14191524) sites on six
continents (59,418 annotated calls, 434 species inside the output list), on the
INT8 model that gets flashed:

| Model | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|
| v2.0 Raw | 0.165 | 0.120 | 0.190 | 0.282 |
| v2.0 Hybrid | 0.183 | 0.134 | 0.209 | 0.303 |
| v2.1 Raw | 0.274 | 0.220 | 0.241 | 0.356 |
| v2.2 Raw | 0.401 | 0.329 | 0.309 | 0.445 |
| **v2.3 Raw** | **0.547** | **0.424** | **0.362** | **0.510** |
| BirdNET+ V3.0 preview 3.1 (the teacher, 11x the parameters) | 0.545 | 0.450 | 0.459 | 0.597 |

2.3 also scores higher overall: at 2.2's window precision (0.773, threshold
0.70) it finds 24% more of the annotated windows; at threshold 0.5 its window
precision is 0.722 against 2.2's 0.773. Per region and per site:
[Pre-trained Models](docs/pretrained-models.md#the-global-benchmark-20).

**The model:** the 2.0 Raw frontend (two-exposure learned filterbank, 448
frames per 2.5 s) at 128 bands, into a wider N6-B0 (`efficientnet_b0_n6w`):
expansion 4 in stages 2–4 and the residual stream doubled in stages 4–6, where
2.2's N6-B0 used 92–96% of its channels. Trained 50 epochs on dataset v0.5.0,
which adds recordings for the species with the least data, field negatives and
confirmed absences, with the background-bird rule for species a recording does
not name. Then the classifier refit with `finetune-head` and four epochs of
quantization-aware training (INT8 validation cMAP 0.8081 -> 0.8109). The INT8
model keeps 98.3% of the float WABAD AUPRC (0.510 against 0.519). 12.1 M
parameters, 13.2 MB as INT8, 1.18 G MACs. It passed the release gates:
Keras/TFLite parity (cosine 0.9998), ONNX validation, INT8 catalog cMAP 0.760
against 0.765 float before QAT (gate: at most 0.05 below; 2.2 Raw: 0.726),
STM32N6 compilation (82 epochs, 2 in software; 1,751 kB of NPU activation
memory), on-target validation (cos 0.99995, 62.1 ms per inference) and a 25-file
board test (25/25 agree with the host on the top species; one near-threshold
score 0.37 apart, from the NPU's integer arithmetic: over 101,300 outputs of 100
WABAD windows, 0.14% differ from the host by more than 0.5 logit and 0.006% by
more than 1, and the AP is unchanged).

### Changed

- `train` defaults to the 2.3 backbone, `efficientnet_b0_n6w`: N6-B0 with
  expansion 4 in stages 2–4 and the residual stream doubled in stages 4–6
  (160 / 224 / 384 channels; 2.2.0's experimental version widened it by 1.5).
  12.1 M parameters, 1.18 G MACs, 62 ms on the STM32N6570-DK with the same
  1,751 KiB of NPU activations. `--backbone efficientnet_b0_n6` trains 2.2's
  N6-B0.
- The background-bird rule is always on with teacher targets, in `train` (base
  training and QAT) and `finetune-head`: a species the file does not name takes
  the teacher's own score from 0.3 and 1 from 0.8 instead of the blend. The
  `--teacher_background` flag is gone.
- QAT defaults to the 2.3 schedule: 4 epochs at learning rate 1e-5, two of
  warm-up and two of cosine decay (was 8 epochs at 2e-5).

## [2.2.0] - 2026-10-18

One model ships: `BirdNET_Tiny_N6_GLOBAL_1K_V2.2_Raw`, the same 1,007 bird
species and six non-bird outputs as 2.0 and 2.1, trained on dataset v0.4.0. It
finds 46% more annotated calls on WABAD than 2.1 Raw, more in every region
(+36% in North America to +206% in Oceania and the Pacific), and runs entirely
on the NPU at 35 ms per 2.5 s chunk. 2.2 ships no hybrid model:
`BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` (release v2.0) stays the hybrid model.

### Model performance

Scored on all 61 [WABAD](https://zenodo.org/records/14191524) sites on six
continents (59,418 annotated calls, 434 species inside the output list), on the
INT8 model that gets flashed:

| Model | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|
| v2.0 Raw | 0.165 | 0.120 | 0.190 | 0.282 |
| v2.0 Hybrid | 0.183 | 0.134 | 0.209 | 0.303 |
| v2.1 Raw | 0.274 | 0.220 | 0.241 | 0.356 |
| **v2.2 Raw** | **0.401** | **0.329** | **0.309** | **0.445** |
| BirdNET+ V3.0 preview 3.1 (the teacher, 28x the parameters) | 0.545 | 0.450 | 0.459 | 0.597 |

Per region and per site:
[Pre-trained Models](docs/pretrained-models.md#the-global-benchmark-20).

**The model:** the 2.0 Raw frontend (two-exposure learned filterbank, 448
frames per 2.5 s) at 128 bands, into N6-B0: EfficientNet-B0 with ReLU6 instead
of SiLU, no squeeze-and-excite and a bounded residual stream, the changes that
let it survive INT8 on the N6 (B0 as published lost 14% of its WABAD AP to
quantization). Trained 50 epochs, then the classifier refit with `finetune-head`
(as in 2.1) and two epochs of quantization-aware training, which helps for the
first time since its two bugs are fixed (below). The INT8 conversion runs the
frontend's band mix and compressor as two exposures and keeps 95.5% of the float
WABAD AUPRC (0.445 against 0.465 before QAT). 4.9 M parameters (backbone
3.58 M), 5.6 MB as INT8, 539 M MACs. It passed the release gates: Keras/TFLite
parity (cosine 0.9996), ONNX validation, INT8 catalog cMAP 0.726 against 0.734
float before QAT (gate: at most 0.05 below; 2.1 Raw: 0.648), STM32N6 compilation
(82 epochs, 2 in software; 1,751 kB of NPU activation memory), on-target
validation (cos 0.99993, 34.6 ms per inference) and a 25-file board test (25/25
agree with the host on the top species; scores within 0.053 of the host).

### Added

- N6-B0, an EfficientNet-B0 backbone built for INT8 on the N6 (`--backbone
  efficientnet_b0_n6`): ReLU6 instead of SiLU, no squeeze-and-excite and a
  bounded residual stream, at 128 bands into a 1,280-channel top conv (4.9 M
  parameters, 523 M MACs, 34 ms on the STM32N6570-DK). `efficientnet_b0_n6w`
  widens its bottlenecks (experimental).
- Two-exposure PWL conversion: a raw frontend with a PWL compressor is converted
  as its float-exact two-exposure rewrite, the band magnitude and the PWL split
  per band into a quiet path on a fine INT8 grid and a loud path that is exactly
  zero on quiet bins (`conversion/pwl_split.py`). On 2.2's N6-B0, INT8 WABAD-61
  window AUPRC 0.4366 -> 0.4409 at 34.6 ms (33.7), every op on the NPU.
- `--teacher_background` (`train`, `finetune-head`, experimental): a species a
  file does not name takes the teacher's own score from 0.3 and 1 from 0.8.
- WABAD precision-recall curves by region for the 2.x models, the BirdNET+ V3.0
  teacher and BirdNET V2.4, in the README and in Pre-trained Models.

### Changed

- `train` builds N6-B0 by default (`--backbone efficientnet_b0_n6`, `--num_mels
  128`, `--embeddings_size 1280`); `dscnn` stays for the releases up to 2.1.
- The raw frontend's activation ranges are cut at the 99.99th percentile, the
  rest stays at 99.999: INT8 WABAD-61 window AUPRC 0.429 -> 0.437 and catalog
  cMAP 0.7115 -> 0.7150 on 2.2's N6-B0.

### Fixed

- QAT drew from the raw, unbalanced training list and ignored the class cap and
  the field table; it now draws as the float run does.
- QAT simulated a sigmoid-output INT8 model (probabilities on a 1/256 grid) and
  its selection converted one, while every release since 1.5 emits INT8 logits;
  it now simulates and selects the logit output, with the converter's frontend
  ranges and two-exposure PWL.
- `train --resume` kept training a mixed-precision checkpoint in float32.

### Removed

- `--calibration_dir` (`convert`, `equalize`, `train --qat`): field calibration
  never helped (2.2's N6-B0: WABAD bench 0.4685 -> 0.4619).

## [2.1.0] - 2026-10-14

One model ships: `BirdNET_Tiny_N6_GLOBAL_1K_V2.1_Raw`, the same 1,007 bird
species and six non-bird outputs as 2.0, trained on dataset v0.4.0. It finds 66%
more annotated calls on WABAD than 2.0 Raw and 50% more than 2.0 Hybrid, more
than either in every region, and runs entirely on the NPU at 32 ms per 2.5 s
chunk. 2.1 ships no hybrid model: `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid`
(release v2.0) stays the hybrid model.

### Model performance

Scored on all 61 [WABAD](https://zenodo.org/records/14191524) sites on six
continents (59,418 annotated calls, 434 species inside the output list), on the
INT8 model that gets flashed:

| Model | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|
| v2.0 Raw | 0.165 | 0.120 | 0.190 | 0.282 |
| v2.0 Hybrid | 0.183 | 0.134 | 0.209 | 0.303 |
| **v2.1 Raw** | **0.274** | **0.220** | **0.241** | **0.356** |
| BirdNET+ V3.0 preview 3.1 (the teacher, 37x the parameters) | 0.545 | 0.450 | 0.459 | 0.597 |

The largest gains are in the Neotropics (Central America and the Caribbean:
event recall at 0.5 0.045 -> 0.185); in Africa v2.1 Raw logs more calls at 0.5
than the teacher. On the five northeastern sites and the same 44 species as the
1.x table it ranks calls about as well as v1.9 Raw (window cMAP 0.361 vs 0.351)
and logs nearly twice as many as 2.0 Raw at 0.5 (0.268 against 0.142), still
fewer than v1.9's 0.370. Per region and per site:
[Pre-trained Models](docs/pretrained-models.md#the-global-benchmark-20).

**The model:** the 2.0 Raw frontend (two-exposure learned filterbank, 448
frames per 2.5 s) in a backbone widened where 2.0 used its width (stage widths
48 / 128 / 512 / 1024, the 1024-d embedding merged into the last stage), trained
50 epochs without an L2 penalty on the pointwise kernels, then the classifier
refit with `finetune-head` (co-occurrence weighting 0.3 over 23 geographic
regions). 3.70 M parameters (backbone 2.66 M), 4.0 MB as INT8, 392 M MACs.
It passed the release gates: Keras/TFLite parity (cosine 0.9993), ONNX
validation, INT8 catalog cMAP 0.648 against 0.663 float (gate: at most 0.05
below; 2.0 Raw: 0.534), STM32N6 compilation (49 epochs, 2 in software, the same
945 kB of NPU activation memory as 2.0), on-target validation (cos 0.99986, 18.0
ms per inference) and a 25-file board test (25/25 agree with the host on the top
species; two scores move by up to 0.22 between board and host, against none for
2.0 Raw).

### Added

- `finetune-head`, a post-training step between `train` and `equalize`: it
  embeds every training file once through the frozen backbone (cached on disk,
  cut and targeted as training does) and refits only the classifier from its
  trained weights, class-capped per epoch as in training. Optionally it weighs
  negatives by geographic co-occurrence (`--cooccurrence_csv`, `--far_weight`).
  On 2.1 Raw it adds 3.9% WABAD micro AP in INT8 without a species mask, and
  10–19% per region with one.

### Changed

- The pointwise kernels of the DS-CNN blocks no longer carry an L2 penalty
  (was 1e-4), as the depthwise kernels already did not. In a model widened in
  stages 3–4 it left 35–49% of the depthwise channels permanently inactive and
  the model behind the narrower 2.0 one; without it no channel died, and after
  four epochs the widened model matched the WABAD float score of 2.0 Raw after
  fifty. Saved models keep the regularizer they were trained with.
- `train` defaults to the 2.1 stage widths, `--stage_widths 32 86 342 683`
  (48 / 128 / 512 / 1024 at width 1.5, the last stage doubling as the 1024-d
  embedding); 2.0 used `32 64 128 256`. Configs saved without the field still
  load with the 2.0 widths.

## [2.0.0] - 2026-10-10

Two models ship, the first global BirdNET Tiny models: 1,007 bird species from
around the world plus the six non-bird outputs of 1.9 (1,013 outputs), trained
on dataset v0.4.0. `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Raw` runs entirely on the NPU
at 22 ms per 2.5 s chunk; `BirdNET_Tiny_N6_GLOBAL_1K_V2.0_Hybrid` finds 11% more
annotated calls at 53 ms (33 ms of it the STFT on the Cortex-M55). For the
northeastern United States, 1.9 Raw remains the better model; it stays available.

### Model performance

Scored on all 61 [WABAD](https://zenodo.org/records/14191524) sites on six
continents (59,418 annotated calls, 434 species inside the output list), on the
INT8 model that gets flashed:

| Model | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC |
|---|---:|---:|---:|---:|
| v2.0 Raw | 0.165 | 0.120 | 0.190 | 0.282 |
| **v2.0 Hybrid** | **0.183** | **0.134** | **0.209** | **0.303** |
| BirdNET+ V3.0 preview 3.1 (the teacher, 70x the parameters) | 0.545 | 0.450 | 0.459 | 0.597 |

On the five northeastern sites and the same 44 species as the 1.x table, v2.0
Hybrid ranks calls as well as v1.9 Raw (window cMAP 0.355 vs 0.351) and v2.0 Raw
nearly so (0.313), but both are far less confident: event recall at 0.5 is 0.164
and 0.142 against 0.370. With 1,013 classes the hybrid frontend's lead over raw
has grown (+0.049 AUPRC on those 44 species, against +0.031 between v1.8 Hybrid
and v1.9 Raw). Per region and
per site: [Pre-trained Models](docs/pretrained-models.md#the-global-benchmark-20).

**The models:** one wider backbone (width 1.5, 5 × 5 depthwise kernels, 1024-d
embedding) behind each frontend.

- **v2.0 Raw:** the 1.9 Raw frontend (two-exposure learned filterbank, 448
  frames per 2.5 s), 1.94 M parameters, 2.2 MB as INT8. Keras/TFLite parity
  cosine 0.9996, INT8 catalog cMAP 0.534 against 0.546 float, 49 NPU epochs (2
  in software), on target cos 0.99995 at 11.2 ms per inference.
- **v2.0 Hybrid:** the 1.5-1.8 hybrid frontend (512-point STFT on the M55,
  square-root compressed, 384 frames, then a learned mel mixer on the NPU),
  1.88 M parameters, 2.1 MB as INT8. Parity cosine 0.9999, INT8 catalog cMAP
  0.542 against 0.549 float, 36 NPU epochs (2 in software), on target cos
  0.99993 at 9.3 ms per inference.

Both passed the release gates: Keras/TFLite parity, ONNX validation, INT8
catalog cMAP at most 0.05 below the float model, STM32N6 compilation,
on-target validation and a 25-file board test (25/25 agree with the host).

### Changed

- **Percentile activation ranges.** INT8 conversion cuts every activation range
  to the 99.999th percentile of its values on the calibration data instead of
  their min/max (input and output keep min/max). On 2.0 Raw over the 61 WABAD
  sites: window AUPRC 0.258 -> 0.282 (float 0.302) and 17% more annotated calls
  found at 0.5, at the same size and on-device speed; catalog cMAP 0.525 ->
  0.534. See [Conversion](docs/conversion.md#activation-ranges).
- **ST Edge AI Core 4.1.** The deployment toolchain is now ST Edge AI Core 4.1
  (`stedgeai`, installed with ST's modular installer), replacing X-CUBE-AI 10.2.
  `generate` and `validate` enable the NPU's epoch controller from 4.0: 2.0 Raw
  runs in 11.24 ms instead of 12.55 ms in `stedgeai validate --mode target`
  (22 ms instead of 25 ms per chunk in the firmware), with identical outputs.
  `board-test`, `deploy` and the standalone firmware Makefile handle the 4.x
  layout (shared `Applications/Drivers`, the moved `N6_scripts`, the `network`
  C name instead of `Default`) and still work with 10.2 and 4.0.1. ST Edge AI
  Core 3.0 dropped the STM32N6 and is not supported. See
  [Deployment](docs/platforms/stm32n6/deployment.md).
- `convert` emits logits by default (`--output_activation logit`, as every
  release since 1.5); `--output_activation sigmoid` keeps the sigmoid.
- `train` defaults are the 2.0 recipe: width 1.5, 5 × 5 depthwise kernels,
  1024-d embedding, 448 frames for `raw` (384 `hybrid`, 256 `librosa`), the
  two-exposure raw filterbank at gain 16 trained from scratch, a per-class cap
  of 3,000 files per epoch, learning rate 2e-4 after a half-epoch warm-up, no
  weight decay on the depthwise kernels (with it, 54-62% of the depthwise
  channels died during training), and with `--teacher_cache` a teacher weight
  of 0.5 and teacher-chosen crops. On a GPU, float training runs XLA-compiled
  in mixed precision.
- **QAT is no longer part of the recipe** (train, equalize, convert). On 2.0
  Raw no QAT epoch beat its starting point (INT8 cMAP 0.545 at epoch 0,
  0.520-0.541 after each of 8 epochs), and on hybrid models it scored below
  plain post-training quantization at every epoch. `--qat` remains available.
- `evaluate`'s per-species bootstrap confidence intervals draw each class's
  resamples as counts over the groups its AP depends on: the same bootstrap
  distribution, under a minute instead of hours for 1,013 classes over 53k files.
- Model names: `GLOBAL` is the region code for models covering birds worldwide,
  and from 1,000 bird species the count is rounded to thousands (`1K`).
- **Release labels read `<scientific name>_<common name>`**, as BirdNET's do:
  `Cardinalis cardinalis_Northern Cardinal`, `Homo sapiens_Human`,
  `Canis familiaris_Domestic Dog`; the non-bird outputs that are no species
  repeat their name (`Engine_Engine`). The bundle's `_labels.txt` and the
  config's `class_names` both carry them, in the same output order. Bundles
  before 2.0 keep their lowercase machine labels.

- Firmware: SD file paths are at most 127 characters (`SD_MAX_PATH` 128, was
  256), and longer names are skipped with a warning instead of cut. The file
  list shares the 1 MB application SRAM with the code and every buffer, and a
  hybrid build with 1,013 classes overflowed it by 31 KB.

### Removed

- `convert --quantization dynamic`: dynamic-range models keep float
  activations, which the STM32N6 NPU cannot run. Conversion is full INT8 only.
- `add-exposure`: two exposures train from scratch from 2.0.
- `train --upsample_ratio` (the per-epoch class cap balances classes),
  `--raw_exposure_mode` (always the compressor), `--dw_weight_decay` (always
  0), `--dw_activation` (always ReLU6), `--frontend_trainable`,
  `--mixed_precision` and `--jit_compile` (automatic on a GPU).

## [1.9.0] - 2026-10-03

One model ships: `BirdNET_Tiny_N6_USNE_90_V1.9_Raw`. It is the v1.8 Raw design
trained on about five times the audio for the same 90 species, and the first raw
model to find more annotated calls on WABAD than the hybrid model, at 22 ms on the
NPU. The hybrid model is not re-issued; the current hybrid release stays v1.8
Hybrid (the v1.5 weights).

### Model performance

Scored on [WABAD](https://zenodo.org/records/14191524) (3,794 annotated calls,
five northeastern sites, 44 species inside the output list), on the INT8 model
that gets flashed:

| Model | Event recall @0.5 | Macro recall @0.5 | Window cMAP | Window AUPRC | Compute per 2.5 s |
|---|---:|---:|---:|---:|---:|
| v1.8 Raw | 0.348 | 0.314 | 0.329 | 0.421 | 22 ms (NPU) |
| **v1.9 Raw** | **0.370** | **0.369** | **0.351** | **0.430** | 22 ms (NPU) |
| v1.8 Hybrid (the v1.5 weights) | 0.361 | 0.339 | 0.376 | 0.461 | 19 ms NPU + 33 ms STFT |

v1.9 Raw finds 6% more annotated calls than v1.8 Raw and 17% more per species
(macro recall), gains at four of five sites and holds the fifth. On the catalog
test, the 86 species whose test files are unchanged since v1.8 average 0.773 AP
against 0.759. It passed the release gates: Keras/TFLite parity, ONNX validation,
STM32N6 compilation (51 epochs, 3 in software), on-target validation (cos 0.9996),
the operational gate and a 25-file board test (25/25 same top-1).

**The training data (dataset v0.3.0):** up to 5,000 recordings per species
instead of ~700, chosen to spread over recordists, places, call types and months
rather than at random, with a cross-platform guard so no recordist of the test
split trains on any platform.

**The outputs changed (96, was 100):**

- Four classes now hold the intended taxon: `american_yellow_warbler` (was
  `mangrove_warbler`, whose training audio was largely Mangrove Yellow Warbler),
  `american_herring_gull` (was `european_herring_gull`), and `green_winged_teal`
  and `northern_house_wren`, each now the American taxon.
- `chainsaw` is part of `power_tools`, `gun` includes fireworks, and `rain`,
  `thunder` and `wind` are no longer outputs: their recordings train as
  all-zero negatives. Code that maps outputs by index must use the bundle's
  `_labels.txt`.

### Added

- **Per-file label additions (`train --label_sidecar`).** A CSV keyed by sample id adds
  classes to a file's folder label (soundscape segments and field clips that hold several
  species) and marks classes confirmed absent: their target stays 0 and the teacher's soft
  target is not blended in for them. Files without an entry are unchanged.
- **`train --warmup_epochs`**: the learning-rate warm-up in epochs, fractional allowed
  (default 2, as before). With one epoch per pass over a large dataset, two epochs of
  warm-up would be a sizeable share of the run.
- **Teacher embedding distillation in training.** When `--teacher_cache` also
  holds the teacher's embedding of each window (`emb.npy`), `train` adds a
  cosine loss between the student's pooled embedding, through a training-only
  linear projector, and the teacher's. It is on by default at
  `--teacher_embedding_weight 0.2` for such a cache; `0` disables it. Mixed
  chunks and chunks with no usable teacher window are left out of the loss, and
  a run from trained weights (`--init_checkpoint`, `--resume`) first fits the
  projector to them by ridge regression. The projector never reaches a
  checkpoint, so exported models are unchanged. Trained from scratch on the
  raw frontend at 448 frames, it raised the float window AUPRC on WABAD from
  0.442 to 0.475 and the INT8 catalog cMAP from 0.712 to 0.728.
- `birdnet_stm32.data.generator.sample_chunks`: one finite pass of training
  chunks through the loader's own workers, without `tf.data`.
- `train_model(training_wrapper=...)`: wrap the model for training only; the
  unwrapped model is what gets checkpointed.
- `train --steps_per_epoch N` (also for `--qat`): fix the steps per epoch instead of
  one pass over the training files, so a schedule's warm-up, cosine decay and
  validation cadence stay the same when the dataset grows.

### Changed

- **Early stopping waits for the last 20% of the schedule.** With patience 10
  from the first epoch, a 200-epoch run stopped at epoch 35: under the cosine
  schedule the learning rate is still near its peak there and validation cMAP
  plateaus noisily. Early stopping now starts at 80% of `--epochs`; checkpoint
  selection still covers every epoch.
- **Loader workers are no longer recycled every 100 files.** Re-opening the
  teacher cache on each respawn took ~0.5 s against ~5 ms per file, and the
  pool spent most of its time starting workers: on the step-1 recipe (batch 32,
  one chunk per file) the loader alone delivered 6.9 batches/s with 14 workers
  and now delivers 16.6 (measured beside a running job). Worker private memory
  stays flat; the RSS growth is the shared, memory-mapped teacher cache.

## [1.8.0] - 2026-09-29

Two models ship: `BirdNET_Tiny_N6_USNE_90_V1.8_Raw`, a new model, and
`..._V1.8_Hybrid`, the v1.5 Hybrid weights re-issued a third time — its INT8
model is byte-identical — under a 1.8 model card. The new raw model is the v1.7
two-exposure design at 448 frames per chunk (v1.7: 384) and comes within 0.013
event recall of the hybrid model on WABAD, as a single NPU model with no CPU
frontend.

### Model performance

Scored on [WABAD](https://zenodo.org/records/14191524) (3,794 annotated calls,
five northeastern sites, 44 species inside the output list) and on the catalog
test split, on the INT8 model that gets flashed:

| Model | Event recall @0.5 | Window cMAP | Window AUPRC | Catalog cMAP | Compute per 2.5 s |
|---|---:|---:|---:|---:|---:|
| v1.7 Raw | 0.325 | 0.325 | 0.414 | 0.7349 | 21 ms (NPU) |
| **v1.8 Raw** | **0.348** | **0.329** | **0.421** | **0.7412** | 22 ms (NPU) |
| v1.8 Hybrid (the v1.5 weights) | 0.361 | 0.376 | 0.461 | 0.7574 | 19 ms NPU + 33 ms STFT |

v1.8 Raw finds 7% more annotated calls than v1.7 Raw (36% more than v1.6 Raw)
and is better on every pooled WABAD metric and on the catalog; per site it gains
at four of five and gives some back at the second smallest (SD). A second
training seed confirms the gain over v1.7. Its activations span three NPU memory
banks (about 1 MB); it passed the release gates: Keras/TFLite parity, ONNX
validation, STM32N6 compilation (51 epochs, 3 in software), on-target validation
(cos 0.99986), the operational gate and a 25-file board test with host parity
(25/25 same top-1).

### Added

- `add-exposure --mag_scale none` drops the PWL magnitude scaling while it
  switches a raw model to the two-exposure compressor. At 384 frames the PWL was
  dead weight (a tie on the field benchmarks, 8 NPU epochs); at 448 it still
  earns its place, so v1.8 Raw keeps it.

## [1.7.0] - 2026-09-28

Two models ship: `BirdNET_Tiny_N6_USNE_90_V1.7_Raw`, a new model, and
`..._V1.7_Hybrid`, the v1.5 Hybrid weights re-issued a second time — its INT8
model is byte-identical — under a 1.7 model card. The new raw model reads 384
frames per chunk (v1.6: 256) and computes its filterbank twice, the second time
at 16x gain, compressing the two into one envelope inside the NPU, so quiet and
dense field audio keeps its resolution through the INT8 frontend. It closes two
thirds of the field recall gap to hybrid while staying a single NPU model with no
CPU frontend.

### Model performance

Scored on [WABAD](https://zenodo.org/records/14191524) (3,794 annotated calls,
five northeastern sites, 44 species inside the output list) and on the catalog
test split, on the INT8 model that gets flashed:

| Model | Event recall @0.5 | Window cMAP | Window AUPRC | Catalog cMAP | Compute per 2.5 s |
|---|---:|---:|---:|---:|---:|
| v1.6 Raw | 0.255 | 0.269 | 0.352 | 0.7134 | 16 ms (NPU) |
| **v1.7 Raw** | **0.325** | **0.325** | **0.414** | **0.7349** | 21 ms (NPU) |
| v1.7 Hybrid (the v1.5 weights) | 0.361 | 0.376 | 0.461 | 0.7574 | 19 ms NPU + 33 ms STFT |

v1.7 Raw finds 27% more annotated calls than v1.6 Raw, is better at every WABAD
site and on the catalog (+0.022), and its float-to-INT8 loss in the field fell by
more than half. It passed the release gates: Keras/TFLite
parity, ONNX validation, STM32N6 compilation (54 epochs, 3 in software),
on-target validation (cos 0.99981), the operational gate and a 25-file board
test with host parity (25/25 same top-1).

### Added

- **A second, clamped exposure of the raw filterbank** (`raw_exposure_gain`,
  `raw_exposure_mode`; `train --raw_exposure_gain/--raw_exposure_mode`). The
  fused bank carries every filter twice, the second time at gain G, and every
  partial convolution and partial sum is clamped to ±1 — a clamp the converter
  folds into the operation itself, so the whole frontend stays on the NPU.
  Below the clamp the high copy holds each INT32 sum at log2(G) more bits. In
  `compress` mode the two copies are mixed per band before the band stage into
  a knee compressor, so every INT8 grid after it carries a compressed envelope.
  Off by default; existing checkpoints load unchanged.
- `add-exposure`: switch a trained raw model to the compressing two-exposure
  frontend (the 1.7 raw recipe: train on the linear envelope, then switch and
  fine-tune — trained from scratch with the compressor, a model loses float
  accuracy). `train --init_checkpoint` fine-tunes the result from epoch 0;
  checkpoint selection and early stopping start after the learning-rate warm-up,
  whose first epoch still validates close to the starting model.

### Changed

- `equalize` accepts a raw model without a PWL magnitude (only its filterbank
  stage applies) and leaves a two-exposure filterbank alone, which is already
  normalized per band.

## [1.6.0] - 2026-09-26

Two models ship: `BirdNET_Tiny_N6_USNE_90_V1.6_Raw`, a new model, and
`..._V1.6_Hybrid`, the v1.5 Hybrid weights re-issued unchanged — its INT8 model
is byte-identical — with a 1.6 model card and re-validated on the 1.6 firmware,
which computes its input in half the time. Alongside the models, 1.6 publishes a
reference implementation of the audio processing, in Python and C, with test
vectors, and slims the bundles to the files a user needs.

### Model performance

Scored on [WABAD](https://zenodo.org/records/14191524) (3,794 annotated calls,
five northeastern sites, 44 species inside the output list) and on the catalog
test split, on the INT8 model that gets flashed:

| Model | Event recall @0.5 | Window cMAP | Window AUPRC | Catalog cMAP | NPU per 2.5 s |
|---|---:|---:|---:|---:|---:|
| v1.5 Raw | 0.248 | 0.258 | 0.342 | 0.7110 | 15 ms |
| **v1.6 Raw** | **0.255** | **0.269** | **0.352** | **0.7134** | 16 ms |
| v1.5 Hybrid | 0.361 | 0.376 | 0.461 | 0.7574 | 19 ms + 69 ms STFT |
| **v1.6 Hybrid** (same weights) | 0.361 | 0.376 | 0.461 | 0.7574 | 19 ms + **33 ms** STFT |

v1.6 Raw is better than v1.5 Raw on every field metric at the same catalog
accuracy (+0.002, within noise), from one change to how its filterbank is cut
for the NPU, which costs nothing at inference. It passed the release gates:
Keras/TFLite parity, ONNX validation, STM32N6 compilation (52 epochs, 3 in
software), on-target validation (cos 0.99979), the operational gate and a
25-file board test with host parity.

### Added

- **A reference implementation in `reference/`**, linked from the top of the
  README: the whole inference contract — windows, per-window normalization, the
  hybrid STFT, logits, pooling — as one readable Python file that depends only on
  NumPy, SoundFile and TensorFlow Lite, and the same frontend in portable C
  (`reference/c/`: windows, peak normalization and the hybrid STFT through
  CMSIS-DSP's real FFT), ready to drop into a firmware.
  It ships with a synthetic test recording and, for each released bundle, the
  value of every intermediate stage on it (`reference/vectors/`), and
  `--check-vectors` compares an implementation against them stage by stage —
  with `--stages`, a port's own stage printout, no model needed.
  `tests/test_reference_implementation.py` keeps the reference and the training
  package building identical model inputs. It replaces
  `examples/reference_inference.py`; the docs page is now
  [Reference Implementation](docs/inference.md).
- `--calibration_dir` for `equalize`, `train --qat` and `convert`: draw the
  INT8 calibration audio from any directory (stratified by subfolder) instead
  of the training files, so a model trained on focal recordings can be
  calibrated on field recordings from where it will be deployed. The parity
  check that gates a conversion still uses held-out training files.

### Changed

- **The firmware computes the hybrid STFT with CMSIS-DSP on Helium: 33 ms
  instead of 69 ms** per 2.5 s chunk at 400 MHz, with identical board scores
  (25/25 files, same maximum difference to the host). The FFT and magnitude are
  CMSIS-DSP's `arm_rfft_fast_f32` and `arm_cmplx_mag_f32`, built for the M55's
  vector extension, and the spectrogram is stored eight frames at a time so its
  frequency-major writes fill cache lines. A hybrid chunk now costs 52 ms of
  compute (19 ms NPU + 33 ms STFT). An unmodified subset of CMSIS-DSP v1.16.2
  (Apache-2.0) is vendored in `firmware/Drivers/CMSIS-DSP`; the plain-C
  `fft.c` is gone, and the STFT accepts any power-of-two FFT length up to 512.
- **Raw models cut their filterbank along the kernel.** The NPU needs the
  filterbank split into four partial convolutions; each partial used to take a
  group of the folded input channels, which in time is a comb of short pieces
  that aliases every frequency into every band, so on broadband field audio the
  partials cancel in their sum and the band signal is lost to their INT8
  rounding. Each partial is now one contiguous segment of the filter. Same
  function, operations and cost, validated on the NPU; trained and taken
  through QAT it gains 0.007 catalog cMAP with better field recall. Checkpoints
  from 1.5 and earlier load with the split they were trained with.

### Fixed

- **Device timings were published with the wrong clock.** The firmware runs
  ST's all-400 MHz profile (CPU, NPU and buses, nominal core voltage), and every
  timing in the docs was measured there, but they were labelled "at 1 GHz", and
  the firmware pages described 600 MHz CPU / 800 MHz NPU as the default, a
  combination the generated firmware never selects because the NPU is out of
  specification at 800 MHz without overdrive. Timing tables are updated to the
  current firmware; the README's benchmark windows are 2.5 s, not 3 s.

### Removed

- **Leaner release bundles.** A bundle and its zip now hold the model files,
  labels, config, model card and license files only. The `.gz` copies, the
  backbone fingerprint, the compiler report and the classifier's own labels
  (identical to the model's) are still produced and validated, but no longer
  published; `convert --split_head` still writes them for your own models.
- Training options that were measured and lost, so the CLI only offers what a
  model is actually trained with: `--raw_time_masks` / `--raw_time_mask_ms`
  (waveform time masking for `raw`), `--crop_policy uniform`, and
  `--head_pooling` with its `freq_mean_time_maxmean` head. Released models all
  use `gap` pooling and load unchanged.

## [1.5.0] - 2026-09-25

Two models ship: `BirdNET_Tiny_N6_USNE_90_V1.5_Raw` and
`..._V1.5_Hybrid`. The release is a **labels** release — nothing about the
architecture changed — and it is the largest field improvement the project has
measured.

### Model performance

Scored on [WABAD](https://zenodo.org/records/14191524), a public passive
acoustic monitoring benchmark (3,794 annotated calls, five northeastern sites,
44 species inside the output list), on the INT8 model that gets flashed:

| Model | Event recall @0.5 | Window cMAP | Window AUPRC | Catalog cMAP |
|---|---:|---:|---:|---:|
| v1.4 Raw | 0.154 | 0.204 | 0.250 | 0.6923 |
| **v1.5 Raw** | **0.248** | **0.258** | **0.342** | **0.7110** |
| v1.4 Hybrid | 0.185 | 0.285 | 0.335 | 0.7385 |
| **v1.5 Hybrid** | **0.361** | **0.376** | **0.461** | **0.7574** |

Raw gains 61% field recall and 37% pooled AUPRC over v1.4 Raw; hybrid gains 95%
and 38%. Both improve their catalog accuracy at the same time, so neither trades
one axis for the other.

### Changed

- **Both released models emit INT8 logits instead of probabilities.** Quantizing
  probabilities puts every score on the 1/256 grid, which floors everything below
  about 0.002 and ties the rest; logits keep their resolution where scores are
  small, worth +0.021 catalog cMAP on raw and +0.035 on hybrid. **Callers apply
  the sigmoid themselves**: `1 / (1 + exp(-x))`, or compare a logit against
  `log(t / (1 - t))` since thresholding is monotonic. The firmware and this
  package do it automatically from `output_activation` in the bundle's
  `_model_config.json`; see [Running Inference](docs/inference.md). The bundle's
  `_FP32.keras` and `_FP32.onnx` keep their sigmoid head and still return
  probabilities — the config describes the `.tflite`, which is what the device
  runs.
- **Training draws its chunks where the teacher hears the species, and blends the
  teacher's scores into the label** (`--crop_policy teacher`,
  `--teacher_weight 0.5`). A recording carries one species label, so every chunk
  drawn from it used to train as that species whether it held the call, silence
  or a different bird: 21.2% of energy-cropped chunks had a teacher score below
  0.05 on their own label, which teacher cropping cuts to 7.2%. This is where the
  field gain comes from — it is worth more than doubling the training schedule.
- **The raw frontend crosses fewer INT8 activation grids.** Its quadrature pair
  is now one convolution bank of `2 x num_mels` filters sliced in half rather
  than two banks, and its envelope is `|re| + |im|` rather than an 11-op
  approximation of the modulus: 37 frontend operations against 46, identical
  float accuracy, and post-training quantization loss cut from 0.139 to 0.104.
  `--raw_magnitude` and `--raw_bank` are not exposed; this is simply what a raw
  model is now. Checkpoints from 1.0-1.4 keep loading as the frontends they were
  trained with.
- **TensorFlow 2.21 and NumPy 2 are now the supported baseline** (previously
  TensorFlow 2.16+ and NumPy 1.x). No source change was needed; the floors in
  `pyproject.toml`, `requirements.txt`, the CI workflows and the documented
  requirements moved together.

  The upgrade was verified against the published 1.4 artifacts rather than
  assumed. Re-converting both 1.4 release checkpoints under 2.21, with the
  release pipeline's own invocation, reproduces the shipped INT8 models: the
  same catalog cMAP to four decimals, the same TFLite operator and tensor
  inventory, the same compiler report from `stedgeai` (MACC, weights, arena
  placement and epoch counts), the same on-target cosine and mean absolute
  error, and the same host-versus-board agreement and per-file timing. The
  ONNX export path and the full test suite pass unchanged.
- **librosa and resampy are no longer runtime dependencies**, and numba and
  llvmlite drop out with them. The package has computed its own spectrogram
  input since 1.2 and never imports any of them; they had stayed declared.
  librosa moves to the `dev` extra, where `tests/test_reference_stft.py` still
  uses it as an independent reference for `birdnet_stm32.audio.stft`.
  `requirements.txt` now pins `scipy` and `soundfile` explicitly: both are
  imported directly, but had only ever arrived through librosa.

### Added

- **`--crop_policy`** selects how training chunks are drawn from a recording.
  The default `energy` keeps the existing short-time-energy ranking; `uniform`
  draws start offsets at random and skips the activity ranking; `teacher`
  keeps the chunk where a cached teacher hears the recording's labelled species
  most (see `--teacher_cache`), falling back to energy where it has no score. Energy ranking
  favours the loudest part of a recording, which in field audio is as often
  rain, wind or an insect chorus as the target species. Evaluation is
  unaffected: it always scores whole files with overlapping windows.
- **`convert --output_activation logit`** removes the final sigmoid before
  conversion, so the model emits logits instead of probabilities. Quantizing
  probabilities puts every score on the INT8 1/256 grid, which floors everything
  below about 0.002 and ties the rest; logits keep their resolution where scores
  are small. Measured over the full catalog: +0.021 cMAP on a raw model and
  +0.044 on a hybrid one. Field metrics are unchanged, since those positives sit
  well above the grid floor.

  Conversion now writes a `_model_config.json` beside every converted model,
  recording `output_activation` along with the rest of the contract, and
  `evaluate`, `board-test` and `measure-operational` apply the sigmoid
  automatically when it says `logit`. Callers outside this package apply
  `1 / (1 + exp(-x))`, or compare logits against `log(t / (1 - t))` since
  thresholding is monotonic.
- **`examples/reference_inference.py` and [Running Inference](docs/inference.md)**
  document the whole path from an audio file to a detection, and which steps run
  on the host and on the device. The script uses NumPy and TensorFlow Lite only,
  so it reads as a specification for a firmware re-implementation.
- **`--teacher_cache` and `--teacher_weight`** train on soft targets from a
  larger teacher model. Its per-window scores are computed once, offline, over
  every training recording and cached; training blends the teacher window that
  best matches each chunk into the chunk's label, on the classes the teacher
  covers. A recording carries one species label, so every chunk drawn from it
  has trained as that species alone, whether it held the call, silence or a
  different bird. The teacher never runs during training, and validation and
  checkpoint selection keep hard labels. Off by default. The loader now tracks
  where each chunk starts in its recording (`load_audio_window(...,
  return_offset=True)`, `chunk_start_samples`, and `return_starts` on both crop
  functions); without it the lookup would be misaligned.
- **A pooled area under the precision-recall curve on field data.** The field
  benchmarks reported only `window_cmap_present`: one curve per species,
  averaged, so a bird heard twice weighs as much as one heard four hundred
  times. `birdnet_stm32.evaluation.metrics.micro_average_precision` pools every
  window-species decision into a single curve, which is closer to what a
  deployed recorder returns. Both are reported, per site and pooled, because
  they move independently.
- **WABAD results are published** with each release: in every bundle's model
  card, in the README, and on the docs site. It is a public benchmark, so those
  figures can be compared with anything published elsewhere, which catalog cMAP
  on our own dataset split can never support.
- **`--raw_time_masks` and `--raw_time_mask_ms`** apply SpecAugment-style time
  masking to the waveform for the `raw` frontend, which never sees a
  spectrogram in the loader and so could not use `--time_mask_max`. Off by
  default.

## [1.4.0] - 2026-09-20

Accuracy. A staged ablation over the backbone, scaling and spectrogram
resolution, followed by longer finalist runs, produced a clearly better model
family on both frontends. The architecture changes are 5 x 5 depthwise kernels
in stages 2-4, a 1024-d embedding and a wider backbone (`alpha` 1.5); `hybrid`
additionally moves from 256 to 384 STFT frames.

### Models

1.4 ships two bundles of the same 100-output USNE family (90 birds, 10 nuisance
sounds, dataset v0.2.0), as 1.3 did: `BirdNET_Tiny_N6_USNE_90_V1.4_Raw` takes
2.5 s of audio and runs entirely on the NPU, and
`BirdNET_Tiny_N6_USNE_90_V1.4_Hybrid` takes a sqrt-compressed STFT computed on
the Cortex-M55 and is the more accurate of the two. Each carries its own
backbone/classifier pair. Release gates were anchored to the matching 1.3
bundle before either candidate was measured, and both bundles passed the
catalog, on-target and board checks before publication.

### Added

- **`--head_pooling`, `--dw_kernel_size` and `--stage_widths`** (also
  `ModelConfig` fields) make the pooling head, the depthwise kernel size in
  stages 2-4, and the per-stage channel counts configurable. All default to the
  release architecture, so existing checkpoints and configs are unchanged.
  `freq_mean_time_maxmean` builds its frequency mean as a frozen depthwise
  convolution, because an `AveragePool` or `MEAN` over frequency alone falls
  back to the Cortex-M55.

### Fixed

- **Per-epoch file validation leaked a traced graph every epoch.** `FileCmap`
  built a new `KerasRunner` (and so a new `tf.function`) on every
  `on_epoch_end`, and `Int8Selection` did the same for its deployment, teacher
  and simulated models. The graphs accumulated on the GPU until a long run ran
  out of memory. Runners are now traced once per model and reused; the traced
  graph reads the model's variables, so it still sees the current weights.
- **Conversion and evaluation fall back to TFLite's reference kernels when
  XNNPACK refuses a graph.** XNNPACK rejects some valid INT8 graphs outright,
  for example when a PWL hinge calibrates to an almost empty range and its
  requantization scale exceeds the delegate's limit. Graphs XNNPACK accepts
  still run on it, unchanged.

## [1.3.1] - 2026-09-18

Training throughput. A full 50-epoch run of the 1.3 recipe drops from about 8 h
to about 2.6 h on the development host (one epoch over the 91k-file training set
plus selection: 186 s instead of ~9.6 min). Two runs can now share the host
(1.56× the throughput of running them one after the other). Results are
unchanged: evaluation scores match the previous code to float32 rounding
(identical for TFLite), and the full test suite passes.

### Fixed

- **Loader workers intermittently deadlocked, leaving training input-starved.**
  The worker pool forked the TensorFlow training process, and
  `maxtasksperchild` respawned every worker every 100 files; a child forked
  while another thread held a lock hung forever. The same seeded run trained at
  55 or at 390 ms/step (GPU at 6%), in 4 of 7 runs. Workers now start from a
  `forkserver` that preloads only the new TensorFlow-free
  `birdnet_stm32.data.worker` module: 5 of 5 runs at 49–57 ms/step.

### Changed

- **`evaluate()` batches chunks across files** and preprocesses files on a
  thread pool (`num_workers`, default up to 8). It previously ran one small
  batch per file. `KerasRunner` runs a traced `tf.function` instead of eager
  op-by-op dispatch, and `TFLiteRunner` uses up to 8 interpreter threads
  (`num_threads`). On 500 validation files: Keras 29.2 → 3.7 s, INT8 TFLite
  23.2 → 6.8 s. This speeds up per-epoch selection, QAT selection and the
  `evaluate` CLI alike.
- **Keras' per-epoch validation pass reads the `--validation_subset` files**,
  in `train` and in QAT. It previously re-decoded the entire validation set
  every epoch for `val_loss` and chunk metrics that select nothing.
- The training loader hands whole batches to `tf.data` instead of single
  samples: 32× fewer Python-to-TensorFlow conversions per step, so loading
  and the training step overlap (loader alone 46.7 → 37.4 ms per batch).

## [1.3.0] - 2026-09-18

INT8 quality. With the device proven to reproduce the host in 1.2.0, the
remaining float-to-INT8 loss was measured, attributed and cut: for `raw` from
−0.070 to −0.042 catalog cMAP (INT8 0.5895 → 0.6173), for `hybrid` from −0.042
to −0.013 with a compressed input (INT8 0.6498, the best measured). `raw` stays
the release frontend. Options that measurement disproved are removed, and the
CLI defaults are now the best measured recipe. Full results and the negative
findings: [INT8 quality](docs/dev/int8-parity-plan.md).

### Models

1.3 ships two bundles of the same 100-output USNE family (90 birds, 10 nuisance
sounds, dataset v0.2.0). From this release a family basename carries its
frontend as a suffix when more than one ships.

| | v1.2 | `BirdNET_Tiny_N6_USNE_90_V1.3_Raw` | `BirdNET_Tiny_N6_USNE_90_V1.3_Hybrid` |
|---|---|---|---|
| Input | 2.5 s audio | 2.5 s audio | `256 x 256` sqrt-compressed STFT, computed on the M55 |
| Catalog INT8 cMAP | 0.5895 | **0.6173** | **0.6498** |
| Detection / false alarm @0.5 | 0.562 / 0.229 | 0.591 / 0.218 | 0.614 / 0.212 |
| Hard-negative alarms @0.5 | 0.237 | 0.192 | 0.146 |
| Top-1 / MRR | 0.602 / 0.701 | 0.638 / 0.732 | 0.659 / 0.755 |
| On-target cos / mae | 0.99965 / 0.00045 | 0.99945 / 0.00063 | 0.99886 / 0.00059 |
| Board parity (25 files) | 25/25, max 0.054 | 25/25, max 0.043 | 25/25, max 0.032 |
| Per file on STM32N6570-DK | 71 ms | 71 ms | 117 ms |

Both beat v1.2 at every operating threshold, with more detections *and* fewer
false alarms. `_Raw` is the v1.2 float model, per-band equalized and QAT-tuned;
the whole pipeline runs on the NPU. `_Hybrid` is post-training quantized (QAT
made it worse) and needs its input computed exactly as in
the page Spectrogram Input of release 2.6; the firmware does this.
Both carry the backbone/classifier split pair. Release gates were anchored to
v1.2 before either candidate was measured: INT8 cMAP ≥ 0.6045, detection
≥ 0.552 and false alarm ≤ 0.234 at 0.5, on-target cos ≥ 0.99 and
mae ≤ 1/256, and board parity against the host.

### Added

- **`birdnet_stm32 equalize`** (`birdnet_stm32/conversion/equalize.py`):
  function-preserving per-band rescaling of a trained raw frontend, so that
  every band gets the same share of the filterbank, BatchNorm and PWL INT8
  grids instead of one loud band setting each range. Exact in float (the
  command refuses to save if the output moves by more than 1e-3), run between
  training and QAT. On the v1.2 raw model: +0.028 validation cMAP after
  post-training quantization, +0.017 catalog cMAP after QAT, with more
  detections *and* fewer false alarms at every operating threshold.
- **`--input_compression {none,sqrt,log}`** for the `hybrid` and `librosa`
  frontends: compresses the spectrogram where it is computed (host, or the
  Cortex-M55 via the new firmware `spec_compress()`), before the model's first
  INT8 tensor. `hybrid` + `sqrt`: float 0.6624, INT8 0.6498, board parity 25/25
  with the tightest residual of any model (0.032). Stored in the model config,
  so evaluation, calibration, `board-test` and `gen_app_config.py` follow it.
  Training still ranks chunks by activity on the uncompressed spectrogram.
- **Reference spectrogram implementation** `birdnet_stm32.audio.stft`: the
  `hybrid` and `librosa` inputs in float32 numpy (centered zero-padded frames,
  periodic Hann, `|rfft|` without Nyquist, Slaney mel, compression, min-max),
  specified step by step for re-implementers in
  the page Spectrogram Input of release 2.6. Tests hold it to librosa
  (≤ 2.4e-7) and the compiled firmware to it (< 1e-3), including the
  precomputed log-mel path.
- **`--qat_range_refresh`** recalibrates QAT activation ranges on the current
  weights after every epoch, so QAT trains against the grid conversion will use.
- QAT selection logs the fake-quant graph's cMAP next to the converted model's
  (`val_sim_int8_cmap`, `simulated_int8_cmap`), so a simulation that drifts
  from what ships is visible.

### Changed

- **Breaking: CLI defaults are the release recipe.** `train` now defaults to
  `--audio_frontend raw` (was `hybrid`), `--chunk_duration 2.5` (was 3),
  `--embeddings_size 512` (was 256), `--max_chunks_per_file 1` (was 3) and
  `--learning_rate 5e-4` (was 1e-3). With `--qat`, `--epochs` and
  `--learning_rate` default to 8 and 2e-5, and `--qat_range_refresh` is on
  (`--no-qat_range_refresh` disables it); `--linear_probe` keeps 1e-3. Explicit
  values still win. Scripts relying on the old defaults must pass them.
- **The QAT simulation quantizes what the converter quantizes.** Each partial
  filterbank convolution output is now a fake-quant boundary; without it QAT
  scored 0.021 above the converted model. Training-only; the deployment graph
  is unchanged.
- **The raw magnitude is computed without `MINIMUM`/`MAXIMUM`**, as the exact
  identity `b + 0.4a + 0.6 relu(a − b)`. TFLite's INT8 `MINIMUM` ties its
  inputs to its output's scale, which saturated the loudest filterbank
  magnitudes at conversion. Same weights and same float function, so existing
  raw checkpoints load unchanged, but their converted graph differs and must
  pass the on-target check again (the equalized QAT model with it did:
  cos 0.999806).
- The host no longer uses librosa to compute model inputs; the mel mixer and
  Gabor filterbank are seeded from the reference implementation. The package
  no longer imports librosa; it stays a dependency as the tests' reference.
- Firmware STFT: unpack twiddles precomputed once instead of 256 `cosf`/`sinf`
  pairs per FFT, and `-O3` for `fft.c`/`audio_stft.c`. Bit-identical output;
  STFT 90 → 42 ms per file on the STM32N6570-DK.
- Loading a training file is up to twice as fast: vectorized activity ranking
  and a faster reference STFT, and one BLAS thread per loader worker instead of
  a full OpenBLAS pool each.

### Removed

- **`--mag_scale cpwl`** (added in 1.2.0). Best float of any raw model, worst
  INT8 (post-training 0.4878, QAT 0.5798). Compress the input with
  `--input_compression` instead, which acts before the first INT8 tensor.
- **`--qat_calibration_percentile`** and the persistent activation bounds it
  wrote into the frontend. p99.9 and p99.99 both scored below the full range.
  Checkpoints saved without bounds (every p100 run, including all releases)
  load as before; a checkpoint that carries bounds is rejected.

### Fixed

- `python -m birdnet_stm32 train` could deadlock in file-level validation: the
  main process ran a multithreaded OpenBLAS product after forking the loader
  pool. Training now pins OpenBLAS/OpenMP to one thread (TensorFlow uses
  neither).

## [1.2.0] - 2026-09-16

The `raw` frontend computes correctly on the STM32N6 NPU for the first time,
and the firmware now provably computes what the host does. Three device-level
defects are fixed (raw NPU arithmetic, the hybrid STFT, and the NPU input copy),
and the board test checks itself against the host instead of being read by eye.

### Added

- **`board-test --host_audio_dir`: host x board parity.** The deployed
  `.tflite` runs on the host over local copies of the SD card's files, through
  the host's evaluation preprocessing, and every file's board result is checked
  against it: the same top-1 (or a tie within `--parity_tolerance`) and the same
  detection call at `--detection_threshold`. A flip next to the threshold is
  excused as `borderline`, since NPU rounding can tip a score that close; larger
  score gaps that change neither are flagged as `drift`. The firmware's top-k
  order, including ties between saturated INT8 outputs, is replicated exactly.
  It prints a per-file table, counts correct detections when a `manifest.csv`
  is present, and exits nonzero on a mismatch. This comparison was previously
  done by hand.
- **`birdnet_stm32 measure-operational`** and
  `birdnet_stm32/evaluation/operational.py`: the device-facing INT8 release
  gate, promoted out of the untracked experiment directory so a release can be
  reproduced from the tracked repository alone. It scores the converted model
  **on its own**, with no float reference, reporting detection and false-alarm
  rates at real operating thresholds, micro and macro, plus the false-positive
  rate on all-zero hard negatives. A required gate profile supplies explicit
  release limits and the command exits nonzero when any is missed. Reports bind
  the model, config, class order, manifest, measured inputs, and gate profile by
  SHA-256.

  It scores **whole files**: each file is chunked with overlap
  (`--chunk_overlap`, default half the chunk) and the chunk scores are pooled
  per file (`--pooling`, default `max`), as in the catalog evaluation. Draws are
  sized with `--num_files`, which replaces `--num_chunks`. Reports add
  threshold-free ranked-list metrics (top-1/3/5, micro and macro, mean
  reciprocal rank), and a gate profile may require `min_macro_top_k_rates`.
  Scoring one random chunk per file put detection at 0.5 near 0.28 for every
  model tried, because many chunks of a catalog recording hold no call; whole
  files separate models instead.

  The command exists because both parity-shaped metrics punish the better
  model. Cosine p05 runs anti-correlated with float quality, and float-to-INT8
  top-1 *retention* carries the float model in its denominator, so a stronger
  float model — which has more marginal-but-correct chunks, exactly what
  quantization kills — scores worse while delivering more. Measured: a
  candidate retaining 98.3% of float top-1 above 0.5 against an incumbent's
  99.6% still delivered 12.6% more correct detections at a lower false-alarm
  rate.
- **`--validation_subset N`** scores checkpoint selection — standard training
  and QAT alike — on a fixed stratified draw instead of the whole manifest.
  Selection converts and evaluates an INT8 model every epoch, which dominates
  run time. The draw is seeded and its hash is recorded. Subset cMAP is biased
  upward and is **not** comparable to full-manifest numbers; it is valid only
  for comparing checkpoints scored on the same draw.
- **`--mag_scale cpwl`**, an experimental compressive variant of `pwl`: the
  same learned hinge sum, constrained concave and monotone and initialized
  log-like, to spread the magnitude layer's output over more INT8 codes.
  Measured on the 100-output raw model it trains to the best float cMAP of the
  three frontend/scaling combinations tried (0.6608) but quantizes worst
  (PTQ 0.4878, QAT INT8 0.5798 against `pwl`'s 0.5895), so it stays opt-in and
  `pwl` remains the default.
- `tests/test_firmware_stft.py` compiles the firmware's STFT natively and
  checks it against the host's spectrogram, so frontend drift is caught without
  a board.
- A test pinning the documented argument reference to the actual parser, so the
  table cannot drift back out of step with the code.

### Changed

- **Breaking.** The raw filterbank is emitted as `RAW_SPLIT` convolutions per
  quadrature component instead of one, so raw checkpoints saved before this
  change cannot be loaded and must be retrained. Parameter count is unchanged.
  The QAT activation-range names `audio_frontend_fb_re` / `_fb_im` still name
  the filterbank outputs.
- QAT checkpoints now maximize **exact converted INT8 file cMAP**, using the
  CLI evaluator with max pooling and half-window overlap by default. Epoch zero
  is eligible. Selected Keras and TFLite artifacts are kept together, with
  hashes, calibration identity, epoch history and loss against untouched float
  in a selection report. QAT requires explicit disjoint validation data and a
  new output location; proxy checkpoint-monitor overrides are removed.
- Standard CLI training selects exact file cMAP. Library training computes
  exact chunk cMAP when no file manifest is supplied. Approximate Keras PR-AUC
  is named `pr_auc` and remains a diagnostic.
- Percentile calibration now serializes real internal frontend bounds into the
  deployment model, then recalibrates that bounded graph. Waveform and
  classifier ranges are not percentile-clipped. The default p100 remains
  unbounded. This fixes the previous training-only clip disappearing at export.

### Fixed

- **The `raw` frontend now computes correctly on the STM32N6 NPU.** Two NPU
  defects were found with `stedgeai validate --mode target` and worked around.
  A single 448-tap filterbank convolution is miscomputed for filters whose
  energy spans many taps (the low mel bands; filterbank cos 0.756), so each
  filterbank is now emitted as `RAW_SPLIT = 4` convolutions over channel groups
  and summed — an exact decomposition (cos 0.99956). And `ABS` ignores its
  input's zero-point, returning a constant bias of `|zp| * scale`, so the
  magnitude uses `relu(x) + (relu(x) - x)` — ReLU, SUB and ADD, all on the
  NPU — which is bit-exact. Full model on target: cos 0.285 before, 0.999747
  after; a 25-species board test now matches the host's top-1 on 25/25 files.
  Cost on the 100-output architecture: +0.31% MACs, +1.7 kB weights,
  activations unchanged, 47 -> 58 epochs, still three software epochs.
- **The firmware fed a hybrid model 256 of its 65,536 input values.**
  `run_inference()` sized the input copy as `shape[1] * shape[2]`, but
  LL_ATON's `shape` is not in tensor order: a `[1, 256, 256, 1]` input is
  reported as `{1, 256, 1, 256}`. The NPU ran on one frequency row and leftover
  memory, so the hybrid board test answered nonsense (0/25 top-1 against the
  host) while `stedgeai validate`, which stages its own inputs, passed. The raw
  input put every sample in `shape[1]` and worked by coincidence. Both copies
  are now sized from the buffer's byte range (`offset_end - offset_start`) and
  the firmware refuses to run if that differs from what its frontend produces.
- **The firmware's hybrid frontend fed the model a different input than the
  host.** `firmware/Src/audio_stft.c` started frame *t* at `t * hop` with a
  symmetric Hann window, and the firmware never min-max normalized the
  spectrogram; the host uses `librosa.stft(center=True, pad_mode="constant")`
  with a periodic Hann window and normalizes every spectrogram to [0, 1]. On a
  board-test file the two agreed at cos 0.32 (raw magnitudes up to ~70 against
  the host's [0, 1]). Frames are now centred and zero-padded, the window is
  periodic, and `spec_minmax_normalize()` runs after the STFT (hybrid) and
  after the mel projection (precomputed): cos 0.99996 on the same file. With
  the input-size fix above, the hybrid model matches the host on 25/25
  board-test files.
- Pair the no-overdrive firmware build with `NO_OVD_CLK400` and implement that
  branch. Without it the NPU ran at 800 MHz at nominal VDDCORE, which is out of
  spec; an under-volted NPU completes every epoch with plausible timings and
  returns wrong results rather than failing loudly.
- Keep BatchNorm frozen in cloned QAT frontends; simulate sigmoid logit
  quantization and the fixed TFLite 1/256 probability grid. Frozen outer
  convolution/dense kernels also receive deployment quantization noise.
- Compute validation metrics before checkpoint/early-stop callbacks and never
  overwrite a selected shared checkpoint at training end. Fresh runs truncate
  old CSV headers. Calibration sampling is independent of incoming path order
  and rejects incomplete QAT manifests.
- Write the training labels file next to the model config before training
  starts, so an interrupted run cannot leave a usable checkpoint without its
  labels.
- Correct the `--batch_validate` help text: it repeats validation over the same
  deterministic manifest to measure runtime repeatability, not "different
  random seeds".
- Consolidate the model experiments around an isolated driver that stops on
  failure, preserves the selected INT8 bytes and leaves catalog-test data for
  final evaluation.

### Removed

**Breaking.** The training and quantization surface is reduced to what the
shipped models actually use. Nothing removed here was used by any release; each
removal is a hard failure rather than a silently ignored flag, so a script that
still passes one stops instead of quietly doing nothing.

- **Gradual magnitude pruning** and every `--prune*` flag, plus
  `--no_prune_head` and `--no_qat_preserve_sparsity` (914 lines). No release or
  experiment ever ran it, and the sparsity it produced was never shipped.
- **Optuna hyperparameter search**, `--tune` and `--n_trials` (240 lines).
  Never used; architecture decisions were made by explicit ablation instead.
- **`mfcc` and `log_mel` frontends** and `--n_mfcc`. Both were host-precomputed
  variants of the `librosa` path. The three real frontend modes — `librosa`,
  `hybrid` and `raw` — are unchanged.
- **`pcen` and `db` magnitude scaling.** dB's log op produces exactly the wide
  dynamic range INT8 cannot hold, which is the failure the frontend exists to
  avoid; PCEN was never used by a release. `pwl` and `none` remain.
- **Attention pooling** and `--use_attention_pooling`. Every shipped config set
  it to false.
- The **`tune` install extra** and its `optuna` dependency, which existed only
  for the removed search. `pip install -e ".[tune]"` no longer resolves; `[all]`
  no longer pulls Optuna.

The `train` CLI drops from 68 options to 50, and the package from 10,295 to
9,020 lines. Model configs are loaded with unknown keys ignored, so existing
checkpoints still load.

### Known issues

- **Every `raw` model released before this change computes wrong results on
  the device** — v1.0, v1.1, and the C1a candidate. On-board numerical accuracy
  was never checked for them: every board run used only background audio, where
  a broken model and a working one both return low scores, and "board evidence"
  meant timing and memory. They must be retrained with the current frontend and
  pass the on-target gate before any raw model ships again.
- **Hybrid board runs before this release measured the wrong input.** The two
  firmware defects above mean any hybrid board result recorded before 1.2.0 —
  timings included — describes a model fed something other than what the host
  evaluated.
- **The v1.2 raw model loses more to quantization than v1.1 did**: 0.070 cMAP
  end to end (float 0.6595 -> INT8 0.5895) against v1.1's 0.047. It still ships
  a higher absolute INT8 cMAP than v1.1's 0.565, and unlike v1.1 it is verified
  correct on the device. Closing that gap is the next quantization task.

## [1.1.0] - 2026-09-01

### Added

- `birdnet_stm32 convert --split_head` additionally emits the model as a
  backbone (audio to embeddings) and a separate classifier head (embeddings to
  scores). The head is the only part that changes with the species list, so
  shipping it alone turns a model update over a narrowband satellite link from
  hundreds of kilobytes into a few. Each half is written with a deterministic
  `.gz` beside it and the head carries its own labels file. The flag is
  opt-in: the firmware still runs a single network, and the split costs two
  extra calibration passes.
- The head is calibrated on embeddings from the *quantized* backbone, and the
  chained pipeline must clear the same cosine gates as the monolithic model
  before either half is promoted. Backbone and chained parity, both file
  sizes, and the INT8 sparsity of each half are recorded under `split` in the
  conversion report.
- `birdnet_stm32/conversion/split.py`: split point discovery, model splitting,
  reproducible gzip packaging, and TFLite weight-sparsity measurement.
- `ChainedTFLiteRunner` and `birdnet_stm32 evaluate --classifier_path`: score a
  split model as the chained pipeline the board would run.
- `--prune_head_sparsity` gives the classifier head its own pruning target so
  the shipped artifact can be compressed harder than the backbone.
- Gradual magnitude pruning as a separate training step (`--prune`), mirroring
  `--qat`: it fine-tunes a converged checkpoint while a cubic sparsity ramp
  grows binary masks over the dense convolution kernels, then holds the mask
  fixed for the rest of the run. Masks are re-derived from live weight
  magnitudes and applied in the forward pass only, so masked weights can
  revive during the ramp; only the final mask is baked into the saved
  checkpoint. Depthwise kernels, `Dense` layers, the audio frontend, and any
  kernel below `--prune_min_layer_params` are exempt.
- Pruning reuses QAT's frozen-teacher consistency objective (Bernoulli KL plus
  mean and worst-sample cosine distance) and ends with a held-out macro
  ROC-AUC comparison against the unpruned teacher. The run fails when the drop
  exceeds `--prune_max_auc_drop` (default 0.005) instead of emitting a quietly
  degraded checkpoint. `{name}_pruned_pruning_report.json` records the
  per-layer sparsity breakdown and the gate result.
- `--prune_scope global` ranks all prunable weights against one threshold so
  redundant layers absorb more of the budget, capped at 95% per layer.
- `birdnet_stm32.training.distillation`: the teacher-consistency model and loss
  weights shared by QAT and pruning.
- `train_model(checkpoint_start_epoch=...)`: defers checkpoint selection and
  early stopping, so a compression schedule cannot checkpoint a model that has
  not yet reached its target perturbation.
- `LICENSE-MODELS.md`: the Apache License 2.0, now covering all trained model
  artifacts (checkpoints, `.tflite`/`.onnx` exports, labels, model config).
  Source code remains under the MIT License.
- `ACCEPTABLE_USE.md`: the BirdNET acceptable use policy, matching the wording
  used across the BirdNET ecosystem.
- `docs/license.md` and a "License & Acceptable Use" documentation page.
- `docs/pretrained-models.md`: bundle contents and a board quickstart, replacing
  the model-specific paragraphs previously duplicated across the README, docs
  index, and getting-started pages.
- Release bundles now ship `LICENSE-MODELS.md` and `ACCEPTABLE_USE.md`, and
  `manifest.json` records `"license": "Apache-2.0"`.
- `birdnet_stm32 convert --backbone_path <backbone.tflite>` converts *only* a
  new classifier head, calibrating it on embeddings the given already-quantized
  backbone emits. This is the deployment half of the split workflow: a device
  was flashed with one backbone and must keep it, so reconverting would
  recalibrate activation ranges against whatever data the new classes arrived
  with and silently produce a backbone the device does not have. The monolithic
  model is still converted alongside, which is what the board flashes.
- `birdnet_stm32/conversion/split.py` gains `backbone_fingerprint()`, a SHA-256
  over a backbone's float weights in graph order, written beside the artifact as
  `<backbone>.tflite.fingerprint.json` whenever `--split_head` produces one. A
  head-only conversion verifies it and refuses a mismatch, so a head calibrated
  against a backbone that moved during fine-tuning cannot ship to a device
  flashed with the original. `--allow_backbone_mismatch` forces it for
  diagnostics.
- `--qat_checkpoint_monitor` selects which validation metric decides the kept
  QAT epoch.
- `--model_config` supplies the architecture config for `--qat`, `--prune`, and
  `--linear_probe`. A QAT checkpoint writes no config of its own, so probing one
  previously failed looking for a sibling that never existed.
- `birdnet_stm32 evaluate --benchmark` now records `per_class_ap`, keyed by
  class name so a later reordering cannot misattribute scores. A macro average
  over a hundred classes says nothing about which of them carry it.
- A 100-output northeastern-US model: 90 bird species plus 10 non-bird outputs,
  up from 30 species and 8 non-bird outputs. Every output carries a canonical
  BirdNET taxonomy identifier, and the non-bird set follows that taxonomy's
  anthropogenic and geophony classes rather than a local convention. The bundle
  adds the backbone/classifier split artifacts alongside the monolithic model,
  so a species-list update ships as kilobytes. Its model card records the
  measured accuracy, the per-step compression budgets it was gated against, and
  the on-board timing; broadband non-bird outputs are documented there as the
  weakest classes.

### Changed

- Pruning now includes the classifier head by default (`--no_prune_head` opts
  out), so the head is already compressed whenever it is exported on its own:
  zeroed INT8 weights are the only ones gzip can collapse. Squeeze-and-excite
  `Dense` gates stay exempt. Previously all `Dense` layers were exempt.
- `--prune_scope global` selects weights by rank rather than by a magnitude
  threshold, so it reaches the requested sparsity exactly even when many
  weights tie.
- QAT detects a pruned checkpoint's exact zeros and re-applies them after every
  training step, so quantization-aware fine-tuning no longer silently refills
  pruned weights. Disable with `--no_qat_preserve_sparsity`.
- `--tune`, `--prune`, `--qat`, and `--linear_probe` are now rejected when
  combined in one invocation; they are separate steps.
- QAT keeps the epoch with the lowest `val_distillation_kl` instead of the
  lowest `val_distillation_cosine_tail_loss`. The tail loss measures numerical
  *parity*; minimising it was right for a backbone whose p05 parity was the
  failure. Where parity is already comfortable the two criteria move in opposite
  directions over a run — tail loss falls monotonically while teacher KL rises —
  so selecting on parity kept the worst epoch for per-class precision, an effect
  that grows with class count. Pass
  `--qat_checkpoint_monitor val_distillation_cosine_tail_loss` to restore the
  previous behaviour.
- `--linear_probe` honours `--data_path_val` and `--classes_file`. It previously
  ignored both, taking a random slice of the training set as validation and its
  class order from a directory listing. Since the head's output order *is* the
  labels file that ships with it, that order has to come from a schema.
- Release bundles are now models-only: all model formats, labels, model config,
  the STM32N6 compiler report, the model card, and the two license documents.
  Benchmark, conversion, and board reports, fixed validation inputs,
  `manifest.json`, and `SHA256SUMS` are no longer published. Every release gate
  still runs; `assemble_release.py` writes the full validation record to a
  sibling `release/<basename>_audit/` directory that is kept, not uploaded.
- The model card drops its metrics tables in favor of a provenance section
  (repository version, git revision, dataset identity, gates passed), since
  `manifest.json` no longer ships with the bundle.

### Removed

- Squeeze-and-excite attention and inverted-residual blocks, along with the
  `--no_se`, `--se_reduction`, `--no_inverted_residual` and `--expansion_factor`
  flags and the matching `ModelConfig` fields. That backbone could not reach the
  INT8 parity gates: per-channel PTQ landed far below the 0.95 minimum and QAT
  did not recover the lower tail, with the dominant residual errors at the signed
  linear projection and the `Add` boundaries inside an inverted-residual block.
  Both were *enabled by default*, so every training run had to pass two negative
  flags to get the architecture that actually ships. Rebuilding a model without
  them produces a parameter-for-parameter identical graph.
  `ModelConfig.from_dict` already drops unknown keys, so previously published
  model configs still load.
- The architecture options above are no longer part of the `--tune` search
  space, which cannot now propose a model that fails conversion.
- `TERMS_OF_USE.md`, superseded by `ACCEPTABLE_USE.md`. The previous binding
  prohibitions are now stated as project guidance rather than license
  conditions.

## [1.0.0] — 2026-08-05

### Added

- A fixed-validation training path with explicit output ordering and all-zero
  noise examples for leakage-safe multi-label experiments.
- Host-memory guards and bounded loader settings for long-running training on
  large audio collections.
- The public model naming convention
  `BirdNET_Tiny_N6_<REGION>_<SPECIES_COUNT>_V<MAJOR.MINOR>_<PRECISION>` and a
  gitignored release-staging workflow with validation reports and checksums.
- The `BirdNET_Tiny_N6_USNE_30_V1.0` model: 30 northeastern-US bird
  species plus eight nuisance outputs, validated Keras/TFLite/ONNX formats,
  an untouched pre-QAT checkpoint, model card, sanitized reports, and physical
  STM32N6570-DK measurements.
- Native Keras 3 activation-aware QAT with differentiable per-channel kernel
  and per-tensor activation INT8 grids, including the model input and internal
  raw-frontend boundaries. QAT and final conversion share one exact
  deterministic calibration manifest; frozen-teacher Bernoulli KL plus mean
  and configurable worst-sample cosine consistency preserve calibrated outputs
  and lower-tail parity. Synchronized clean checkpoints contain no
  training-only quantization operators. QAT checkpoint selection minimizes
  validation tail loss instead of discarding parity improvements when ROC-AUC
  moves within noise.

### Audio frontend rewrite

The raw frontend is rebuilt around a learned **Gabor quadrature filterbank**, and
both in-model frontends drop the per-sample normalization. Measured with
`stedgeai analyze` on a 100-output profiling model (24 kHz, 2.5 s, `raw`,
`pwl`): **software epochs 11 → 3**, and the filterbank convolutions moved off the
Cortex-M55 onto the NPU. MACC rises 93.2M → 108.4M, which buys a filterbank that
reads the whole signal instead of 5.7% of it.

- **The old raw filterbank skipped most of the audio.** It used a fixed 16-tap
  kernel against a hop of `ceil(T / spec_width)` — 282 samples at 24 kHz × 3 s —
  so each frame saw 0.67 ms of audio and **94% of every waveform was never read**.
  The window is now tied to the hop (`window = 2 × hop`), so every input sample
  reaches at least one frame. Covered by `test_responds_to_every_region_of_the_input`.
- **A single real-valued filter cannot measure magnitude.** Its output oscillates
  with the carrier, and sampling that at the frame rate aliases. The bank is now a
  cosine/sine quadrature pair combined as `max(|re|,|im|) + 0.4·min(|re|,|im|)` —
  within ~4% of the true modulus, against ~17% ripple for `|re| + |im|`, and it
  keeps INT8 range far better than `sqrt(re² + im²)`.
- **Filters are seeded from mel-spaced Gabor atoms.** Untrained, the bank already
  reproduces a librosa mel spectrogram (Pearson r ≈ 0.89 on real recordings);
  training refines it rather than starting from noise.
- **Per-band temporal lowpass after the modulus** (learnable 5-tap depthwise,
  Hann-initialized), the standard fix for envelope fluctuation in a Gabor
  filterbank. Raises per-band agreement with librosa mel from ~0.43 to ~0.69 for
  ~82k MACs.
- **The waveform is folded into `hop/2` interleaved channels** before the
  convolution. Free — NHWC memory is contiguous, so `[T, 1]` and `[T/fold, fold]`
  are the same bytes. This is what keeps the filterbank on the NPU: measured,
  **the N6 runs convolutions with stride > 2 in software**, so the natural
  large-hop "learned STFT" formulation executes entirely on the Cortex-M55.
  `raw_filterbank_geometry()` derives a layout with folded stride 2 and a fold
  that is a multiple of 8.
- **Per-sample max normalization removed** from the raw and hybrid paths. It cost
  a `ReduceMax` and a `Div` — both software epochs, each dragging a
  quantize/dequantize pair with it — and it was a data-dependent gain: one loud
  transient rescaled the whole spectrogram, so the same call at a different
  distance produced different features. Per-band calibration is now learned
  (BatchNorm plus an always-trainable magnitude-scaling layer).
- **`ReLU6` after the filterbank replaced with `ReLU`.** The upper clip emitted a
  `MINIMUM` against a constant, which the N6 ran in software.
- **Hybrid input drops the Nyquist bin**: `fft_bins` is now `fft_length // 2`
  (256 rather than 257), a multiple of 8. This removes the runtime `FILL` +
  `CONCATENATION` pair that padded the channel axis on every inference.
  `hybrid_fft_bins()` is the single source of truth; the spectrogram producer,
  data pipeline, evaluation and calibration paths all use it.

### Changed

- **Best-checkpoint selection now tracks validation ROC-AUC** instead of `val_loss`. With long-tail class priors, `val_loss` keeps improving after ranking quality has peaked, so the saved checkpoint was not the best detector. Early stopping follows the same metric.
- **Learning rate now warms up linearly for 2 epochs** before cosine decay (`WarmupCosineDecay` in `birdnet_stm32/training/trainer.py`).
- `--resume` continues along the original LR schedule. Previously the cosine schedule restarted from step 0 while `initial_epoch` jumped ahead, so a resumed run trained its remaining epochs at close to the peak learning rate.
- The classifier head is pinned to `dtype="float32"` so `--mixed_precision` does not run the sigmoid in float16.
- `train` prints the per-layer MAC/N6-compatibility profile instead of `model.summary()`. The profiler was previously documented but unreachable.
- `MagnitudeScalingLayer` accepts `pcen_pool_width` (default 3) controlling the width of each PCEN smoothing stage.
- Conversion now uses deterministic, exactly sized, disjoint calibration and
  validation samples; requires both mean and fifth-percentile cosine parity;
  records reproducible manifest identities; and atomically promotes TFLite
  artifacts only after all gates pass.
- ONNX export now uses the Keras 3 exporter and atomically promotes an artifact
  only after full ONNX checker validation and ONNX Runtime parity.

### Fixed

- All-zero noise examples now survive class upsampling and are included in
  evaluation without being mistaken for output classes.
- Evaluation reports the number of files actually evaluated rather than the
  number discovered before filtering.
- Training aborts cleanly under sustained host-memory pressure instead of
  allowing worker processes to exhaust the machine.
- **PCEN was a no-op.** Its smoothing stages used `pool_size=(1, 1)`, making the AGC branch an identity, which silently reduced `--mag_scale pcen` to a fixed affine rescale. Smoothing now runs over the time axis.
- **QAT was weight-only and skipped frontend kernels.** It now simulates
  the quantized model input, fused activation requantization, and nested
  raw-frontend kernels and elementwise boundaries as part of the clean Keras 3
  workflow.
- Validation `.npz` files no longer contain a duplicated batch dimension.
- **`--frontend_trainable` did nothing for the hybrid frontend.** The mel mixer was hard-wired to `trainable=False` and never saw `is_trainable`.
- `compute_det_curve()` ran one full pass per distinct score, which is intractable on multi-class evaluation sets (hundreds of thousands of distinct scores). It now uses a single sort plus cumulative counts, and no longer contains a dead indexing statement.
- `validate_models()` shares the `TFLiteRunner` code path instead of driving its own interpreter.

### Removed

- `birdnet_stm32/training/lr_finder.py` and `birdnet_stm32/training/distillation.py` — never imported or reachable from any CLI.
- `birdnet_stm32/models/registry.py` (frontend registry) — only its own test referenced it; `normalize_frontend_name()` is the mechanism actually in use.
- `build_model()` / `register_model()` / `list_models()` from `birdnet_stm32/models/__init__.py`. There is one architecture and the CLI calls `build_dscnn_model()` directly.
- Deprecated frontend aliases `precomputed` → `librosa` and `tf` → `raw`; the canonical names are now the only accepted values.
- Dead `train_mel_scale` learnable-mel-breakpoint branch in `AudioFrontendLayer` (permanently disabled by the constructor).
- Unused `sort_by_s2n()`, `get_s2n_from_spectrogram()`, `get_s2n_from_audio()` (the pipeline uses `sort_by_activity()`) and `save_wav()`.

## [0.4.0] — 2026-05-12

### Added

- **Memory-aware data loader**: per-frontend reservoir sizing via `_compute_reservoir_limits()`, configurable through the new `loader_buffer_mb` kwarg (default 128 MB). Replaces fixed reservoir constants that ignored sample size.
- **Bounded random-offset reads**: training pipeline now reads only the bytes it needs from each long file (`load_duration` capped by `candidate_chunks_per_file × chunk_duration`), instead of decoding `max_duration` and discarding most of the audio.
- `load_audio_window()` and `split_audio_into_chunks()` helpers in `birdnet_stm32/audio/io.py` for callers that want a single-pass read followed by their own chunk selection.
- `convert` CLI now writes a `{output_path_stem}_labels.txt` file alongside the converted TFLite model so downstream consumers can interpret the output tensor without the full Keras model config.

### Changed

- `representative_data_gen()` now bounds calibration reads via `cfg["max_duration"]` (or a sensible per-chunk multiple) instead of a hard-coded 30 s window.
- Mixup is now a single co-vocalization augmentation path: additive multi-source mixing with union labels, matching the project's overlapping-species training goal.
- **Always multi-label**: the classifier head is now hard-wired to sigmoid + binary crossentropy. Soundscape recordings are inherently multi-label even when the source label is single-class, so the softmax/categorical-crossentropy code path has been removed.
- `tf.keras.metrics.AUC` now passes `num_labels=num_classes` (read from the model output shape) for a more accurate multi-label ROC-AUC estimate.

### Removed

- `BinaryFocalLoss` and the `--loss` / `--focal_gamma` CLI knobs. Focal loss over-fits weak/noisy labels by emphasising "hard" examples, which is the opposite of what we want for crowdsourced bird soundscape data.
- `--label_smoothing` CLI knob. With ~100 sparse classes, smoothing pushes BCE toward the constant-prediction trivial minimum (AUC ≈ 0.5).
- `--no_class_weights` and the balanced inverse-frequency class weighting. Keras `class_weight=` is single-label only; with multi-hot targets it silently `argmax`es the label and scales the whole per-sample loss, which is incorrect.
- `class_activation` parameter from `build_dscnn_model()`; the head is always sigmoid.
- `is_multilabel`, `class_weights`, and `loss_fn=categorical_crossentropy` defaults from `train_model()`.

### Fixed

- Short audio files (< chunk size) now preserve the leading samples and pad once, instead of being silently dropped or zero-filled before the salient region.
- Removed duplicate `if __name__ == "__main__"` block in `birdnet_stm32/cli/board_test.py`.

### Removed

- Legacy backup scripts at the repo root: `convert.py.bak`, `test.py.bak`, `train.py.bak`.
- Unused `utils/audio.py` (superseded by `birdnet_stm32/audio/*.py`).

## [0.9.0] — 2026-04-20

### Added

- **Dynamic GPU memory growth**: training now calls `tf.config.experimental.set_memory_growth` so TensorFlow allocates GPU VRAM incrementally instead of grabbing the full device.
- **Smart crop** for weakly-labeled long recordings: short-time energy (STE) analysis finds salient audio regions, reducing label noise from silent chunks (`birdnet_stm32/audio/activity.py::smart_crop`).
- **Dirichlet multi-source mixup**: replaces Beta-distribution blending with Dirichlet sampling over 2–3 sources, realistically emulating overlapping bird vocalizations in soundscapes.
- **Linear probing** (`--linear_probe`): freeze a pretrained backbone and train only a new classification head on custom species data (`birdnet_stm32/training/linear_probe.py`).

### Changed

- **Consolidated CLI defaults**: SE blocks, inverted residuals, SpecAugment, deterministic training, balanced class weights, label smoothing (0.1), and gradient clipping (1.0) are now **on by default**. Use `--no_se`, `--no_inverted_residual`, `--no_spec_augment`, `--no_class_weights` to disable. `--max_duration` raised from 30 to 60 s.
- Removed `--deterministic` flag — training is always deterministic.

## [0.8.0] — 2026-04-20

### Added

- **Memory profiling** (`--profile_memory`): measures peak RSS and delta during inference via `resource.getrusage`.
- **Deploy CLI enhancements**: `--dry_run` (print commands without executing), `--skip_validate` (skip on-target validation), colored ANSI terminal output (auto-disabled when not a tty), auto-detect board on `/dev/ttyACM*`.
- **Config TOML migration**: `config.toml.example` now has `[deploy]`, `[build]`, and `[n6_loader]` sections; config resolver auto-generates n6_loader JSON from TOML `[n6_loader]` table.
- **Setup and download scripts**: `scripts/setup_stm32.sh` (toolchain check), `scripts/download_checkpoints.sh`, `scripts/download_data.sh` (placeholders for release assets).
- **Deploy config tests**: 6 new tests for config resolution, TOML fallback, and board detection.
- **Quantization-Aware Training (QAT)** (`--qat`): shadow-weight fake-quantization fine-tuning for Keras 3. Freezes BatchNorm, injects INT8 noise into kernel weights during training, maintains FP32 shadow weights with STE-like gradient transfer. No FakeQuant ops in saved model — full N6 NPU compatibility. Improves quantized model accuracy (cmAP +1.5pp, ROC-AUC +0.8pp on 10-class test set).
- `extra_callbacks` parameter for `train_model()` to support QAT and other custom callbacks.
- **Species-level AP report** (`--species_report`): per-species average precision with bootstrap confidence intervals (`--n_bootstrap`).
- **DET curve** (`--det_curve`, `--save_det_plot`): Detection Error Tradeoff curve (FAR vs FRR) — ASCII and matplotlib output.
- **Benchmark mode** (`--benchmark`): structured JSON report with all metrics, per-species AP, latency stats, and model config.
- **Latency measurement** (`--benchmark_latency`): per-chunk inference timing with mean/median/p95/p99 statistics.
- **HTML evaluation report** (`--report_html`): self-contained HTML with inline CSS, summary metrics table, per-species AP table, and confusion matrix heatmap (base64 matplotlib).
- Dev guide docs: implementation notes, adding-a-frontend, adding-a-model, experiment-tracking, release-process.
- Integration CI workflow (weekly + manual trigger).

## [0.7.0] — 2026-04-19

### Added

- **Optuna hyperparameter tuning** (`--tune`, `--n_trials`): searches over alpha, depth_multiplier, embeddings_size, learning_rate, dropout, batch_size, mixup_alpha, label_smoothing, optimizer, weight_decay, grad_clip, use_se, use_inverted_residual, use_attention_pooling, se_reduction, expansion_factor. Maximizes val_roc_auc with MedianPruner.
- **Per-channel / per-tensor quantization** (`--per_tensor`): per-channel (default, more accurate) or per-tensor (simpler, use if N6 rejects per-channel).
- **Dynamic range quantization** (`--quantization dynamic`): INT8 weights with runtime float activations — no calibration data needed.
- **Stratified representative dataset**: calibration sampling now draws equal samples per class with SNR filtering (near-silent chunks skipped).
- **Batch validation** (`--batch_validate N`): run Keras-vs-TFLite validation N times with different seeds, report worst-case metrics.
- **ONNX export** (`--export_onnx`): exports `.onnx` alongside `.tflite` (requires `tf2onnx`).
- **Conversion report** (`--report_json`): structured JSON with validation metrics, compression ratio, model sizes, and config.
- **Float32 I/O runtime assertion**: `convert_to_tflite()` now verifies the quantized model preserved float32 I/O after conversion.
- **`pip install -e ".[all]"`**: meta extras group pulling in dev + docs + deploy + tune dependencies.
- **ModelConfig dataclass** (`birdnet_stm32/training/config.py`): validated, JSON-serializable, backward-compatible.
- **Resumable training** (`--resume`): reloads model + optimizer state from checkpoint.
- **Gradient clipping** (`--grad_clip`): max gradient norm for optimizer.
- **Mixed precision** (`--mixed_precision`): FP16 compute, FP32 accumulation.
- **Balanced class weights** (`--class_weights balanced`): inverse-frequency weighting.
- **LR finder** (`birdnet_stm32/training/lr_finder.py`): LR range test utility.
- **Training dashboard**: CSV history (`_history.csv`) + training curves PNG (`_curves.png`).

### Changed

- Representative dataset generator now uses stratified class sampling instead of random shuffle.
- Cosine similarity function handles near-zero vectors gracefully (both-zero = perfect match for noise/background class predictions).
- Removed stale `setuptools-scm` build requirement from `pyproject.toml`.
- Removed deprecated license classifier (PEP 639 compliance).

## [0.6.0] — 2026-04-19

### Added

- **MFCC frontend** (`--audio_frontend mfcc`): mel spectrogram → power-to-dB → librosa DCT. Configurable via `--n_mfcc` (default 20).
- **Log-mel frontend** (`--audio_frontend log_mel`): mel spectrogram → log1p → normalize. Lightweight alternative to librosa precompute.
- **Squeeze-and-excite (SE) blocks** (`--use_se`): channel attention after each DS block. NPU-compatible (GAP + Dense + Sigmoid + Multiply).
- **MobileNetV2-style inverted residual blocks** (`--use_inverted_residual`): expand → DW → project with configurable `--expansion_factor`.
- **Attention pooling** (`--use_attention_pooling`): learned spatial attention replacing GlobalAveragePooling2D.
- **Label smoothing** (`--label_smoothing`): applies to CategoricalCrossentropy (single-label) or BinaryCrossentropy (multilabel/mixup).
- **Knowledge distillation** (`birdnet_stm32/training/distillation.py`): `DistillationLoss` combining hard labels with soft teacher logits (KL divergence, configurable temperature and alpha).
- **Model registry** (`birdnet_stm32/models/__init__.py`): `build_model(name, **kwargs)`, `register_model()`, `list_models()` dispatcher pattern.
- **Model profiler** (`birdnet_stm32/models/profiler.py`): per-layer MACs, params, activation memory. N6 NPU compatibility check with `N6_SUPPORTED_OPS` and `N6_WARN_OPS` sets.
- **Frontend registry** (`birdnet_stm32/models/registry.py`): `FrontendInfo` dataclass with N6 compatibility metadata. `register_frontend()`, `get_frontend_info()`, `list_frontends()`.
- **Species list utilities** (`birdnet_stm32/data/species.py`): `load_species_list()`, `save_species_list()`, `combine_species_lists()` extracted from dev scripts.
- **Beta distribution mixup** (`use_beta=True` in `apply_mixup()`): sample mixing weights from Beta(α, α) instead of uniform.
- Test suite for frontend registry and new spectrogram modes (`tests/test_frontend_registry.py`).

### Changed

- **Default sample rate**: 22050 → 24000 Hz across all CLI defaults, audio I/O, and data generators.
- **Unified DS-CNN model**: SE, inverted residual, and attention pooling options are now flags on the single `build_dscnn_model()` function (removed separate `dscnn_se` module).
- **`_make_divisible()` moved** from `dscnn.py` to `blocks.py` to avoid circular imports; `blocks.py` is now the canonical source for all building blocks.
- Deploy config (`birdnet_stm32/deploy/config.py`) now supports TOML config files alongside JSON, with env vars `STEDGEAI_PATH`, `CUBEIDE_PATH`, `ARM_TOOLCHAIN_PATH`.
- CLI deploy command accepts `--stedgeai_path`, `--model`, `--cubeide_path`, `--arm_toolchain_path`.
- Top-level `train.py`, `test.py`, `convert.py` are now thin wrappers with deprecation warnings, delegating to the package CLI.

### Fixed

- Label smoothing with mixup: now correctly uses `BinaryCrossentropy(label_smoothing=...)` when mixup is active (sigmoid output), instead of `CategoricalCrossentropy`.
- `pick_random_samples()` `pick_first` logic: when `pick_first=True` and `num_samples > 1`, first sample is always included plus random picks from remaining.
- Model profiler handles Keras 3 layers that lack `output_shape` attribute (e.g., `InputLayer`).

### Removed

- `TERMS_OF_USE.txt` (redundant with `TERMS_OF_USE.md`).
- `birdnet_stm32/models/dscnn_se.py` (merged into `dscnn.py`).
- `notes.txt` (moved to `dev/notes.md`).

## [0.5.0] — 2026-04-17

### Added

- `gen_app_config.py` — single source of truth for generating `app_config.h` and `app_labels.h` from `model_config.json` + labels file. Used by both `make configure` and `board_test.py`.
- `make configure` target in firmware Makefile — generates firmware headers from model config without running the full board-test pipeline.
- `USE_OVERDRIVE` compile-time flag — selects between non-overdrive (CPU @ 600 MHz, NPU @ 800 MHz, default) and overdrive (CPU @ 800 MHz, NPU @ 1 GHz) clock configurations.
- Fractional chunk duration support — `APP_CHUNK_SAMPLES` is now computed as `int(sample_rate × chunk_duration)` and emitted as a literal integer, avoiding truncation from integer-only C macro arithmetic (e.g., 2.9 s × 22050 Hz = 63945 samples).
- NPU_Validation board support defines (`USE_UART_BAUDRATE`, `USE_USB_PACKET_SIZE`, `USE_OVERDRIVE`, `NUCLEO_N6_CONFIG`, etc.) included in generated `app_config.h` with `#ifndef` guards.
- Raw UART output printed during board-test for easier debugging of firmware errors.
- Serial capture reads all summary lines after `=== DONE ===` marker (Processed + Benchmark).

### Changed

- `board_test.py` delegates header generation to `gen_app_config.py` (via `importlib`) instead of duplicating the logic.
- `_patch_app_config()` now fully replaces `app_config.h` instead of appending to the NPU_Validation original — eliminates dependency on the original file's `#endif` guard format.
- `main.c` clock init is now conditional on `#if USE_OVERDRIVE` with a non-overdrive fallback calling `SystemClock_Config_HSI_no_overdrive()`.

### Fixed

- Board-test compilation failures when building inside NPU_Validation tree due to missing `USE_UART_BAUDRATE` and `USE_USB_PACKET_SIZE` defines.
- Integer truncation of fractional chunk durations (e.g., 2.9 → 3) causing wrong `APP_CHUNK_SAMPLES` and model input shape mismatches.

## [0.3.0] — 2026-04-16

### Added

- `normalize_frontend_name()` with canonical names (`librosa`, `hybrid`, `raw`) and deprecation warnings for legacy aliases (`precomputed` → `librosa`, `tf` → `raw`)
- `MagnitudeScalingLayer` — standalone composable Keras layer for magnitude scaling (`pwl`, `pcen`, `db`, `none`), decoupled from `AudioFrontendLayer`
- SpecAugment augmentation (`--spec_augment`, `--freq_mask_max`, `--time_mask_max`) with frequency and time masking
- `BinaryFocalLoss` for imbalanced datasets (`--loss focal`, `--focal_gamma`)
- Configurable optimizer (`--optimizer adam|sgd|adamw`), weight decay (`--weight_decay`), and dropout rate (`--dropout`)
- Deterministic training mode (`--deterministic`, `--seed`) — sets all RNG seeds and TF deterministic ops
- Automatic cosine similarity threshold in conversion (`--min_cosine_sim`, default 0.95) — fails conversion if below threshold
- Confusion matrix output (`--confusion_matrix` for ASCII, `--save_cm_plot` for matplotlib image)
- Per-class threshold optimization via precision-recall curve (`--optimize_thresholds`)
- New test suites: `test_spec_augment`, `test_focal_loss`, `test_magnitude`, `test_optimizer`, `test_threshold_opt`

### Changed

- `AudioFrontendLayer` now delegates magnitude scaling to `MagnitudeScalingLayer`
- `validate_models()` returns a metrics dict instead of printing only
- All frontend name lookups normalized through `normalize_frontend_name()` across the codebase

## [0.2.0]

### Added

- Project scaffolding: CODE_OF_CONDUCT, CONTRIBUTING, CITATION.cff, SECURITY, CHANGELOG
- `pyproject.toml` with dev/docs dependency groups
- Pre-commit hooks (ruff, yaml, whitespace)
- `birdnet_stm32/` Python package structure
- Test framework with pytest fixtures and synthetic audio data
- `config.example.json` replacing hardcoded paths

### Changed

- Refactored flat scripts into `birdnet_stm32/` package modules
- Replaced `deploy.sh` hardcoded paths with config resolution (env vars, config file, CLI args)
- Updated `.gitignore` for new project structure

### Removed

- Hardcoded personal paths from `deploy.sh`, `config.json`, `config_n6l.json`
