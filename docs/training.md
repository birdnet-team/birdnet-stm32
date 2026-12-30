# Training

## Basic usage

```bash
python -m birdnet_edge train \
  --data_path_train data/train \
  --checkpoint_path checkpoints/my_model.keras
```

The defaults train a model on 2.5 s chunks at 24 kHz with the N6-B0 backbone. The [argument reference](#full-argument-reference) lists every
default. On a GPU, float training runs XLA-compiled in mixed precision.

For a fixed validation split and a stable output order, pass a validation root
and a classes file with one label per line:

```bash
python -m birdnet_edge train \
  --data_path_train data/train \
  --data_path_val data/validation \
  --classes_file data/labels.txt
```

The classes file sets the order of the model outputs. With `--data_path_val`,
`--val_split` is ignored.

Training writes these files next to the checkpoint:

| File | Content |
|---|---|
| `my_model.keras` | Trained Keras model |
| `my_model_model_config.json` | Frontend, shapes and classes, read by conversion and evaluation |
| `my_model_labels.txt` | Ordered class names |
| `my_model_history.csv` | Metrics per epoch |
| `my_model_curves.png` | Loss and validation cMAP curves |
| `my_model_last.keras` | Weights of the last epoch |
| `my_model_last_optimizer.npz` | Optimizer state of the last epoch, for `--resume` |
| `my_model_train_state.json` | Epoch counter for `--resume` |
| `my_model_train_options.json` | All options of the run |
| `my_model_filterbank.json` | Center and bandwidth of every band per epoch, with `--learned_filterbank` |

## Release pipeline

The released models are built in five steps:

```bash
# 1. Train with a teacher cache
python -m birdnet_edge train --data_path_train data/train \
  --data_path_val data/validation --classes_file data/labels.txt \
  --teacher_cache data/teacher_cache --checkpoint_path checkpoints/model.keras

# 2. Refit the classifier head on every training file
python -m birdnet_edge finetune-head --checkpoint_path checkpoints/model.keras \
  --data_path_train data/train --data_path_val data/validation \
  --teacher_cache data/teacher_cache --output_path checkpoints/model_ft.keras

# 3. Equalize the ranges of the frontend's bands and of the embedding's channels
python -m birdnet_edge equalize --checkpoint_path checkpoints/model_ft.keras \
  --data_path_train data/train --output_path checkpoints/model_eq.keras

# 4. Four epochs of quantization-aware training on the equalized checkpoint
#    (checkpoints/qat/model.keras is a copy of model_eq.keras; QAT writes model_qat.keras)
python -m birdnet_edge train --qat --checkpoint_path checkpoints/qat/model.keras \
  --data_path_train data/train --data_path_val data/validation --classes_file data/labels.txt \
  --teacher_cache data/teacher_cache --field_table data/field_table.csv \
  --steps_per_epoch 2850

# 5. Convert
python -m birdnet_edge convert \
  --checkpoint_path checkpoints/qat/model_qat.keras \
  --model_config checkpoints/qat/model_qat_model_config.json \
  --data_path_train data/train
```

2.6 Raw adds these options to step 1: `--epochs 30 --learning_rate 1.2e-3
--dropout 0 --drop_connect 0 --teacher_embedding_weight 0.02 --no_spec_augment
--class_cap_per_epoch 6000 --class_floor_per_epoch 1500 --opus_share 0.1
--field_table data/field_table.csv --field_set_cap 60000
--field_empty_cap 30000`. Its embedding channels were equalized after step 4
(`equalize --stages embedding`) instead of in step 3.

## Audio frontend

The model takes the peak-normalized waveform and computes its spectrogram with a
Gabor filterbank. Learned are the smoothing, the band mix and the
compression, a piecewise-linear curve. The whole pipeline is one model; see
[Audio Frontend](dev/audio-frontends.md).

!!! warning "Length of a chunk"
    A model for the STM32N6 needs a `--chunk_duration` with
    [fewer than 65,536 samples](platforms/stm32n6/limits.md#summary), about
    2.7 s at 24 kHz. 2.5 s is the tested setting.

### Learned filterbank

By default the filters stay as they are designed: Gabor pairs spaced on the mel
scale from 150 Hz to the Nyquist frequency. `--learned_filterbank` trains where
each filter sits and how wide it is.

- The filters stay Gabor pairs of the same length. A model has the same
  structure, size and cost with and without the option.
- The bands keep their order and their range. The bandwidth of a band stays
  above what the filter length can resolve.
- The run starts at the mel spacing. A band that moves takes the gain that belongs
  to its new frequency.
- A run of more than 58,680 steps trains the spread at a lower learning rate, by the
  square root of the ratio, so that the bands do not wander further in a longer run.
- Weight decay does not apply to the spread. It would pull the bands back to the
  mel spacing.

After every epoch the log has the number of bands per frequency range and how far
the bands have moved, in units of the distance between neighboring mel bands. It also
has the number of bands within 2% of the smallest bandwidth they can reach, the
smallest distance between two centers, and the largest value of a trained parameter.
A warning says when two bands are less than 5 Hz apart:

```text
[filterbank] epoch=6 bands 0-500 Hz: 15, 500-1000 Hz: 20, 1000-2000 Hz: 26, 2000-4000 Hz: 24, 4000-8000 Hz: 27, 8000-12000 Hz: 16; moved by 1.35 bands (median), 2.29 at most; 0 at their narrowest; smallest distance 23.1 Hz; largest parameter 0.09
```

`<checkpoint>_filterbank.json` has the centers and bandwidths in Hz for the mel
spacing (`mel`) and for every epoch (`epochs`).

A checkpoint holds the trained filters as plain numbers next to the spread they were
computed from. `evaluate`, `convert`, `equalize`, `finetune-head`, `--qat` and
`--linear_probe` use the plain filters and do not change them. `--resume` needs the
option again. With `--init_checkpoint` the option trains the spread of that model
further, or starts it at the mel spacing if the model has none; without the option
the filters stay as they are in the checkpoint.

## Model architecture

`--backbone` picks the network behind the frontend.

| Backbone | Parameters | MACs | PC, one core | STM32N6 | Description |
|---|---:|---:|---:|---:|---|
| `efficientnet_b0_n6` (default) | 4.9 M | 539 M | 16 ms | 62 ms | N6-B0: EfficientNet-B0 with ReLU6, no squeeze-and-excite and a bounded residual stream |
| `efficientnet_b0_n6w` | 12.1 M | 1.18 G | 27 ms | 91 ms | N6-B0 with expansion 4 in stages 2–4 and the residual stream doubled in stages 4–6 |

Times are per 2.5 s chunk with 1,013 outputs; see
[Benchmarks](benchmarks.md#cost-on-the-device) for the conditions.

N6-B0 runs at 128 bands (`--num_mels`) into a 1,280-channel top convolution
(`--embeddings_size`).

`--b0_blocks` takes a stage table in place of the backbone's own, one
  `expand,kernel,repeats,channels,stride` group per stage, separated by `/`.
  N6-B0 at half depth is
  `1,3,1,16,1/6,3,1,24,2/6,5,1,40,2/6,3,2,80,2/6,5,2,112,1/6,5,2,192,2/6,3,1,320,1`.
  Strides other than 1 and 2 are refused. The strides and the channel counts
follow from the [limits of the STM32N6](platforms/stm32n6/limits.md).

## Input lengths

The weights of the model fit inputs of any length. `--input_lengths` trains on
several lengths, each with its share of the batches:

```bash
--input_lengths 1.25:0.04,2:0.16,2.5:0.35,3:0.30,5:0.12,7:0.02,10:0.01
```

Every batch has one length, drawn at random with the shares. A recording goes
through the network in one pass, peak-normalized once.

| Length | Embedding | Target |
|---|---|---|
| Up to 3 s | Mean over the whole input | One, from the teacher window nearest the input |
| Above 3 s | Mean over each 2.5 s stretch, one every 1.2 s, the last one at the end of the input (5 s: at 0, 1.2 and 2.5 s) | One per stretch, from the teacher window nearest the stretch |

- The label of a recording counts in the one stretch where the teacher scores the
  species highest. The other stretches treat it as a species the recording does
  not name, because the call may be elsewhere. A class the teacher does not cover
  keeps its label in every stretch. A stretch without a teacher window is left
  out of the loss for the teacher's classes. A recording that is not in the
  teacher cache keeps its label in every stretch.
- The loss is the mean over all targets of a batch, so batches of every length
  weigh the same.
- Recordings are not padded. One that is too short for the length it was drawn
  for goes into a batch of a shorter length, and another recording takes its
  place. Every recording of an epoch is used once and the classes keep their
  shares, as long as the shares of the short lengths have room for the short
  recordings; the rest is left out, and each epoch prints how many. A class with
  only short recordings has no long inputs. A recording shorter than every length
  is replaced by another one of its class.
- The saved model, checkpoint selection and all later steps use
  `--chunk_duration`. `--validation_3s` also scores 3 s windows every epoch and
  logs them as `val_cmap_3s`.
- GPU time and memory grow in proportion to the length. The shares above take
  20% more compute per epoch than 2.5 s alone.

## Training options

### Data augmentation

| Option | Flags | What it does |
|---|---|---|
| Mixup | `--mixup_alpha`, `--mixup_probability`, `--mixup_cooccurrence` | Mixes 2–3 sources per sample with Dirichlet weights; labels are combined by element-wise max |
| SpecAugment | `--no_spec_augment`, `--freq_mask_max`, `--time_mask_max` | Random frequency and time masks; on by default |
| Opus round trip | `--opus_share` | Encodes a share of the training chunks with Opus at random settings and decodes them again |
| Audio rounding | `--audio_rounding` | Rounds a share of the inputs to the 8-bit grid of the converted model's input, optionally after adding weak noise |
| Smart crop | `--crop_policy` | Picks the training chunk of a long recording by energy or by teacher score |

- **Mixup.** `--mixup_cooccurrence` takes a `[classes, classes]` `.npy` with 1
  where two classes can occur together. Partners are then drawn only among
  samples whose primary classes can co-occur.
- **SpecAugment.** The frontend's in-model spectrogram is masked during float
  training only; the exported model has no masking.
- **Opus round trip.** Bitrate (12 to 48 kbit/s), rate control, application,
  frame length, bandwidth and complexity are drawn per chunk. The coded chunk is
  peak-normalized again. A chunk that loses more than 90% of its energy (about 3%
  of the coded ones) stays uncoded. It prepares the
  model for audio sent over a narrowband link. It needs the libopus system
  library (Debian/Ubuntu: `libopus0`) and teacher embeddings in the cache.
- **Audio rounding.** An INT8 model rounds its input to 256 levels.
  `--audio_rounding 0.5` does the same to half of the training inputs.
  `--audio_rounding 0.5 -60 -40` first adds white noise to them, at a random
  level between -60 and -40 dB relative to the RMS of the input. The targets
  stay as they are.
- **Smart crop.** `energy` keeps the loudest part of a recording. `teacher`
  (the default with `--teacher_cache`) keeps the chunk where the teacher scores
  the labeled species highest. It falls back to energy for noise recordings,
  classes the teacher does not cover, and recordings missing from the cache.
  Evaluation always scores whole files.

### Teacher targets

`--teacher_cache` points at per-chunk scores from a larger model, computed
once over every training recording. The cache format is documented in
`birdnet_edge/data/teacher.py`.

- **Soft labels** (`--teacher_weight`, default 0.5 with a cache): each chunk's
  target is `(1 - w) * label + w * teacher` on the classes the teacher covers.
  A recording carries one label for its whole length; the teacher says which
  chunks hold the species. Other classes and recordings missing from the cache
  keep their hard label. Validation always uses hard labels.
- **Final targets** (`final.npy` in the cache): chunks whose stored row is a
  complete target vector, for example soundscape segments with human
  annotations. The row is used as it is. A value of -1 marks a class whose
  presence is unknown; the loss and `finetune-head` leave these entries out.
- **Teacher embeddings** (`emb.npy` in the cache, `--teacher_embedding_weight`,
  default 0.2): adds a cosine loss between the student's pooled embedding,
  mapped through a training-only linear projector, and the teacher's embedding.
  `0` turns it off.
- **Label sidecar** (`--label_sidecar`): a CSV of extra positives and confirmed
  negatives per file.

### Location and date head

`--aux_table` adds a training-only linear head that predicts where and when a
recording was made from the embedding (`--aux_weight`, default 0.05). It needs
teacher embeddings. Build the table from a dataset manifest:

```bash
python -m birdnet_edge.data.aux_targets <manifest.csv> <out_dir> [--site_coords sites.json]
```

`sites.json` gives one `[lat, lon]` per `source` for single-site collections
without coordinates.

### Distillation from a larger model

`--distill_from` runs a trained `.keras` model, frozen, on every training batch
and adds a Bernoulli KL divergence between its class probabilities and the
student's (`--distill_weight`, default 1.0). The teacher must take the
student's input and score the student's classes, or the first of them, in the
same order. It applies to float training only.

The projector, the location and date head and the distillation model are
training-only: none of them reaches the checkpoint.

### Loss function

The classifier head is sigmoid with binary cross-entropy, so every class is
scored independently and a chunk can hold several species.

### Optimizer

Select with `--optimizer` (default `adam`):

| Optimizer | Description |
|---|---|
| `adam` | Adaptive moment estimation (default) |
| `sgd` | SGD with momentum 0.9 |
| `adamw` | AdamW with decoupled weight decay |

`--weight_decay` (default 0) is used by `adamw` only. The gradient of
every variable is clipped to a norm of its own (`--grad_clip 1.0`; 0 disables), not
the gradient of the model as a whole.

At a high learning rate a few embedding channels can grow far beyond the rest.
They set the INT8 step of the whole embedding, so the other channels lose
resolution. Training prints the median and the largest gain of the last batch
norm after every epoch and warns above twice the median.
`--embedding_gain_cap 3` bounds the gain during training; `equalize` scales
such channels down afterwards.

### Learning rate

A linear warm-up of `--warmup_epochs` (default 0.5) reaches `--learning_rate`
(default 2e-4), followed by cosine decay over `--epochs` (default 50).

The best checkpoint is the one with the highest validation cMAP, scored on
whole files with the configured overlap and pooling. Early stopping (patience
10) starts after 80% of `--epochs`. The chunk PR-AUC is logged as `pr_auc` and
does not select checkpoints.

### Reproducibility

Training sets all random seeds (Python, NumPy, TensorFlow) and enables
`TF_DETERMINISTIC_OPS`. Change the seed with `--seed` (default 42). The seed fixes
the files of every pass and their order. With several loader workers the order in
which chunks reach the batches, and so the crop of a file, depends on their speed.

### Mixed precision and XLA

On a GPU, float training runs in mixed precision (FP16 compute, FP32
accumulation) with an XLA-compiled training step. QAT, linear probing and CPU
training run in float32 without XLA. Checkpoints are loaded in float32 for
conversion and evaluation.

### Resumable training

`--resume` continues from the last saved epoch of a checkpoint:

```bash
# Initial training (interrupted or completed at epoch 30)
python -m birdnet_edge train --epochs 30 --checkpoint_path ckpt/model.keras ...

# Resume and extend to 50 epochs
python -m birdnet_edge train --epochs 50 --resume --checkpoint_path ckpt/model.keras ...
```

A resumed run goes on with the files, the learning rate and the optimizer state of
the stopped one. The files are those of the uninterrupted run, apart from up to
about 1,000 around the stop that were loaded but not trained. The first start may
have `--resume` too: without a checkpoint it is a new run. Without `--resume`,
training refuses a `--checkpoint_path` that already holds a run.

An epoch's weights are saved before its validation. When the validation fails, for
example on an unreadable file, `--resume` repeats it.

`--init_checkpoint` starts a run at epoch 0 from another model's weights. Dropout
and stochastic depth follow the options of the new run.

### Quantization-Aware Training (QAT)

`--qat` fine-tunes a trained model with simulated INT8 quantization, so the
weights lose less accuracy when converted.

!!! warning "QAT requires a pretrained model"
    Train normally first, then fine-tune with `--qat`. A model does not
    converge with `--qat` from scratch. The dataset must have the same classes
    as the pretrained model; use `--linear_probe` first to adapt to a different
    class set.

How it works:

- Activation ranges are calibrated on the converter's calibration set
  (`--qat_calibration_samples`, default 1,024) and recalibrated after every
  epoch (`--qat_range_refresh`, on by default).
- The filterbank does not train, also after `--learned_filterbank`.
- Kernels are quantized per channel and activations per tensor, as in the
  converted model. BatchNorm layers are frozen.
- A frozen copy of the starting checkpoint is the teacher. The loss adds a
  Bernoulli KL divergence and mean and worst-sample cosine distances to it
  (`--qat_distillation_weight`, `--qat_cosine_weight`,
  `--qat_cosine_tail_weight`, `--qat_cosine_tail_fraction`).
- Each epoch is converted to INT8 and scored on validation cMAP, including
  epoch zero. The best epoch is kept, with the TFLite file that was scored.

QAT takes its targets and its draw of the files from the options of float
training: `--teacher_cache`, `--teacher_weight`, `--crop_policy`,
`--label_sidecar`, the class cap and floor, and the field table. Give it the same
values. It has no augmentation. An option without effect, such as `--opus_share`
or `--mixup_alpha`, is named in a warning.

With `--qat`, the defaults change to 4 epochs at learning rate 1e-5. The result
is saved as `{name}_qat.keras` next to the original and contains no FakeQuant
ops. The [release pipeline](#release-pipeline) shows the full command.

### Head fine-tuning

`finetune-head` refits only the classifier (`pred`) on the frozen backbone,
over every training file.

1. It embeds one chunk per training file, cut and targeted as the training
   loader does, and stores the embeddings in a disk cache (`--cache_dir`). The
   cache is resumable. It is reused when the backbone, the files, the targets and
   the settings match, and refused otherwise.
2. The head trains from its trained weights. Each epoch draws the cached files
   class-capped (`--class_cap_per_epoch`, `--class_floor_per_epoch`).
3. The epoch with the best validation class-mean AP plus micro AP is kept
   (`--epochs` 30, `--patience` 5, `--learning_rate` 3e-4).
4. The highest logit of every class on the cached files goes into the model
   config. `convert` derives an
   [output step per class](conversion.md#output-step-per-class) from it.

The cache takes 2 kB per file for the embedding plus 2 bytes per output: about
12 GB for 3 million files and 1,013 outputs.

`--cooccurrence_csv` weighs the negatives by geography. The CSV lists
`label,group` rows, for example each species' regions. A negative from a species
that shares no group with an output counts `--far_weight` (0.3). Labels missing
from the CSV co-occur with everything.

### Two-exposure filterbank

The model computes its filterbank twice: once as it is and once at gain 16,
clamped to ±1. The two are mixed per band into a knee compressor, so quiet
audio keeps its resolution in INT8.

### Linear probing

`--linear_probe` freezes a pretrained backbone and trains a new classification
head on your own species:

```bash
python -m birdnet_edge train --data_path_train data/my_species \
  --linear_probe --checkpoint_path checkpoints/pretrained.keras \
  --data_path_val data/my_species_val \
  --classes_file data/my_species/labels.txt \
  --epochs 20 --learning_rate 0.001
```

The probe model is saved as `{name}_probe.keras` with its own labels file and
`{name}_probe_model_config.json`.

Pass `--classes_file` whenever the head will be shipped: without it, the output
order comes from a directory listing. `--data_path_val` gives the probe a fixed
validation root, so repeated runs are comparable.

A QAT checkpoint has no config of its own. Pass the base model's with
`--model_config`:

```bash
python -m birdnet_edge train --data_path_train data/my_species \
  --linear_probe --checkpoint_path checkpoints/pretrained_qat.keras \
  --model_config checkpoints/pretrained_model_config.json \
  --classes_file data/my_species/labels.txt --epochs 20
```

To ship the head on its own, convert it against the backbone already on the
device. See
[Updating the head against a flashed backbone](conversion.md#updating-the-head-against-a-flashed-backbone).

## Full argument reference

| Argument | Default | Description |
|---|---|---|
| `--data_path_train` | *(required)* | Path to training data |
| `--data_path_val` | None | Separate validation root; disables random validation splitting |
| `--classes_file` | None | Ordered one-label-per-line output schema |
| `--non_bird_classes` | None | File with the labels that are not birds, one per line; the model config marks them, and [`select-classes`](species-lists.md) always keeps them |
| `--max_classes` | None | Use only the N most populated classes |
| `--max_samples` | None | Max files per class |
| `--sample_rate` | 24000 | Audio sample rate (Hz) |
| `--num_mels` | 128 | Number of frontend bands |
| `--spec_width` | 448 | Frames per chunk |
| `--chunk_duration` | 2.5 | Chunk duration (seconds) |
| `--input_lengths` | the chunk duration | Input lengths and their shares of the batches, `seconds:share,...`; the shares sum to 1 (see [Input lengths](#input-lengths)). Not with `--distill_from` |
| `--max_duration` | 60 | Max seconds to load per file |
| `--embeddings_size` | 1280 | Embedding channels before the head |
| `--backbone` | efficientnet_b0_n6 | `efficientnet_b0_n6` or `efficientnet_b0_n6w` (see [Model architecture](#model-architecture)) |
| `--b0_blocks` | the backbone's own | Stage table: `expand,kernel,repeats,channels,stride` per stage, separated by `/` |
| `--mixup_alpha` | 0.2 | Mixup alpha (0 disables) |
| `--mixup_probability` | 0.25 | Fraction of batch to mix |
| `--mixup_cooccurrence` | none | `.npy` of which classes can occur together: mixup partners only among those |
| `--no_spec_augment` | False | Disable SpecAugment masking (on by default) |
| `--freq_mask_max` | 8 | Max frequency mask width (bins) |
| `--time_mask_max` | 25 | Max time mask width (frames) |
| `--teacher_cache` | None | Directory of cached per-chunk teacher scores, and optionally embeddings |
| `--teacher_weight` | 0.5 with `--teacher_cache`, else 0 | Teacher share of the training target in [0, 1] (0 = hard labels only). A species the file does not name takes the teacher's own score from 0.3 and 1 from 0.8 instead of the blend |
| `--label_sidecar` | None | CSV of per-file label additions (`sample_id`, `positives`, `negatives`; classes separated by `;`): positives join the folder's class in the hard label (recordings with several species), negatives are confirmed absent, held at 0 and never raised by the teacher's soft target |
| `--teacher_embedding_weight` | 0.2 with embeddings | Weight of a cosine loss to the teacher's embedding of each chunk; on when `--teacher_cache` holds `emb.npy`, 0 disables |
| `--aux_table` | none | Folder of per-recording location/date targets: a training-only head predicts them from the embedding |
| `--aux_weight` | 0.05 | Weight of the location/date head's loss with `--aux_table` |
| `--distill_from` | None | A trained `.keras` model to distil from online: frozen, run on every training batch; float training only |
| `--distill_weight` | 1.0 with `--distill_from` | Weight of the Bernoulli KL to the `--distill_from` model's class probabilities |
| `--crop_policy` | teacher with `--teacher_cache`, else energy | How training chunks are chosen: `energy` or `teacher` (needs `--teacher_cache`) |
| `--learned_filterbank` | False | Train the center frequency and the bandwidth of every filter of the frontend, from the mel spacing; see [Learned filterbank](#learned-filterbank) |
| `--dropout` | 0.5 | Dropout rate before classifier head |
| `--drop_connect` | 0.2 | Stochastic-depth rate of the EfficientNet backbones' last block, rising linearly from 0 at the first |
| `--optimizer` | adam | `adam`, `sgd`, or `adamw` |
| `--weight_decay` | 0.0 | Weight decay (adamw only) |
| `--grad_clip` | 1.0 | Largest gradient norm of each variable (0 = no clipping) |
| `--embedding_gain_cap` | 0 | Largest gain of the batch norm in front of the embedding, with its offset at most 0 (0 = no cap) |
| `--field_table` | None | CSV `sample_id,site,recording` of field clips; with `--class_cap_per_epoch` they are drawn for diversity: round-robin over sites and recordings, at most `--field_share` of a class's cap |
| `--field_share` | 0.5 | Max share of a class's per-epoch cap filled by field clips (more only when focal files cannot fill the rest) |
| `--field_per_recording` | 2 | Max segments of one field recording per class and epoch |
| `--field_set_cap` | 0 | Max labeled field clips of one dataset offered per epoch, rotating over epochs so that every clip is used; needs a `set` column in the field table (0 = off) |
| `--field_empty_cap` | 0 | Max field clips without a positive label (noise folder) offered per epoch, over all datasets with a `set` entry, rotating (0 = off) |
| `--resume` | False | Resume training from checkpoint |
| `--init_checkpoint` | — | Start from this model's weights at epoch 0; its frontend must match the architecture flags. Checkpoint selection and early stopping start after the learning-rate warm-up |
| `--seed` | 42 | Random seed |
| `--batch_size` | 32 | Batch size |
| `--num_workers` | 8 | Parallel data loading workers (0 = sequential) |
| `--max_chunks_per_file` | 1 | Max salient chunks per file open (reduces redundant I/O) |
| `--prefetch_batches` | 2 | Loader prefetch depth in batches |
| `--epochs` | 50 (4 with `--qat`) | Number of epochs |
| `--steps_per_epoch` | 0 | Training steps per epoch; 0 = one pass over the training files. Fix it to keep a schedule unchanged when the dataset grows |
| `--warmup_epochs` | 0.5 | Linear learning-rate warm-up before the cosine decay, in epochs; may be fractional |
| `--class_cap_per_epoch` | 3000 | At most this many files per class in each epoch (0 = off): a larger class contributes a different subset each epoch, rotating through all its files, so the draw is more balanced without repeating or discarding files. Noise folders are not capped |
| `--class_floor_per_epoch` | 0 | With `--class_cap_per_epoch`: a class with fewer files repeats them, newly cropped and augmented, up to this many draws per epoch and at most 3 times its own count (0 = off) |
| `--opus_share` | 0 | Share of the training chunks passed through an Opus round trip with random encoder settings (needs the libopus system library) |
| `--audio_rounding` | off | Share of the training inputs rounded to 8 bits; two more values add white noise before the rounding, at a random level between them in dB relative to the input's RMS |
| `--learning_rate` | 2e-4 (1e-5 with `--qat`, 1e-3 with `--linear_probe`) | Initial learning rate |
| `--val_split` | 0.2 | Validation split fraction when `--data_path_val` is not supplied |
| `--checkpoint_path` | checkpoints/best_model.keras | Output path (.keras) |
| `--qat` | False | Quantization-aware fine-tuning |
| `--qat_calibration_samples` | 1024 | Exact stratified samples used for QAT and conversion calibration |
| `--qat_distillation_weight` | 1.0 | Frozen-teacher Bernoulli-KL weight |
| `--qat_cosine_weight` | 0.10 | Mean teacher/student cosine-loss weight |
| `--qat_cosine_tail_weight` | 0.75 | Worst-sample cosine-loss weight |
| `--qat_cosine_tail_fraction` | 0.10 | Fraction of each batch included in the worst-sample loss |
| `--qat_range_refresh` | on | Recalibrate activation ranges on the current weights after every epoch, so QAT trains against the grid conversion will use; `--no-qat_range_refresh` disables it |
| `--linear_probe` | False | Freeze backbone and train only classifier head |
| `--model_config` | *(inferred)* | Architecture config for `--qat`, `--linear_probe`; required when the checkpoint has no sibling config |
| `--validation_overlap` | half the chunk duration | File validation overlap in seconds |
| `--validation_3s` | False | Also score validation on 3 s windows after every epoch, logged as `val_cmap_3s`; it selects nothing |
| `--validation_pooling` | max | File validation pooling |
| `--validation_subset` | 0 | Score checkpoint selection (training and QAT) on a fixed class-balanced draw of N validation files, seed 1234 (0 = all). Biased upward; not comparable to full-manifest cMAP |

## Data pipeline

A multiprocessing pool decodes, resamples, crops and computes spectrograms in
parallel.

- `--num_workers`: worker processes (0 = sequential).
- `--max_chunks_per_file`: chunks taken per file open. Values above 1 reuse one
  decode of a long recording; the chunks go through a shuffled in-memory
  reservoir.
- `--prefetch_batches`: queued batches; higher uses more RAM.

Every epoch prints how many files gave no audio, with a few paths. Such a file is
left out. Training stops when they are more than 1% of the files of a pass, for
example because a disk is gone; fix the cause and continue with `--resume`. A file
that keeps a worker longer than 120 s counts as one of them.

Training also refuses validation files that are in the training folder: files with
the same name and content, in any class.

Training checks the available host memory every 25 batches. It stops before
available RAM falls below a reserve of 20% of host RAM (between 2 and 12 GiB).
The checkpoint of the last completed epoch remains, and `--resume` continues
from it.

## Noise classes

Folders named `noise`, `silence`, `background` or `other` under the training
root are loaded as examples with all-zero labels. They teach the model to
reject non-target sounds. Do not list them in the classes file.
