# Dataset Preparation

## Folder structure

`train`, `convert` and `evaluate` expect audio files organized by species:

```
data/
├── train/
│   ├── species_name_1/
│   │   ├── file1.wav
│   │   ├── file2.wav
│   │   └── ...
│   ├── species_name_2/
│   └── ...
└── test/
    ├── species_name_1/
    ├── species_name_2/
    └── ...
```

Each subfolder name becomes a class label. The files can be WAV, MP3, FLAC, OGG or M4A.

## Noise folders

Folders named `noise`, `silence`, `background` or `other` are loaded as
examples with all-zero labels. They teach the model to reject non-target
sounds. They are not model outputs.

## Example data: iNatSounds

[iNatSounds 2024](https://github.com/visipedia/inat_sounds/tree/main/2024) is
a public dataset that fits this layout. After downloading, sort the files into
species folders using its train and test annotation CSVs. To train a small
model, pick a subset of species, for example those of one region.

## What training does with the data

1. Finds all audio files under `data/train/<class>/`.
2. Caps the files per class if `--max_samples` is set.
3. Balances each epoch: at most `--class_cap_per_epoch` (default 3,000) files
   per class, a different subset each epoch. With `--class_floor_per_epoch`, a
   class below the floor repeats its files, newly cropped, up to the floor and
   at most 3 times its own count.
4. Loads up to `--max_duration` (default 60 seconds) of each file and cuts
   chunks of `--chunk_duration` (default 2.5 seconds).
5. Computes the model input for the selected `--audio_frontend`.
6. Splits randomly into train and validation (`--val_split`, default 0.2), or
   loads a fixed validation root with `--data_path_val`. Use a fixed root when
   recordings of one source, recordist, site or session must stay together.

`--classes_file` fixes the order of the model outputs across training runs.

## Tips

- Aim for at least 50–100 files per species.
- Balance file counts, not total duration: longer files contribute more chunks.
- Add noise folders with the background sounds of your deployment.
- `--max_samples` gives balanced class counts for quick experiments.
