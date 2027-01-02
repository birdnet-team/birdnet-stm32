# Species Lists and Places

`select-classes` cuts a converted model down to part of its classes. The kept
rows of the final layer are copied as they are, so every kept score is
identical to the full model's. Nothing is retrained, and no training data is
needed. It works on INT8 files of every input length, on the
[any-length](conversion.md#input-length) `_FP16.tflite` and on the classifier half
of a split model. The result runs with [`detect`](detect.md) and on every
[platform](platforms/index.md) like the full model. The command needs the
[`train` extra](train.md#install).

Eight models for one region each are ready to
[download](pretrained-models.md#regional-models).

## Cut a model

```bash
# The 300 most likely species of one place, from the BirdNET+ Geomodel
python -m birdnet_edge select-classes \
  --model_path <bundle>_INT8.tflite --model_config <bundle>_model_config.json \
  --geomodel "BirdNET+_Geomodel_V4.1_Global_17K_FP32.tflite" \
  --location 50.83 12.92 --num_species 300 \
  --output_path models/chemnitz.tflite

# Your own list: one species per line, scientific name, common name or label
python -m birdnet_edge select-classes \
  --model_path <bundle>_INT8.tflite --model_config <bundle>_model_config.json \
  --species_list my_species.txt --output_path models/my_species.tflite
```

With both, the list comes first and the geomodel fills it up to
`--num_species`. The geomodel is a separate download
([birdnet-team/geomodel](https://github.com/birdnet-team/geomodel/releases)):
the `_FP32.tflite` file and the `_Labels.txt` file next to it.

## Options

| Argument | Default | Description |
|---|---|---|
| `--model_path` | *(required)* | `.tflite` model, INT8 or FP16, or the classifier half of a split one |
| `--model_config` | *(required)* | The `_model_config.json` of this file |
| `--output_path` | *(required)* | Output `.tflite`; config and labels are written next to it |
| `--species_list` | None | Species to keep, one per line |
| `--geomodel` | None | BirdNET+ Geomodel `.tflite`; needs `--location` |
| `--geomodel_labels` | *(inferred)* | Labels file of the geomodel |
| `--location` | None | Latitude and longitude; repeat it for several places, the scores are averaged |
| `--weeks` | whole year | Weeks to average, 1 to 48 (four per month) |
| `--num_species` | 300 | Number of species to reach with `--geomodel` |

Dog, human and the other non-bird classes are always kept. The model config marks
them in `class_is_bird`, one value per output, which
[`train --non_bird_classes`](training.md#full-argument-reference) writes. Without
the mark, they are the outputs whose label repeats one name, such as
`Siren_Siren`.

## Run it

The config and the labels are written next to the model, so its path is enough:

```bash
python -m birdnet_edge detect recording.wav --model_path models/my_species.tflite
```
