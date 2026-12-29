# Run on Audio

`detect` runs a model on recordings or on a microphone and prints what it
finds. It needs the base install only, not TensorFlow. See
[Quick Start](getting-started.md) for the installation.

```bash
# One file, several files, or folders with their subfolders
python -m birdnet_edge detect recording.wav --bundle model/
python -m birdnet_edge detect recordings/ --bundle model/ --save_csv detections.csv

# A model outside a bundle; its config and labels are found by their name
python -m birdnet_edge detect recording.wav --model_path models/my_species.tflite
```

A bundle is the folder of an unpacked release zip. `detect` needs three of its
files: a `.tflite` model, `*_model_config.json` and `*_labels.txt`.

## Output

Each row is one species in one chunk. Chunks are 2.5 s long and start every
1.25 s, so a call usually appears in two rows. The score is between 0 and 1.

```text
Model: model/BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw_INT8.tflite

recording.wav (60.0 s)
    start       end  score  species
     0.00      2.50  0.951  Common Chiffchaff (Phylloscopus collybita)
     0.00      2.50  0.636  Common Blackbird (Turdus merula)
     0.00      2.50  0.558  Song Thrush (Turdus philomelos)
```

`--save_csv` writes the same rows with the columns `file`, `start`, `end`,
`scientific_name`, `common_name` and `score`. The labels of 1.x models have no
scientific name, so that column is empty for them.

A file that cannot be read is skipped and reported, and the command then exits
with status 1.

## Options

| Argument | Default | Description |
|---|---|---|
| `audio` | | Audio files or folders (WAV, FLAC, OGG, Opus, MP3, AIFF) |
| `--bundle` | None | Folder with the model, its config and its labels |
| `--precision` | `auto` | Precision token of the `.tflite` file to take from the bundle (`int8`, `fp16`, `fp32`); `auto` takes the INT8 file |
| `--model_path` | None | A `.tflite` file; wins over `--bundle` and `--precision` |
| `--model_config` | *(inferred)* | Its `_model_config.json` |
| `--labels` | *(inferred)* | Its `_labels.txt` |
| `--threshold` | 0.5 | Lowest score to report |
| `--overlap` | half a chunk | Overlap of the chunks in seconds; `0` halves the computing time |
| `--top_k` | None | At most this many species per chunk |
| `--threads` | up to 4 | CPU threads |
| `--save_csv` | None | CSV file for the detections |
| `--microphone` | off | Listen until Ctrl+C, to the default microphone or to a device number or name |

The first line of the output names the model file in use.
[Models](pretrained-models.md#precision) explains the precisions.

A lower threshold finds more calls and gives more false detections.
[Benchmarks](benchmarks.md) has the recall at 0.25 and 0.5.

## Microphone

```bash
pip install "birdnet-edge[microphone]"
python -m birdnet_edge detect --microphone --bundle model/
python -m sounddevice      # lists the devices for --microphone DEVICE
```

On Linux, the `sounddevice` package needs the PortAudio library (Debian and
Raspberry Pi OS: `libportaudio2`). Times are seconds since the start.
Microphone input is tested with a simulated device only.

## Limits

- A file is loaded as a whole. Split recordings of many hours before the run.
- Audio at another sample rate is resampled to the model's 24 kHz.
- `raw` and `hybrid` models run. Models with the `librosa` frontend do not; use
  [`evaluate`](evaluation.md) for them.

## From Python

```python
from birdnet_edge.detection import Detector, find_model, read_audio

detector = Detector(find_model("model/"), threads=4)
audio = read_audio("recording.wav", detector.sample_rate)
for start, scores in detector.score(audio):
    for d in detector.detections(scores, start / detector.sample_rate, start / detector.sample_rate + detector.window):
        print(d.start, d.common_name, d.score)
```
