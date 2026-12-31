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
files: a `.tflite` model, `*_model_config.json` and `*_labels.txt`. The config is
the one with the name of the model, or that name without precision and length.

## Output

Each row is one species in one chunk. The chunks have the length of the model,
2.5 s in the released ones, and overlap by half, so a call usually appears in two
rows. The score is between 0 and 1.

```text
Model: model/BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw_INT8.tflite
Chunks: 2.5 s (auto: INT8 is the default)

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
| `--precision` | `auto` | Precision of the `.tflite` file to take from the bundle (`int8`, `fp16`, `fp32`); see [Length of the chunks](#length-of-the-chunks) |
| `--model_path` | None | A `.tflite` file; wins over `--bundle` and `--precision` |
| `--model_config` | *(inferred)* | Its `_model_config.json` |
| `--labels` | *(inferred)* | Its `_labels.txt` |
| `--threshold` | 0.5 | Lowest score to report |
| `--chunk_duration` | the model's | Length of the chunks in seconds; see [Length of the chunks](#length-of-the-chunks) |
| `--overlap` | half a chunk, at most 1.5 s | Overlap of the chunks in seconds; `0` halves the computing time |
| `--top_k` | None | At most this many species per chunk |
| `--threads` | up to 4 | CPU threads |
| `--save_csv` | None | CSV file for the detections |
| `--microphone` | off | Listen until Ctrl+C, to the default microphone or to a device number or name |

The first lines of the output name the model file in use, the length of the chunks
and why `auto` took this file.
[Models](pretrained-models.md#precision) explains the precisions.

A lower threshold finds more calls and gives more false detections.
[Benchmarks](benchmarks.md) has the recall at 0.25 and 0.5.

## Length of the chunks

An INT8 file has one input length, which its config gives. A bundle can hold
several, with the length in the name (`_INT8_3s`, `_INT8_2.5s`). An `_FP16` file
takes chunks of any length from 1.25 s on.

```bash
python -m birdnet_edge detect recording.wav --bundle model/ --chunk_duration 10
```

| `--precision` | Without `--chunk_duration` | With `--chunk_duration` |
|---|---|---|
| `auto` | The INT8 file: the one for 3 s, or the only one | The INT8 file of that length, else the FP16 file |
| `int8` | The same INT8 file | The INT8 file of that length |
| `fp16` | The FP16 file, in chunks of 3 s | The FP16 file |

Above 3 s, an FP16 file scores stretches of 2.5 s within the chunk. A row then has
the times of the stretch where the species scored highest. An INT8 file above 3 s
gives the times of the chunk. A recording shorter than a chunk is padded with
silence for an INT8 file; an FP16 file takes it as it is.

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

- An INT8 file takes one sampling rate, 24 kHz in a release; other audio is resampled to it.
- An FP16 file takes [six rates](inference.md#sampling-rates). `detect` reads the rate of each
  recording and uses that one, or resamples to the nearest. A wrong rate in the header of a
  file gives wrong scores.
- Everything above 12 kHz is discarded, whatever the rate of the recording.
- Models from 2.0 on run ([table](pretrained-models.md#what-runs-with-this-version)). For
  a 1.x model use release 2.6 of the repository.

## From Python

```python
from birdnet_edge.detection import Detector, find_model, read_audio

detector = Detector(find_model("model/"), threads=4)
audio = read_audio("recording.wav", detector.sample_rate)
for sample, window in detector.windows(audio):
    start = sample / detector.sample_rate
    for d in detector.detect(window, start, start + detector.window):
        print(d.start, d.common_name, d.score)
```

`detector.set_sample_rate(48000)` before reading the audio switches an FP16 file to the
nearest rate it takes, and returns that rate.
