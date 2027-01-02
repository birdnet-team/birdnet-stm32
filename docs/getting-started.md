# Quick Start

Run a model on a recording, on a 64-bit Raspberry Pi, a PC or a Mac. No GPU and
no TensorFlow are needed. Only Linux on a PC is
[tested](platforms/index.md) so far.

## 1. Install

Python 3.11 or later is required.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install https://github.com/birdnet-team/birdnet-stm32/archive/refs/heads/master.zip
```

This installs the small [LiteRT](https://ai.google.dev/edge/litert) runtime,
NumPy, SciPy and SoundFile, about 280 MB with their dependencies.

## 2. Download a model

```bash
curl -LO https://github.com/birdnet-team/birdnet-stm32/releases/download/v2.6/BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw.zip
unzip BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw.zip -d model
```

[Models](pretrained-models.md) lists the others, including smaller ones for one
region.

## 3. Detect

```bash
python -m birdnet_edge detect recording.wav --bundle model/
```

```text
Model: model/BirdNET_Tiny_N6_GLOBAL_3K_V2.6_Raw_INT8.tflite
Chunks: 2.5 s (auto: INT8 is the default)

recording.wav (60.0 s)
    start       end  score  species
     0.00      2.50  0.951  Common Chiffchaff (Phylloscopus collybita)
     0.00      2.50  0.636  Common Blackbird (Turdus merula)
     0.00      2.50  0.558  Song Thrush (Turdus philomelos)
     1.25      3.75  0.979  Common Chiffchaff (Phylloscopus collybita)
     2.50      5.00  0.992  Song Thrush (Turdus philomelos)
...
Detections: 86, files: 1, audio: 60.0 s, time: 0.4 s
```

The recording is from site BIAL of
[WABAD](https://zenodo.org/records/14191524).

## Next steps

| Task | Page |
|---|---|
| Folders, CSV files, microphone, thresholds | [Run on Audio](detect.md) |
| A model for your place or species list | [Species Lists and Places](species-lists.md) |
| Other devices | [Platforms](platforms/index.md) |
| The STM32N6570-DK board | [Board Quick Start](platforms/stm32n6/index.md) |
| Your own model | [Train a Model](train.md) |
