#!/usr/bin/env python3
"""Draw docs/assets/header.png: the architecture with the real tensors of one audio window.

Run it for each release, with the released bundle and a recording that holds several species:

    python scripts/make_header.py --bundle <bundle> --audio recording.wav --start 17.25 --font xkcd-script.ttf

Sizes, classes and shapes come from the bundle. The header in the repository uses WABAD (Zenodo 14191524), file
BIAL_20210422_061107.wav. The xkcd-script font is not part of the repository
(https://github.com/ipython/xkcd-font); without it matplotlib takes the closest installed one.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.patches import FancyBboxPatch

from birdnet_edge.audio.io import load_audio_window, peak_normalize
from birdnet_edge.detection import find_model, sibling
from birdnet_edge.models.runners import TFLiteRunner, load_keras_model

BLUE, INK, MUTED, FLOAT, INT = "#2a78d6", "#0b0b0b", "#52514e", "#fbe6c4", "#d9e8fb"
MIDDLE = 4.55  # height of the arrows and of the pictures' centers


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--bundle", type=Path, required=True, help="Folder of a released raw model (.keras, .tflite, config)"
    )
    p.add_argument("--audio", type=Path, required=True, help="Recording")
    p.add_argument("--start", type=float, default=0.0, help="Start of the window in seconds")
    p.add_argument("--font", type=Path, help="xkcd-script.ttf")
    p.add_argument("--output", type=Path, default=Path("docs/assets/header.png"))
    return p.parse_args()


def tensors(args: argparse.Namespace) -> dict:
    """Run one window through the model and collect what the figure shows."""
    int8 = find_model(args.bundle, precision="int8", seconds=2.5).model
    keras_model = next(p for p in args.bundle.glob("*_FP32.keras") if "original" not in p.name)
    config = json.loads(sibling(keras_model, "_model_config.json").read_text(encoding="utf-8"))
    rate, seconds = config["sample_rate"], config["chunk_duration"]
    audio = load_audio_window(str(args.audio), sample_rate=rate, max_duration=None, chunk_duration=seconds)
    first = int(args.start * rate)
    window = peak_normalize(audio[first : first + int(rate * seconds)]).astype(np.float32)
    batch = window.reshape(1, -1, 1)
    model = load_keras_model(str(keras_model))
    names = ("audio_frontend", "top_act", "gap")
    frontend, features, embedding = tf.keras.Model(model.input, [model.get_layer(n).output for n in names])(batch)
    stages = [model.get_layer("stem_conv").output.shape]
    blocks = [layer for layer in model.layers if layer.name.endswith("_project_conv")]
    for stage in sorted({layer.name[:6] for layer in blocks}):
        stages.append([layer for layer in blocks if layer.name.startswith(stage)][-1].output.shape)
    scores = 1 / (1 + np.exp(-TFLiteRunner(str(int8)).predict(batch)[0]))
    return {
        "window": window,
        "rate": rate,
        "frontend": np.asarray(frontend)[0, :, :, 0],
        "features": features.shape[1:],
        "embedding": np.asarray(embedding)[0],
        "stages": [(s[1], s[3]) for s in stages] + [(features.shape[1], features.shape[3])],
        "scores": scores,
        "labels": config["class_names"],
        "megabytes": int8.stat().st_size / 1e6,
        "parameters": model.count_params() / 1e6,
        "seconds": seconds,
    }


def draw(d: dict, output: Path) -> None:
    """Draw the figure, 16:9 on white."""
    classes, per_second = f"{len(d['labels']):,}", d["frontend"].shape[1] / d["seconds"]
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    page = fig.add_axes([0, 0, 1, 1])
    page.axis("off")
    page.set(xlim=(0, 16), ylim=(0, 9))

    def text(x, y, words, size=13, **kwargs):
        page.text(x, y, words, **{"ha": "center", "va": "center", "fontsize": size, "color": INK, **kwargs})

    def zone(x, width, color, name):
        box = FancyBboxPatch((x, 1.75), width, 5.75, boxstyle="round,pad=0.08", facecolor=color, edgecolor="none")
        page.add_patch(box)
        text(x + width / 2, 7.22, name, 14)

    def block(x, width, height, alpha=1.0):
        shape = {"boxstyle": "round,pad=0.03", "facecolor": BLUE, "edgecolor": INK, "linewidth": 1.8, "alpha": alpha}
        page.add_patch(FancyBboxPatch((x, MIDDLE - height / 2), width, height, **shape))

    def arrow(x0, x1):
        style = {"arrowstyle": "-|>", "color": INK, "lw": 2.4, "mutation_scale": 22}
        page.annotate("", xy=(x1, MIDDLE), xytext=(x0, MIDDLE), arrowprops=style)

    def picture(x, width):
        ax = fig.add_axes([x / 16, (MIDDLE - 1.3) / 9, width / 16, 2.6 / 9])
        ax.set(xticks=[], yticks=[])
        return ax

    def part(x, name, shape, *lines):
        text(x, 6.65, name, 19)
        text(x, 6.22, shape, 12.5, color=MUTED)
        for n, line in enumerate(lines):
            text(x, 2.8 - 0.4 * n, line)

    text(8, 8.4, "BirdNET Edge", 28)
    zone(0.3, 2.6, FLOAT, "float32")
    zone(3.2, 9.6, INT, "INT8 (float16 in the FP16 file)")
    zone(13.1, 2.6, FLOAT, "float32")

    part(1.6, "input", f"[{d['rate']} t, 1]", f"{d['rate'] / 1000:g} kHz mono,", "peak normalized")
    ax = picture(0.55, 2.1)
    ax.plot(d["window"][::12], color=BLUE, lw=0.5)
    ax.set(xlim=(0, len(d["window"][::12])), ylim=(-1.05, 1.05))

    bands = d["frontend"].shape[0]
    part(
        4.75,
        "frontend",
        f"[{bands}, {per_second:.0f} t, 1]",
        f"Gabor filterbank, {bands} bands,",
        "learned band mix and compression",
    )
    # Odd and even rows hold two views of the same bands, because the stem skips every second row: show one of them.
    rows = d["frontend"][0::2]
    limits = {"vmin": np.percentile(rows, 5), "vmax": np.percentile(rows, 99.5)}
    picture(3.55, 2.4).imshow(rows, origin="lower", aspect="auto", cmap="Blues", **limits)

    height, _, depth = d["features"]
    shape = f"[{height}, {d['features'][1] / d['seconds']:.1f} t, {depth}]"
    part(8.75, "backbone", shape, "EfficientNet-B0 with ReLU6,", "no squeeze-and-excite")
    for n, (rows_left, channels) in enumerate(d["stages"]):
        x = 6.95 + 0.44 * n
        block(x - 0.14, 0.28, 0.55 + 0.42 * (np.log2(rows_left) - 2), alpha=0.55 + 0.05 * n)
        text(x, 3.22, f"{channels}", 10.5, color=MUTED)

    part(11.85, "head", f"[{depth}], [{classes}]", "mean pooling,", "dense layer")
    values = np.sqrt(np.clip(d["embedding"], 0, None))
    picture(11.2, 0.6).imshow(values.reshape(64, -1), aspect="auto", cmap="Blues")
    block(12.3, 0.3, 1.9)

    part(14.4, "output", f"[{classes}] logits", "birds, other animals,", "non-bird sounds")
    best = [i for i in np.argsort(-d["scores"]) if d["scores"][i] >= 0.5][:4]
    for n, i in enumerate(best):
        y, score = 5.4 - 0.58 * n, d["scores"][i]
        text(14.66, y, d["labels"][i].split("_")[-1], 10.5, ha="right")
        page.barh(y, 0.45 * score, left=14.74, height=0.26, color=BLUE, edgecolor=INK, linewidth=1.3)
        text(14.79 + 0.45 * score, y, f"{score:.2f}", 11, ha="left")

    for x0, x1 in ((2.75, 3.45), (6.05, 6.7), (10.75, 11.12), (11.85, 12.22), (12.68, 13.35)):
        arrow(x0, x1)
    text(
        8,
        1.0,
        f"{d['parameters']:.1f} M parameters, {d['megabytes']:.0f} MB in INT8, t = 2.5 s on NPUs, 1.25 to 10 s on CPU and GPU",
        15,
    )
    fig.savefig(output, dpi=150, facecolor="white")


def main() -> None:
    args = get_args()
    if args.font:
        fm.fontManager.addfont(str(args.font))
    data = tensors(args)
    with plt.xkcd():
        plt.rcParams["path.effects"] = []
        draw(data, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
