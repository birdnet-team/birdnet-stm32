"""Where the bands of a learned filterbank are, after every epoch (``train --learned_filterbank``)."""

from __future__ import annotations

import json
import os

import numpy as np
import tensorflow as tf


class FilterbankReport(tf.keras.callbacks.Callback):
    """Print the bands per frequency range and their median movement, and add the epoch to a JSON file.

    The file has the start (the mel spacing) and one entry per epoch, each with the center and the bandwidth of every
    band in Hz, so the filterbank of any checkpoint of the run can be read from it. A resumed run keeps the entries of
    the epochs before it.

    Args:
        path: The JSON file.
        start: Finished epochs of the run that is resumed; 0 for a new run.
    """

    def __init__(self, path: str, start: int = 0):
        super().__init__()
        self.path = path
        self.epochs: dict[int, dict] = {}
        if start and os.path.isfile(path):
            with open(path) as f:
                self.epochs = {e["epoch"]: e for e in json.load(f)["epochs"] if e["epoch"] <= start}

    def on_epoch_end(self, epoch, logs=None):
        frontend = self.model.get_layer("audio_frontend")
        frontend.write_filterbank()  # for a reader of the taps outside a training step
        spread, design = frontend.band_spread(), frontend.filter_spread
        summary = design.summary(spread.centers)
        ranges = ", ".join(f"{name} Hz: {n}" for name, n in summary["bands_per_range"].items())
        print(
            f"\n[filterbank] epoch={epoch + 1} bands {ranges}; moved by {summary['median_movement']:.2f} bands "
            f"(median), {summary['largest_movement']:.2f} at most"
        )
        self.epochs[epoch + 1] = {"epoch": epoch + 1, **summary, **_bands(*spread)}
        fixed = np.zeros(design.bands + 1, np.float32), np.zeros(design.bands, np.float32)
        report = {
            "mel": _bands(*design.spread(*fixed)),
            "epochs": [self.epochs[e] for e in sorted(self.epochs)],
        }
        with open(self.path + ".tmp", "w") as f:
            json.dump(report, f)
        os.replace(self.path + ".tmp", self.path)


def _bands(centers, bandwidths) -> dict:
    return {"centers_hz": np.round(centers, 1).tolist(), "bandwidths_hz": np.round(bandwidths, 1).tolist()}
