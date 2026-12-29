"""Per-window soft targets from a cached teacher model.

A teacher (a larger audio classifier) is run once, offline, over every
training recording on a fixed window grid, and its scores are stored on disk.
Training then looks up the teacher window that best matches each chunk and
blends its scores into the chunk's label. The teacher never runs during
training, so this costs nothing per step.

Why: training labels are weak. A recording carries one species label, so every
chunk drawn from it trains as that species alone, whether the chunk holds the
call, silence, or a different bird calling over it. A per-window teacher score
says which of those it is.

Kept free of TensorFlow: the loader's worker processes import it.

Cache format (a directory):

- ``meta.json``: ``classes`` (must match the training class order),
  ``teacher_mask`` (one bool per class; ``False`` where the teacher has no
  corresponding output, and such classes keep their hard label), and
  ``teacher_window_s`` (teacher window length in seconds).
- ``mapped.npy``: float16 ``[n_windows, n_classes]`` teacher probabilities.
- ``starts.npy``: float32 ``[n_windows]`` window start, in seconds from the
  start of the recording.
- ``index.npz``: ``sample_id`` (recording file stem), ``row_offset`` and
  ``n_windows``, locating each recording's rows.
- ``emb.npy`` (optional): float16 ``[n_windows, emb_dim]`` teacher embeddings,
  row-aligned with ``mapped.npy``. Needed only for embedding distillation.
- ``final.npy`` (optional): bool ``[n_windows]``. A marked row of ``mapped.npy`` is a
  complete target vector built offline (for example from human labels of a soundscape):
  values in ``[0, 1]`` are targets and -1 marks a class whose presence is unknown, which the
  loss leaves out. Such a row is used as it is, without the hard label.

- ``label_parts.npz`` (optional): ``sample_id``, ``start_s``, ``length_s``. The part of a field
  clip that holds its human labels; the rest is context. See :func:`labeled_starts`.

A cache can be an add-on to an older one, for a schema that only appends classes. ``meta.json``
then names the older cache in ``base`` (a path, relative paths from the add-on's directory), its
number of windows in ``n_base`` and in ``base_new`` a float16 array ``[n_base, appended classes]``.
Rows below ``n_base`` are the older cache's rows with the appended columns, the following rows are
those of the add-on's own arrays; ``index.npz`` covers both. The older cache is only read.

A chunk longer than the teacher window takes every window with at least ``MIN_OVERLAP_S`` inside
it: scores by :func:`merge_rows`, embeddings by the mean.

The large arrays are memory-mapped, so every worker shares one copy through
the page cache.
"""

from __future__ import annotations

import contextlib
import json
import mmap
from pathlib import Path

import numpy as np


def _random_access(array: np.ndarray) -> np.ndarray:
    """Have the kernel read only the pages a lookup touches.

    A cache is many times larger than RAM and is read a few rows at a time, all over the file.
    By default every page fault on a memory map also reads the pages around it (128 kB on a
    SATA disk): measured, ~590 kB of disk reads per training chunk, enough to saturate the disk.
    """
    mm = getattr(array, "_mmap", None)
    if mm is not None and hasattr(mmap, "MADV_RANDOM"):
        with contextlib.suppress(OSError, ValueError):
            mm.madvise(mmap.MADV_RANDOM)
    return array


class _Part:
    """The arrays of one cache directory; ``extra`` holds columns that follow those of ``mapped.npy``."""

    def __init__(self, root: Path, embeddings: bool, extra: np.ndarray | None = None):
        self.extra = extra
        self.mapped = _random_access(np.load(root / "mapped.npy", mmap_mode="r"))
        self.starts = _random_access(np.load(root / "starts.npy", mmap_mode="r"))
        self.emb: np.ndarray | None = None
        if embeddings:
            if not (root / "emb.npy").is_file():
                raise FileNotFoundError(f"teacher cache {root} has no emb.npy (build it with embeddings)")
            self.emb = _random_access(np.load(root / "emb.npy", mmap_mode="r"))
            if self.emb.shape[0] != self.mapped.shape[0]:
                raise ValueError(f"emb.npy has {self.emb.shape[0]} rows, mapped.npy {self.mapped.shape[0]}")
        # Rows whose stored scores are final targets (label blend built offline): used as they are, with -1 on the
        # classes whose presence is unknown (left out of the loss).
        self.final: np.ndarray | None = None
        if (root / "final.npy").is_file():
            self.final = np.load(root / "final.npy", mmap_mode="r")
            if self.final.shape[0] != self.mapped.shape[0]:
                raise ValueError(f"final.npy has {self.final.shape[0]} rows, mapped.npy {self.mapped.shape[0]}")

    def scores(self, row: int) -> np.ndarray:
        own = np.asarray(self.mapped[row], dtype=np.float32)
        return own if self.extra is None else np.concatenate([own, np.asarray(self.extra[row], dtype=np.float32)])


class TeacherTargets:
    """Look up cached teacher scores for a chunk of a training recording.

    Args:
        cache_dir: Directory in the format described in the module docstring.
        classes: The training class order. Must equal the cache's, so a cache
            built for another schema cannot silently mislabel classes.
        embeddings: Also memory-map ``emb.npy``, for :meth:`embedding`.
    """

    def __init__(self, cache_dir: str | Path, classes: list[str], embeddings: bool = False):
        root = Path(cache_dir)
        meta = json.loads((root / "meta.json").read_text())
        if list(meta["classes"]) != list(classes):
            raise ValueError(
                f"teacher cache {root} was built for a different class list "
                f"({len(meta['classes'])} classes) than training ({len(classes)})"
            )
        self.mask = np.asarray(meta["teacher_mask"], dtype=bool)
        if self.mask.shape != (len(classes),):
            raise ValueError(f"teacher_mask has shape {self.mask.shape}, expected ({len(classes)},)")
        self.window_s = float(meta["teacher_window_s"])
        # The cache's own arrays, after the rows of the cache it extends (if any).
        self._parts: list[_Part] = []
        if meta.get("base"):
            base = root / meta["base"]  # an absolute path replaces root
            old = json.loads((base / "meta.json").read_text())["classes"]
            if list(classes[: len(old)]) != list(old):
                raise ValueError(
                    f"teacher cache {root} extends {base}, whose classes are not the first {len(old)} here"
                )
            extra = _random_access(np.load(root / meta["base_new"], mmap_mode="r"))
            if extra.shape != (int(meta["n_base"]), len(classes) - len(old)):
                raise ValueError(f"{meta['base_new']} has shape {extra.shape}")
            self._parts.append(_Part(base, embeddings, extra))
            if len(self._parts[0].mapped) != int(meta["n_base"]):
                raise ValueError(f"{base} has {len(self._parts[0].mapped)} rows, {root} expects {meta['n_base']}")
        self._parts.append(_Part(root, embeddings))
        self._n_base = len(self._parts[0].mapped) if len(self._parts) == 2 else 0
        self.label_parts: dict[str, tuple[float, float]] = {}
        if (root / "label_parts.npz").is_file():
            with np.load(root / "label_parts.npz") as z:
                self.label_parts = {
                    str(i): (float(a), float(n))
                    for i, a, n in zip(z["sample_id"], z["start_s"], z["length_s"], strict=True)
                }
        index = np.load(root / "index.npz")
        self.index: dict[str, tuple[int, int]] = {
            str(sid): (int(off), int(n))
            for sid, off, n in zip(index["sample_id"], index["row_offset"], index["n_windows"], strict=True)
        }

    def __contains__(self, sample_id: str) -> bool:
        return sample_id in self.index

    @property
    def embedding_dim(self) -> int:
        """Width of the teacher embedding (0 when embeddings are not loaded)."""
        emb = self._parts[-1].emb
        return 0 if emb is None else int(emb.shape[1])

    def _part(self, row: int) -> tuple[_Part, int]:
        """The arrays that hold cache row ``row``, and the row in them."""
        if row < self._n_base:
            return self._parts[0], row
        return self._parts[-1], row - self._n_base

    def _rows(self, sample_id: str, chunk_start_s: float, chunk_duration_s: float) -> tuple[_Part, list[int]] | None:
        """The cached windows that describe a chunk, or ``None``.

        A chunk up to one teacher window long takes the window whose centre is
        nearest its own. ``None`` when the recording is not cached or no window
        centre lies within one window length of the chunk's centre. Windows sit
        on a 1.25 s grid, so the nearest 3 s window still covers most of a 2.5 s
        chunk. A longer chunk takes every window with at least ``MIN_OVERLAP_S``
        inside it, which on that grid leaves at most 0.25 s of either end out.
        """
        entry = self.index.get(sample_id)
        if entry is None or entry[1] <= 0:
            return None
        part, offset = self._part(entry[0])
        starts = np.asarray(part.starts[offset : offset + entry[1]], dtype=np.float64)
        if chunk_duration_s > self.window_s:
            end = np.minimum(starts + self.window_s, chunk_start_s + chunk_duration_s)
            inside = np.flatnonzero(end - np.maximum(starts, chunk_start_s) >= MIN_OVERLAP_S - 1e-6)
            if len(inside):
                return part, [offset + int(i) for i in inside]
        centres = starts + self.window_s / 2.0
        distance = np.abs(centres - (chunk_start_s + chunk_duration_s / 2.0))
        i = int(np.argmin(distance))
        if distance[i] > self.window_s:
            return None
        return part, [offset + i]

    def lookup(self, sample_id: str, chunk_start_s: float, chunk_duration_s: float) -> np.ndarray | None:
        """Teacher scores for a chunk: the nearest window's, or for a long chunk those of its windows, merged.

        Args:
            sample_id: Recording identifier (the file stem).
            chunk_start_s: Where the chunk starts in the recording, in seconds.
            chunk_duration_s: Chunk length in seconds.

        Returns:
            float32 ``[n_classes]`` teacher scores, or ``None`` when the
            recording is not in the cache, no teacher window lies within one
            window length of the chunk, or the teacher's scores for its windows
            are not finite. Callers fall back to the hard label.

        A non-finite row means the teacher's output was undefined, not that it
        heard nothing: BirdNET+ V3.0 returns NaN on digital silence (the muted
        stretches of edited recordings), where its input normalization divides
        by zero. Reading that as "no species present" would be wrong, and a
        single NaN target is enough to turn every weight non-finite.
        """
        return self.lookup_final(sample_id, chunk_start_s, chunk_duration_s)[0]

    def lookup_final(
        self, sample_id: str, chunk_start_s: float, chunk_duration_s: float
    ) -> tuple[np.ndarray | None, bool]:
        """As :meth:`lookup`, plus whether the rows hold final targets (``final.npy``).

        A final row is a complete target vector: entries in ``[0, 1]`` are targets, ``MASKED`` (-1) marks a class
        whose presence is unknown. The caller uses it without blending in the hard label.
        """
        found = self._rows(sample_id, chunk_start_s, chunk_duration_s)
        if found is None:
            return None, False
        part, rows = found
        scores = merge_rows(np.stack([part.scores(r) for r in rows]))
        if scores is None:
            return None, False
        return scores, bool(part.final is not None and part.final[rows[0]])

    def embedding(self, sample_id: str, chunk_start_s: float, chunk_duration_s: float) -> np.ndarray | None:
        """Teacher embedding for a chunk: the nearest window's, or for a long chunk the mean over its windows.

        Returns:
            float32 ``[embedding_dim]``, or ``None`` under the same conditions as
            :meth:`lookup` (non-finite rows included); the caller then leaves
            the chunk out of the embedding loss.

        Raises:
            RuntimeError: If the cache was opened without ``embeddings=True``.
        """
        if self._parts[-1].emb is None:
            raise RuntimeError("teacher embeddings were not loaded (embeddings=False)")
        found = self._rows(sample_id, chunk_start_s, chunk_duration_s)
        if found is None:
            return None
        part, rows = found
        vectors = np.stack([np.asarray(part.emb[r], dtype=np.float32) for r in rows])
        vectors = vectors[np.isfinite(vectors).all(axis=1)]
        return vectors.mean(axis=0) if len(vectors) else None


MIN_OVERLAP_S = 2.0  # of a 3 s teacher window, to describe a chunk longer than the window
PRESENT = 0.3  # a merged score from here on counts as known presence


def merge_rows(rows: np.ndarray) -> np.ndarray | None:
    """One target vector from the ``[windows, classes]`` rows of a chunk: the maximum per class.

    A class that is ``MASKED`` in one window and below ``PRESENT`` in the others stays ``MASKED``: it may be in the
    chunk. Rows that are not finite are left out; ``None`` if none is left. A single finite row is returned unchanged.
    """
    rows = rows[np.isfinite(rows).all(axis=1)]
    if len(rows) == 0:
        return None
    if len(rows) == 1:
        return rows[0]
    best = rows.max(axis=0)
    return np.where((rows < 0).any(axis=0) & (best < PRESENT), np.float32(MASKED), best)


def labeled_starts(
    clip_s: float, chunk_s: float, part_start_s: float, part_length_s: float, n: int, rng=np.random
) -> np.ndarray:
    """``n`` random chunk starts (seconds) in a clip whose human labels belong to one part of it.

    A chunk shorter than the part lies inside it, a longer one holds all of it, so the chunk's target carries the
    human labels as if the clip were cut to the part. A clip shorter than the chunk gives 0.
    """
    m = min(chunk_s, part_length_s)
    last = max(0.0, clip_s - chunk_s)
    lo = min(max(0.0, part_start_s + m - chunk_s), last)
    hi = max(lo, min(last, part_start_s + part_length_s - m))
    return rng.uniform(lo, hi, size=n)


MASKED = -1.0  # target value of a class whose presence is unknown: left out of the loss (masked_bce)


# Background birds (``blend_targets(..., background=True)``): an unlabelled species takes the teacher's own score from
# BACKGROUND_FLOOR up and 1 from BACKGROUND_PROMOTE, instead of ``weight`` times it. Focal recordings name one species,
# while in a quarter of their training chunks the teachers hear another bird at >= 0.5; blended, such a bird stays below
# 0.5 however clearly it calls. A head refit on 2.1 Raw with these targets: WABAD-61 window recall@0.5 +29%, micro AP +2%.
BACKGROUND_FLOOR = 0.3
BACKGROUND_PROMOTE = 0.8


def blend_targets(
    hard: np.ndarray, teacher: np.ndarray, mask: np.ndarray, weight: float, background: bool = False
) -> np.ndarray:
    """Mix a hard label with teacher scores on the classes the teacher covers.

    ``(1 - weight) * hard + weight * teacher`` where ``mask`` is set, and the
    hard label unchanged elsewhere. A non-finite teacher entry also keeps the
    hard label (``np.clip`` passes NaN through, so clipping alone would not
    catch it). Every entry stays in ``[0, 1]``, so the result is a valid soft
    target for binary cross-entropy.

    With ``weight`` 0.5, a labelled class the teacher also hears stays near 1,
    a labelled class on a chunk where the teacher hears nothing drops to 0.5,
    and an unlabelled species the teacher hears clearly rises toward 0.5.

    Args:
        hard: float32 ``[n_classes]`` hard label (0/1, or all zero for noise).
        teacher: float32 ``[n_classes]`` teacher scores.
        mask: bool ``[n_classes]``, where the teacher has a corresponding output.
        weight: Teacher share in ``[0, 1]``. 0 returns the hard label.
        background: Where the hard label is 0 (a species the file does not
            name), use the teacher's score itself from ``BACKGROUND_FLOOR``
            and 1 from ``BACKGROUND_PROMOTE`` rather than the blend.

    Returns:
        float32 ``[n_classes]`` blended target.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"teacher weight must be in [0, 1], got {weight}")
    out = np.asarray(hard, dtype=np.float32).copy()
    t = np.asarray(teacher, dtype=np.float32)
    use = np.asarray(mask, dtype=bool) & np.isfinite(t)
    t = np.clip(t, 0.0, 1.0)
    unlabelled = use & (out <= 0.0)
    out[use] = (1.0 - weight) * out[use] + weight * t[use]
    if background and weight > 0:
        own = unlabelled & (t >= BACKGROUND_FLOOR)
        out[own] = t[own]
        out[unlabelled & (t >= BACKGROUND_PROMOTE)] = 1.0
    return out
