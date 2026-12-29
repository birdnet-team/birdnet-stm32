"""Training batches assembled in a separate process, with every chunk in shared memory.

The training process used to do all of this in its own Python thread: send files to the
worker pool, receive and unpickle every chunk, buffer chunks in the shuffling reservoir and
stack batches. Here a feeder process runs the pool, draws each pass's files and keeps the
reservoir, and the chunks themselves never travel through a pipe: a worker writes each chunk
straight into a cell of a shared-memory arena and returns only how many it wrote. The
reservoir and the batches are lists of cell indices; the training process gathers a batch's
cells into TensorFlow in one copy and hands the cells back.

Kept free of TensorFlow, like the worker module: the feeder starts from the forkserver.
"""

from __future__ import annotations

import atexit
import contextlib
import multiprocessing as mp
import os
import queue
import random
import signal
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from itertools import count, islice
from multiprocessing import shared_memory
from typing import Any

import numpy as np

from birdnet_edge.data.species import NOISE_CLASSES
from birdnet_edge.data.worker import _init_worker, _process_into, _process_length_into, arena_bytes, arena_columns

# How long the feeder waits for a worker result before it looks for freed cells again.
_POOL_POLL_INTERVAL_S = 0.01

# Batches the feeder may have handed to the trainer and not yet got back (a raw batch of 32 is ~8 MB).
_BATCHES_AHEAD = 8
# A class below the per-epoch floor repeats its drawn files at most this many times in one pass.
FLOOR_MAX_REPEAT = 3
# Other files of its class tried in place of a recording that is too short for every input length.
_REPLACE_TRIES = 3
# Passes over the files without one recording long enough for the next batch before training stops with an error.
_MAX_DRY_PASSES = 3

# How often the feeder checks its files in flight for a timeout.
_TIMEOUT_CHECK_S = 1.0
# Files of one pass that may give no audio (unreadable, or slower than the file timeout) before training stops.
MAX_FAILED_SHARE = 0.01


def _pool_context():
    """Start workers from a clean forkserver rather than by forking the trainer.

    Forking the training process copies a snapshot of dozens of TensorFlow and
    loader threads. A child forked while one of them held a lock (logging,
    malloc, BLAS) hangs on first use, and with ``maxtasksperchild`` respawning
    every worker every 100 files, some runs lost most of their pool: measured,
    the same seeded run trained at 55 or at 390 ms/step with the GPU at 6%.
    The forkserver is single-threaded and preloads only the TF-free worker
    and feeder modules, so a replacement worker (after a timeout) cannot inherit a held lock.
    """
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["birdnet_edge.data.worker", "birdnet_edge.data.feeder"])
    return ctx


def _create_worker_pool(num_workers: int, worker_cfg: dict) -> mp.pool.Pool:
    """Create a worker pool with the project's standard settings.

    Every worker gets its own NumPy random state, drawn from this process's ``random``. The forkserver would
    otherwise hand all of them the same one, and they would draw the same crop offsets in the same order.
    """
    return _pool_context().Pool(
        num_workers,
        initializer=_init_worker,
        initargs=(dict(worker_cfg, seed=random.getrandbits(64)),),
        # Workers live for the whole run. Recycling them every 100 files cost more
        # than the files did (~0.5 s to re-open the teacher cache against ~5 ms a
        # file) and capped the loader at ~10 batches/s; a worker's private memory
        # stays flat (measured over 4,000 files), the growth in its RSS is the
        # shared, memory-mapped teacher cache.
        maxtasksperchild=None,
    )


def _terminate_worker_pool(pool: mp.pool.Pool | None) -> None:
    """Terminate a worker pool if it exists."""
    if pool is not None:
        pool.terminate()
        pool.join()


class ClassCappedPasses:
    """File lists for successive passes with at most ``cap`` files per class (the folder).

    A class with more files than ``cap`` contributes a different ``cap`` of them each pass: it
    walks through a shuffled order of all its files, continuing where the last pass stopped and
    reshuffling once every file has been used, so over successive passes every file is drawn
    and none is discarded. Smaller classes contribute all their files every pass. Nothing is
    repeated within a pass. Noise-like folders (all-zero negatives) are not a class and are
    never capped.

    With a ``field`` table (file stem -> (site, recording)) a class's field clips are drawn for
    diversity, not at random: at most ``field_share`` of its quota (more only when it lacks
    focal files to fill the rest), taken round-robin over its sites and, within a site, over
    recordings, with at most ``per_recording`` segments of one recording per pass (consecutive
    windows of a recording are near duplicates). Every recording rotates through its segments
    across passes. Focal files fill the remaining quota as above.

    With a ``floor``, a class that draws fewer files than ``floor`` in a pass repeats its drawn
    files (each repeat is cropped and augmented anew by the worker) up to ``floor`` draws, but at
    most ``FLOOR_MAX_REPEAT`` times its own count, so rare classes keep a minimum share of a pass
    when the cap is large.

    ``set_cap`` and ``empty_cap`` keep one large dataset from filling a pass. They apply to field
    clips whose table entry names a dataset (site, recording, set): a pass offers the class draw at
    most ``set_cap`` labeled clips of one set, and at most ``empty_cap`` clips without a positive
    label (noise folders) over all sets. Larger pools rotate: each pass continues through a shuffled
    order, so every clip is offered over successive passes.
    """

    def __init__(
        self,
        file_paths: list[str],
        cap: int,
        rng: random.Random | None = None,
        field: dict[str, tuple[str, str]] | None = None,
        field_share: float = 0.5,
        per_recording: int = 2,
        floor: int = 0,
        set_cap: int = 0,
        empty_cap: int = 0,
    ):
        self.cap = int(cap)
        self.floor = max(0, int(floor))
        self.rng = rng or random
        self.field_share = float(field_share)
        self.per_recording = max(1, int(per_recording))
        groups: dict[str, list[str]] = {}
        sites: dict[str, dict[str, dict[str, list[str]]]] = {}
        pools: dict[str | None, list[tuple]] = {}  # set (None: no positive label) -> (class, site, recording, path)
        for p in file_paths:
            parts = p.replace("\\", "/").split("/")
            k = parts[-2]
            info = field.get(os.path.splitext(parts[-1])[0]) if field else None
            empty = k.lower() in NOISE_CLASSES
            if info is not None and len(info) > 2 and (empty_cap if empty else set_cap) > 0:
                pools.setdefault(None if empty else info[2], []).append((k, info[0], info[1], p))
            elif info is not None and not empty:
                site, rec = info[:2]
                sites.setdefault(k, {}).setdefault(site, {}).setdefault(rec, []).append(p)
            else:
                groups.setdefault(k, []).append(p)
        self.pools: list[tuple[int, list[tuple]]] = []  # pools above their cap: (cap, clips)
        for name, clips in pools.items():
            limit = int(empty_cap if name is None else set_cap)
            if len(clips) > limit:
                self.pools.append((limit, clips))
                for k, *_ in clips:
                    groups.setdefault(k, [])
            else:
                self._add(groups, sites, clips)
        for k in sites:
            groups.setdefault(k, [])
        self.groups = groups  # focal (or all, without a field table) files per class
        self.sites = sites  # field clips per class -> site -> recording
        self.order = {k: [] for k in groups}
        self.rec_order: dict[tuple[str, str, str], list[str]] = {}
        self.rec_start: dict[tuple[str, str], int] = {}
        self.pool_order: list[list[tuple]] = [[] for _ in self.pools]
        self.offered: list[tuple] = []
        if self.pools:
            self._rotate()

    @staticmethod
    def _add(groups: dict, sites: dict, clips: list[tuple]) -> None:
        for k, site, rec, p in clips:
            if k.lower() in NOISE_CLASSES:
                groups.setdefault(k, []).append(p)
            else:
                sites.setdefault(k, {}).setdefault(site, {}).setdefault(rec, []).append(p)

    def _rotate(self) -> None:
        """Replace the offered clips of the capped pools by the next ones, for the coming pass."""
        gone = {c[3] for c in self.offered}
        for k in {c[0] for c in self.offered if c[0].lower() in NOISE_CLASSES}:
            self.groups[k] = [p for p in self.groups[k] if p not in gone]
        for k, site, rec in {c[:3] for c in self.offered if c[0].lower() not in NOISE_CLASSES}:
            recs = self.sites[k][site]
            recs[rec] = [p for p in recs[rec] if p not in gone]
            self.rec_order.pop((k, site, rec), None)
            if not recs[rec]:
                del recs[rec]
            if not recs:
                del self.sites[k][site]
        self.offered = []
        for i, (limit, clips) in enumerate(self.pools):
            take: list[tuple] = []
            while len(take) < limit:
                if not self.pool_order[i]:
                    # A new round starts within this pass: clips already taken go to its end.
                    taken = {c[3] for c in take}
                    order = [c for c in clips if c[3] not in taken]
                    self.rng.shuffle(order)
                    self.pool_order[i] = order + take
                n = limit - len(take)
                take = take + self.pool_order[i][:n]
                self.pool_order[i] = self.pool_order[i][n:]
            self.offered += take
        self._add(self.groups, self.sites, self.offered)

    def _new_round(self, paths: list[str], taken: list[str]) -> list[str]:
        """All files in a new random order, those already taken in this pass at the end."""
        done = set(taken)
        order = [p for p in paths if p not in done]
        self.rng.shuffle(order)
        return order + taken

    def _cap(self, k: str) -> int:
        return len(self.groups[k]) if k.lower() in NOISE_CLASSES else self.cap

    def _field_plan(self, k: str) -> int:
        """How many field clips class ``k`` takes per pass (deterministic, for ``len``)."""
        recs = [r for site in self.sites.get(k, {}).values() for r in site.values()]
        if not recs:
            return 0
        eligible = sum(min(self.per_recording, len(r)) for r in recs)
        target = int(self.field_share * self.cap)
        target = max(target, self.cap - len(self.groups[k]))  # field fills what focal cannot
        return min(eligible, target, self.cap)

    def _floored(self, k: str, n: int) -> int:
        """Draws of class ``k`` after the floor, given ``n`` drawn files."""
        if not self.floor or n >= self.floor or k.lower() in NOISE_CLASSES:
            return n
        return min(self.floor, FLOOR_MAX_REPEAT * n)

    def __len__(self) -> int:
        """Draws of the coming pass (with rotating pools, passes differ slightly)."""
        total = 0
        for k, paths in self.groups.items():
            n_field = self._field_plan(k)
            total += self._floored(k, n_field + min(len(paths), self._cap(k) - n_field))
        return total

    def _draw_field(self, k: str, n: int) -> list[str]:
        if n <= 0:
            return []
        site_names = list(self.sites[k])
        self.rng.shuffle(site_names)
        cursors = []
        for site in site_names:
            recs = sorted(self.sites[k][site])
            start = self.rec_start.get((k, site), 0) % len(recs)
            self.rec_start[(k, site)] = start + 1  # the next pass starts at another recording
            cursors.append([recs[(start + i) % len(recs)] for i in range(len(recs))])
        used: dict[tuple[str, str], list[str]] = {}
        take: list[str] = []
        while len(take) < n:
            progressed = False
            for site, recs in zip(site_names, cursors, strict=True):
                while recs:
                    rec = recs[0]
                    key = (site, rec)
                    clips = self.sites[k][site][rec]
                    drawn = used.setdefault(key, [])
                    if len(drawn) >= min(self.per_recording, len(clips)):
                        recs.pop(0)
                        continue
                    order_key = (k, site, rec)
                    if not self.rec_order.get(order_key):
                        self.rec_order[order_key] = self._new_round(clips, drawn)[::-1]  # taken from its end
                    take.append(self.rec_order[order_key].pop())
                    drawn.append(take[-1])
                    recs.append(recs.pop(0))  # next recording of this site on the next round
                    progressed = True
                    break
                if len(take) >= n:
                    break
            if not progressed:
                break
        return take

    def next_pass(self) -> list[str]:
        out: list[str] = []
        for k, paths in self.groups.items():
            n_field = self._field_plan(k)
            drawn = self._draw_field(k, n_field)
            quota = self._cap(k) - n_field
            if len(paths) <= quota:
                drawn.extend(paths)
            else:
                take: list[str] = []
                while len(take) < quota:
                    if not self.order[k]:
                        self.order[k] = self._new_round(paths, take)
                    n = quota - len(take)
                    take.extend(self.order[k][:n])
                    self.order[k] = self.order[k][n:]
                drawn.extend(take)
            extra = self._floored(k, len(drawn)) - len(drawn)
            while extra > 0:  # repeats: whole shuffled rounds of the drawn files, the last one partial
                again = list(drawn)
                self.rng.shuffle(again)
                out.extend(again[:extra])
                extra -= len(again[:extra])
            out.extend(drawn)
        self.rng.shuffle(out)
        if self.pools:
            self._rotate()
        return out


def chunk_layout(
    sample_shape: tuple[int, ...], num_classes: int, embedding_dim: int = 0, aux_dim: int = 0, stretches: int = 0
):
    """Shape and dtype of each element of a chunk: sample, label and, with teacher embeddings,
    the float16 embedding and its valid flag, and with auxiliary targets, those and their two
    valid flags (the worker's tuple).

    With several input lengths, ``sample_shape`` is that of the longest and ``stretches`` its number of
    stretches: the label, the embedding and its flag have one row per stretch, and the index of the
    length follows as the last element."""
    rows = (stretches,) if stretches else ()
    layout = [(tuple(sample_shape), "float32"), ((*rows, num_classes), "float32")]
    if embedding_dim:
        layout += [((*rows, embedding_dim), "float16"), (rows, "float32")]
    if aux_dim:
        layout += [((aux_dim,), "float32"), ((2,), "float32")]
    if stretches:
        layout.append(((), "int32"))
    return layout


def gather(columns: list[np.ndarray], cells, lengths=None) -> list[np.ndarray]:
    """Copies of a batch's cells, one array per column.

    With several input lengths (``worker_cfg["lengths"]``) the batch has one of them; the arrays are cut to its samples
    and stretches, and the column with its index is left out.
    """
    index = np.asarray(cells)
    if not lengths:
        return [column[index] for column in columns]
    _seconds, samples, stretches = lengths[int(columns[-1][index[0]])]
    x, *rest = columns[:-1]
    per_stretch, per_chunk = rest[:3], rest[3:]
    return [
        x[index, :samples],
        *(column[index, : len(stretches)] for column in per_stretch),
        *(column[index] for column in per_chunk),
    ]


class LengthPlan:
    """The input length of every batch, and the length each file is drawn at.

    Batch lengths are drawn at random with the shares, ahead of time. A file is drawn for the first batch that still
    lacks chunks. When it is too short, the worker takes another length for it, drawn with the shares among those the
    file holds, the chunk joins a later batch of that length, and the next file takes the open place. So every file of
    a pass is trained once, whatever its length, and the class balance of the pass stays as drawn. What the class
    balance cannot give is a long input from a class that only has short recordings.

    Args:
        shares: Share of the batches per length.
        batch_size: Chunks per batch.
        ahead: Batches planned ahead. At most as many chunks again wait for batches that are not planned yet.
        rng: Random generator of the batch lengths.
    """

    def __init__(self, shares: list[float], batch_size: int, ahead: int, rng: random.Random):
        self.shares = list(shares)
        self.batch_size = int(batch_size)
        self.ahead = max(1, int(ahead))
        self.rng = rng
        self.batches: deque[int] = deque()
        self.ready: list[list[int]] = [[] for _ in shares]  # cells of the chunks, per length
        self.pending = [0] * len(shares)  # chunks on their way, per length
        # Since the start of the pass: chunks per length, files drawn at another length, files replaced or left out.
        self.drawn = [0] * len(shares)
        self.moved = self.replaced = self.dropped = self.dry = 0
        self._fallback_rng = random.Random(rng.getrandbits(64))
        while len(self.batches) < self.ahead:
            self._plan()

    def _plan(self) -> None:
        self.batches.append(self.rng.choices(range(len(self.shares)), weights=self.shares)[0])

    def _waiting(self) -> int:
        """Chunks beyond the places of the planned batches."""
        places = [self.batches.count(k) * self.batch_size for k in range(len(self.shares))]
        return sum(max(0, len(self.ready[k]) + self.pending[k] - n) for k, n in enumerate(places))

    def order(self) -> list[int] | None:
        """The lengths to try for the next file, or ``None`` when every planned batch is covered."""
        have = [len(cells) + n for cells, n in zip(self.ready, self.pending, strict=True)]
        for want in self.batches:
            have[want] -= self.batch_size
            if have[want] < 0:
                break
        else:
            return None
        # Exponential waiting times sort the other lengths as a weighted draw without replacement would.
        times = {k: self._fallback_rng.expovariate(s) for k, s in enumerate(self.shares) if k != want}
        return [want, *sorted(times, key=times.get)]

    def submitted(self, k: int, chunks: int) -> None:
        self.pending[k] += chunks

    def arrived(self, wanted: int, used: int | None, chunks: int, cells: list[int]) -> bool:
        """Book a file's result. ``False`` when it cannot be used: too short, or too many chunks wait already."""
        self.pending[wanted] -= chunks
        if used is None or (cells and used != wanted and self._waiting() >= self.ahead * self.batch_size):
            return False
        self.ready[used].extend(cells)
        self.drawn[used] += len(cells)
        self.moved += used != wanted
        return True

    def buffered(self) -> int:
        return sum(len(cells) for cells in self.ready)

    def next_batch(self) -> list[int] | None:
        """The cells of the next batch, or ``None`` while it lacks chunks."""
        cells = self.ready[self.batches[0]]
        if len(cells) < self.batch_size:
            return None
        self._fallback_rng.shuffle(cells)
        batch = cells[-self.batch_size :]
        del cells[-self.batch_size :]
        self.batches.popleft()
        self._plan()
        return batch

    def end_pass(self, seconds: list[float]) -> str:
        """A line on the pass that ends; starts the counts of the next one.

        Raises:
            ValueError: Several passes in a row held no recording long enough for the next batch.
        """
        k = self.batches[0]
        self.dry = self.dry + 1 if not self.drawn[k] and len(self.ready[k]) < self.batch_size else 0
        if self.dry >= _MAX_DRY_PASSES:
            raise ValueError(f"no training recording is long enough for an input length of {seconds[k]:g} s")
        total = max(1, sum(self.drawn))
        shares = ", ".join(f"{s:g} s {n / total:.3f}" for s, n in zip(seconds, self.drawn, strict=True))
        line = (
            f"{total} chunks: {shares}; {self.moved} files too short for the length they were drawn "
            f"for, {self.replaced} replaced by another file of their class, {self.dropped} left out"
        )
        self.drawn = [0] * len(self.shares)
        self.moved = self.replaced = self.dropped = 0
        return line


def inflight_cap(batch_size: int, num_workers: int, reservoir_high: int, max_chunks_per_file: int) -> int:
    """Most files the stream keeps in flight, whatever the tuner asks for."""
    return max(32, batch_size * 2, num_workers * 4, (reservoir_high // max(1, max_chunks_per_file)) * 2)


def arena_size(
    batch_size: int, num_workers: int, reservoir_high: int, max_chunks_per_file: int, batches_ahead: int
) -> int:
    """Cells enough for a full reservoir, every file in flight and every batch not yet returned."""
    in_flight = inflight_cap(batch_size, num_workers, reservoir_high, max_chunks_per_file) * max_chunks_per_file
    return reservoir_high + in_flight + (batches_ahead + 1) * batch_size + max_chunks_per_file


class CellPool:
    """The arena's free cells."""

    def __init__(self, n_cells: int):
        self.free = list(range(n_cells))

    def __len__(self) -> int:
        return len(self.free)

    def take(self, k: int) -> list[int]:
        out = self.free[len(self.free) - k :]
        del self.free[len(self.free) - k :]
        return out

    def give(self, cells) -> None:
        self.free.extend(int(c) for c in cells)


def sample_stream(
    file_paths: list[str],
    worker_cfg: dict,
    num_workers: int,
    *,
    cells: CellPool,
    batch_size: int,
    reservoir_high: int,
    reservoir_low: int,
    max_inflight_files: int,
    file_task_timeout_s: float,
    class_cap: int = 0,
    class_floor: int = 0,
    field: dict[str, tuple[str, str]] | None = None,
    field_share: float = 0.5,
    per_recording: int = 2,
    set_cap: int = 0,
    empty_cap: int = 0,
    length_shares: list[float] | None = None,
    inflight: Callable[[], int] | None = None,
    report: Callable[[str, Any], None] | None = None,
    reclaim: Callable[[], None] | None = None,
    seed: int | None = None,
    skip_files: int = 0,
) -> Iterator[int]:
    """Infinite stream of arena cells holding training chunks, shuffled through a reservoir.

    Each pass covers ``file_paths`` once, or a class-capped draw of them (``class_cap``, see
    ``ClassCappedPasses``). Workers (or, without workers, this process) write each file's
    chunks into cells taken from ``cells``; ``class_floor`` sets the capped draw's per-class floor; the consumer gives a cell back once it has read it.
    ``reclaim`` is called whenever the stream waits, to collect cells given back from elsewhere;
    ``inflight`` returns the current cap on files in flight (tuned online by the trainer);
    ``report`` receives loader events: ``failed_files`` and ``stalled_files``, each ``(count so far, last paths)``.

    A file that gives no chunk is left out of its pass. A file that keeps a worker longer than ``file_task_timeout_s``
    is too; the pool is then replaced and the other files in flight are sent again.

    The files of every pass and their order follow from ``seed`` alone, whatever the workers' speed. ``skip_files``
    starts the stream that many files later, so a resumed run goes on with the files it has not drawn yet.

    Raises:
        RuntimeError: More than ``MAX_FAILED_SHARE`` of the files of a pass failed.
        ValueError: No files.

    With ``length_shares`` (one share per entry of ``worker_cfg["lengths"]``) every ``batch_size`` cells in a row
    hold chunks of one length, see ``LengthPlan``.
    """
    max_chunks_per_file = int(worker_cfg["max_chunks_per_file"])
    if not file_paths:
        raise ValueError("no files to load")
    draw = random.Random(random.getrandbits(64) if seed is None else seed)
    capped = (
        ClassCappedPasses(
            file_paths,
            class_cap,
            rng=draw,
            field=field,
            field_share=field_share,
            per_recording=per_recording,
            floor=class_floor,
            set_cap=set_cap,
            empty_cap=empty_cap,
        )
        if class_cap > 0
        else None
    )
    report = report or (lambda key, value: None)
    reclaim = reclaim or (lambda: None)
    cap = inflight_cap(batch_size, num_workers, reservoir_high, max_chunks_per_file)
    pool = None
    if num_workers > 0:
        pool = _create_worker_pool(num_workers, worker_cfg)
    else:
        _init_worker(worker_cfg)
    done: queue.SimpleQueue = queue.SimpleQueue()  # (job id, cells written) from the pool's result thread
    errors: deque = deque(maxlen=1)  # the last exception a worker raised
    failures: deque = deque(maxlen=3)  # the last files without a chunk
    n_failed = n_stalled = failed_in_pass = 0
    job_ids = count()
    plan = None
    if length_shares:
        plan = LengthPlan(
            length_shares, batch_size, reservoir_high // batch_size, random.Random(random.getrandbits(64))
        )
        of_class: dict[str, list[str]] = {}
        for p in file_paths:
            of_class.setdefault(p.split("/")[-2], []).append(p)

    def next_pass() -> list[str]:
        if capped is not None:
            return capped.next_pass()
        files = list(file_paths)
        draw.shuffle(files)
        return files

    def failed(path) -> None:
        """Count a file without a chunk; stop when too many of this pass are."""
        nonlocal n_failed, failed_in_pass
        n_failed += 1
        failed_in_pass += 1
        failures.append(str(path))
        report("failed_files", (n_failed, list(failures)))
        if failed_in_pass > MAX_FAILED_SHARE * pass_size:
            raise RuntimeError(
                f"{failed_in_pass} of the {pass_size} files of this pass gave no audio, more than {MAX_FAILED_SHARE:.0%}: "
                f"{', '.join(failures)}. Check the disk and the links, or remove the files."
                + (f" Last error in a worker: {errors[0]!r}" if errors else "")
            )

    def settle(path, tries, taken, order, result) -> None:
        """Book what a worker made of ``path`` in the length plan; queue another file when it was too short."""
        written, used = result
        if plan.arrived(order[0], used, len(taken), taken[:written]):
            cells.give(taken[written:])
            if not written:
                failed(path)
            return
        cells.give(taken)
        others = of_class[path.split("/")[-2]]
        if tries and len(others) > 1:
            plan.replaced += 1
            todo.append((random.choice(others), tries - 1))
        else:
            plan.dropped += 1

    shuffled = next_pass()
    while 0 < len(shuffled) <= skip_files:
        skip_files -= len(shuffled)
        shuffled = next_pass()

    try:
        while True:
            pass_size, failed_in_pass = len(shuffled), 0
            reservoir: list[int] = []
            todo = deque((path, _REPLACE_TRIES) for path in shuffled[skip_files:])
            skip_files = 0

            if pool is None:
                while todo:
                    order = plan.order() if plan else None
                    if plan and (order is None or plan.buffered() >= reservoir_low):
                        batch = plan.next_batch()
                        if batch is not None:
                            yield from batch
                            continue
                    path, tries = todo.popleft()
                    if len(cells) < max_chunks_per_file:
                        reclaim()
                    if len(cells) < max_chunks_per_file:
                        raise RuntimeError("Loader arena exhausted: give cells back after reading each batch")
                    taken = cells.take(max_chunks_per_file)
                    if plan:
                        plan.submitted(order[0], len(taken))
                        settle(path, tries, taken, order, _process_length_into(path, taken, order))
                        continue
                    written = _process_into(path, taken) or 0
                    if not written:
                        failed(path)
                    reservoir.extend(taken[:written])
                    cells.give(taken[written:])
                    if len(reservoir) >= reservoir_high:
                        random.shuffle(reservoir)
                        while len(reservoir) > reservoir_low:
                            yield reservoir.pop()
            else:
                pending: dict[int, tuple] = {}  # job id -> (path, cells, tries, lengths to try), oldest first
                started: dict[int, float] = {}  # when a job was first seen at a worker
                last_timeout_check = time.monotonic()

                while todo or pending:
                    reclaim()
                    current_inflight = inflight() if inflight is not None else max_inflight_files
                    current_inflight = max(32, min(current_inflight, cap))

                    while todo and len(pending) < current_inflight and len(cells) >= max_chunks_per_file:
                        order = plan.order() if plan else None
                        if plan and order is None:
                            break
                        path, tries = todo.popleft()
                        job = next(job_ids)
                        taken = cells.take(max_chunks_per_file)
                        pending[job] = (path, taken, tries, order)
                        if plan:
                            plan.submitted(order[0], len(taken))
                        pool.apply_async(
                            _process_length_into if plan else _process_into,
                            (path, taken, order) if plan else (path, taken),
                            callback=lambda n, job=job: done.put((job, n)),
                            error_callback=lambda e, job=job: (errors.append(e), done.put((job, None))),
                        )

                    made_progress = False
                    while True:
                        try:
                            job, written = done.get_nowait()
                        except queue.Empty:
                            break
                        entry = pending.pop(job, None)
                        if entry is None:
                            continue  # from a pool recycled after a timeout
                        started.pop(job, None)
                        path, taken, tries, order = entry
                        made_progress = True
                        if plan:
                            settle(path, tries, taken, order, written or (0, order[0]))
                            continue
                        written = written or 0
                        if not written:
                            failed(path)
                        reservoir.extend(taken[:written])
                        cells.give(taken[written:])

                    now = time.monotonic()
                    if file_task_timeout_s > 0 and now - last_timeout_check > _TIMEOUT_CHECK_S:
                        last_timeout_check = now
                        # The pool takes the jobs in order, so the oldest ones are at the workers; the others wait.
                        for job in islice(pending, num_workers):
                            started.setdefault(job, now)
                        stalled = [job for job, since in started.items() if now - since > file_task_timeout_s]
                        if stalled:
                            _terminate_worker_pool(pool)  # no worker writes into the arena after this
                            pool = _create_worker_pool(num_workers, worker_cfg)
                            for _path, taken, _tries, order in pending.values():
                                cells.give(taken)
                                if plan:
                                    plan.arrived(order[0], order[0], len(taken), [])
                            lost = [pending.pop(job)[0] for job in stalled]
                            todo.extendleft([(path, tries) for path, _, tries, _ in pending.values()][::-1])
                            pending.clear()
                            started.clear()
                            n_stalled += len(lost)
                            report("stalled_files", (n_stalled, lost))
                            for path in lost:
                                failed(path)
                            continue

                    if plan and (plan.buffered() >= reservoir_low or not made_progress):
                        batch = plan.next_batch()
                        if batch is not None:
                            yield from batch
                            made_progress = True
                    elif len(reservoir) >= reservoir_high:
                        random.shuffle(reservoir)
                        while len(reservoir) > reservoir_low:
                            yield reservoir.pop()
                            made_progress = True
                    elif reservoir and not made_progress:
                        yield reservoir.pop()
                        made_progress = True

                    if not made_progress:
                        if pending:  # wait for a result, then put it back for the loop above
                            with contextlib.suppress(queue.Empty):
                                done.put(done.get(timeout=_POOL_POLL_INTERVAL_S))
                        else:  # every cell is out with the consumer
                            time.sleep(_POOL_POLL_INTERVAL_S)

            if plan:  # the chunks of incomplete batches stay for the next pass
                report("input_lengths", plan.end_pass([seconds for seconds, *_ in worker_cfg["lengths"]]))

            # Drain remaining samples at end of epoch
            if reservoir:
                random.shuffle(reservoir)
                while reservoir:
                    yield reservoir.pop()
            shuffled = next_pass()
    finally:
        _terminate_worker_pool(pool)


class _Stop(Exception):
    """The trainer closed the feeder."""


def _feeder_main(stream_kwargs, seed, arena, batches_ahead, free_conn, ready_conn, inflight_value) -> None:
    """Feeder process: send the trainer batches of arena cells, at most ``batches_ahead`` unreturned.

    Exits when the trainer closes its end of ``free_conn`` (or dies). Any error is sent to the
    trainer, which raises it.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is the trainer's; it stops the feeder
    # A closing screen or terminal hangs up the trainer, this process and the resource tracker
    # at once, and nobody would remove the arena; this process outlives the hang-up to do it.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # run the finally blocks: stop the pool
    random.seed(seed)
    np.random.seed(seed % 2**32)
    batch_size = int(stream_kwargs["batch_size"])
    cells = CellPool(arena[1])
    outstanding = 0
    orphaned = False

    def reclaim(block: bool = False) -> None:
        nonlocal outstanding
        while block or free_conn.poll():
            freed = free_conn.recv()  # EOFError: the trainer is gone without closing the feeder
            if freed is None:
                raise _Stop
            cells.give(freed)
            outstanding -= 1
            block = False

    worker_cfg = dict(stream_kwargs["worker_cfg"], arena=arena)
    stream = sample_stream(
        **dict(stream_kwargs, worker_cfg=worker_cfg),
        cells=cells,
        inflight=lambda: int(inflight_value.value),
        report=lambda key, value: ready_conn.send(("control", key, value)),
        reclaim=reclaim,
    )
    try:
        while True:
            while outstanding >= batches_ahead:
                reclaim(block=True)
            batch = [next(stream) for _ in range(batch_size)]
            ready_conn.send(("batch", batch))
            outstanding += 1
    except _Stop:
        pass
    except (EOFError, BrokenPipeError, ConnectionResetError):
        orphaned = True
    except SystemExit:
        raise
    except BaseException:
        with contextlib.suppress(OSError):
            ready_conn.send(("error", traceback.format_exc()))
        raise
    finally:
        stream.close()
        if orphaned:  # the trainer died and cannot remove the arena (Linux shared memory path)
            with contextlib.suppress(OSError):
                os.unlink(f"/dev/shm/{arena[0].lstrip('/')}")


class BatchFeeder:
    """Training-process end of the feeder: start it, receive its batches, stop it.

    The arena lives in shared memory created here. A batch arrives as a list of cells, is
    gathered into fresh arrays (one copy) and its cells go back to the feeder.
    """

    def __init__(
        self,
        stream_kwargs: dict,
        layout: list[tuple[tuple[int, ...], str]],
        seed: int,
        batches_ahead: int = _BATCHES_AHEAD,
    ):
        ctx = _pool_context()
        self._closed = False
        self._lengths = stream_kwargs["worker_cfg"].get("lengths")
        n_cells = arena_size(
            int(stream_kwargs["batch_size"]),
            int(stream_kwargs["num_workers"]),
            int(stream_kwargs["reservoir_high"]),
            int(stream_kwargs["worker_cfg"]["max_chunks_per_file"]),
            batches_ahead,
        )
        self.shm = shared_memory.SharedMemory(create=True, size=arena_bytes(n_cells, layout))
        self.columns = arena_columns(self.shm.buf, n_cells, layout)
        free_r, self.free = ctx.Pipe(duplex=False)
        self.ready, ready_w = ctx.Pipe(duplex=False)
        self.inflight = ctx.Value("i", int(stream_kwargs["max_inflight_files"]), lock=False)
        # Not a daemon: a daemon may not start the worker pool. close() (also run at exit,
        # before multiprocessing joins its children) stops it.
        self.proc = ctx.Process(
            target=_feeder_main,
            args=(
                stream_kwargs,
                seed,
                (self.shm.name, n_cells, layout),
                batches_ahead,
                free_r,
                ready_w,
                self.inflight,
            ),
            name="loader-feeder",
        )
        try:
            self.proc.start()
        except BaseException:
            self.close()
            raise
        free_r.close()  # only the feeder's copies remain: EOF reaches each side when the other exits
        ready_w.close()
        atexit.register(self.close)

    def next(self, control: dict | None = None) -> list[np.ndarray]:
        """The next batch's columns (copies); loader events go into ``control``."""
        if isinstance(control, dict):
            self.inflight.value = int(control.get("max_inflight_files", self.inflight.value))
        while True:
            try:
                message = self.ready.recv()
            except EOFError:
                raise RuntimeError(f"Loader feeder process exited (exit code {self.proc.exitcode})") from None
            kind = message[0]
            if kind == "batch":
                cells = message[1]
                batch = gather(self.columns, cells, self._lengths)
                # A dead feeder no longer reads its free list. The batch is already copied, so
                # deliver it; the next call reaches EOF and raises the "exited" error.
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.free.send(cells)
                return batch
            if kind == "control":
                if isinstance(control, dict):
                    control[message[1]] = message[2]
            elif kind == "error":
                raise RuntimeError(f"Loader feeder process failed:\n{message[1]}")

    def close(self) -> None:
        """Stop the feeder and its pool and release the shared memory. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        if getattr(self, "free", None) is not None:
            with contextlib.suppress(OSError):
                self.free.send(None)  # a stop, not a crash: the arena is ours to remove
        for conn in (getattr(self, "free", None), getattr(self, "ready", None)):
            if conn is not None:
                conn.close()
        proc = getattr(self, "proc", None)
        if proc is not None and proc.pid is not None:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()  # SIGTERM: the feeder unwinds and stops its pool
                proc.join(timeout=15)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        self.columns = []
        self.shm.close()
        with contextlib.suppress(FileNotFoundError):
            self.shm.unlink()
