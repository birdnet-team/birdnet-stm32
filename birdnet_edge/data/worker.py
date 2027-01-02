"""Per-file loading and preprocessing, run inside the loader's worker processes.

Kept free of TensorFlow on purpose. The worker pool uses the ``forkserver``
start method, whose server preloads only this module, so workers start from a
small single-threaded process instead of a fork of the TensorFlow trainer.
"""

import contextlib
import multiprocessing
import signal
import threading
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import soundfile as sf

from birdnet_edge.audio.activity import smart_crop, sort_by_activity
from birdnet_edge.audio.io import (
    chunk_start_samples,
    estimate_num_chunks,
    load_audio_window,
    peak_normalize,
    split_audio_into_chunks,
)
from birdnet_edge.data.aux_targets import AuxTargets
from birdnet_edge.data.teacher import MASKED, TeacherTargets, blend_targets, labeled_starts, stretch_labels

# ---------------------------------------------------------------------------
# Multiprocessing worker — module-level for pickling
# ---------------------------------------------------------------------------

_worker_cfg: dict = {}
_teacher: TeacherTargets | None = None
_aux: AuxTargets | None = None
_arena: list[np.ndarray] = []  # where _process_into writes chunks (see arena_columns)
_arena_shm: shared_memory.SharedMemory | None = None


def arena_columns(buf, n_cells: int, layout) -> list[np.ndarray]:
    """``[n_cells, *shape]`` arrays over ``buf``, one per chunk column, each 64-byte aligned.

    ``layout`` is a list of ``(shape, dtype)``, one per element of the tuples ``_process_file``
    returns: sample, label and, with teacher embeddings, the embedding and its valid flag, and with an
    auxiliary table, the location/date targets and their valid flags. Training on several input
    lengths appends the index of the length.
    """
    columns, offset = [], 0
    for shape, dtype in layout:
        columns.append(np.ndarray((n_cells, *shape), dtype=dtype, buffer=buf, offset=offset))
        offset += -(-columns[-1].nbytes // 64) * 64
    return columns


def arena_bytes(n_cells: int, layout) -> int:
    """Size of the buffer ``arena_columns`` lays out."""
    return sum(
        -(-(n_cells * int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize) // 64) * 64
        for shape, dtype in layout
    )


class InProcessWorker:
    """Runs the worker functions in this process, with the settings and the arena of one loader.

    The settings are module globals, as a pool's worker serves one loader. In one process, the training and the
    validation loader take turns and may run in two threads, so every call sets its own under a lock.
    """

    _lock = threading.Lock()

    def __init__(self, cfg: dict, arena: list[np.ndarray]):
        with self._lock:
            _init_worker(cfg)
            self._state = _worker_cfg, _teacher, _aux, arena

    def __call__(self, function, *args):
        """``function(*args)``, where ``function`` is :func:`_process_into` or :func:`_process_length_into`."""
        global _worker_cfg, _teacher, _aux, _arena  # noqa: PLW0603
        with self._lock:
            _worker_cfg, _teacher, _aux, _arena = self._state
            return function(*args)


# A recording may be this much shorter than an input length (rounding of cuts and resampling).
LENGTH_TOLERANCE_S = 0.001


def _process_length_into(path: str, cells: list[int], order: list[int]) -> tuple[int, int | None]:
    """:func:`_process_into` at the first input length of ``order`` that the recording holds.

    The chunks fill the first part of their cells, and the last column gets the index of the length.

    Returns:
        ``(cells written, index of the length)``; the index is ``None`` for a recording shorter than every length.
    """
    lengths = _worker_cfg["lengths"]
    try:
        duration = sf.info(path).duration
    except Exception:
        return 0, order[0]
    fits = [k for k in order if lengths[k][0] <= duration + LENGTH_TOLERANCE_S]
    if not fits:
        return 0, None
    result = _process_file(path, lengths[fits[0]]) or []
    for cell, item in zip(cells, result, strict=False):
        for column, value in zip(_arena, (*item, np.int32(fits[0])), strict=True):
            if column.ndim > 1:
                column[cell, : len(value)] = value
            else:
                column[cell] = value
    return min(len(result), len(cells)), fits[0]


def _process_into(path: str, cells: list[int]) -> int | None:
    """Process one file and write its chunks into the arena ``cells``, in order.

    Returns how many cells were written (at most ``len(cells)``), or ``None`` when the file
    yields nothing. Only that count crosses back to the loader, not the chunks.
    """
    result = _process_file(path)
    if not result:
        return None
    for cell, item in zip(cells, result, strict=False):
        for column, value in zip(_arena, item, strict=True):
            column[cell] = value
    return min(len(result), len(cells))


def _init_worker(cfg: dict) -> None:
    """Initializer called once per worker process.

    Ignores SIGINT so only the main process handles Ctrl+C, preventing
    ``BrokenPipeError`` when workers try to write after the pool is torn down.
    """
    # Only set signal handler in actual child processes (not the main thread
    # fallback used by num_workers=0).
    if threading.current_thread() is threading.main_thread():
        with contextlib.suppress(ValueError):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
    # One BLAS thread per worker: the pool provides the parallelism. Left at the
    # default, every worker starts a full OpenBLAS pool for the mel matrix
    # product, and 8 workers x 16 threads thrash a 16-core host.
    with contextlib.suppress(ImportError):
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    global _worker_cfg, _teacher, _aux, _arena, _arena_shm  # noqa: PLW0603
    _worker_cfg = cfg
    if "seed" in cfg:  # a pool's worker; the in-process loader keeps the process's own random state
        np.random.seed([cfg["seed"] >> 32, cfg["seed"] & 0xFFFFFFFF, *multiprocessing.current_process()._identity])
    arena = cfg.get("arena")  # (shared-memory name, cells, layout) from the feeder
    if arena is not None:
        name, n_cells, layout = arena
        _arena_shm = shared_memory.SharedMemory(name=name)
        _arena = arena_columns(_arena_shm.buf, n_cells, layout)
    # Memory-mapped, so every worker shares one copy through the page cache.
    cache = cfg.get("teacher_cache")
    embeddings = bool(cfg.get("teacher_embeddings", False))
    needed = cfg.get("teacher_weight", 0.0) > 0 or cfg.get("crop_policy") == "teacher" or embeddings
    _teacher = TeacherTargets(cache, cfg["classes"], embeddings=embeddings) if cache and needed else None
    _aux = AuxTargets(cfg["aux_table"]) if cfg.get("aux_table") else None


def _process_file(path: str, length: tuple[float, int, list[float]] | None = None):
    """Load and preprocess one audio file in a worker process.

    Returns a **list** of ``(sample, label)`` tuples (one per salient chunk),
    or ``None`` on failure / unknown class.  The number of chunks per file is
    controlled by ``max_chunks_per_file`` in the worker config.

    With ``teacher_embeddings`` set, each tuple is ``(sample, label, embedding,
    valid)``: the teacher's float16 embedding of the chunk's nearest window, and
    ``valid`` 1.0 when there is one (zeros and 0.0 when the recording is not
    cached or the window is non-finite). With ``aux_table`` set, two more
    elements follow: the recording's location/date targets (float32 [5]) and
    their valid flags (float32 [2]; see ``birdnet_edge.data.aux_targets``).

    ``length`` draws chunks of another length than the model's: seconds, samples and the start of
    every stretch the network scores separately (``birdnet_edge.models.any_length``). The label, the
    embedding and ``valid`` then have a leading axis over the stretches, each with the target of its
    own position. With several stretches and teacher scores, the file's label counts in one of them
    (``stretch_labels``), and a stretch without a teacher window is masked on the teacher's classes.
    A recording that is not in the cache keeps its label in every stretch.
    """
    cfg = _worker_cfg
    label_str = path.split("/")[-2]

    # --- label ---
    noise_labels = cfg["noise_labels"]
    class_to_idx = cfg["class_to_idx"]
    num_classes = cfg["num_classes"]

    labelled = None  # class index of the recording's label; None for noise
    if label_str.lower() in noise_labels:
        label = np.zeros(num_classes, dtype=np.float32)
    elif label_str in class_to_idx:
        label = np.zeros(num_classes, dtype=np.float32)
        labelled = class_to_idx[label_str]
        label[labelled] = 1.0
    else:
        return None  # unknown class

    # Per-file additions (see birdnet_edge.data.sidecar): more classes present, or
    # classes confirmed absent, which the teacher's soft target may then not raise.
    negatives = None
    extra = cfg.get("label_sidecar", {}).get(Path(path).stem)
    if extra:
        positives, absent = extra
        if positives:
            label[list(positives)] = 1.0
        if absent:
            label[list(absent)] = 0.0
            negatives = np.zeros(num_classes, dtype=bool)
            negatives[list(absent)] = True

    sr = cfg["sr"]
    cd = cfg["cd"]
    T = cfg["T"]
    stretches, stretch_s = [0.0], cd
    load_duration = cfg.get("load_duration", cfg.get("max_duration"))
    snr_threshold = cfg["snr_threshold"]
    random_offset = cfg["random_offset"]
    max_chunks = cfg["max_chunks_per_file"]
    candidate_chunks = cfg.get("candidate_chunks_per_file", min(8, max(4, max_chunks * 2)))
    if length is not None:
        model_cd = cd
        cd, T, stretches = length
        stretch_s = model_cd if len(stretches) > 1 else cd
        # A short input has as many candidates as a chunk; a long one reads no more audio than a chunk does.
        load_duration = min(cfg.get("max_duration") or np.inf, max(cd, min(cd, model_cd) * candidate_chunks))

    crop_policy = cfg.get("crop_policy", "energy")
    sample_id = Path(path).stem
    # A field clip with context: chunks are drawn on the part its human labels belong to (training only), so the
    # loaded window has to hold that part, at any chunk length and crop policy.
    part = _teacher.label_parts.get(sample_id) if _teacher is not None else None
    if part is not None:
        load_duration = cfg.get("max_duration")

    try:
        audio, window_offset_s = load_audio_window(
            path,
            sample_rate=sr,
            max_duration=load_duration,
            chunk_duration=cd,
            random_offset=random_offset,
            return_offset=True,
            around=None if part is None else part[0] + part[1] / 2,
        )
    except Exception:
        return None

    if audio.size == 0:
        return None

    available_chunks = estimate_num_chunks(audio.shape[0], sr, cd)
    # Each chunk's start (samples into the loaded window) is carried along so a
    # teacher target can be looked up for the exact stretch of audio it holds.
    if part is not None:
        starts = labeled_starts(audio.shape[0] / sr, cd, part[0] - window_offset_s, part[1], max_chunks)
        chunk_starts = [int(v * sr) for v in starts]
        audio_chunks = [np.pad(c, (0, T - c.shape[0])) for c in (audio[v : v + T] for v in chunk_starts)]
    elif crop_policy == "teacher":
        # Every half-overlapping chunk of the loaded window is a candidate; the
        # teacher, not energy, ranks them below.
        audio_chunks = list(split_audio_into_chunks(audio, sample_rate=sr, chunk_duration=cd, chunk_overlap=cd / 2))
        chunk_starts = [int(v) for v in chunk_start_samples(audio.shape[0], sr, cd, cd / 2)]
    elif available_chunks > candidate_chunks:
        audio_chunks, chunk_starts = smart_crop(audio, sr, cd, max_chunks=candidate_chunks, return_starts=True)
    else:
        audio_chunks = list(split_audio_into_chunks(audio, sample_rate=sr, chunk_duration=cd))
        chunk_starts = [int(v) for v in chunk_start_samples(audio.shape[0], sr, cd)]

    if len(audio_chunks) == 0:
        return None

    teacher_rank = (
        part is None
        and crop_policy == "teacher"
        and _teacher is not None
        and labelled is not None
        and bool(_teacher.mask[labelled])
        and sample_id in _teacher
    )
    if teacher_rank:
        # Rank candidates by the teacher's score for the labelled species, which needs
        # only each chunk's position. A chunk without a usable teacher score ranks last. Chunks with the same score (a short
        # segment inside one teacher window) are drawn at random, so every part of
        # the audio is trained.
        order = np.random.permutation(len(audio_chunks))

        def heard(i):
            start = window_offset_s + chunk_starts[i] / sr
            rows = [_teacher.lookup(sample_id, start + s, stretch_s) for s in stretches]
            return max(-1.0 if scores is None else float(scores[labelled]) for scores in rows)

        keep = sorted((int(i) for i in order), key=heard, reverse=True)[:max_chunks]
        audio_chunks = [audio_chunks[i] for i in keep]
        chunk_starts = [chunk_starts[i] for i in keep]

    start_of = {id(chunk): start for chunk, start in zip(audio_chunks, chunk_starts, strict=True)}

    # Most salient first: already in teacher order (and cut to max_chunks) under
    # the teacher policy, drawn at random on a clip's labeled part; otherwise by energy, which is also the teacher policy's
    # fallback for noise recordings, teacher-less classes and uncached files.
    pool = (
        list(audio_chunks)
        if teacher_rank or part is not None
        else (sort_by_activity(audio_chunks, threshold=snr_threshold) or audio_chunks)
    )
    if not pool:
        return None

    # Take up to max_chunks salient items
    selected = [(chunk, start_of[id(chunk)]) for chunk in pool[:max_chunks]]

    aux = _aux.lookup(sample_id) if _aux is not None else None
    blend = _teacher is not None and cfg.get("teacher_weight", 0.0) > 0
    embed = _teacher is not None and bool(cfg.get("teacher_embeddings", False))

    mask = None if not blend else _teacher.mask if negatives is None else _teacher.mask & ~negatives

    def labels(starts_s):
        """The target of ``stretch_s`` seconds from each of ``starts_s``."""
        if not blend:
            return [label] * len(starts_s)
        found = [_teacher.lookup_final(sample_id, s, stretch_s) for s in starts_s]
        hard = [label]
        if len(found) > 1:
            hard = stretch_labels(label, [None if final else teacher for teacher, final in found], mask)
        rows = []
        for (teacher, final), own in zip(found, hard, strict=True):
            if final:
                row = np.where(teacher < 0, np.float32(-1.0), np.clip(teacher, 0.0, 1.0)).astype(np.float32)
            elif teacher is not None:
                row = blend_targets(own, teacher, mask, cfg["teacher_weight"], cfg.get("teacher_background", False))
            elif len(found) > 1 and _teacher.index.get(sample_id, (0, 0))[1] > 0:
                row = np.where(mask, np.float32(MASKED), own)
            else:
                row = own
            rows.append(row)
        return rows

    def described(start_s, target):
        """The target, then the teacher embedding of its position and its flag if used."""
        if not embed:
            return (target,)
        vector = _teacher.embedding(sample_id, start_s, stretch_s)
        valid = np.float32(vector is not None)
        vector = np.zeros(_teacher.embedding_dim, np.float16) if vector is None else vector.astype(np.float16)
        return target, vector, valid

    results = []
    for item, start in selected:
        starts_s = [window_offset_s + start / sr + s for s in stretches]
        rows = [described(s, target) for s, target in zip(starts_s, labels(starts_s), strict=True)]
        columns = rows[0] if length is None else tuple(np.stack(column) for column in zip(*rows, strict=True))
        x = item[:T]
        if x.shape[0] < T:
            x = np.pad(x, (0, T - x.shape[0]))
        sample = peak_normalize(x)
        sample = np.expand_dims(sample, axis=-1).astype(np.float32)
        results.append((sample, *columns, *(aux or ())))

    return results if results else None
