"""Per-file loading and preprocessing, run inside the loader's worker processes.

Kept free of TensorFlow on purpose. The worker pool uses the ``forkserver``
start method, whose server preloads only this module, so workers start from a
small single-threaded process instead of a fork of the TensorFlow trainer.
"""

import contextlib
import signal
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

from birdnet_stm32.audio.activity import smart_crop, sort_by_activity
from birdnet_stm32.audio.augmentation import apply_spec_augment
from birdnet_stm32.audio.io import (
    chunk_start_samples,
    estimate_num_chunks,
    load_audio_window,
    peak_normalize,
    split_audio_into_chunks,
)
from birdnet_stm32.audio.spectrogram import get_spectrogram_from_audio
from birdnet_stm32.data.aux_targets import AuxTargets
from birdnet_stm32.data.teacher import TeacherTargets, blend_targets, labeled_starts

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
    auxiliary table, the location/date targets and their valid flags.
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


def set_arena(columns: list[np.ndarray]) -> None:
    """Point ``_process_into`` at ``columns`` (the in-process loader's own arena)."""
    global _arena  # noqa: PLW0603
    _arena = columns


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
    import threading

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


def _process_file(path: str):
    """Load and preprocess one audio file in a worker process.

    Returns a **list** of ``(sample, label)`` tuples (one per salient chunk),
    or ``None`` on failure / unknown class.  The number of chunks per file is
    controlled by ``max_chunks_per_file`` in the worker config.

    With ``teacher_embeddings`` set, each tuple is ``(sample, label, embedding,
    valid)``: the teacher's float16 embedding of the chunk's nearest window, and
    ``valid`` 1.0 when there is one (zeros and 0.0 when the recording is not
    cached or the window is non-finite). With ``aux_table`` set, two more
    elements follow: the recording's location/date targets (float32 [5]) and
    their valid flags (float32 [2]; see ``birdnet_stm32.data.aux_targets``).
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

    # Per-file additions (see birdnet_stm32.data.sidecar): more classes present, or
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
    fft_length = cfg["fft_length"]
    mel_bins = cfg["mel_bins"]
    spec_width = cfg["spec_width"]
    mag_scale = cfg["mag_scale"]
    compression = cfg.get("input_compression", "none")
    load_duration = cfg.get("load_duration", cfg.get("max_duration"))
    snr_threshold = cfg["snr_threshold"]
    random_offset = cfg["random_offset"]
    spec_augment = cfg["spec_augment"]
    freq_mask_max = cfg["freq_mask_max"]
    time_mask_max = cfg["time_mask_max"]
    audio_frontend = cfg["audio_frontend"]
    max_chunks = cfg["max_chunks_per_file"]
    candidate_chunks = cfg.get("candidate_chunks_per_file", min(8, max(4, max_chunks * 2)))

    try:
        audio, window_offset_s = load_audio_window(
            path,
            sample_rate=sr,
            max_duration=load_duration,
            chunk_duration=cd,
            random_offset=random_offset,
            return_offset=True,
        )
    except Exception:
        return None

    if audio.size == 0:
        return None

    crop_policy = cfg.get("crop_policy", "energy")
    sample_id = Path(path).stem
    # A field clip with context: chunks are drawn on the part its human labels belong to (training only).
    part = _teacher.label_parts.get(sample_id) if crop_policy == "teacher" and _teacher is not None else None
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
        # Rank candidates by the teacher's score for the labelled species *before*
        # computing any features: ranking needs only each chunk's position, and a
        # spectrogram for every half-overlapping candidate would multiply the
        # hybrid loader's STFT work by the candidate count. A chunk without a
        # usable teacher score ranks last. Chunks with the same score (a short
        # segment inside one teacher window) are drawn at random, so every part of
        # the audio is trained.
        order = np.random.permutation(len(audio_chunks))

        def heard(i):
            scores = _teacher.lookup(sample_id, window_offset_s + chunk_starts[i] / sr, cd)
            return -1.0 if scores is None else float(scores[labelled])

        keep = sorted((int(i) for i in order), key=heard, reverse=True)[:max_chunks]
        audio_chunks = [audio_chunks[i] for i in keep]
        chunk_starts = [chunk_starts[i] for i in keep]

    # --- Compute spectrograms / raw features for all chunks ---
    # Chunks are ranked on the uncompressed spectrogram whatever the model input
    # is, so input compression changes the representation and not which chunks
    # a file contributes.
    if audio_frontend == "librosa":
        pairs = [
            get_spectrogram_from_audio(
                chunk,
                sr,
                n_fft=fft_length,
                mel_bins=mel_bins,
                spec_width=spec_width,
                mag_scale=mag_scale,
                compression=compression,
                with_uncompressed=True,
            )
            for chunk in audio_chunks
        ]
    elif audio_frontend == "hybrid":
        pairs = [
            get_spectrogram_from_audio(
                chunk,
                sr,
                n_fft=fft_length,
                mel_bins=-1,
                spec_width=spec_width,
                compression=compression,
                with_uncompressed=True,
            )
            for chunk in audio_chunks
        ]
    elif audio_frontend == "raw":
        pairs = [(chunk, chunk) for chunk in audio_chunks]
    else:
        raise ValueError(f"Invalid audio frontend: {audio_frontend}")
    features = [ranked for _, ranked in pairs]
    model_input = {id(ranked): item for item, ranked in pairs}
    start_of = {id(ranked): start for (_, ranked), start in zip(pairs, chunk_starts, strict=True)}

    # Most salient first: already in teacher order (and cut to max_chunks) under
    # the teacher policy, drawn at random on a clip's labeled part; otherwise by energy, which is also the teacher policy's
    # fallback for noise recordings, teacher-less classes and uncached files.
    pool = (
        list(features)
        if teacher_rank or part is not None
        else (sort_by_activity(features, threshold=snr_threshold) or features)
    )
    if not pool:
        return None

    # Take up to max_chunks salient items
    selected = [(model_input[id(ranked)], start_of[id(ranked)]) for ranked in pool[:max_chunks]]

    aux = _aux.lookup(sample_id) if _aux is not None else None
    blend = _teacher is not None and cfg.get("teacher_weight", 0.0) > 0
    embed = _teacher is not None and bool(cfg.get("teacher_embeddings", False))
    results = []
    for item, start in selected:
        target = label
        if blend:
            teacher, final = _teacher.lookup_final(sample_id, window_offset_s + start / sr, cd)
            if final:
                target = np.where(teacher < 0, np.float32(-1.0), np.clip(teacher, 0.0, 1.0)).astype(np.float32)
            elif teacher is not None:
                mask = _teacher.mask if negatives is None else _teacher.mask & ~negatives
                target = blend_targets(
                    label, teacher, mask, cfg["teacher_weight"], cfg.get("teacher_background", False)
                )
        if embed:
            vector = _teacher.embedding(sample_id, window_offset_s + start / sr, cd)
            valid = np.float32(vector is not None)
            vector = np.zeros(_teacher.embedding_dim, np.float16) if vector is None else vector.astype(np.float16)
        if audio_frontend == "raw":
            x = item[:T]
            if x.shape[0] < T:
                x = np.pad(x, (0, T - x.shape[0]))
            sample = peak_normalize(x)
        else:
            sample = item

        if spec_augment and audio_frontend in ("librosa", "hybrid"):
            sample = apply_spec_augment(sample, freq_mask_max=freq_mask_max, time_mask_max=time_mask_max)

        sample = np.expand_dims(sample, axis=-1).astype(np.float32)
        item = (sample, target, vector, valid) if embed else (sample, target)
        results.append(item + aux if aux is not None else item)

    return results if results else None
