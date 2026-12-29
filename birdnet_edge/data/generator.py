"""Batch generator and tf.data.Dataset wrapper for training and validation.

Uses ``multiprocessing.Pool`` for true parallel audio loading and
preprocessing, bypassing the GIL so FLAC decode, resampling, smart-crop
and peak normalization run concurrently across CPU cores. A feeder
process runs the pool and assembles batches (``birdnet_edge.data.feeder``).

Long files yield multiple salient chunks per open, stored in a shuffled
in-memory reservoir to maximize I/O reuse and batch diversity.
"""

import random
from typing import Any

import numpy as np
import tensorflow as tf

from birdnet_edge.audio.augmentation import round_audio
from birdnet_edge.data.aux_targets import AUX_DIM
from birdnet_edge.data.feeder import (  # noqa: F401  (ClassCappedPasses is re-exported)
    BatchFeeder,
    CellPool,
    ClassCappedPasses,
    _create_worker_pool,
    _terminate_worker_pool,
    chunk_layout,
    gather,
    sample_stream,
)
from birdnet_edge.data.worker import _init_worker, _process_file, set_arena


def mixup_batch(
    samples: tf.Tensor,
    labels: tf.Tensor,
    alpha: float = 0.2,
    probability: float = 0.25,
    cooccurrence: tf.Tensor | None = None,
):
    """Multi-source mixup on a batch, in TensorFlow ops (runs inside tf.data, off the Python lock).

    Emulates several birds calling at once: ``floor(B * probability)`` random samples of the batch
    are each replaced by a blend of themselves and 1 or 2 random partners (even odds), with gains
    from a Dirichlet(``alpha``) distribution (normalized Gamma draws), and their labels become the
    element-wise max over the sources so every contributing species stays a target. Every blend
    reads the original batch.

    With ``cooccurrence`` (float ``[C, C]``, 1 where two classes can occur together, e.g. share a
    geomodel region; non-bird classes with everything) the partners are drawn only among the batch
    samples whose primary class (the label argmax) can co-occur with the sample's own; samples
    without a positive label pair with anything. A sample always qualifies as its own partner, so
    one with no plausible partner in the batch stays (nearly) unmixed.

    Labels may have an axis over the stretches of a sample, ``[B, stretches, C]``: the max is then taken per stretch.

    Returns:
        ``(samples, labels, mixed)``: ``mixed`` is a float32 ``[B]`` mask of the replaced samples
        (the teacher embedding of such a chunk no longer describes its audio).
    """
    b = tf.shape(samples)[0]
    if alpha <= 0 or probability <= 0:
        return samples, labels, tf.zeros([b], tf.float32)
    n = tf.cast(tf.floor(tf.cast(b, tf.float32) * probability), tf.int32)
    chosen = tf.random.shuffle(tf.range(b))[:n]
    mixed = tf.scatter_nd(chosen[:, None], tf.ones([n], tf.float32), [b])
    if cooccurrence is None:
        partners = tf.random.uniform([n, 2], maxval=b, dtype=tf.int32)
    else:
        present = labels if labels.shape.rank == 2 else tf.reduce_max(labels, axis=1)  # anywhere in the sample
        primary = tf.argmax(present, axis=1, output_type=tf.int32)
        labelled = tf.reduce_max(present, axis=1) > 0
        ok = tf.gather(tf.gather(cooccurrence, tf.gather(primary, chosen)), primary, axis=1) > 0  # [n, B]
        ok = ok | ~(tf.gather(labelled, chosen)[:, None] & labelled[None, :])
        partners = tf.random.categorical(tf.where(ok, 0.0, -1e9), 2, dtype=tf.int32)
    sources = tf.concat([chosen[:, None], partners], axis=1)  # [n, 3]
    third = tf.cast(tf.random.uniform([n]) < 0.5, tf.float32)
    active = tf.stack([tf.ones([n]), tf.ones([n]), third], axis=1)
    gains = tf.random.gamma([n, 3], alpha) * active + 1e-12 * active
    gains = gains / tf.reduce_sum(gains, axis=1, keepdims=True)
    extra = tf.ones([tf.rank(samples) - 1], tf.int32)
    blend = tf.reduce_sum(tf.reshape(gains, tf.concat([[n, 3], extra], 0)) * tf.gather(samples, sources), axis=1)
    gathered = tf.gather(labels, sources)
    active = active[:, :, None] if labels.shape.rank == 2 else active[:, :, None, None]
    merged = tf.reduce_max(gathered * active, axis=1)
    # A class one source does not know (target -1) stays unknown in the mix unless another source has it present.
    unknown = tf.reduce_any((gathered < 0) & (active > 0), axis=1)
    merged = tf.where(unknown & (merged < 0.5), -1.0, merged)
    return (
        tf.tensor_scatter_nd_update(samples, chosen[:, None], blend),
        tf.tensor_scatter_nd_update(labels, chosen[:, None], merged),
        mixed,
    )


def estimate_samples_per_epoch(n_files: int, max_chunks_per_file: int = 1) -> int:
    """Estimate the number of samples produced per full pass over the files.

    Short files produce 1 chunk, longer files up to ``max_chunks_per_file``.
    On average we estimate ``(1 + max_chunks_per_file) / 2`` samples per file.
    """
    avg = (1 + max_chunks_per_file) / 2.0
    return max(1, int(n_files * avg))


# Default reservoir capacity — number of ready samples to buffer.
_DEFAULT_BUFFER_MB = 128.0
_MAX_RESERVOIR_SAMPLES = 1024


def _estimate_sample_bytes(sample_shape: tuple[int, ...], num_classes: int) -> int:
    """Estimate bytes per buffered sample, including labels."""
    sample_elems = int(np.prod(sample_shape, dtype=np.int64))
    return (sample_elems + int(num_classes)) * np.dtype(np.float32).itemsize


def _compute_reservoir_limits(
    sample_shape: tuple[int, ...],
    num_classes: int,
    batch_size: int,
    loader_buffer_mb: float,
) -> tuple[int, int]:
    """Derive memory-aware reservoir high/low watermarks.

    The target buffer is expressed in megabytes, then converted to a bounded
    number of ready samples based on the actual tensor size for the chosen
    frontend.
    """
    sample_bytes = max(1, _estimate_sample_bytes(sample_shape, num_classes))
    min_high = max(batch_size * 4, 32)
    target_bytes = int(max(loader_buffer_mb, 1.0) * 1024 * 1024)
    high = max(min_high, min(_MAX_RESERVOIR_SAMPLES, target_bytes // sample_bytes))
    low = max(batch_size * 2, high // 3)
    if low >= high:
        low = max(batch_size, high - batch_size)
    return int(high), int(low)


def _worker_config(
    classes: list[str],
    max_chunks_per_file: int,
    **kwargs: Any,
) -> tuple[dict, tuple[int, ...]]:
    """The per-file processing a loader worker runs, and the shape of one sample.

    Returns:
        ``(worker_cfg, sample_shape)``: the picklable config handed to every
        worker (see ``birdnet_edge.data.worker``) and one sample's shape.
    """
    sr = kwargs.get("sample_rate", 24000)
    cd = kwargs.get("chunk_duration", 3)
    chunk_len = int(sr * cd)
    max_duration = kwargs.get("max_duration", 60)
    snr_threshold = kwargs.get("snr_threshold", 0.5)
    random_offset = kwargs.get("random_offset", False)
    crop_policy = kwargs.get("crop_policy", "energy")
    teacher_cache = kwargs.get("teacher_cache")
    teacher_weight = float(kwargs.get("teacher_weight", 0.0))
    teacher_embeddings = bool(kwargs.get("teacher_embeddings", False))
    if teacher_embeddings and not teacher_cache:
        raise ValueError("teacher_embeddings needs a teacher_cache")
    candidate_chunks_per_file = int(kwargs.get("candidate_chunks_per_file", min(8, max(4, max_chunks_per_file * 2))))
    if random_offset:
        load_duration = max(cd, cd * candidate_chunks_per_file)
        if max_duration:
            load_duration = min(max_duration, load_duration)
    else:
        load_duration = max_duration

    num_classes = len(classes)

    sample_shape = (chunk_len, 1)

    # Worker config (picklable dict — no closures)
    worker_cfg = {
        "sr": sr,
        "cd": cd,
        "T": chunk_len,
        "max_duration": max_duration,
        "snr_threshold": snr_threshold,
        "random_offset": random_offset,
        "noise_labels": ("noise", "silence", "background", "other"),
        "class_to_idx": {c: i for i, c in enumerate(classes)},
        "num_classes": num_classes,
        "max_chunks_per_file": max_chunks_per_file,
        "candidate_chunks_per_file": candidate_chunks_per_file,
        "load_duration": load_duration,
        "crop_policy": crop_policy,
        "classes": list(classes),
        "teacher_cache": str(teacher_cache) if teacher_cache else None,
        "teacher_weight": teacher_weight,
        "teacher_background": bool(kwargs.get("teacher_background", False)),
        "teacher_embeddings": teacher_embeddings,
        "label_sidecar": kwargs.get("label_sidecar") or {},
        "aux_table": str(kwargs["aux_table"]) if kwargs.get("aux_table") else None,
        # Several input lengths: (seconds, samples, stretch starts) each, instead of the one above.
        "lengths": [(p.seconds, p.samples, p.starts) for p in kwargs.get("input_lengths") or []],
    }

    return worker_cfg, sample_shape


def sample_chunks(
    file_paths: list[str],
    classes: list[str],
    num_workers: int = 8,
    max_chunks_per_file: int = 1,
    **kwargs: Any,
) -> list[tuple[np.ndarray, ...]]:
    """Process each file once, exactly as a training loader would, and return the chunks.

    A finite draw with the loader's own worker processing (crop policy, teacher
    targets and embeddings) but no ``tf.data``, reservoir or mixup: for
    one-off statistics such as fitting a training-only head before training.
    A second ``tf.data`` iterator over the infinite training loader would have to
    be torn down mid-stream, and tearing down its worker pool can hang.

    Returns:
        The worker's tuples, in file order; files that fail to load are skipped.
    """
    worker_cfg, _ = _worker_config(classes, max_chunks_per_file, **kwargs)
    if num_workers <= 0:
        _init_worker(worker_cfg)
        results = [_process_file(path) for path in file_paths]
    else:
        pool = _create_worker_pool(num_workers, worker_cfg)
        try:
            results = pool.map(_process_file, list(file_paths), chunksize=16)
        finally:
            _terminate_worker_pool(pool)
    return [item for result in results if result for item in result]


def load_dataset(
    file_paths: list[str],
    classes: list[str],
    batch_size: int = 32,
    num_workers: int = 8,
    max_chunks_per_file: int = 1,
    **kwargs: Any,
) -> tf.data.Dataset:
    """Build a high-throughput tf.data pipeline with multiprocessing workers.

    Uses ``multiprocessing.Pool`` so FLAC decode, resampling, smart-crop
    and peak normalization run in **separate processes**, bypassing the
    GIL entirely.

    When ``max_chunks_per_file > 1``, each file open extracts up to that many
    salient chunks, which are buffered in a shuffled in-memory reservoir.
    This dramatically reduces redundant I/O for long recordings (e.g. a 60 s
    file decoded once yields 3 usable chunks instead of 1).

    Args:
        file_paths: Audio file paths.
        classes: Ordered class names.
        batch_size: Batch size.
        num_workers: Number of worker processes (0 = single-process fallback).
        max_chunks_per_file: Max salient chunks to extract per file open.
        **kwargs: Forwarded to loading logic (sample_rate, chunk_duration, etc.).

    Returns:
        Infinite tf.data.Dataset of (inputs, labels) with prefetching. With
        ``teacher_embeddings=True`` (needs a ``teacher_cache`` holding
        ``emb.npy``) the labels are ``(labels, teacher_embedding, valid)``:
        float32 ``[B, D]`` embeddings and a float32 ``[B]`` flag that is 0 for
        chunks with no usable teacher window and for chunks mixup mixed, whose
        audio the cached embedding no longer describes. With ``aux_table`` (a
        folder built by ``birdnet_edge.data.aux_targets``; needs
        ``teacher_embeddings``) the labels are ``(labels, teacher_embedding,
        valid, aux, aux_valid)``: float32 ``[B, 5]`` location/date targets and
        ``[B, 2]`` flags (location known, date known), zeroed for mixed chunks.

        ``input_lengths`` (a list of ``birdnet_edge.training.input_lengths.InputLength``) draws one of them for
        every batch: the inputs are ``[B, samples, 1]``, and the labels have one row per stretch of every chunk,
        ``[B * stretches, C]`` and so on. ``audio_rounding`` holds the arguments of
        ``birdnet_edge.audio.augmentation.round_audio``.

        ``seed`` fixes the files of every pass and their order (default: drawn from ``random``). A run that resumes
        after ``start_batch`` batches goes on with the files it has not drawn yet.
    """
    worker_cfg, sample_shape = _worker_config(classes, max_chunks_per_file, **kwargs)
    input_lengths = kwargs.get("input_lengths") or []
    cd = worker_cfg["cd"]
    num_classes = worker_cfg["num_classes"]
    teacher_embeddings = worker_cfg["teacher_embeddings"]
    aux = bool(worker_cfg["aux_table"])
    if aux and not teacher_embeddings:
        raise ValueError("aux_table needs teacher_embeddings (the auxiliary head trains in the embedding wrapper)")
    aux_dim = AUX_DIM if aux else 0
    embedding_dim = 0
    if teacher_embeddings:
        embedding_dim = int(np.load(f"{worker_cfg['teacher_cache']}/emb.npy", mmap_mode="r").shape[1])
    mixup_alpha = kwargs.get("mixup_alpha", 0.2)
    mixup_probability = kwargs.get("mixup_probability", 0.25)
    mixup_cooccurrence = kwargs.get("mixup_cooccurrence")
    if mixup_cooccurrence is not None:
        cooc = np.asarray(mixup_cooccurrence, np.float32)
        if cooc.shape != (num_classes, num_classes):
            raise ValueError(f"mixup co-occurrence matrix {cooc.shape} does not match {num_classes} classes")
        mixup_cooccurrence = tf.constant(cooc)
    # Keep prefetch bounded to avoid RAM spikes with large raw batches.
    prefetch_batches = int(kwargs.get("prefetch_batches", 2))
    loader_buffer_mb = float(kwargs.get("loader_buffer_mb", _DEFAULT_BUFFER_MB))
    # Bound in-flight multiprocessing tasks so result queues cannot grow
    # unbounded during long epochs.
    max_inflight_files = int(kwargs.get("max_inflight_files", max(256, num_workers * 64)))
    loader_control = kwargs.get("loader_control")
    file_task_timeout_s = float(kwargs.get("file_task_timeout_s", max(120.0, cd * 10.0)))

    mean_shape = (int(sum(p.share * p.samples for p in input_lengths)), 1) if input_lengths else sample_shape
    reservoir_high, reservoir_low = _compute_reservoir_limits(
        sample_shape=mean_shape,
        num_classes=num_classes,
        batch_size=batch_size,
        loader_buffer_mb=loader_buffer_mb,
    )

    stream_kwargs = dict(
        file_paths=list(file_paths),
        worker_cfg=worker_cfg,
        num_workers=num_workers,
        batch_size=batch_size,
        reservoir_high=reservoir_high,
        reservoir_low=reservoir_low,
        max_inflight_files=max_inflight_files,
        file_task_timeout_s=file_task_timeout_s,
        # Per-epoch class cap (train --class_cap_per_epoch): a balanced draw without repetition.
        class_cap=int(kwargs.get("class_cap_per_epoch", 0) or 0),
        class_floor=int(kwargs.get("class_floor_per_epoch", 0) or 0),
        field=kwargs.get("field_table"),
        field_share=float(kwargs.get("field_share", 0.5)),
        per_recording=int(kwargs.get("field_per_recording", 2)),
        set_cap=int(kwargs.get("field_set_cap", 0) or 0),
        empty_cap=int(kwargs.get("field_empty_cap", 0) or 0),
        length_shares=[p.share for p in input_lengths] or None,
    )
    stretches = max((len(p.starts) for p in input_lengths), default=0)
    if input_lengths:
        sample_shape = (max(p.samples for p in input_lengths), 1)
    layout = chunk_layout(sample_shape, num_classes, embedding_dim, aux_dim, stretches)

    seed = kwargs.get("seed")
    start_batch = int(kwargs.get("start_batch", 0))
    # Files that so many batches took: exact with one chunk per file, otherwise as estimate_samples_per_epoch counts.
    skip_files = int(start_batch * batch_size / estimate_samples_per_epoch(1000, max_chunks_per_file) * 1000)

    def _report(key, value):
        if isinstance(loader_control, dict):
            loader_control[key] = value

    def _batched():
        """Whole batches, built off the training process's Python thread when there are workers.

        With workers, a feeder process (``birdnet_edge.data.feeder``) runs the pool and the
        reservoir, workers write chunks into shared memory, and this only gathers each batch's
        chunks. Without, the same stream runs here, serially, over a local arena. A partial batch
        carries over to the next pass, as ``batch(drop_remainder=True)`` on an infinite sample
        stream would.
        """
        stream_seed = random.getrandbits(63) if seed is None else int(seed)
        stream_kwargs.update(seed=stream_seed, skip_files=skip_files)
        if num_workers > 0:
            # The rest of the feeder's random draws (crops, lengths) must not repeat those from before a resume.
            feeder = BatchFeeder(
                stream_kwargs, layout, seed=random.Random(f"{stream_seed} {start_batch}").getrandbits(63)
            )
            try:
                while True:
                    yield _structure(feeder.next(loader_control))
            finally:
                feeder.close()
        else:
            n_cells = reservoir_high + 2 * batch_size + max_chunks_per_file  # every batch is given back at once
            if input_lengths:
                n_cells += reservoir_high  # chunks that wait for a batch of their length
            arena = [np.empty((n_cells, *shape), dtype) for shape, dtype in layout]
            cells = CellPool(n_cells)
            set_arena(arena)
            stream = sample_stream(**stream_kwargs, cells=cells, report=_report)
            try:
                while True:
                    index = [next(stream) for _ in range(batch_size)]
                    batch = gather(arena, index, worker_cfg["lengths"])
                    cells.give(index)
                    yield _structure(batch)
            finally:
                stream.close()

    def _structure(columns):
        if aux:
            x, y, emb, valid, aux_t, aux_v = columns
            return x, (y, emb.astype(np.float32), valid, aux_t, aux_v)
        if teacher_embeddings:
            x, y, emb, valid = columns
            return x, (y, emb.astype(np.float32), valid)
        return columns[0], columns[1]

    # With several input lengths, a batch has one of them, and one label row per stretch of every chunk.
    rows = (None,) if input_lengths else ()
    label_sig = tf.TensorSpec(shape=(batch_size, *rows, num_classes), dtype=tf.float32)
    if teacher_embeddings:
        label_sig = (
            label_sig,
            tf.TensorSpec(shape=(batch_size, *rows, embedding_dim), dtype=tf.float32),
            tf.TensorSpec(shape=(batch_size, *rows), dtype=tf.float32),
        )
    if aux:
        label_sig = label_sig + (
            tf.TensorSpec(shape=(batch_size, aux_dim), dtype=tf.float32),
            tf.TensorSpec(shape=(batch_size, 2), dtype=tf.float32),
        )
    samples = None if input_lengths else sample_shape[0]
    output_sig = (tf.TensorSpec(shape=(batch_size, samples, 1), dtype=tf.float32), label_sig)

    dataset = tf.data.Dataset.from_generator(_batched, output_signature=output_sig)

    # Mixup on batches
    if mixup_alpha > 0 and mixup_probability > 0:

        def _apply_batch_mixup(samples, labels):
            if aux:
                labels, emb, valid, aux_t, aux_v = labels
            elif teacher_embeddings:
                labels, emb, valid = labels
            mixed_s, mixed_l, mixed = mixup_batch(
                samples, labels, alpha=mixup_alpha, probability=mixup_probability, cooccurrence=mixup_cooccurrence
            )
            if not teacher_embeddings:
                return mixed_s, mixed_l
            # A mixed chunk no longer sounds like the window its embedding came from,
            # nor was it recorded at one place and date.
            out = (mixed_l, emb, valid * (1.0 - (mixed[:, None] if input_lengths else mixed)))
            if aux:
                out = out + (aux_t, aux_v * (1.0 - mixed)[:, None])
            return mixed_s, out

        dataset = dataset.map(_apply_batch_mixup, num_parallel_calls=tf.data.AUTOTUNE)

    # Opus round trip of a share of the windows. The clean batch rides along as the last label so an online teacher
    # can score the uncoded audio.
    opus_share = float(kwargs.get("opus_share", 0.0) or 0.0)
    if opus_share > 0:
        if not teacher_embeddings:
            raise ValueError("opus_share needs the teacher-embedding label tuple")
        from birdnet_edge.audio.opus import opus_batch

        def _apply_opus(samples, labels):
            coded = tf.numpy_function(lambda x: opus_batch(x, worker_cfg["sr"], opus_share), [samples], tf.float32)
            coded.set_shape(samples.shape)
            return coded, tuple(labels) + (samples,)

        dataset = dataset.map(_apply_opus, num_parallel_calls=4)

    audio_rounding = kwargs.get("audio_rounding")
    if audio_rounding:
        dataset = dataset.map(
            lambda samples, labels: (round_audio(samples, *audio_rounding), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    if input_lengths:

        def _one_row_per_stretch(samples, labels):
            """The network's rows: the stretches of a chunk one after the other."""
            if not teacher_embeddings:
                return samples, tf.reshape(labels, [-1, num_classes])
            y, emb, valid, *per_chunk = labels
            n = tf.shape(y)[1]
            if aux:
                per_chunk[:2] = [tf.repeat(column, n, axis=0) for column in per_chunk[:2]]
            rows = (tf.reshape(y, [-1, num_classes]), tf.reshape(emb, [-1, embedding_dim]), tf.reshape(valid, [-1]))
            return samples, (*rows, *per_chunk)

        dataset = dataset.map(_one_row_per_stretch, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.prefetch(max(1, prefetch_batches))
    return dataset
