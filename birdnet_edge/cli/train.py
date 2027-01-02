"""CLI entry point for training."""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import tensorflow as tf

from birdnet_edge.data.dataset import (
    get_classes_with_most_samples,
    load_classes_file,
    load_file_paths_from_directory,
    refuse_overlap,
)
from birdnet_edge.data.generator import ClassCappedPasses, estimate_samples_per_epoch, load_dataset, sample_chunks
from birdnet_edge.data.options import draw_settings, target_settings
from birdnet_edge.models.builder import BACKBONES, build_model
from birdnet_edge.models.profiler import print_profile
from birdnet_edge.training.config import ModelConfig
from birdnet_edge.training.trainer import _WARMUP_EPOCHS, resume_point, train_model


def _read_meminfo_gb() -> tuple[float, float]:
    """Return (total_gb, available_gb) from /proc/meminfo."""
    mem_total_kb = 0
    mem_avail_kb = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
    except OSError:
        return 0.0, 0.0
    return mem_total_kb / (1024 * 1024), mem_avail_kb / (1024 * 1024)


class AdaptiveLoaderTuner(tf.keras.callbacks.Callback):
    """Tune loader in-flight queue online using throughput and free RAM."""

    def __init__(
        self,
        control: dict,
        batch_size: int,
        adjust_every: int = 200,
        min_inflight: int = 128,
        max_inflight: int = 4096,
        target_free_gb: float = 8.0,
    ):
        super().__init__()
        self.control = control
        self.batch_size = batch_size
        self.adjust_every = adjust_every
        self.min_inflight = min_inflight
        self.max_inflight = max_inflight
        self.target_free_gb = target_free_gb
        self._t0 = 0.0
        self._steps = 0
        self._durations: list[float] = []
        self._prev_throughput: float | None = None
        self._direction = 1
        self._step_size = max(32, min(512, min_inflight // 2))

    def on_train_batch_begin(self, batch, logs=None):
        self._t0 = time.perf_counter()

    def on_train_batch_end(self, batch, logs=None):
        dt = time.perf_counter() - self._t0
        self._durations.append(dt)
        self._steps += 1
        if self._steps % self.adjust_every != 0:
            return

        step_sec = float(np.mean(self._durations)) if self._durations else 0.0
        self._durations.clear()
        throughput = self.batch_size / max(step_sec, 1e-6)
        _total_gb, avail_gb = _read_meminfo_gb()

        cur = int(self.control.get("max_inflight_files", self.min_inflight))
        new = cur
        reason = "hold"

        if avail_gb > 0 and avail_gb < self.target_free_gb:
            new = max(self.min_inflight, int(cur * 0.8))
            self._direction = -1
            self._step_size = max(16, self._step_size // 2)
            reason = "memory-pressure"
        elif self._prev_throughput is None:
            new = min(self.max_inflight, cur + self._step_size)
            self._direction = 1
            reason = "initial-probe"
        elif throughput >= self._prev_throughput * 1.01:
            if self._direction >= 0:
                new = min(self.max_inflight, cur + self._step_size)
                reason = "throughput-up"
            else:
                new = max(self.min_inflight, cur - self._step_size)
                reason = "throughput-up-down-dir"
        else:
            self._step_size = max(16, self._step_size // 2)
            if self._direction >= 0:
                new = max(self.min_inflight, cur - self._step_size)
                self._direction = -1
                reason = "reverse-down"
            else:
                new = min(self.max_inflight, cur + self._step_size)
                self._direction = 1
                reason = "reverse-up"

        self._prev_throughput = throughput
        if new != cur:
            self.control["max_inflight_files"] = int(new)
        self.control["last_tuning_event"] = {
            "step": int(self._steps),
            "throughput": float(throughput),
            "available_gb": float(avail_gb),
            "previous_inflight": int(cur),
            "current_inflight": int(self.control.get("max_inflight_files", cur)),
            "reason": reason,
        }


class LoaderReport(tf.keras.callbacks.Callback):
    """Print after every epoch what the training loader reported in ``control``."""

    def __init__(self, control: dict):
        super().__init__()
        self.control = control
        self._seen = {"failed_files": 0, "stalled_files": 0}

    def on_epoch_end(self, epoch, logs=None):
        summary = self.control.pop("input_lengths", None)
        if summary:
            print(f"\n[input lengths] last pass over the files: {summary}")
        for key, text in (("failed_files", "without audio"), ("stalled_files", "over the file timeout")):
            count, paths = self.control.get(key, (0, []))
            new, self._seen[key] = count - self._seen[key], count
            if new or key == "failed_files":
                print(
                    f"\n[loader] epoch={epoch + 1} files {text}: {new}" + (f", e.g. {', '.join(paths)}" if new else "")
                )


class HostMemoryGuard(tf.keras.callbacks.Callback):
    """Abort training before host memory pressure makes the machine unusable."""

    def __init__(
        self,
        check_every: int = 25,
        reserve_gb: float = 12.0,
        reserve_fraction: float = 0.20,
    ):
        super().__init__()
        self.check_every = max(1, int(check_every))
        self.reserve_gb = float(reserve_gb)
        self.reserve_fraction = float(reserve_fraction)
        self._steps = 0

    def _memory_state(self) -> tuple[float, float, float]:
        total_gb, available_gb = _read_meminfo_gb()
        adaptive_reserve_gb = min(self.reserve_gb, max(2.0, total_gb * self.reserve_fraction))
        return total_gb, available_gb, adaptive_reserve_gb

    def on_train_batch_end(self, batch, logs=None):
        self._steps += 1
        if self._steps % self.check_every != 0:
            return

        _total_gb, available_gb, adaptive_reserve_gb = self._memory_state()
        if available_gb > 0 and available_gb < adaptive_reserve_gb:
            raise MemoryError(
                "Host memory guard stopped training: "
                f"{available_gb:.1f} GiB available is below the "
                f"{adaptive_reserve_gb:.1f} GiB reserve. "
                "The last completed-epoch checkpoint is still usable."
            )

    def on_epoch_end(self, epoch, logs=None):
        _total_gb, available_gb, adaptive_reserve_gb = self._memory_state()
        if available_gb > 0:
            print(f"[memory] epoch={epoch + 1} available={available_gb:.1f} GiB reserve={adaptive_reserve_gb:.1f} GiB")


# Internal defaults: keep CLI simple while auto-balancing loader throughput
# and memory usage at runtime.
_LOADER_TUNE_ADJUST_EVERY = 200
_LOADER_TARGET_FREE_GB = 8.0


# Schedule defaults per step: the recipes behind the released and best measured
# models (docs/dev/int8-parity-plan.md).
TRAIN_EPOCHS = 50
# 2.0 recipe (1,013 classes): 2e-4 after a half-epoch warm-up, each epoch one
# pass under a per-class cap of 3,000 files.
TRAIN_LEARNING_RATE = 2e-4
TRAIN_WARMUP_EPOCHS = 0.5
CLASS_CAP_PER_EPOCH = 3000
# Frontend frames per chunk.
SPEC_WIDTH = 448
# Teacher share of the training target whenever --teacher_cache is given.
TEACHER_WEIGHT = 0.5
# Cosine loss to the teacher's embedding, against a BCE of ~0.06: at 0.2 the two
# terms are about equal. From scratch it raised the float field window AUPRC by
# 0.033 and the INT8 catalog cMAP by 0.016 (448 frames, 50 epochs).
TEACHER_EMBEDDING_WEIGHT = 0.2
AUX_WEIGHT = 0.05  # location/date head: about the teacher-embedding term's share of the loss
QAT_EPOCHS = 4  # 2.3: two warm-up epochs, then two of cosine decay; the INT8 selection keeps the best
QAT_LEARNING_RATE = 1e-5
PROBE_LEARNING_RATE = 1e-3


# Training windows that set a two-exposure bank's per-band normalization.
_EXPOSURE_NORM_SAMPLES = 512
# Training files the teacher-embedding projector is fitted on when a run starts
# from trained weights (--init_checkpoint or --resume): one chunk each, drawn as
# training draws them, for a 1024 -> 1280 ridge regression.
_PROJECTOR_FIT_FILES = 6144


# The options a mode reads; get_args names the others that are given.
_SHARED = {"data_path_train", "data_path_val", "classes_file", "max_duration", "batch_size", "epochs", "learning_rate"}
_SHARED |= {"optimizer", "weight_decay", "checkpoint_path", "grad_clip", "seed"}
_USED = {
    "linear_probe": _SHARED | {"linear_probe", "val_split", "dropout", "mixup_alpha", "mixup_probability"},
    "qat": _SHARED
    | {"qat", "qat_calibration_samples", "qat_distillation_weight", "qat_cosine_weight", "qat_cosine_tail_weight"}
    | {"qat_cosine_tail_fraction", "qat_range_refresh", "model_config", "num_workers", "max_chunks_per_file"}
    | {"prefetch_batches", "steps_per_epoch", "resume", "validation_overlap", "validation_pooling", "validation_subset"}
    | {
        "crop_policy",
        "teacher_cache",
        "teacher_weight",
        "label_sidecar",
        "class_cap_per_epoch",
        "class_floor_per_epoch",
    }
    | {"field_table", "field_share", "field_per_recording", "field_set_cap", "field_empty_cap"},
}


def get_args() -> argparse.Namespace:
    """Parse command-line arguments for training.

    Sensible defaults are chosen so that most users only need to specify
    ``--data_path_train``. SpecAugment, deterministic seeding, and gradient
    clipping are enabled by default.
    """
    parser = argparse.ArgumentParser(description="Train STM32N6 audio classifier")

    # -- Data -----------------------------------------------------------------
    parser.add_argument("--data_path_train", type=str, required=True, help="Path to train dataset")
    parser.add_argument(
        "--data_path_val",
        type=str,
        default=None,
        help="Separate validation dataset root; disables the random --val_split",
    )
    parser.add_argument(
        "--non_bird_classes",
        type=str,
        default=None,
        help="File with the labels that are not birds, one per line. The model config marks them, and select-classes "
        "always keeps them; training does not depend on it",
    )
    parser.add_argument(
        "--classes_file",
        type=str,
        default=None,
        help="Ordered one-label-per-line output schema; noise remains an all-zero folder",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default="",
        help=(
            "Architecture config for --qat and --linear_probe. Defaults to the "
            "checkpoint's sibling _model_config.json; pass it explicitly when fine-tuning a "
            "checkpoint that inherited its architecture from an earlier step, such as a QAT "
            "checkpoint, which writes no config of its own."
        ),
    )
    parser.add_argument("--max_classes", type=int, default=None, help="Use top N classes by sample count")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples per class")

    # -- Audio ----------------------------------------------------------------
    parser.add_argument("--sample_rate", type=int, default=24000, help="Audio sample rate (Hz)")
    parser.add_argument("--num_mels", type=int, default=128, help="Number of frontend bands")
    parser.add_argument("--spec_width", type=int, default=SPEC_WIDTH, help="Frontend frames per chunk")
    parser.add_argument("--chunk_duration", type=float, default=2.5, help="Audio chunk duration (seconds)")
    parser.add_argument(
        "--input_lengths",
        type=str,
        default=None,
        help=(
            "Train on several input lengths: 'seconds:share,...' with shares that sum to 1, e.g. "
            "'2:0.2,2.5:0.4,3:0.3,5:0.1'. Every batch has one length, drawn with the shares. Above 3 s every 2.5 s "
            "stretch has its own target. Float training only (default: the chunk duration)"
        ),
    )
    parser.add_argument(
        "--max_duration",
        type=int,
        default=60,
        help=(
            "Maximum seconds to read per file. The loader still reads only the bytes it needs "
            "for the candidate chunks (smart-crop bounded by --max_chunks_per_file)."
        ),
    )

    # -- Model architecture ---------------------------------------------------
    parser.add_argument(
        "--embeddings_size",
        type=int,
        default=1280,
        help="Channels of the backbone's top conv, the embedding",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="efficientnet_b0_n6",
        choices=list(BACKBONES),
        help=(
            "Backbone behind the frontend: efficientnet_b0_n6 (EfficientNet-B0 with ReLU6, no "
            "squeeze-and-excite and a bounded residual stream) or efficientnet_b0_n6w (that with wider bottlenecks)"
        ),
    )
    parser.add_argument(
        "--b0_blocks",
        default=None,
        help=(
            "Stage table instead of the backbone's own: 'e,k,r,c,s/e,k,r,c,s/...' (expand ratio, "
            "depthwise kernel, repeats, output channels, first stride per stage), e.g. N6-B0 at half width or depth"
        ),
    )

    parser.add_argument(
        "--learned_filterbank",
        action="store_true",
        default=False,
        help=(
            "Train the center frequency and the bandwidth of every filter of the frontend, from the mel spacing. The "
            "saved model has plain filters of the same size and cost. Float training only (default: fixed filters)"
        ),
    )

    # -- Augmentation ---------------------------------------------------------
    parser.add_argument("--no_spec_augment", action="store_true", default=False, help="Disable SpecAugment")
    parser.add_argument("--freq_mask_max", type=int, default=8, help="Max frequency mask width (bins)")
    parser.add_argument("--time_mask_max", type=int, default=25, help="Max time mask width (frames)")
    parser.add_argument(
        "--crop_policy",
        type=str,
        default=None,
        choices=["energy", "teacher"],
        help=(
            "How training chunks are chosen from a recording. 'energy' ranks candidates by "
            "short-time energy and keeps the loudest; 'teacher' (needs --teacher_cache) keeps "
            "the chunk where the teacher hears the labelled species most, and falls back to "
            "energy where it has no score. Default: teacher with --teacher_cache, otherwise "
            "energy. Evaluation is unaffected: it always scores whole files with overlapping windows."
        ),
    )
    parser.add_argument(
        "--label_sidecar",
        type=str,
        default=None,
        help=(
            "CSV of per-file label additions for training (sample_id, positives, negatives; "
            "classes separated by ';'): positives join the folder's class in the hard label "
            "(multi-species recordings); negatives are confirmed absent, held at 0 and never "
            "raised by the teacher's soft target. See birdnet_edge.data.sidecar."
        ),
    )
    parser.add_argument(
        "--teacher_cache",
        type=str,
        default=None,
        help=(
            "Directory of cached per-window teacher scores (see birdnet_edge.data.teacher). "
            "Each training chunk's label is blended with the teacher window nearest it. "
            "Validation and checkpoint selection keep hard labels."
        ),
    )
    parser.add_argument(
        "--teacher_weight",
        type=float,
        default=None,
        help=(
            f"Teacher share of the training target in [0, 1] (default {TEACHER_WEIGHT:g} with "
            "--teacher_cache, otherwise 0 = hard labels only)"
        ),
    )
    parser.add_argument(
        "--teacher_embedding_weight",
        type=float,
        default=None,
        help=(
            "Weight of a cosine loss between the student's embedding (through a training-only "
            "projector) and the teacher's embedding of the same window. Default: "
            f"{TEACHER_EMBEDDING_WEIGHT} when --teacher_cache holds emb.npy, otherwise off. "
            "0 disables it. The deployed model is unchanged."
        ),
    )
    parser.add_argument(
        "--aux_table",
        default="",
        help=(
            "Folder of location/date targets per recording (python -m birdnet_edge.data.aux_targets): a "
            "training-only linear head on the embedding predicts where and when each recording was made "
            "(needs teacher embeddings; the deployed model is unchanged)"
        ),
    )
    parser.add_argument(
        "--aux_weight",
        type=float,
        default=AUX_WEIGHT,
        help=f"Weight of the location/date head's loss with --aux_table (default {AUX_WEIGHT})",
    )
    parser.add_argument(
        "--distill_from",
        default=None,
        help=(
            "A trained .keras model to distil from online (2.5): run frozen on every training batch, its class "
            "probabilities add a Bernoulli KL term to the student's loss. It must take the student's input and "
            "score the same classes in the same order. Float training only."
        ),
    )
    parser.add_argument(
        "--distill_weight",
        type=float,
        default=None,
        help="Weight of the --distill_from KL term against the supervised loss (default 1.0)",
    )
    parser.add_argument("--mixup_alpha", type=float, default=0.2, help="Mixup alpha")
    parser.add_argument("--mixup_probability", type=float, default=0.25, help="Mixup batch fraction")
    parser.add_argument(
        "--mixup_cooccurrence",
        default="",
        help="Optional [C, C] .npy (1 = the two classes can occur together, in labels-file order): mixup partners "
        "only among batch samples whose primary classes can co-occur",
    )

    # -- Training -------------------------------------------------------------
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="Parallel data loading workers (0 = sequential)")
    parser.add_argument(
        "--max_chunks_per_file",
        type=int,
        default=1,
        help="Max salient chunks to extract per file open (reduces redundant I/O for long recordings)",
    )
    parser.add_argument(
        "--prefetch_batches",
        type=int,
        default=2,
        help="Loader prefetch queue depth in batches (higher = faster, but more RAM)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Number of epochs (default: {TRAIN_EPOCHS}; {QAT_EPOCHS} with --qat)",
    )
    parser.add_argument(
        "--class_cap_per_epoch",
        type=int,
        default=CLASS_CAP_PER_EPOCH,
        help=(
            f"At most this many training files per class (folder) in each epoch (default {CLASS_CAP_PER_EPOCH}; "
            "0 = off). A larger "
            "class contributes a different subset each epoch, rotating through all its files, so the draw is "
            "more balanced without repeating minority files or discarding majority ones. With "
            "--steps_per_epoch 0 an epoch is one such capped pass."
        ),
    )
    parser.add_argument(
        "--class_floor_per_epoch",
        type=int,
        default=0,
        help=(
            "With --class_cap_per_epoch: a class that draws fewer files than this in an epoch repeats them "
            "(newly cropped and augmented) up to this many draws, at most 6 times its own count (default 0 = off)."
        ),
    )
    parser.add_argument(
        "--warmup_epochs",
        type=float,
        default=TRAIN_WARMUP_EPOCHS,
        help=(
            f"Linear learning-rate warm-up before the cosine decay, in epochs (default {TRAIN_WARMUP_EPOCHS:g}; "
            "may be fractional, e.g. 0.5 when one epoch is a pass over a large dataset)."
        ),
    )
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=0,
        help=(
            "Training steps per epoch (default 0: one pass over the training files). Fixing it keeps a "
            "schedule (warm-up, cosine decay, validation cadence) the same when the dataset grows."
        ),
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help=(
            f"Initial learning rate (default: {TRAIN_LEARNING_RATE:g}; {QAT_LEARNING_RATE:g} with --qat, "
            f"{PROBE_LEARNING_RATE:g} with --linear_probe)"
        ),
    )
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate before classifier head")
    parser.add_argument(
        "--drop_connect",
        type=float,
        default=0.2,
        help="Stochastic-depth rate of the EfficientNet backbones' last block, rising linearly from 0 at the first",
    )
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd", "adamw"], help="Optimizer")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay (adamw only)")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument(
        "--checkpoint_path", type=str, default="checkpoints/best_model.keras", help="Output checkpoint path (.keras)"
    )
    parser.add_argument(
        "--grad_clip", type=float, default=1.0, help="Largest gradient norm of each variable (0 = no clipping)"
    )
    parser.add_argument(
        "--embedding_gain_cap",
        type=float,
        default=0.0,
        help="Largest gain of the batch norm in front of the embedding, with its offset at most 0 (0 = no cap)",
    )
    parser.add_argument(
        "--field_table",
        type=str,
        default=None,
        help="CSV sample_id,site,recording of field clips: the class cap draws them for diversity (see --field_share)",
    )
    parser.add_argument(
        "--field_share", type=float, default=0.5, help="Max share of a class's per-epoch cap filled by field clips"
    )
    parser.add_argument(
        "--field_per_recording", type=int, default=2, help="Max segments of one field recording per class and epoch"
    )
    parser.add_argument(
        "--field_set_cap",
        type=int,
        default=0,
        help="Max labeled field clips of one dataset offered per epoch, rotating (needs the table's set column; 0 = off)",
    )
    parser.add_argument(
        "--field_empty_cap",
        type=int,
        default=0,
        help="Max field clips without a positive label (noise folder) offered per epoch, over all datasets (0 = off)",
    )
    parser.add_argument(
        "--opus_share",
        type=float,
        default=0.0,
        help="Share of training windows passed through an Opus round trip with random encoder settings (default 0).",
    )
    parser.add_argument(
        "--audio_rounding",
        type=float,
        nargs="+",
        default=None,
        metavar=("PROBABILITY", "NOISE_DB"),
        help=(
            "Round this share of the training inputs to the 8-bit grid of the converted model's input. Two more "
            "values add white noise before the rounding, at a random level between them in dB relative to the "
            "input's RMS, e.g. '0.5 -60 -40'. Float training only (default: off)"
        ),
    )
    parser.add_argument("--resume", action="store_true", default=False, help="Resume training from checkpoint")
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default="",
        help="Start from this model's weights at epoch 0; its frontend must match the architecture flags",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic training")

    parser.add_argument(
        "--validation_overlap",
        type=float,
        default=None,
        help="File validation overlap in seconds (default: half the model chunk duration).",
    )
    parser.add_argument(
        "--validation_3s",
        action="store_true",
        default=False,
        help="Also score validation on 3 s windows each epoch, logged as val_cmap_3s; it selects nothing",
    )
    parser.add_argument(
        "--validation_pooling",
        choices=["max", "avg", "lme"],
        default="max",
        help="File validation pooling for exact cMAP checkpoint selection.",
    )
    parser.add_argument(
        "--validation_subset",
        type=int,
        default=0,
        help=(
            "Score checkpoint selection (standard training and QAT) on a fixed stratified subset of "
            "this many validation files instead of all of them. Classes are drawn round-robin with "
            "seed 1234, so the subset is as class-balanced as the folders allow and identical across "
            "runs and epochs. Subset cMAP is biased upward and not comparable to full-manifest "
            "numbers. 0 uses all."
        ),
    )

    # -- QAT ------------------------------------------------------------------
    parser.add_argument(
        "--qat",
        action="store_true",
        default=False,
        help="Quantization-aware fine-tuning (requires pretrained --checkpoint_path)",
    )
    parser.add_argument(
        "--qat_calibration_samples",
        type=int,
        default=1024,
        help="Exact stratified samples used for QAT ranges and final INT8 calibration",
    )
    parser.add_argument(
        "--qat_distillation_weight",
        type=float,
        default=1.0,
        help="QAT teacher Bernoulli-KL loss weight",
    )
    parser.add_argument(
        "--qat_cosine_weight",
        type=float,
        default=0.10,
        help="QAT mean teacher/student cosine-loss weight",
    )
    parser.add_argument(
        "--qat_cosine_tail_weight",
        type=float,
        default=0.75,
        help="QAT worst-sample teacher/student cosine-loss weight",
    )
    parser.add_argument(
        "--qat_cosine_tail_fraction",
        type=float,
        default=0.10,
        help="Fraction of each QAT batch included in the worst-sample loss",
    )
    parser.add_argument(
        "--qat_range_refresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recalibrate QAT activation ranges on the current weights after every epoch",
    )
    # -- Linear probing -------------------------------------------------------
    parser.add_argument(
        "--linear_probe",
        action="store_true",
        default=False,
        help="Freeze backbone and train only the classifier head (requires pretrained --checkpoint_path)",
    )

    args = parser.parse_args()
    for mode, used in _USED.items():
        given = [f"--{k}" for k, v in vars(args).items() if k not in used and v != parser.get_default(k)]
        if getattr(args, mode) and given:
            print(f"[WARN] No effect with --{mode}: {' '.join(given)}")

    # Derive positive flags from --no_* flags
    args.spec_augment = not args.no_spec_augment
    if args.teacher_weight is None:
        args.teacher_weight = TEACHER_WEIGHT if args.teacher_cache else 0.0
    if args.crop_policy is None:
        args.crop_policy = "teacher" if args.teacher_cache else "energy"
    if not 0.0 <= args.teacher_weight <= 1.0:
        parser.error(f"--teacher_weight must be in [0, 1], got {args.teacher_weight}")
    if args.teacher_weight > 0 and not args.teacher_cache:
        parser.error("--teacher_weight > 0 needs --teacher_cache")
    has_embeddings = bool(args.teacher_cache) and os.path.isfile(os.path.join(args.teacher_cache, "emb.npy"))
    if args.teacher_embedding_weight is None:
        # On wherever the cache can feed it: float training with teacher embeddings.
        float_training = not (args.qat or args.linear_probe)
        args.teacher_embedding_weight = TEACHER_EMBEDDING_WEIGHT if has_embeddings and float_training else 0.0
    if args.teacher_embedding_weight < 0:
        parser.error(f"--teacher_embedding_weight must be >= 0, got {args.teacher_embedding_weight}")
    if args.teacher_embedding_weight > 0 and not has_embeddings:
        parser.error("--teacher_embedding_weight > 0 needs a --teacher_cache that holds emb.npy")
    if args.field_table and args.class_cap_per_epoch <= 0:
        parser.error("--field_table shapes the per-epoch class cap: it needs --class_cap_per_epoch > 0")
    if (args.field_set_cap > 0 or args.field_empty_cap > 0) and not args.field_table:
        parser.error("--field_set_cap and --field_empty_cap need a --field_table with a set column")
    if args.teacher_embedding_weight > 0 and (args.qat or args.linear_probe):
        parser.error("--teacher_embedding_weight applies to float training only (not --qat or --linear_probe)")
    if args.aux_table:
        if args.teacher_embedding_weight <= 0:
            parser.error("--aux_table trains in the teacher-embedding wrapper: it needs teacher embeddings")
        if not os.path.isfile(os.path.join(args.aux_table, "keys.npy")):
            parser.error(
                f"--aux_table {args.aux_table} holds no keys.npy (build it with birdnet_edge.data.aux_targets)"
            )
        if args.aux_weight <= 0:
            parser.error(f"--aux_weight must be > 0 with --aux_table, got {args.aux_weight}")
    if args.b0_blocks:
        from birdnet_edge.models.efficientnet import parse_blocks

        try:
            args.b0_blocks = [list(b) for b in parse_blocks(args.b0_blocks)]
        except ValueError as exc:
            parser.error(f"--b0_blocks: {exc}")
    else:
        args.b0_blocks = []
    if args.distill_weight is not None and not args.distill_from:
        parser.error("--distill_weight needs --distill_from")
    if args.distill_from:
        if args.qat or args.linear_probe:
            parser.error("--distill_from applies to float training only (QAT distils from its own float model)")
        if not os.path.isfile(args.distill_from):
            parser.error(f"--distill_from: no such file {args.distill_from}")
        if args.distill_weight is None:
            from birdnet_edge.training.distillation import DEFAULT_ONLINE_DISTILLATION_WEIGHT

            args.distill_weight = DEFAULT_ONLINE_DISTILLATION_WEIGHT
        if args.distill_weight <= 0:
            parser.error(f"--distill_weight must be > 0, got {args.distill_weight}")
    if args.crop_policy == "teacher" and not args.teacher_cache:
        parser.error("--crop_policy teacher needs --teacher_cache")
    args.deterministic = True  # always deterministic
    # Float training on a GPU runs XLA-compiled in mixed precision (~3x faster on
    # the raw 448 model). QAT simulates the INT8 grid in float32, uncompiled.
    float_training = not (args.qat or args.linear_probe)
    has_gpu = bool(tf.config.list_physical_devices("GPU"))
    args.mixed_precision = args.jit_compile = float_training and has_gpu

    for name in ("input_lengths", "audio_rounding", "validation_3s", "learned_filterbank"):
        if getattr(args, name) and not float_training:
            parser.error(f"--{name} applies to float training only (not --qat or --linear_probe)")
    if args.input_lengths:
        from birdnet_edge.training.input_lengths import parse_input_lengths

        if args.distill_from:
            parser.error("--input_lengths cannot be combined with --distill_from")
        try:
            args.input_lengths = parse_input_lengths(args.input_lengths)
        except ValueError as exc:
            parser.error(f"--input_lengths: {exc}")
        if args.max_duration and max(seconds for seconds, _ in args.input_lengths) > args.max_duration:
            parser.error("--input_lengths: a length exceeds --max_duration")
    if args.audio_rounding:
        probability, *noise = args.audio_rounding
        if not 0.0 < probability <= 1.0 or len(noise) not in (0, 2) or (noise and noise[0] > noise[1]):
            parser.error(
                "--audio_rounding takes a probability in (0, 1] and optionally a lower and an upper noise level"
            )

    if args.init_checkpoint:
        if args.resume:
            parser.error("--init_checkpoint starts a new run; it cannot be combined with --resume")
        if args.epochs is not None and args.epochs <= _WARMUP_EPOCHS:
            parser.error(
                f"--init_checkpoint selects no checkpoint before epoch {_WARMUP_EPOCHS + 1}: give more --epochs"
            )

    if args.validation_subset < 0:
        parser.error("--validation_subset must be non-negative")

    # The compression steps run one at a time against a converged checkpoint;
    # the documented order is QAT, then convert.
    exclusive = [name for name in ("qat", "linear_probe") if getattr(args, name)]
    if len(exclusive) > 1:
        raise SystemExit(f"Options are mutually exclusive, run them as separate steps: {exclusive}")

    # Each step has its own best schedule: fine-tuning at the training rate
    # destroys a converged model (measured for QAT at 2e-4).
    if args.epochs is None:
        args.epochs = QAT_EPOCHS if args.qat else TRAIN_EPOCHS
    if args.learning_rate is None:
        args.learning_rate = (
            QAT_LEARNING_RATE if args.qat else PROBE_LEARNING_RATE if args.linear_probe else TRAIN_LEARNING_RATE
        )

    return args


def main():
    """Train a model on a class-structured audio dataset."""
    args = get_args()

    # Enable dynamic GPU memory growth so we don't reserve all VRAM
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    # Deterministic mode: seed all RNGs and enable TF deterministic ops
    if args.deterministic:
        seed = args.seed
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        if args.jit_compile:
            # Keras turns XLA off whenever TF op determinism is on, so XLA keeps the
            # seeds but not the deterministic kernels (GPU sums may differ in the last bits).
            print(f"Seeded (seed={seed}); deterministic TF ops off: they would disable XLA.")
        else:
            os.environ["TF_DETERMINISTIC_OPS"] = "1"
            print(f"Deterministic mode enabled (seed={seed}).")

    T = int(args.sample_rate * args.chunk_duration)
    if T >= (1 << 16):
        print(f"[WARN] A chunk has {T} samples: the STM32N6 takes fewer than 65,536, so the model will not run on it.")

    # Mixed precision
    if args.mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled (float16 compute, float32 accumulation).")

    # Quantization-aware fine-tuning
    if args.qat:
        from birdnet_edge.training.qat import run_qat

        run_qat(args)
        return

    # Linear probing: freeze backbone, retrain head only
    if args.linear_probe:
        from birdnet_edge.training.linear_probe import run_linear_probe

        run_linear_probe(args)
        return

    initial_epoch = 0
    last_path = args.checkpoint_path.replace(".keras", "_last.keras")
    if args.resume:
        point = resume_point(args.checkpoint_path)
        if point is None:
            print(f"[resume] No checkpoint at '{args.checkpoint_path}': starting a new run.")
            args.resume = False
        else:
            initial_epoch = point.epoch
            options_path = os.path.splitext(args.checkpoint_path)[0] + "_train_options.json"
            if os.path.isfile(options_path):
                with open(options_path) as f:
                    learned = json.load(f).get("learned_filterbank", False)
                if learned != args.learned_filterbank:
                    raise SystemExit(f"The run was started {'with' if learned else 'without'} --learned_filterbank")
            print(f"[resume] The loader first draws, without reading, the files of {initial_epoch} finished epochs.")
    elif os.path.exists(args.checkpoint_path) or os.path.exists(last_path):
        raise SystemExit(
            f"'{args.checkpoint_path}' already holds a run: continue it with --resume or choose another --checkpoint_path"
        )

    # Load file paths
    top_classes = load_classes_file(args.classes_file) if args.classes_file else None
    if top_classes is not None and args.max_classes is not None:
        raise ValueError("--classes_file and --max_classes are mutually exclusive")
    if args.max_classes is not None:
        top_classes = get_classes_with_most_samples(args.data_path_train, n_classes=args.max_classes)
        print(f"Selected top {len(top_classes)} classes by sample count.")
    file_paths, classes = load_file_paths_from_directory(
        args.data_path_train, classes=top_classes, max_samples=args.max_samples
    )
    if top_classes is not None and classes != top_classes:
        missing = [class_name for class_name in top_classes if class_name not in classes]
        raise ValueError(f"Training dataset is missing configured classes: {missing}")
    is_bird = []
    if args.non_bird_classes:
        others = set(load_classes_file(args.non_bird_classes))
        if unknown := sorted(others - set(classes)):
            raise ValueError(f"--non_bird_classes names {len(unknown)} labels that are not classes, e.g. {unknown[:5]}")
        is_bird = [name not in others for name in classes]

    # Train/val split
    if args.data_path_val:
        train_paths = file_paths
        val_paths, val_classes = load_file_paths_from_directory(
            args.data_path_val, classes=classes, max_samples=args.max_samples
        )
        if val_classes != classes:
            missing = [class_name for class_name in classes if class_name not in val_classes]
            # a class too small for a recordist-disjoint split has no validation files: its AP counts as 0
            print(f"Validation has no files for {len(missing)} of {len(classes)} classes, e.g. {missing[:5]}")
        refuse_overlap(train_paths, val_paths)
        print("Using separate validation root; --val_split is ignored.")
    else:
        split_idx = int(len(file_paths) * (1 - args.val_split))
        train_paths = file_paths[:split_idx]
        val_paths = file_paths[split_idx:]
    print(f"Training on {len(train_paths)} files, validating on {len(val_paths)} files.")

    # Datasets
    common_kwargs = dict(
        sample_rate=args.sample_rate,
        max_duration=args.max_duration,
        chunk_duration=args.chunk_duration,
        prefetch_batches=args.prefetch_batches,
    )

    initial_inflight = max(256, args.num_workers * 64)
    common_kwargs["max_inflight_files"] = initial_inflight

    train_loader_control: dict = {"max_inflight_files": int(initial_inflight)}
    extra_callbacks: list[tf.keras.callbacks.Callback] = [HostMemoryGuard(), LoaderReport(train_loader_control)]
    if args.num_workers > 0:
        extra_callbacks.append(
            AdaptiveLoaderTuner(
                control=train_loader_control,
                batch_size=args.batch_size,
                adjust_every=_LOADER_TUNE_ADJUST_EVERY,
                min_inflight=max(64, args.num_workers * 8),
                max_inflight=max(512, args.num_workers * 256),
                target_free_gb=_LOADER_TARGET_FREE_GB,
            )
        )
        print(f"Loader auto-tuning enabled (initial max_inflight_files={initial_inflight}).")

    train_kwargs = dict(common_kwargs, loader_control=train_loader_control, class_draw=draw_settings(args))
    draw = train_kwargs["class_draw"]
    if draw and draw["field"]:
        print(
            f"Field table: {len(draw['field'])} field clips, share {args.field_share}, {args.field_per_recording} per recording"
        )
    epoch_files = len(train_paths)
    if draw:
        epoch_files = len(ClassCappedPasses(train_paths, rng=random.Random(args.seed), **draw))
        floor_note = f", floor {args.class_floor_per_epoch}" if args.class_floor_per_epoch else ""
        print(
            f"Per-epoch class cap {args.class_cap_per_epoch}{floor_note}: "
            f"{epoch_files} "
            f"draws from {len(train_paths)} training files per epoch"
        )

    val_kwargs = dict(common_kwargs)
    embed = args.teacher_embedding_weight > 0
    if args.teacher_cache and (args.teacher_weight > 0 or args.crop_policy == "teacher" or embed):
        # Fail here, in the main process, rather than inside every loader worker.
        from pathlib import Path

        from birdnet_edge.data.teacher import TeacherTargets

        teacher = TeacherTargets(args.teacher_cache, classes, embeddings=embed)
        covered = sum(Path(p).stem in teacher for p in train_paths)
        print(
            f"Teacher targets: {covered}/{len(train_paths)} training files covered, "
            f"{int(teacher.mask.sum())}/{len(classes)} classes, weight {args.teacher_weight}, "
            f"crop policy {args.crop_policy}"
            + (f", embeddings {teacher.embedding_dim}-d at weight {args.teacher_embedding_weight}" if embed else "")
        )
    # How a training chunk is drawn and labelled; shared with the projector fit below.
    chunk_kwargs = dict(
        num_workers=args.num_workers,
        max_chunks_per_file=args.max_chunks_per_file,
        random_offset=True,
        snr_threshold=0.1,
        **target_settings(args, classes),
        teacher_embeddings=embed,
        aux_table=args.aux_table or None,
    )
    if args.aux_table:
        from pathlib import Path

        from birdnet_edge.data.aux_targets import AuxTargets

        aux_targets = AuxTargets(args.aux_table)
        covered = sum(Path(p).stem in aux_targets for p in train_paths)
        print(
            f"Location/date head: {covered}/{len(train_paths)} training files in {args.aux_table}, weight {args.aux_weight}"
        )
    if args.label_sidecar:
        n_pos = sum(bool(p) for p, _ in chunk_kwargs["label_sidecar"].values())
        n_neg = sum(bool(n) for _, n in chunk_kwargs["label_sidecar"].values())
        print(f"Label sidecar: {n_pos} files with extra positives, {n_neg} with confirmed absences")
    from birdnet_edge.training.validation import (
        VALIDATION_SUBSET_SEED,
        FileCmap,
        LengthCmap,
        stratified_validation_subset,
    )

    selection_paths = stratified_validation_subset(val_paths, args.validation_subset)
    if len(selection_paths) < len(val_paths):
        print(
            f"Selecting checkpoints on a fixed stratified subset of {len(selection_paths)} "
            f"of {len(val_paths)} validation files (seed {VALIDATION_SUBSET_SEED})"
        )
    # Keras' own per-epoch validation pass (val_loss and the chunk metrics in the
    # history) reads the same files as selection. Over the full manifest it
    # re-decoded every validation file each epoch for numbers that select nothing.
    val_dataset = load_dataset(
        selection_paths,
        classes,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_chunks_per_file=1,
        mixup_alpha=0.0,
        mixup_probability=0.0,
        random_offset=False,
        snr_threshold=0.5,
        **val_kwargs,
    )

    steps_per_epoch = args.steps_per_epoch or max(
        1, math.ceil(estimate_samples_per_epoch(epoch_files, args.max_chunks_per_file) / float(args.batch_size))
    )
    val_steps = max(1, math.ceil(len(selection_paths) / float(args.batch_size)))

    # Build model
    print("Building model...")
    learned_filterbank = args.learned_filterbank
    if args.init_checkpoint and not learned_filterbank:
        from birdnet_edge.models.runners import has_learned_filterbank

        # The filters of a checkpoint keep their learned spread, which then does not train further.
        learned_filterbank = has_learned_filterbank(args.init_checkpoint)
    model = build_model(
        num_mels=args.num_mels,
        spec_width=args.spec_width,
        sample_rate=args.sample_rate,
        chunk_duration=args.chunk_duration,
        num_classes=len(classes),
        backbone=args.backbone,
        b0_blocks=args.b0_blocks,
        embeddings_size=args.embeddings_size,
        dropout_rate=args.dropout,
        drop_connect=args.drop_connect,
        learned_filterbank=learned_filterbank,
    )
    # Per-layer MACs and N6 compatibility, rather than a plain Keras summary:
    # on this target the MAC budget and op support decide whether the model is
    # deployable at all.
    print_profile(model)

    input_lengths = None
    if args.input_lengths:
        from birdnet_edge.training.input_lengths import plan_input_lengths

        input_lengths = plan_input_lengths(args.input_lengths, model)
        mean = sum(p.share * p.seconds for p in input_lengths)
        print(f"Input lengths (mean {mean:.2f} s, {mean / args.chunk_duration - 1:+.0%} audio per step):")
        for p in input_lengths:
            print(f"  {p.seconds:g} s: share {p.share:g}, {len(p.starts)} score vector(s)")
    train_dataset = load_dataset(
        train_paths,
        classes,
        batch_size=args.batch_size,
        mixup_alpha=args.mixup_alpha,
        mixup_probability=args.mixup_probability,
        mixup_cooccurrence=np.load(args.mixup_cooccurrence) if args.mixup_cooccurrence else None,
        seed=args.seed,
        start_batch=initial_epoch * steps_per_epoch,
        opus_share=args.opus_share,
        audio_rounding=args.audio_rounding,
        input_lengths=input_lengths,
        **chunk_kwargs,
        **train_kwargs,
    )

    # Save model config
    cfg = ModelConfig(
        sample_rate=args.sample_rate,
        num_mels=args.num_mels,
        spec_width=args.spec_width,
        chunk_duration=args.chunk_duration,
        embeddings_size=args.embeddings_size,
        backbone=args.backbone,
        b0_blocks=args.b0_blocks,
        num_classes=len(classes),
        class_names=classes,
        class_is_bird=is_bird,
        dropout_rate=args.dropout,
        learned_filterbank=learned_filterbank,
    )
    if args.init_checkpoint:
        from birdnet_edge.models.runners import load_keras_model

        start = load_keras_model(args.init_checkpoint)
        got, want = start.get_layer("audio_frontend"), model.get_layer("audio_frontend")
        if not isinstance(got, type(want)):
            raise SystemExit(
                "--init_checkpoint is a hybrid model, which this version runs and converts but does not train"
            )
        for key in ("mel_bins", "spec_width", "sample_rate", "chunk_duration"):
            if getattr(got, key) != getattr(want, key):
                raise SystemExit(
                    f"--init_checkpoint {key}={getattr(got, key)!r} but the flags say {getattr(want, key)!r}"
                )
        # A learned spread that the checkpoint does not have starts at 0.
        added = {} if got.learned_filterbank else {id(v): v.numpy() for v in want.spread_weights}
        if start.count_params() + sum(v.size for v in added.values()) != model.count_params():
            raise SystemExit("--init_checkpoint does not match the architecture flags")
        # The built model has the dropout rates and the precision of this run.
        weights = iter(start.get_weights())
        model.set_weights([added[id(v)] if id(v) in added else next(weights) for v in model.weights])
        print(f"Starting from {args.init_checkpoint} (epoch 0)")
    elif not args.resume:
        # The low exposure must span +-1 per band before training: the clamps
        # are in the graph from the first step, and the filterbank is frozen, so
        # this normalization holds for the whole run.
        from birdnet_edge.conversion.equalize import normalize_exposure_bank
        from birdnet_edge.conversion.quantize import representative_data_gen, stratified_sample_paths

        norm_paths = stratified_sample_paths(train_paths, _EXPOSURE_NORM_SAMPLES, seed=42)
        tensors = [item[0] for item in representative_data_gen(norm_paths, cfg.to_dict(), num_samples=len(norm_paths))]
        print(f"[exposure] normalized on {len(tensors)} windows: {normalize_exposure_bank(model, tensors)}")
    cfg_path = os.path.splitext(args.checkpoint_path)[0] + "_model_config.json"
    cfg.save(cfg_path)
    print(f"Saved model config to '{cfg_path}'")
    with open(os.path.splitext(args.checkpoint_path)[0] + "_train_options.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # Write the labels before training starts. The class list is already fixed
    # here, and the checkpoint callback can leave a usable .keras behind at any
    # epoch, so the contract files must not depend on the run reaching its end:
    # an interrupt or a crash would otherwise strand a checkpoint with no labels.
    labels_file = args.checkpoint_path.replace(".keras", "_labels.txt")
    with open(labels_file, "w") as f:
        for cls in classes:
            f.write(f"{cls}\n")
    print(f"Saved labels to '{labels_file}'")

    extra_callbacks.append(
        FileCmap(
            selection_paths,
            classes,
            cfg.to_dict(),
            overlap=args.validation_overlap,
            pooling=args.validation_pooling,
            batch_size=args.batch_size,
        )
    )

    if args.learned_filterbank:
        from birdnet_edge.training.filterbank_report import FilterbankReport

        report_path = os.path.splitext(args.checkpoint_path)[0] + "_filterbank.json"
        extra_callbacks.append(FilterbankReport(report_path, initial_epoch))

    if args.validation_3s:
        extra_callbacks.append(
            LengthCmap(
                selection_paths,
                classes,
                cfg.to_dict(),
                3.0,
                pooling=args.validation_pooling,
                batch_size=args.batch_size,
            )
        )

    def length_network(student):
        """The student on every input length, or ``None`` to train at the chunk length."""
        if not input_lengths:
            return None
        from birdnet_edge.models.any_length import any_length_network

        return any_length_network(student)

    training_wrapper = None
    distill_teacher = None
    if args.distill_from:
        from birdnet_edge.training.trainer import load_for_resume

        # Its saved dtype policy, so the teacher runs in mixed precision beside the student.
        distill_teacher = load_for_resume(args.distill_from)
        teacher_labels = os.path.splitext(args.distill_from)[0] + "_labels.txt"
        if os.path.isfile(teacher_labels):
            with open(teacher_labels) as f:
                teacher_classes = [line.strip() for line in f if line.strip()]
                if teacher_classes != list(classes)[: len(teacher_classes)]:
                    raise SystemExit(f"--distill_from scores other classes than this run ({teacher_labels})")
        print(
            f"Distilling online from {args.distill_from} ({distill_teacher.count_params():,} parameters), "
            f"KL weight {args.distill_weight}"
        )

        def training_wrapper(student):
            from birdnet_edge.training.distillation import OnlineDistilledModel

            return OnlineDistilledModel(student, distill_teacher, args.distill_weight)

    if input_lengths and not embed:

        def training_wrapper(student):
            from birdnet_edge.training.input_lengths import InputLengthModel

            return InputLengthModel(student, length_network(student))

    if embed:
        from birdnet_edge.training.embedding_distillation import (
            EmbeddingDistilledModel,
            fit_aux_head,
            fit_projector,
        )

        # From trained weights, a random projector would open with the largest
        # possible loss and push its gradients into a converged backbone; fit it
        # to the student as it is instead. From scratch there is nothing to fit.
        from_trained = bool(args.init_checkpoint) or args.resume

        def training_wrapper(student):
            wrapped = EmbeddingDistilledModel(
                student,
                teacher.embedding_dim,
                args.teacher_embedding_weight,
                output_teacher=distill_teacher,
                output_weight=args.distill_weight or 0.0,
                aux_weight=args.aux_weight if args.aux_table else 0.0,
                network=length_network(student),
            )
            wrapped.opus_clean_last = args.opus_share > 0
            if from_trained:
                rng = random.Random(args.seed)
                files = rng.sample(train_paths, min(_PROJECTOR_FIT_FILES, len(train_paths)))
                chunks = sample_chunks(files, classes, **chunk_kwargs, **common_kwargs)
                batches = [
                    (
                        np.stack([c[0] for c in chunks[i : i + 64]]),
                        (
                            None,
                            np.stack([c[2] for c in chunks[i : i + 64]]),
                            np.stack([c[3] for c in chunks[i : i + 64]]),
                        ),
                    )
                    for i in range(0, len(chunks), 64)
                ]
                fit = fit_projector(wrapped, batches)
                print(f"[teacher embeddings] projector fitted by ridge regression on {len(files)} files: {fit}")
                if args.aux_table:
                    aux_batches = [
                        (
                            np.stack([c[0] for c in chunks[i : i + 64]]),
                            np.stack([c[4] for c in chunks[i : i + 64]]),
                            np.stack([c[5] for c in chunks[i : i + 64]]),
                        )
                        for i in range(0, len(chunks), 64)
                    ]
                    print(f"[location/date head] fitted by ridge regression: {fit_aux_head(wrapped, aux_batches)}")
            return wrapped

    def _arm_spec_augment(m: tf.keras.Model) -> None:
        # The frontend computes the spectrogram in the model, out of the loader's reach, so float
        # training masks the frontend output in the graph. Not in the saved config: finetune-head, QAT and conversion run without it.
        if args.spec_augment and not (args.qat or args.linear_probe):
            m.get_layer("audio_frontend").train_spec_augment = (args.freq_mask_max, args.time_mask_max)
            print(f"SpecAugment on the frontend output (freq <= {args.freq_mask_max}, time <= {args.time_mask_max})")

    def _prepare(m: tf.keras.Model) -> None:
        _arm_spec_augment(m)
        if args.learned_filterbank:
            m.get_layer("audio_frontend").learn_filterbank()

    _prepare(model)

    # Train
    print("Starting training...")
    try:
        train_model(
            model,
            train_dataset,
            val_dataset,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            checkpoint_path=args.checkpoint_path,
            steps_per_epoch=steps_per_epoch,
            val_steps=val_steps,
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
            gradient_clip_norm=args.grad_clip,
            embedding_gain_cap=args.embedding_gain_cap,
            resume=args.resume,
            prepare_model=_prepare,
            extra_callbacks=extra_callbacks,
            # A run from --init_checkpoint starts near a trained model: its first
            # epoch, still at warm-up learning rates, validates high, and the
            # full-rate epochs after it take a while to pass it. Selecting and
            # early-stopping from epoch 1 kept that barely adapted checkpoint once
            # (a 20-epoch fine-tune stopped at epoch 11 and shipped epoch 1).
            checkpoint_start_epoch=_WARMUP_EPOCHS if args.init_checkpoint else 0,
            training_wrapper=training_wrapper,
            warmup_epochs=args.warmup_epochs,
            jit_compile=args.jit_compile,
        )
        print(f"Training complete. Best model saved to '{args.checkpoint_path}'.")
    except KeyboardInterrupt:
        print(f"\nTraining interrupted. Best checkpoint so far: '{args.checkpoint_path}'")


if __name__ == "__main__":
    main()
