"""Training loop with cosine LR schedule, early stopping, and checkpointing."""

import csv
import json
import os
import shutil
import zipfile
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import tensorflow as tf

from birdnet_edge.models.filter_spread import rate_factor
from birdnet_edge.training.masked_loss import ClippedAUC

VALID_OPTIMIZERS = ("adam", "sgd", "adamw")

# Exact class-macro AP selects float runs; QAT selects converted INT8 AP.
_MONITOR = "val_cmap"
_MONITOR_MODE = "max"

# Early stopping watches only the last part of a run, when the cosine schedule has
# brought the learning rate down; checkpoint selection still covers every epoch.
EARLY_STOP_FROM = 0.8

# Validation metrics where a larger value is better. Anything not listed is
# treated as a loss and minimised. Deriving this from a name suffix is how a
# checkpoint selector silently inverts when a new metric is added.
_MAXIMISED_METRICS = frozenset(
    {"roc_auc", "cmap", "int8_cmap", "deployment_cmap", "pr_auc", "auc", "accuracy", "precision", "recall"}
)


def monitor_mode(monitor: str) -> str:
    """Return ``"max"`` or ``"min"`` for a validation metric name."""
    stem = monitor[4:] if monitor.startswith("val_") else monitor
    return "max" if stem in _MAXIMISED_METRICS else "min"


# A short linear ramp before cosine decay; the frontend and BN statistics are
# still settling in the first epochs and a full-rate Adam step there is wasteful.
_WARMUP_EPOCHS = 2


class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup followed by cosine decay to zero.

    Also carries a step offset so a resumed run continues along the same
    schedule instead of jumping back to the peak learning rate.

    Args:
        initial_learning_rate: Peak learning rate reached at the end of warmup.
        decay_steps: Total number of steps in the full run (warmup included).
        warmup_steps: Number of steps spent ramping up linearly from ~0.
        offset_steps: Steps already completed by a previous run.
    """

    def __init__(
        self,
        initial_learning_rate: float,
        decay_steps: int,
        warmup_steps: int = 0,
        offset_steps: int = 0,
    ):
        super().__init__()
        self.initial_learning_rate = float(initial_learning_rate)
        self.decay_steps = max(1, int(decay_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.offset_steps = max(0, int(offset_steps))

    def __call__(self, step):
        step = tf.cast(step, tf.float32) + float(self.offset_steps)
        peak = tf.constant(self.initial_learning_rate, tf.float32)
        warmup = tf.constant(float(self.warmup_steps), tf.float32)
        total = tf.constant(float(self.decay_steps), tf.float32)

        warmup_lr = peak * (step + 1.0) / tf.maximum(warmup, 1.0)

        progress = (step - warmup) / tf.maximum(total - warmup, 1.0)
        progress = tf.clip_by_value(progress, 0.0, 1.0)
        cosine_lr = peak * 0.5 * (1.0 + tf.cos(tf.constant(3.14159265, tf.float32) * progress))

        if self.warmup_steps == 0:
            return cosine_lr
        return tf.where(step < warmup, warmup_lr, cosine_lr)

    def get_config(self) -> dict:
        """Return a serializable configuration dict."""
        return {
            "initial_learning_rate": self.initial_learning_rate,
            "decay_steps": self.decay_steps,
            "warmup_steps": self.warmup_steps,
            "offset_steps": self.offset_steps,
        }


def _build_optimizer(
    name: str,
    learning_rate: tf.keras.optimizers.schedules.LearningRateSchedule,
    weight_decay: float = 0.0,
    gradient_clip_norm: float = 0.0,
) -> tf.keras.optimizers.Optimizer:
    """Build a Keras optimizer by name.

    Args:
        name: Optimizer name ('adam', 'sgd', or 'adamw').
        learning_rate: Learning rate schedule.
        weight_decay: Weight decay factor (only used by adamw).
        gradient_clip_norm: Largest gradient norm of each variable (0 = no clipping).

    Returns:
        Configured Keras optimizer.

    Raises:
        ValueError: If name is not a valid optimizer.
    """
    name = name.lower()
    clip_kw = {"clipnorm": gradient_clip_norm} if gradient_clip_norm > 0 else {}
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate, **clip_kw)
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9, **clip_kw)
    if name == "adamw":
        return tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay, **clip_kw)
    raise ValueError(f"Invalid optimizer: '{name}'. Valid options: {VALID_OPTIMIZERS}")


def _scale_learning_rate(optimizer: tf.keras.optimizers.Optimizer, variables: list, factor: float) -> None:
    """Train ``variables`` at ``factor`` times the learning rate of the others.

    It wraps the update of this optimizer object, so its class, its state and a saved model stay those of the plain
    optimizer. Scaling the gradients would do nothing: the step of Adam does not depend on their size.
    """
    keys, update = {optimizer._var_key(v) for v in variables}, optimizer.update_step  # noqa: SLF001

    def update_step(gradient, variable, learning_rate):
        slow = optimizer._var_key(variable) in keys  # noqa: SLF001
        update(gradient, variable, learning_rate * factor if slow else learning_rate)

    optimizer.update_step = update_step


def load_for_resume(checkpoint_path: str) -> tf.keras.Model:
    """Load a checkpoint to continue training it, keeping each layer's saved dtype policy.

    ``load_keras_model`` rebuilds a mixed-precision checkpoint in float32, which evaluation and conversion need; a
    resumed run must keep the policy it was trained with, or it trains on in float32 (2026-10-14: 87 instead of
    55 ms per step on the probe that resumed after a stop).
    """
    from birdnet_edge.models.runners import _KERAS_CUSTOM_OBJECTS

    return tf.keras.models.load_model(checkpoint_path, compile=False, custom_objects=_KERAS_CUSTOM_OBJECTS)


def _truncate_history(csv_path: str, epoch: int) -> None:
    """Drop history rows after ``epoch`` (a resume that rewinds to the best checkpoint), keeping a backup."""
    if not os.path.isfile(csv_path):
        return
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) <= 1:
        return
    kept = [rows[0]] + [r for r in rows[1:] if r and int(float(r[0])) <= epoch]
    if len(kept) == len(rows):
        return
    shutil.copy2(csv_path, f"{csv_path}.ep{int(float(rows[-1][0]))}_rewound")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(kept)


class ResumePoint(NamedTuple):
    """The checkpoint a resumed run starts from, its epoch, and the saved train state."""

    path: str
    epoch: int
    state: dict


def resume_point(checkpoint_path: str) -> ResumePoint | None:
    """Where ``--resume`` continues the run at ``checkpoint_path``; ``None`` without a checkpoint.

    Every epoch writes the last weights (``*_last.keras``) and then the train state, so a stopped run continues from
    its last completed epoch. Without a matching last checkpoint (older runs) it is the best checkpoint and that
    checkpoint's epoch, so the schedule and the history never run ahead of the weights.
    """
    state_path = checkpoint_path.replace(".keras", "_train_state.json")
    last_path = checkpoint_path.replace(".keras", "_last.keras")
    state: dict = {}
    if os.path.isfile(state_path):
        with open(state_path) as f:
            state = json.load(f)
    if os.path.isfile(last_path) and "last_epoch" in state and state["last_epoch"] == state["epoch"]:
        return ResumePoint(last_path, int(state["epoch"]), state)
    if os.path.isfile(checkpoint_path):
        return ResumePoint(checkpoint_path, int(state.get("best_epoch", state.get("epoch", 0))), state)
    return None


def _training_variables(model: tf.keras.Model, checkpoint_model: tf.keras.Model) -> list:
    """What a checkpoint does not hold: the optimizer's variables and the weights of training-only heads."""
    saved = {id(v) for v in checkpoint_model.trainable_variables}
    return [*model.optimizer.variables, *(v for v in model.trainable_variables if id(v) not in saved)]


def _save_training_variables(path: str, epoch: int, variables: list) -> None:
    with open(path + ".tmp", "wb") as f:
        np.savez(f, epoch=epoch, **{str(i): v.numpy() for i, v in enumerate(variables)})
    os.replace(path + ".tmp", path)


def _load_training_variables(path: str, epoch: int, variables: list) -> bool:
    """Restore what :func:`_save_training_variables` wrote for ``epoch``; ``False``, and no change, if it does not fit."""
    try:
        with np.load(path) as z:
            values = [z[str(i)] for i in range(len(z.files) - 1)]
            fits = int(z["epoch"]) == epoch
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False
    if not fits or [v.shape for v in values] != [tuple(v.shape) for v in variables]:
        return False
    for variable, value in zip(variables, values, strict=True):
        variable.assign(value)
    return True


def train_model(
    model: tf.keras.Model,
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    epochs: int = 50,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    patience: int = 10,
    checkpoint_path: str = "checkpoints/best_model.keras",
    steps_per_epoch: int | None = None,
    val_steps: int | None = None,
    optimizer: str = "adam",
    weight_decay: float = 0.0,
    loss_fn: str | tf.keras.losses.Loss | None = None,
    gradient_clip_norm: float = 1.0,
    embedding_gain_cap: float = 0.0,
    resume: bool = False,
    prepare_model: Callable[[tf.keras.Model], None] | None = None,
    extra_callbacks: list[tf.keras.callbacks.Callback] | None = None,
    jit_compile: bool = False,
    checkpoint_model: tf.keras.Model | None = None,
    checkpoint_sync: Callable[[], None] | None = None,
    checkpoint_monitor: str = _MONITOR,
    checkpoint_mode: str = _MONITOR_MODE,
    checkpoint_start_epoch: int = 0,
    checkpoint_managed: bool = False,
    training_wrapper: Callable[[tf.keras.Model], tf.keras.Model] | None = None,
    warmup_epochs: float = _WARMUP_EPOCHS,
) -> tf.keras.callbacks.History:
    """Train a model with cosine LR schedule, early stopping, and checkpointing.

    The classifier head is always sigmoid + binary crossentropy (multi-label).
    Soundscape recordings are inherently multi-label even when the source
    label is a single species, so we always optimise per-class probabilities.

    Checkpointing and early stopping track validation cmAP; the best model
    is saved as a full .keras file.

    Args:
        model: Model to train.
        train_dataset: Training dataset (infinite).
        val_dataset: Validation dataset (infinite).
        epochs: Number of epochs.
        learning_rate: Initial learning rate for cosine schedule.
        batch_size: Unused; kept for API symmetry with data loader.
        patience: Early stopping patience (epochs). Early stopping only starts
            after ``EARLY_STOP_FROM`` of ``epochs``: under a cosine schedule the
            learning rate is still high in the middle of a long run and the
            validation metric plateaus noisily there (a 200-epoch run stopped at
            epoch 35 of 200 on a 10-epoch plateau).
        checkpoint_path: Path to save the best .keras model.
        steps_per_epoch: Training steps per epoch (> 0 required).
        val_steps: Validation steps per epoch (defaults to 1 if <= 0).
        optimizer: Optimizer name ('adam', 'sgd', or 'adamw').
        weight_decay: Weight decay factor (only used by 'adamw').
        loss_fn: Optional custom loss function. Defaults to ``binary_crossentropy``.
        gradient_clip_norm: Largest gradient norm of each variable (0 = no clipping).
        embedding_gain_cap: Largest gain of the batch norm in front of the embedding (0 = no cap).
        prepare_model: Called on the model before training, also on one a resume reloaded (training-only
            settings that the checkpoint does not carry).
        resume: If True, reload the model from the checkpoint and continue from
            the recorded epoch (see ``resume_point``), with the optimizer state and the weights of
            training-only heads when their file is there. The learning-rate schedule and the best
            value carry on. An epoch whose validation did not finish is scored first.
        extra_callbacks: Additional Keras callbacks (e.g. QAT callback).
        jit_compile: XLA-compile the training step (float training; not with fake-quant QAT models).
        checkpoint_model: Optional deployment model that shares weights with
            ``model``. When supplied, checkpoints contain this clean model
            instead of training-only wrappers such as fake-quant layers.
        checkpoint_sync: Optional hook that copies separately cloned weights
            into ``checkpoint_model`` immediately before each save.
        checkpoint_monitor: Validation metric used for checkpoint selection
            and early stopping.
        checkpoint_mode: Whether a larger (``max``) or smaller (``min``)
            monitored value is better.
        checkpoint_managed: An external callback owns checkpoint artifacts (INT8 selection).
        checkpoint_start_epoch: First epoch (0-based) eligible for checkpoint
            selection and early stopping. Compression schedules use this so a
            model that has not yet reached its target sparsity or quantization
            noise cannot win on the strength of the perturbation it is missing.
        training_wrapper: Optional function that wraps the model for training
            only (e.g. with a training-only loss head). It is applied after a
            ``resume`` reload, and the unwrapped model becomes the checkpoint.
        warmup_epochs: Length of the linear learning-rate warm-up, in epochs (may be
            fractional: with one epoch per pass over a large dataset, half an epoch).

    Returns:
        Keras training history.

    Raises:
        ValueError: If ``steps_per_epoch`` is not positive.
        FileNotFoundError: ``resume`` without a checkpoint.
    """
    if steps_per_epoch is None or steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be > 0")
    if val_steps is None or val_steps <= 0:
        val_steps = 1
    if checkpoint_mode not in {"min", "max"}:
        raise ValueError("checkpoint_mode must be 'min' or 'max'")
    checkpoint_start_epoch = max(0, int(checkpoint_start_epoch))

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)

    initial_epoch = 0
    state_path = checkpoint_path.replace(".keras", "_train_state.json")
    last_path = checkpoint_path.replace(".keras", "_last.keras")
    optimizer_path = checkpoint_path.replace(".keras", "_last_optimizer.npz")
    csv_path = checkpoint_path.replace(".keras", "_history.csv")
    resume_best: float | None = None
    state: dict = {}
    if resume:
        point = resume_point(checkpoint_path)
        if point is None:
            raise FileNotFoundError(f"No checkpoint to resume at {checkpoint_path}")
        initial_epoch, state = point.epoch, point.state
        resume_best = state.get("best")
        if initial_epoch < state.get("epoch", 0):
            print(f"[resume] No last checkpoint for epoch {state['epoch']}: rewinding to the best checkpoint")
            _truncate_history(csv_path, initial_epoch)
        print(f"[resume] Loading {point.path}, resuming from epoch {initial_epoch}")
        model = load_for_resume(point.path)

    if prepare_model is not None:  # training-only settings outside the saved config, e.g. the raw SpecAugment
        prepare_model(model)

    if training_wrapper is not None:
        if checkpoint_model is not None:
            raise ValueError("training_wrapper and checkpoint_model cannot be combined")
        checkpoint_model = model
        model = training_wrapper(model)

    warmup_steps = int(round(max(0.0, warmup_epochs) * steps_per_epoch))
    lr_schedule = WarmupCosineDecay(
        initial_learning_rate=learning_rate,
        decay_steps=epochs * steps_per_epoch,
        warmup_steps=warmup_steps,
        offset_steps=initial_epoch * steps_per_epoch,
    )
    print(f"LR schedule: {warmup_epochs:g} warmup epoch(s) -> cosine decay over {epochs} epochs.")

    opt = _build_optimizer(optimizer, lr_schedule, weight_decay, gradient_clip_norm)
    learned = [v for layer in model.layers for v in getattr(layer, "spread_parameters", []) if v.trainable]
    if learned:  # they are 0 at the mel spacing, so weight decay would pull the bands back to it
        opt.exclude_from_weight_decay(var_list=learned)
        factor = rate_factor(epochs * steps_per_epoch)
        _scale_learning_rate(opt, learned, factor)
        print(f"Learned filterbank: {factor:.3g} times the learning rate over {epochs * steps_per_epoch:,} steps")

    from birdnet_edge.training.embedding_gain import EmbeddingGainMonitor, cap_embedding_gain

    if embedding_gain_cap > 0:
        cap_embedding_gain(model, embedding_gain_cap)

    if loss_fn is None or loss_fn == "binary_crossentropy":
        from birdnet_edge.training.masked_loss import masked_bce

        loss_fn = masked_bce

    num_labels = None
    try:
        num_labels = int(model.output_shape[-1])
    except (TypeError, IndexError):
        num_labels = None

    auc_metric = ClippedAUC(
        curve="ROC",
        multi_label=True,
        num_labels=num_labels,
        name="roc_auc",
    )

    # Class-macro average precision, tracked alongside ROC-AUC because the two
    # do not move together on a long-tail multi-label problem. Measured on the
    # 100-output v0.2 schema, quantization cost 0.005 val ROC-AUC and 0.035
    # catalog cmAP: a run that looks healthy on ROC-AUC can be losing an order
    # of magnitude more of what the model is actually selected on. Threshold-free
    # ROC-AUC is dominated by the easy negative mass and saturates; AP is not.
    #
    # PR-AUC is only a training diagnostic. An exact AP callback supplies the
    # selection metric before checkpointing and early stopping run.
    pr_metric = ClippedAUC(
        curve="PR",
        multi_label=True,
        num_labels=num_labels,
        name="pr_auc",
    )

    model.compile(
        optimizer=opt,
        loss=loss_fn,
        metrics=[auc_metric, pr_metric],
        # Off by default: fake-quant operators (QAT) compile fragile and memory
        # hungry under XLA. Float training of the raw 448 model is another matter:
        # the depthwise backbone runs ~3x faster with XLA and mixed precision
        # (``train --jit_compile --mixed_precision``).
        jit_compile=jit_compile,
    )

    if resume and not checkpoint_managed:
        model.optimizer.build(model.trainable_variables)
        if _load_training_variables(
            optimizer_path, initial_epoch, _training_variables(model, checkpoint_model or model)
        ):
            # The optimizer's own step count carries on: the schedule must not add the finished epochs again.
            lr_schedule.offset_steps -= int(model.optimizer.iterations)
            print("[resume] Restored the optimizer state")
        else:
            print(
                f"[resume] No optimizer state for epoch {initial_epoch} in {optimizer_path}: the optimizer starts anew"
            )

    class _SaveTrainState(tf.keras.callbacks.Callback):
        """Save what a resume needs: the last weights, the optimizer, the epoch and the best checkpoint's epoch and value.

        The weights are saved before the epoch is validated, so an error in the validation does not lose them, and the
        state says that the epoch has no score yet. They go first, so the state never names an epoch whose weights are
        not on disk. A run whose checkpoints an external callback owns (QAT's INT8 selection) keeps only the state.
        """

        def __init__(self):
            super().__init__()
            self.best = resume_best
            self.best_epoch = state.get("best_epoch") if resume_best is not None else None
            self.epoch = initial_epoch

        def on_epoch_begin(self, epoch, logs=None):
            self.epoch = epoch + 1

        def on_test_begin(self, logs=None):
            if checkpoint_managed:
                return
            target = checkpoint_model if checkpoint_model is not None else self.model
            temporary = last_path.replace(".keras", ".tmp.keras")
            target.save(temporary)
            os.replace(temporary, last_path)
            _save_training_variables(optimizer_path, self.epoch, _training_variables(self.model, target))
            self._write(scored=False)

        def on_epoch_end(self, epoch, logs=None):
            value = (logs or {}).get(checkpoint_monitor)
            if (
                value is not None
                and epoch >= checkpoint_start_epoch
                and (self.best is None or (value > self.best if checkpoint_mode == "max" else value < self.best))
            ):
                self.best, self.best_epoch = float(value), epoch + 1
            self.epoch = epoch + 1
            self._write(scored=True)

        def _write(self, scored: bool):
            new_state = {"epoch": self.epoch, "scored": scored}
            if self.best is not None:
                new_state.update(best=self.best, best_epoch=self.best_epoch)
            if not checkpoint_managed:
                new_state["last_epoch"] = self.epoch
            with open(state_path + ".tmp", "w") as f:
                json.dump(new_state, f)
            os.replace(state_path + ".tmp", state_path)

    class _ScoreResumedEpoch(tf.keras.callbacks.Callback):
        """Validate the epoch a run resumes from when it stopped before that epoch had its score."""

        def on_train_begin(self, logs=None):
            if state.get("scored", True) or state["epoch"] != initial_epoch:
                return
            print(f"[resume] Epoch {initial_epoch} has no validation score yet")
            logs = {}
            for callback in callbacks:
                if callback is not self:
                    callback.on_epoch_end(initial_epoch - 1, logs)

    class _CSVHistoryLogger(tf.keras.callbacks.Callback):
        """Append per-epoch metrics to a CSV file alongside the checkpoint."""

        def __init__(self, csv_path):
            super().__init__()
            self.csv_path = csv_path
            self._header_written = os.path.isfile(csv_path) and resume

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            write_header = not self._header_written
            fields = ["epoch"] + sorted(logs.keys())
            if not write_header:
                with open(self.csv_path, newline="") as f:
                    fields = next(csv.reader(f), fields)
            with open(self.csv_path, "w" if write_header else "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                    self._header_written = True
                row = {"epoch": epoch + 1}
                row.update({k: f"{v:.6f}" for k, v in logs.items()})
                writer.writerow(row)

    class _SharedWeightsCheckpoint(tf.keras.callbacks.Callback):
        """Checkpoint a clean model that shares variables with the train graph."""

        def __init__(self, target: tf.keras.Model):
            super().__init__()
            self.target = target
            self.best = -float("inf") if checkpoint_mode == "max" else float("inf")

        def on_epoch_end(self, epoch, logs=None):
            value = (logs or {}).get(checkpoint_monitor)
            if value is None or epoch < checkpoint_start_epoch:
                return
            improved = value > self.best if checkpoint_mode == "max" else value < self.best
            if improved:
                self.best = float(value)
                if checkpoint_sync is not None:
                    checkpoint_sync()
                self.target.save(checkpoint_path)

    class _DelayedModelCheckpoint(tf.keras.callbacks.ModelCheckpoint):
        """Ignore epochs before ``checkpoint_start_epoch`` when selecting."""

        def on_epoch_end(self, epoch, logs=None):
            if epoch < checkpoint_start_epoch:
                return
            super().on_epoch_end(epoch, logs)

    checkpoint_callback: tf.keras.callbacks.Callback
    if checkpoint_model is None or checkpoint_model is model:
        checkpoint_callback = _DelayedModelCheckpoint(
            checkpoint_path,
            monitor=checkpoint_monitor,
            save_best_only=True,
            mode=checkpoint_mode,
            save_weights_only=False,
        )
    else:
        checkpoint_callback = _SharedWeightsCheckpoint(checkpoint_model)
    if resume_best is not None:  # a resumed run keeps the best value it had reached
        checkpoint_callback.best = resume_best

    from birdnet_edge.training.validation import ExactCmap, FileCmap

    callbacks = list(extra_callbacks or [])
    if not any(isinstance(callback, FileCmap) for callback in callbacks):
        callbacks.insert(0, ExactCmap(val_dataset, val_steps))
    callbacks += [
        EmbeddingGainMonitor(),
        tf.keras.callbacks.EarlyStopping(
            monitor=checkpoint_monitor,
            patience=patience,
            restore_best_weights=not checkpoint_managed,
            mode=checkpoint_mode,
            start_from_epoch=max(checkpoint_start_epoch, int(EARLY_STOP_FROM * epochs)),
        ),
        *([] if checkpoint_managed else [checkpoint_callback]),
        _SaveTrainState(),
        _CSVHistoryLogger(csv_path),
        _ScoreResumedEpoch(),
    ]
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        initial_epoch=initial_epoch,
        steps_per_epoch=steps_per_epoch,
        validation_steps=val_steps,
        callbacks=callbacks,
    )

    # Save training curves as PNG
    _save_training_curves(history, checkpoint_path.replace(".keras", "_curves.png"))

    return history


def _save_training_curves(history: tf.keras.callbacks.History, path: str) -> None:
    """Save loss and ROC-AUC training curves as a PNG image.

    Args:
        history: Keras training history.
        path: Output PNG path.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[info] matplotlib not installed; skipping training curves plot.")
        return

    hist = history.history
    epochs_range = range(1, len(hist.get("loss", [])) + 1)
    if not epochs_range:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax = axes[0]
    ax.plot(epochs_range, hist["loss"], label="train")
    if "val_loss" in hist:
        ax.plot(epochs_range, hist["val_loss"], label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot the task metric that selected the checkpoint.
    ax = axes[1]
    for name, label in [
        ("val_cmap", "float"),
        ("val_deployment_cmap", "deployment float"),
        ("val_int8_cmap", "converted INT8"),
    ]:
        if name in hist:
            ax.plot(epochs_range, hist[name], label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("cMAP")
    ax.set_title("Exact validation cMAP")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Training curves saved to {path}")
