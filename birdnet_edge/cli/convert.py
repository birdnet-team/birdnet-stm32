"""CLI entry point for TFLite conversion."""

import argparse
import functools
import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from birdnet_edge.audio.activity import pick_random_samples
from birdnet_edge.audio.hybrid import hybrid_input, is_hybrid
from birdnet_edge.audio.io import peak_normalize
from birdnet_edge.conversion.input_length import any_length_model, convert_any_length, convert_fp16, fixed_length_model
from birdnet_edge.conversion.pwl_split import SPLIT_YT, can_split, split_pwl
from birdnet_edge.conversion.quantize import (
    ACTIVATION_RANGE_PERCENTILE,
    FRONTEND_RANGE_PERCENTILE,
    calibration_source,
    convert_to_tflite,
    representative_data_gen,
    stratified_sample_paths,
)
from birdnet_edge.conversion.sampling_rate import SAMPLING_RATES, at_sampling_rate, convert_sampling_rates
from birdnet_edge.conversion.split import (
    backbone_fingerprint,
    count_parameters,
    embedding_dimension,
    file_sha256,
    find_embedding_layer,
    read_fingerprint,
    size_record,
    split_model,
    write_fingerprint,
)
from birdnet_edge.conversion.validate import (
    ANY_LENGTH_SECONDS,
    MIN_COSINE_MEAN,
    MIN_COSINE_P05,
    any_length_parity,
    gate_failures,
    parity_metrics,
    validate_models,
)
from birdnet_edge.data.dataset import load_file_paths_from_directory
from birdnet_edge.deploy.stedgeai import MAX_INPUT_SAMPLES
from birdnet_edge.detection import model_family, rate_token, sibling
from birdnet_edge.models.runners import ChainedTFLiteRunner, SignatureRunner, TFLiteRunner, load_keras_model
from birdnet_edge.training.config import ModelConfig

# Held-out samples per length that an any-length file is compared on.
ANY_LENGTH_SAMPLES = 16
# Input lengths in seconds that the other sampling rates of an FP16 file are compared at.
OTHER_RATE_SECONDS = (2.5, 3.0, 10.0)

random.seed(42)
np.random.seed(42)


def get_args() -> argparse.Namespace:
    """Parse command-line arguments for conversion."""
    parser = argparse.ArgumentParser(
        description="Convert Keras model to quantized TFLite (float32 I/O, INT8 internal)."
    )
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to trained .keras model")
    parser.add_argument("--model_config", type=str, default="", help="Path to model config JSON")
    parser.add_argument(
        "--output_activation",
        type=str,
        default="logit",
        choices=["sigmoid", "logit"],
        help=(
            "What the converted model emits. 'logit' (default) removes the "
            "final sigmoid before conversion, so the output stays off the INT8 1/256 probability grid: "
            "measured +0.021 catalog cMAP. The caller applies the sigmoid, "
            "or compares logits against log(t/(1-t)); see docs/inference.md. A config recording "
            "the choice is written next to the model."
        ),
    )
    parser.add_argument(
        "--output_path", type=str, default="", help="Output .tflite path (default: <checkpoint>_INT8_<length>s.tflite)"
    )
    parser.add_argument(
        "--chunk_duration",
        type=float,
        help=(
            "Input length of the INT8 model in seconds (default: the model's own). Same weights, calibrated and "
            "compared with the float model at this length"
        ),
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        help=(
            "Sampling rate of the input in Hz (default: the model's own). Same weights, with the filters computed for "
            "this rate. Every file is then for this one rate, the FP16 file too"
        ),
    )
    parser.add_argument("--data_path_train", type=str, default="", help="Training audio for calibration and validation")
    parser.add_argument(
        "--random_calibration",
        action="store_true",
        default=False,
        help="Calibrate and validate on random noise instead of --data_path_train. For tests of the toolchain only",
    )
    parser.add_argument("--num_samples", type=int, default=1024, help="Representative dataset samples")
    parser.add_argument("--validate_samples", type=int, default=256, help="Validation samples")
    parser.add_argument(
        "--min_cosine_sim",
        type=float,
        default=MIN_COSINE_MEAN,
        help="Smallest mean cosine similarity of the Keras and TFLite probabilities; below it the conversion fails (0 = off)",
    )
    parser.add_argument(
        "--min_cosine_p05",
        type=float,
        default=MIN_COSINE_P05,
        help="Smallest fifth percentile of the same similarity (0 = off)",
    )
    parser.add_argument(
        "--per_tensor",
        action="store_true",
        default=False,
        help="Use per-tensor quantization instead of per-channel (default). Per-channel is more accurate.",
    )
    parser.add_argument(
        "--single_output_step",
        action="store_true",
        help=(
            "One INT8 output step for all classes, without the float multiplication after the dequantization. For "
            "compilers that reject it"
        ),
    )
    parser.add_argument(
        "--batch_validate",
        type=int,
        default=0,
        help=(
            "Repeat validation N times over the same deterministic manifest and report "
            "worst-case metrics, measuring runtime repeatability rather than resampling "
            "(0 = off)."
        ),
    )
    parser.add_argument(
        "--export_fp16",
        action="store_true",
        help=(
            "Also write <name>_FP16.tflite, which takes any input length and normalizes its input itself. It has a "
            f"signature for each of {', '.join(f'{rate:,}' for rate in SAMPLING_RATES)} Hz. That of a hybrid model takes "
            "the input of the INT8 model"
        ),
    )
    parser.add_argument(
        "--export_onnx",
        action="store_true",
        default=False,
        help="Also write <name>_FP32.onnx, with the same input (requires tf2onnx)",
    )
    parser.add_argument(
        "--split_head",
        action="store_true",
        default=False,
        help=(
            "Also emit the model as a separate backbone and classifier head, so the head "
            "can be updated over a narrowband link without reflashing the backbone."
        ),
    )
    parser.add_argument(
        "--backbone_path",
        type=str,
        default="",
        help=(
            "Convert only the classifier head, calibrating it against this already-quantized "
            "backbone .tflite instead of building a new one. Use when fine-tuning added classes "
            "on a frozen backbone that is already flashed to devices."
        ),
    )
    parser.add_argument(
        "--allow_backbone_mismatch",
        action="store_true",
        default=False,
        help=(
            "Proceed even when the checkpoint's backbone weights do not match the fingerprint "
            "recorded for --backbone_path. The resulting head will not work on a device flashed "
            "with that backbone; for diagnostics only."
        ),
    )
    parser.add_argument(
        "--report_json",
        type=str,
        default="",
        help="Path to save a structured JSON conversion report.",
    )
    return parser.parse_args()


def _write_report(path: str, report: dict) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(f"Conversion report saved to {path}")


def _manifest_record(paths: list[str], root: str) -> dict:
    """Return a reproducible, compact identity for an audio path manifest."""
    relative_paths = [os.path.relpath(path, root).replace(os.sep, "/") for path in paths]
    payload = "\n".join(relative_paths).encode("utf-8")
    class_counts: dict[str, int] = defaultdict(int)
    for path in relative_paths:
        class_counts[path.split("/", 1)[0]] += 1
    return {
        "count": len(relative_paths),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "class_counts": dict(sorted(class_counts.items())),
    }


# Largest difference to the Keras model that the any-length files may have at any length. FP16 weights are rounded, so
# that file is judged on probabilities (2.6: 0.021); the ONNX export is exact up to float32 rounding.
MAX_FP16_PROBABILITY_ERROR = 0.1
MAX_ONNX_ERROR = 1e-3


def _write_checked(path: str, write, checks: dict, logits: bool, key: str, limit: float) -> dict:
    """Write a float model to ``path`` once it agrees with its Keras model at several lengths.

    Args:
        path: Output file.
        write: Writes the model to the path it is given.
        checks: Per sampling rate, the Keras model, a function that returns the prediction function of the file at a
            path, a function that yields ``[audio]`` items of a length in seconds, and the lengths. The first rate is
            the one that a plain call of the file takes.
        logits: Whether the models emit logits.
        key: The statistic of :func:`any_length_parity` to judge.
        limit: Its largest value.

    Returns:
        The differences per length, for the first rate and for the others, and the file size.

    Raises:
        RuntimeError: A difference is above ``limit``.
    """
    suffix = os.path.splitext(path)[1]
    with tempfile.NamedTemporaryFile(
        prefix=".exporting-", suffix=suffix, dir=os.path.dirname(os.path.abspath(path)), delete=False
    ) as handle:
        temporary_path = handle.name
    try:
        write(temporary_path)
        parity = {}
        for rate, (model, runner, samples_at, lengths) in checks.items():
            parity[rate] = any_length_parity(model, runner(temporary_path), samples_at, logits, lengths)
            for length, values in parity[rate].items():
                print(f"  {rate} Hz, {length} s: largest difference {values[key]:.2e} over {values['samples']} samples")
            worst = np.max([values[key] for values in parity[rate].values()])
            if not worst <= limit:
                name = os.path.basename(path)
                raise RuntimeError(f"{name} differs from the Keras model at {rate} Hz: {key} {worst:.2e} > {limit:g}")
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    print(f"Float model saved to {path}")
    first, *others = parity
    report = {"path": os.path.basename(path), "size_bytes": os.path.getsize(path), "parity": parity[first]}
    if others:
        report["parity_at_other_rates"] = {rate: parity[rate] for rate in others}
    return report


def _export_hybrid_fp16(model, path: str, samples_at, logits: bool, cfg: dict) -> dict:
    """Write and check the FP16 TFLite model of a hybrid model, which has one input length and one sampling rate."""

    def write(temporary_path):
        Path(temporary_path).write_bytes(convert_fp16(model))

    checks = {cfg["sample_rate"]: (model, lambda p: TFLiteRunner(p).predict, samples_at, (cfg["chunk_duration"],))}
    return _write_checked(path, write, checks, logits, "max_probability_error", MAX_FP16_PROBABILITY_ERROR)


def _export_fp16(model, path: str, samples_at, logits: bool, rates: tuple[int, ...]) -> dict:
    """Write and check the any-length FP16 TFLite model, with a signature for each of ``rates`` or for its own rate."""
    own = model.get_layer("audio_frontend").input_rate

    def write(temporary_path):
        Path(temporary_path).write_bytes(convert_sampling_rates(model, rates) if rates else convert_any_length(model))

    def check(rate):
        def runner(temporary_path):
            return (TFLiteRunner(temporary_path) if rate == own else SignatureRunner(temporary_path, rate)).predict

        lengths = ANY_LENGTH_SECONDS if rate == own else OTHER_RATE_SECONDS
        return at_sampling_rate(model, rate), runner, functools.partial(samples_at, sample_rate=rate), lengths

    checks = {rate: check(rate) for rate in dict.fromkeys((own, *rates))}
    return _write_checked(path, write, checks, logits, "max_probability_error", MAX_FP16_PROBABILITY_ERROR)


def _export_onnx(model, path: str, samples_at, logits: bool, cfg: dict) -> dict:
    """Write and check the ONNX model: for any input length, or with the spectrogram of a hybrid model as its input."""
    try:
        import onnx
        import onnxruntime as ort
        import tf2onnx  # noqa: F401 - required by Keras' ONNX exporter
    except ImportError as exc:
        raise RuntimeError("ONNX export requires tf2onnx, onnx, and onnxruntime") from exc

    def write(temporary_path):
        shape = tuple(model.inputs[0].shape) if is_hybrid(cfg) else (None, None, 1)
        exported = model if is_hybrid(cfg) else any_length_model(model)
        signature = [tf.TensorSpec(shape, tf.float32, name="input")]
        exported.export(temporary_path, format="onnx", input_signature=signature, verbose=False)
        onnx.checker.check_model(onnx.load(temporary_path), full_check=True)

    def runner(temporary_path):
        session = ort.InferenceSession(temporary_path, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        return lambda x: session.run(None, {name: x})[0]

    lengths = (cfg["chunk_duration"],) if is_hybrid(cfg) else ANY_LENGTH_SECONDS
    checks = {cfg["sample_rate"]: (model, runner, samples_at, lengths)}
    return _write_checked(path, write, checks, logits, "max_error", MAX_ONNX_ERROR)


def _save_contract(model_path: str, cfg: dict) -> None:
    """Write the config and the labels of a converted model next to it."""
    base = os.path.splitext(model_path)[0]
    ModelConfig.from_dict(cfg).save(f"{base}_model_config.json")
    print(f"Model config saved to {base}_model_config.json")
    if cfg.get("class_names"):
        with open(f"{base}_labels.txt", "w", encoding="utf-8") as handle:
            handle.writelines(f"{name}\n" for name in cfg["class_names"])
        print(f"Labels saved to {base}_labels.txt")


def _convert_split_head(
    model,
    cfg: dict,
    args: argparse.Namespace,
    rep_data_gen,
    rep_data_gen_val,
    class_logit_max: list[float] | None = None,
) -> dict:
    """Convert and gate the backbone/classifier pair beside the whole model.

    The head is calibrated on embeddings produced by the *quantized* backbone,
    which is the exact input distribution it sees on the board. Both halves are
    staged and promoted together only after the chained pipeline clears the
    same parity gate the monolithic model had to clear.

    Args:
        model: Loaded monolithic Keras model.
        cfg: Model config dict.
        args: Parsed CLI arguments.
        rep_data_gen: Calibration data generator.
        rep_data_gen_val: Disjoint validation data generator.
        class_logit_max: Highest training logit per class, for an output step per class.

    Returns:
        Report dict with parity metrics, sizes, and artifact paths.

    Raises:
        RuntimeError: If the chained pipeline fails the parity gate.
    """
    backbone, classifier = split_model(model)
    embedding_layer_name = find_embedding_layer(model).name
    base = os.path.splitext(args.output_path)[0]
    backbone_path = f"{base}_backbone.tflite"
    classifier_path = f"{base}_classifier.tflite"
    output_dir = os.path.dirname(os.path.abspath(args.output_path))
    print(
        f"\nSplitting at '{embedding_layer_name}': backbone "
        f"{count_parameters(backbone):,} params -> {embedding_dimension(backbone)}-d embeddings, "
        f"classifier head {count_parameters(classifier):,} params"
    )

    staged: list[str] = []
    try:
        for _ in range(2):
            with tempfile.NamedTemporaryFile(
                prefix=".splitting-", suffix=".tflite", dir=output_dir, delete=False
            ) as temporary_file:
                staged.append(temporary_file.name)
        tmp_backbone, tmp_classifier = staged

        convert_to_tflite(
            split_pwl(backbone) if can_split(backbone) else backbone,
            rep_data_gen,
            tmp_backbone,
            per_tensor=args.per_tensor,
        )

        # Calibrate the head on what the quantized backbone actually emits, not
        # on float embeddings the board will never produce.
        backbone_runner = TFLiteRunner(tmp_backbone)
        embeddings = [backbone_runner.predict(np.asarray(sample[0], np.float32)) for sample in rep_data_gen()]
        if not embeddings:
            raise RuntimeError("Backbone produced no calibration embeddings for the classifier head")

        def head_rep_gen():
            for embedding in embeddings:
                yield [np.asarray(embedding, np.float32)]

        convert_to_tflite(
            classifier,
            head_rep_gen,
            tmp_classifier,
            per_tensor=args.per_tensor,
            class_logit_max=class_logit_max,
        )

        chained = ChainedTFLiteRunner(tmp_backbone, tmp_classifier)
        print("\n--- Backbone parity (Keras vs TFLite embeddings) ---")
        backbone_metrics = parity_metrics(
            lambda inputs: backbone(inputs, training=False).numpy(),
            backbone_runner.predict,
            rep_data_gen_val,
            label="backbone",
        )
        print("\n--- Chained parity (Keras whole model vs TFLite backbone + head) ---")
        chained_metrics = parity_metrics(
            lambda inputs: model(inputs, training=False).numpy(),
            chained.predict,
            rep_data_gen_val,
            label="chained",
            logits=args.output_activation == "logit",
        )

        failures = gate_failures(chained_metrics, args.min_cosine_sim, args.min_cosine_p05)
        if failures:
            raise RuntimeError("Split-model quality check failed: " + "; ".join(failures))

        os.replace(tmp_backbone, backbone_path)
        os.replace(tmp_classifier, classifier_path)
        staged = []
    finally:
        for path in staged:
            if os.path.exists(path):
                os.unlink(path)

    # A later head-only conversion has to prove it is calibrating against this
    # exact backbone, so its identity is recorded beside the artifact.
    fingerprint = backbone_fingerprint(backbone)
    write_fingerprint(backbone_path, fingerprint, embedding_dimension(backbone))

    split_report = {
        "embedding_layer": embedding_layer_name,
        "embedding_dim": embedding_dimension(backbone),
        "backbone_params": count_parameters(backbone),
        "classifier_params": count_parameters(classifier),
        "backbone_weights_sha256": fingerprint,
        "backbone": size_record(backbone_path),
        "classifier": size_record(classifier_path),
        "backbone_validation": backbone_metrics,
        "chained_validation": chained_metrics,
        "quality_gate_passed": True,
    }

    # The head defines the class set, so it carries its own labels: an
    # over-the-air head update ships the species list with it.
    if cfg.get("class_names"):
        labels_path = os.path.splitext(classifier_path)[0] + "_labels.txt"
        with open(labels_path, "w", encoding="utf-8") as handle:
            handle.writelines(f"{name}\n" for name in cfg["class_names"])
        split_report["classifier_labels"] = os.path.basename(labels_path)

    head = split_report["classifier"]
    print(
        f"\nBackbone saved to {backbone_path} "
        f"({split_report['backbone']['size_bytes']:,} B, "
        f"{split_report['backbone']['gzip_bytes']:,} B gzipped)"
    )
    print(
        f"Classifier head saved to {classifier_path} "
        f"({head['size_bytes']:,} B, {head['gzip_bytes']:,} B gzipped, "
        f"{head['int8_sparsity']:.1%} of its INT8 weights are zero)"
    )
    return split_report


def _convert_head_only(
    model,
    cfg: dict,
    args: argparse.Namespace,
    rep_data_gen,
    rep_data_gen_val,
    class_logit_max: list[float] | None = None,
) -> dict:
    """Convert only a new classifier head against an already-quantized backbone.

    This is the fine-tuning half of the split workflow. The backbone on the
    device was flashed once and must not move, so it is *not* reconverted here:
    the existing ``.tflite`` is loaded as-is and the new head is calibrated on
    the embeddings that exact file emits. Reconverting would recalibrate the
    backbone's activation ranges against whatever data the new classes came
    with, silently producing a backbone the deployed device does not have.

    Args:
        model: Loaded Keras model whose frozen backbone matches ``--backbone_path``.
        cfg: Model config dict for the new head's class set.
        args: Parsed CLI arguments.
        rep_data_gen: Calibration data generator over the new classes' audio.
        rep_data_gen_val: Disjoint validation data generator.
        class_logit_max: Highest training logit per class, for an output step per class.

    Returns:
        Report dict with parity metrics, sizes, and artifact paths.

    Raises:
        RuntimeError: If the backbone identity check or the parity gate fails.
    """
    backbone, classifier = split_model(model)
    embedding_layer_name = find_embedding_layer(model).name
    fingerprint = backbone_fingerprint(backbone)

    recorded = read_fingerprint(args.backbone_path)
    artifact_fingerprint = file_sha256(args.backbone_path)
    identity_verified = False
    if recorded is None:
        print(
            f"WARNING: no fingerprint recorded beside {args.backbone_path}; "
            "cannot prove the head is calibrated against the flashed backbone"
        )
    else:
        mismatches = []
        if recorded.get("weights_sha256") != fingerprint:
            mismatches.append(
                f"{args.checkpoint_path} carries backbone {fingerprint[:16]}... but the sidecar records "
                f"{recorded.get('weights_sha256', 'missing')[:16]}..."
            )
        recorded_artifact = recorded.get("artifact_sha256")
        if recorded_artifact is None:
            print(
                f"WARNING: {args.backbone_path}.fingerprint.json has no artifact digest; "
                "cannot prove the TFLite file itself is unchanged"
            )
        elif recorded_artifact != artifact_fingerprint:
            mismatches.append(
                f"{args.backbone_path} has digest {artifact_fingerprint[:16]}... but the sidecar records "
                f"{recorded_artifact[:16]}..."
            )

        if mismatches:
            message = (
                "Backbone mismatch: "
                + "; ".join(mismatches)
                + ". A head calibrated against a different backbone will not work on the device."
            )
            if not args.allow_backbone_mismatch:
                raise RuntimeError(message)
            print(f"WARNING: {message}")
        else:
            identity_verified = recorded_artifact is not None
            if identity_verified:
                print(
                    f"Backbone identity verified: {fingerprint[:16]}... matches {os.path.basename(args.backbone_path)}"
                )

    base = os.path.splitext(args.output_path)[0]
    classifier_path = f"{base}_classifier.tflite"
    output_dir = os.path.dirname(os.path.abspath(args.output_path))
    print(
        f"\nHead-only conversion against '{embedding_layer_name}': reusing "
        f"{embedding_dimension(backbone)}-d backbone, converting "
        f"{count_parameters(classifier):,}-param head for {cfg.get('num_classes', '?')} classes"
    )

    staged = ""
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".head-only-", suffix=".tflite", dir=output_dir, delete=False
        ) as temporary_file:
            staged = temporary_file.name

        backbone_runner = TFLiteRunner(args.backbone_path)
        embeddings = [backbone_runner.predict(np.asarray(sample[0], np.float32)) for sample in rep_data_gen()]
        if not embeddings:
            raise RuntimeError("Backbone produced no calibration embeddings for the classifier head")

        def head_rep_gen():
            for embedding in embeddings:
                yield [np.asarray(embedding, np.float32)]

        convert_to_tflite(
            classifier,
            head_rep_gen,
            staged,
            per_tensor=args.per_tensor,
            class_logit_max=class_logit_max,
        )

        chained = ChainedTFLiteRunner(args.backbone_path, staged)
        print("\n--- Chained parity (Keras whole model vs flashed backbone + new head) ---")
        chained_metrics = parity_metrics(
            lambda inputs: model(inputs, training=False).numpy(),
            chained.predict,
            rep_data_gen_val,
            label="chained",
            logits=args.output_activation == "logit",
        )

        failures = gate_failures(chained_metrics, args.min_cosine_sim, args.min_cosine_p05)
        if failures:
            raise RuntimeError("Head-only quality check failed: " + "; ".join(failures))

        os.replace(staged, classifier_path)
        staged = ""
    finally:
        if staged and os.path.exists(staged):
            os.unlink(staged)

    report = {
        "mode": "head_only",
        "embedding_layer": embedding_layer_name,
        "embedding_dim": embedding_dimension(backbone),
        "classifier_params": count_parameters(classifier),
        "backbone_path": os.path.basename(args.backbone_path),
        "backbone_weights_sha256": fingerprint,
        "backbone_artifact_sha256": artifact_fingerprint,
        "backbone_identity_verified": identity_verified,
        "classifier": size_record(classifier_path),
        "chained_validation": chained_metrics,
        "quality_gate_passed": True,
    }

    if cfg.get("class_names"):
        labels_path = os.path.splitext(classifier_path)[0] + "_labels.txt"
        with open(labels_path, "w", encoding="utf-8") as handle:
            handle.writelines(f"{name}\n" for name in cfg["class_names"])
        report["classifier_labels"] = os.path.basename(labels_path)

    head = report["classifier"]
    print(
        f"\nClassifier head saved to {classifier_path} "
        f"({head['size_bytes']:,} B, {head['gzip_bytes']:,} B gzipped, "
        f"{head['int8_sparsity']:.1%} of its INT8 weights are zero)"
    )
    print(f"The backbone at {args.backbone_path} was reused unchanged and is not re-emitted.")
    return report


def main():
    """Convert a trained Keras model to quantized TFLite and validate."""
    args = get_args()

    # Building a backbone and reusing one are opposite intents; asking for both
    # would silently discard whichever ran second.
    if args.split_head and args.backbone_path:
        raise SystemExit(
            "--split_head builds a new backbone and --backbone_path reuses an existing one; pass only one."
        )
    if args.backbone_path and not os.path.isfile(args.backbone_path):
        raise FileNotFoundError(f"Backbone model not found: {args.backbone_path}")

    if args.random_calibration == bool(args.data_path_train):
        raise SystemExit(
            "Give the training audio with --data_path_train, or --random_calibration for a test without audio"
        )
    if args.data_path_train and not os.path.isdir(args.data_path_train):
        raise SystemExit(f"--data_path_train: no such folder: {args.data_path_train}")

    # Resolve config path
    if not args.model_config:
        args.model_config = str(sibling(args.checkpoint_path, "_model_config.json"))
    if not os.path.isfile(args.model_config):
        raise FileNotFoundError(f"Model config JSON not found: {args.model_config}")
    cfg = ModelConfig.load(args.model_config).to_dict()

    own_length = args.chunk_duration is None or args.chunk_duration == cfg["chunk_duration"]
    own_rate = args.sample_rate is None or args.sample_rate == cfg["sample_rate"]
    hybrid = is_hybrid(cfg)
    if hybrid and not (own_length and own_rate):
        raise SystemExit(
            f"--chunk_duration and --sample_rate do not apply to a hybrid model: it takes spectrograms of "
            f"{cfg['chunk_duration']:g} s of audio at {cfg['sample_rate']} Hz"
        )
    # The FP16 file takes the common rates, unless one is asked for or the model is trained at another one.
    fp16_rates = SAMPLING_RATES if args.sample_rate is None and cfg["sample_rate"] in SAMPLING_RATES else ()
    rate_ending = "" if own_rate else rate_token(args.sample_rate)
    if not own_rate:
        cfg = {**cfg, "sample_rate": args.sample_rate}
    float_cfg = cfg
    if not own_length:
        cfg = {**cfg, "chunk_duration": args.chunk_duration}
    checkpoint = Path(args.checkpoint_path)
    if not args.output_path:
        name = f"{model_family(checkpoint.stem)}_INT8_{cfg['chunk_duration']:g}s{rate_ending}.tflite"
        args.output_path = str(checkpoint.with_name(name))
    base = os.path.splitext(args.output_path)[0]
    family = os.path.join(os.path.dirname(base), model_family(os.path.basename(base)))

    # Load model
    model = load_keras_model(args.checkpoint_path)
    print(f"Loaded model from {args.checkpoint_path}")
    head = model.layers[-1]
    activation = getattr(getattr(head, "activation", None), "__name__", None)
    emits_logits = activation == "linear" and cfg["output_activation"] == "logit"

    written = [args.output_path, f"{base}_model_config.json"]
    if args.output_activation == "logit" and own_length and own_rate and not emits_logits:
        written.append(f"{family}_FP32.keras")
    fp16 = f"{family}_FP16{'' if args.sample_rate is None else rate_token(args.sample_rate)}"
    if args.export_fp16:
        written += [f"{fp16}.tflite", f"{fp16}_model_config.json"]
    for source in (args.checkpoint_path, args.model_config):
        if os.path.realpath(source) in map(os.path.realpath, written):
            raise SystemExit(f"--output_path {args.output_path} would write over {source}: choose another name")
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    if args.output_activation == "logit":
        # Remove the final sigmoid so the model emits logits. Quantizing
        # probabilities puts every score on a 1/256 grid, which floors everything
        # below ~0.002 and ties the rest; logits keep their resolution.
        if activation != "sigmoid" and not emits_logits:
            raise ValueError(
                f"--output_activation logit expects a sigmoid output layer, found "
                f"{type(head).__name__} with activation {activation}"
            )
        head.activation = tf.keras.activations.linear
        cfg["output_activation"] = float_cfg["output_activation"] = "logit"
        print("Output activation: logit (the final sigmoid is left to the caller)")
    elif emits_logits:
        raise SystemExit("The checkpoint emits logits: convert it with --output_activation logit")

    try:
        float_model = model if hybrid else at_sampling_rate(model, cfg["sample_rate"])
    except ValueError as exc:
        raise SystemExit(f"--sample_rate {args.sample_rate}: {exc}") from None
    if not own_rate:
        print(f"Sampling rate of the input: {cfg['sample_rate']} Hz")
    try:
        model = float_model if hybrid else fixed_length_model(float_model, cfg["chunk_duration"])
    except ValueError as exc:
        raise SystemExit(f"--chunk_duration {args.chunk_duration:g}: {exc}") from None
    if not own_length:
        cfg["spec_width"] = float_model.get_layer("audio_frontend").layout(model.inputs[0].shape[1])[2]
        print(f"Input length of the INT8 model: {cfg['chunk_duration']:g} s")
    if (samples := model.inputs[0].shape[1]) > MAX_INPUT_SAMPLES:
        print(
            f"WARNING: the INT8 model takes {samples:,} samples. The STM32N6 takes fewer than 65,536; other platforms "
            "can take more."
        )
    if args.backbone_path:
        samples = TFLiteRunner(args.backbone_path).interpreter.get_input_details()[0]["shape"][1]
        if samples != model.inputs[0].shape[1]:
            raise SystemExit(
                f"--backbone_path takes {samples} samples, not {model.inputs[0].shape[1]}: pass its length as "
                "--chunk_duration and its rate as --sample_rate"
            )

    # The written configs keep it, so the Keras model of a bundle converts with the same output steps.
    class_logit_max = cfg["class_logit_max"] or None
    if args.output_activation != "logit" or args.per_tensor or args.single_output_step:
        class_logit_max = None

    # Build representative dataset generator
    data_manifests: dict[str, dict] = {}
    if not args.random_calibration:
        configured_classes = cfg.get("class_names") or None
        file_paths, classes = load_file_paths_from_directory(args.data_path_train, classes=configured_classes)
        if not file_paths:
            raise ValueError("No training audio found for the classes in the model config.")

        calibration_files = calibration_source(args.data_path_train, configured_classes)
        class_count = len({os.path.basename(os.path.dirname(path)) for path in calibration_files})
        stratified_paths = stratified_sample_paths(calibration_files, args.num_samples, seed=42)
        if len(stratified_paths) != args.num_samples:
            raise ValueError(
                f"Requested {args.num_samples} calibration paths but only {len(stratified_paths)} are available."
            )
        print(f"Representative dataset: {len(stratified_paths)} stratified samples from {class_count} folders.")
        data_manifests["calibration"] = _manifest_record(stratified_paths, args.data_path_train)

        def rep_data_gen(num_samples: int | None = None):
            count = len(stratified_paths) if num_samples is None else min(num_samples, len(stratified_paths))
            return representative_data_gen(stratified_paths, cfg, num_samples=count)

        # Calibration and validation must be disjoint; overlap makes parity
        # reports optimistic and invalidates a release gate.
        val_paths_subset = stratified_sample_paths(
            file_paths,
            args.validate_samples,
            seed=43,
            exclude=set(stratified_paths),
        )
        if not val_paths_subset:
            raise ValueError("No files remain for disjoint quantization validation.")
        if len(val_paths_subset) != args.validate_samples:
            raise ValueError(
                f"Requested {args.validate_samples} validation paths but only {len(val_paths_subset)} are available."
            )
        print(f"Validation dataset: {len(val_paths_subset)} disjoint stratified samples.")
        data_manifests["validation"] = _manifest_record(val_paths_subset, args.data_path_train)

        def rep_data_gen_val():
            return representative_data_gen(val_paths_subset, cfg, num_samples=len(val_paths_subset))

        def samples_at(seconds: float, sample_rate: int = cfg["sample_rate"]):
            return representative_data_gen(
                val_paths_subset,
                {**cfg, "chunk_duration": seconds, "sample_rate": sample_rate},
                num_samples=ANY_LENGTH_SAMPLES,
            )
    else:
        print("Calibrating and validating on random noise: the model is not fit for use.")

        def noise(seconds: float, count: int, sample_rate: int = cfg["sample_rate"]):
            for _ in tqdm(range(count), desc="Random samples", unit="sample"):
                samples = np.random.randn(1, int(sample_rate * seconds)).astype(np.float32)
                if hybrid:
                    yield [hybrid_input(samples[0], cfg["spec_width"])[None]]
                    continue
                yield [peak_normalize(samples)[..., None]]

        def rep_data_gen(num_samples: int | None = None):
            return noise(cfg["chunk_duration"], args.num_samples if num_samples is None else num_samples)

        def rep_data_gen_val():
            return rep_data_gen(num_samples=args.validate_samples)

        def samples_at(seconds: float, sample_rate: int = cfg["sample_rate"]):
            return noise(seconds, ANY_LENGTH_SAMPLES, sample_rate)

    # Conversion is staged beside the destination and promoted atomically only
    # after every numerical quality gate passes.  A failed conversion must
    # never leave a release-looking .tflite artifact behind.
    output_dir = os.path.dirname(os.path.abspath(args.output_path))
    with tempfile.NamedTemporaryFile(
        prefix=".quantizing-", suffix=".tflite", dir=output_dir, delete=False
    ) as tmp_handle:
        tmp_path = tmp_handle.name
    report: dict = {
        "output_path": args.output_path,
        "chunk_duration": cfg["chunk_duration"],
        "sample_rate": cfg["sample_rate"],
        "quantization": "ptq",
        "activation_range_percentile": ACTIVATION_RANGE_PERCENTILE,
        "frontend_range_percentile": FRONTEND_RANGE_PERCENTILE,
        "pwl_split": {"yt": SPLIT_YT} if can_split(model) else None,
        "per_tensor": args.per_tensor,
        "output_step_per_class": class_logit_max is not None,
        "random_calibration": args.random_calibration,
        "quality_gate_passed": False,
        "data_manifests": data_manifests,
    }

    try:
        # The INT8 graph of a raw PWL frontend is its float-exact two-exposure rewrite (conversion.pwl_split);
        # validation below still compares against the float model itself.
        if can_split(model):
            print(f"Two-exposure PWL: the frontend's band magnitude and compressor split at y = {SPLIT_YT:g}")
        convert_to_tflite(
            split_pwl(model) if can_split(model) else model,
            rep_data_gen,
            tmp_path,
            per_tensor=args.per_tensor,
            class_logit_max=class_logit_max,
        )

        n_runs = max(1, args.batch_validate) if args.batch_validate > 0 else 1
        all_metrics: list[dict] = []
        for run_idx in range(n_runs):
            if n_runs > 1:
                print(f"\n--- Validation run {run_idx + 1}/{n_runs} ---")
            val_metrics = validate_models(model, tmp_path, rep_data_gen_val, logits=args.output_activation == "logit")
            all_metrics.append(val_metrics)

        # Aggregate metrics across runs. Input manifests are deterministic, so
        # repeated runs measure runtime repeatability rather than resampling.
        if n_runs > 1:
            print(f"\n--- Batch validation summary ({n_runs} runs) ---")
            gated = ["probability_cosine_mean", "probability_cosine_p05"]
            for key in [*gated, "cosine_mean", "cosine_p05", "mse_mean", "mae_mean", "pearson_mean"]:
                vals = [m[key] for m in all_metrics]
                worst = min(vals) if "cosine" in key or "pearson" in key else max(vals)
                mean = np.mean(vals)
                print(f"  {key}: mean={mean:.6f}  worst={worst:.6f}")
            report["batch_validation"] = {"n_runs": n_runs, "all_metrics": all_metrics}
            val_metrics = dict(all_metrics[0])
            val_metrics.update({key: min(m[key] for m in all_metrics) for key in gated})
        else:
            val_metrics = all_metrics[0]
        report["validation"] = val_metrics

        failures = gate_failures(val_metrics, args.min_cosine_sim, args.min_cosine_p05)
        if failures:
            report["quality_gate_failures"] = failures
            _write_report(args.report_json, report)
            raise RuntimeError("Quantization quality check failed: " + "; ".join(failures))

        report["quality_gate_passed"] = True
        os.replace(tmp_path, args.output_path)
        tmp_path = ""
        print(f"TFLite model validated and saved to {args.output_path}")

        # Every artifact this command writes emits logits then, the Keras model as well: a bundle whose .keras returned
        # probabilities while its .tflite returned logits would need two contracts. It has the trained length.
        if f"{family}_FP32.keras" in written:
            float_model.save(f"{family}_FP32.keras")
            print(f"Keras model with logits saved to {family}_FP32.keras")

        # The config beside the model says how it must be driven: its input length and whether it emits logits.
        _save_contract(args.output_path, cfg)

        validation_batches = [sample[0] for sample in rep_data_gen_val()]
        validation_data = np.concatenate(validation_batches, axis=0)
        if validation_data.shape[0] > 25:
            validation_data = pick_random_samples(validation_data, 25)
        val_path = os.path.splitext(args.output_path)[0] + "_validation_data.npz"
        np.savez_compressed(val_path, data=validation_data)
        print(f"Validation data saved to {val_path}")

        # Backbone / classifier split. Opt-in: the firmware still runs a single
        # network, so the pair is produced only when it is asked for. The
        # monolithic model above is converted either way, which is what the
        # board flashes; the split artifacts are what travels over the air.
        if args.split_head:
            report["split"] = _convert_split_head(model, cfg, args, rep_data_gen, rep_data_gen_val, class_logit_max)
        elif args.backbone_path:
            report["split"] = _convert_head_only(model, cfg, args, rep_data_gen, rep_data_gen_val, class_logit_max)

        # The float files, for inputs of any length
        logits = args.output_activation == "logit"
        if args.export_fp16:
            report["fp16"] = (
                _export_hybrid_fp16(float_model, f"{fp16}.tflite", samples_at, logits, float_cfg)
                if hybrid
                else _export_fp16(float_model, f"{fp16}.tflite", samples_at, logits, fp16_rates)
            )
            _save_contract(f"{fp16}.tflite", float_cfg)
        if args.export_onnx:
            report["onnx"] = _export_onnx(
                float_model, f"{family}_FP32{rate_ending}.onnx", samples_at, logits, float_cfg
            )

        report["model_size_bytes"] = os.path.getsize(args.output_path)
        report["keras_size_bytes"] = os.path.getsize(args.checkpoint_path)
        report["compression_ratio"] = report["keras_size_bytes"] / max(report["model_size_bytes"], 1)
        report["config"] = cfg
        _write_report(args.report_json, report)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == "__main__":
    main()
