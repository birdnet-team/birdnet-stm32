"""CLI entry point for TFLite conversion."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from typing import Any

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from birdnet_stm32.audio.activity import pick_random_samples
from birdnet_stm32.conversion.pwl_split import SPLIT_YT, can_split, split_pwl
from birdnet_stm32.conversion.quantize import (
    ACTIVATION_RANGE_PERCENTILE,
    FRONTEND_RANGE_PERCENTILE,
    calibration_source,
    convert_to_tflite,
    representative_data_gen,
    stratified_sample_paths,
)
from birdnet_stm32.conversion.split import (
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
from birdnet_stm32.conversion.validate import cosine_similarity, parity_metrics, validate_models
from birdnet_stm32.data.dataset import load_file_paths_from_directory
from birdnet_stm32.models.frontend import hybrid_fft_bins, normalize_frontend_name
from birdnet_stm32.models.runners import ChainedTFLiteRunner, TFLiteRunner, load_keras_model
from birdnet_stm32.training.config import ModelConfig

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
            "What the converted model emits. 'logit' (default, every release from 1.5) removes the "
            "final sigmoid before conversion, so the output stays off the INT8 1/256 probability grid: "
            "measured +0.021 (raw) and +0.044 (hybrid) catalog cMAP. The caller applies the sigmoid, "
            "or compares logits against log(t/(1-t)); see docs/inference.md. A config recording "
            "the choice is written next to the model."
        ),
    )
    parser.add_argument("--output_path", type=str, default="", help="Output .tflite path")
    parser.add_argument("--data_path_train", type=str, default="", help="Training data directory for rep. dataset")
    parser.add_argument("--num_samples", type=int, default=1024, help="Representative dataset samples")
    parser.add_argument("--validate_samples", type=int, default=256, help="Validation samples")
    parser.add_argument(
        "--min_cosine_sim",
        type=float,
        default=0.95,
        help="Minimum mean cosine similarity threshold. Conversion fails if below (0 to disable).",
    )
    parser.add_argument(
        "--min_cosine_p05",
        type=float,
        default=0.90,
        help="Minimum fifth-percentile cosine similarity (0 to disable).",
    )
    parser.add_argument(
        "--per_tensor",
        action="store_true",
        default=False,
        help="Use per-tensor quantization instead of per-channel (default). Per-channel is more accurate.",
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
        "--export_onnx",
        action="store_true",
        default=False,
        help="Also export an ONNX model (requires tf2onnx).",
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


def _export_and_validate_onnx(model, output_path: str, validation_gen) -> dict:
    """Atomically export ONNX and require checker/runtime parity to pass."""
    try:
        import onnx
        import onnxruntime as ort
        import tf2onnx  # noqa: F401 - required by Keras' ONNX exporter
    except ImportError as exc:
        raise RuntimeError("ONNX export requires tf2onnx, onnx, and onnxruntime") from exc

    output_dir = os.path.dirname(os.path.abspath(output_path))
    with tempfile.NamedTemporaryFile(
        prefix=".exporting-onnx-",
        suffix=".onnx",
        dir=output_dir,
        delete=False,
    ) as handle:
        temporary_path = handle.name
    try:
        signature = [tf.TensorSpec(model.input_shape, tf.float32, name="input")]
        model.export(
            temporary_path,
            format="onnx",
            input_signature=signature,
            verbose=False,
        )
        onnx_model = onnx.load(temporary_path)
        onnx.checker.check_model(onnx_model, full_check=True)
        session = ort.InferenceSession(temporary_path, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        cosines: list[float] = []
        maximum_errors: list[float] = []
        squared_errors: list[float] = []
        for item in validation_gen():
            sample = np.asarray(item[0], dtype=np.float32)
            model_inputs = [sample] if isinstance(model._inputs_struct, (list, tuple)) else sample  # noqa: SLF001
            keras_output = np.asarray(model(model_inputs, training=False))
            onnx_output = np.asarray(session.run(None, {input_name: sample})[0])
            cosines.append(cosine_similarity(keras_output.ravel(), onnx_output.ravel()))
            maximum_errors.append(float(np.max(np.abs(keras_output - onnx_output))))
            squared_errors.append(float(np.mean((keras_output - onnx_output) ** 2)))
            if len(cosines) >= 16:
                break
        if not cosines:
            raise RuntimeError("ONNX validation generator yielded no samples")

        report: dict[str, Any] = {
            "checker_passed": True,
            "runtime": "onnxruntime",
            "validation_samples": len(cosines),
            "cosine_mean": float(np.mean(cosines)),
            "cosine_min": float(np.min(cosines)),
            "max_abs_error": float(np.max(maximum_errors)),
            "mse_mean": float(np.mean(squared_errors)),
            "opset": max((item.version for item in onnx_model.opset_import), default=0),
        }
        if report["cosine_min"] < 0.9999 or report["max_abs_error"] > 1e-4:
            raise RuntimeError(f"ONNX runtime parity failed: {report}")
        os.replace(temporary_path, output_path)
        temporary_path = ""
        report["size_bytes"] = os.path.getsize(output_path)
        return report
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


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
        )

        failures = []
        if args.min_cosine_sim > 0 and chained_metrics["cosine_mean"] < args.min_cosine_sim:
            failures.append(f"chained mean cosine {chained_metrics['cosine_mean']:.6f} < {args.min_cosine_sim:.4f}")
        if args.min_cosine_p05 > 0 and chained_metrics["cosine_p05"] < args.min_cosine_p05:
            failures.append(f"chained p05 cosine {chained_metrics['cosine_p05']:.6f} < {args.min_cosine_p05:.4f}")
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
        )

        failures = []
        if args.min_cosine_sim > 0 and chained_metrics["cosine_mean"] < args.min_cosine_sim:
            failures.append(f"chained mean cosine {chained_metrics['cosine_mean']:.6f} < {args.min_cosine_sim:.4f}")
        if args.min_cosine_p05 > 0 and chained_metrics["cosine_p05"] < args.min_cosine_p05:
            failures.append(f"chained p05 cosine {chained_metrics['cosine_p05']:.6f} < {args.min_cosine_p05:.4f}")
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

    # Resolve config path
    if not args.model_config:
        args.model_config = os.path.splitext(args.checkpoint_path)[0] + "_model_config.json"
    if not os.path.isfile(args.model_config):
        raise FileNotFoundError(f"Model config JSON not found: {args.model_config}")
    cfg = ModelConfig.load(args.model_config).to_dict()

    # Load model
    model = load_keras_model(args.checkpoint_path)
    print(f"Loaded model from {args.checkpoint_path}")

    if args.output_activation == "logit":
        # Remove the final sigmoid so the model emits logits. Quantizing
        # probabilities puts every score on a 1/256 grid, which floors everything
        # below ~0.002 and ties the rest; logits keep their resolution.
        head = model.layers[-1]
        if getattr(head, "activation", None) is None or head.activation.__name__ != "sigmoid":
            raise ValueError(
                f"--output_activation logit expects a sigmoid output layer, found "
                f"{type(head).__name__} with activation {getattr(head, 'activation', None)}"
            )
        head.activation = tf.keras.activations.linear
        cfg["output_activation"] = "logit"
        print("Output activation: logit (the final sigmoid is left to the caller)")
        # Every artifact this command writes then emits logits: the TFLite model,
        # the ONNX export (exported from this same stripped model), and this
        # checkpoint. A bundle whose .keras returned probabilities while its
        # .tflite returned logits would need two contracts to describe one model.
        logit_keras = os.path.splitext(args.output_path)[0] + ".keras"
        model.save(logit_keras)
        print(f"Logit checkpoint saved to {logit_keras}")

    # Only the deployed model's output step depends on it; the converted model's config does not carry it.
    class_logit_max = cfg.pop("class_logit_max") or None
    if args.output_activation != "logit" or args.per_tensor:
        class_logit_max = None

    # Build representative dataset generator
    data_manifests: dict[str, dict] = {}
    if os.path.isdir(args.data_path_train):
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
    else:
        print("No training data directory provided; generating random representative dataset.")

        def rep_data_gen(num_samples: int | None = None):
            count = args.num_samples if num_samples is None else num_samples
            sr = int(cfg["sample_rate"])
            cd = cfg["chunk_duration"]
            T = int(sr * cd)
            spec_width = int(cfg["spec_width"])
            n_fft = int(cfg["fft_length"])
            frontend = normalize_frontend_name(cfg["audio_frontend"])
            num_mels = int(cfg["num_mels"])
            fft_bins = hybrid_fft_bins(n_fft)
            for _ in tqdm(range(count), desc="Random samples", unit="sample"):
                if frontend == "librosa":
                    yield [np.random.rand(1, num_mels, spec_width, 1).astype(np.float32)]
                elif frontend == "hybrid":
                    yield [np.random.rand(1, fft_bins, spec_width, 1).astype(np.float32)]
                else:
                    yield [np.random.randn(1, T, 1).astype(np.float32)]

        def rep_data_gen_val():
            return rep_data_gen(num_samples=args.validate_samples)

    # Output path
    if not args.output_path:
        args.output_path = os.path.splitext(args.checkpoint_path)[0] + "_quantized.tflite"

    # Conversion is staged beside the destination and promoted atomically only
    # after every numerical quality gate passes.  A failed conversion must
    # never leave a release-looking .tflite artifact behind.
    output_dir = os.path.dirname(os.path.abspath(args.output_path))
    os.makedirs(output_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".quantizing-", suffix=".tflite", dir=output_dir, delete=False
    ) as tmp_handle:
        tmp_path = tmp_handle.name
    report: dict = {
        "output_path": args.output_path,
        "quantization": "ptq",
        "activation_range_percentile": ACTIVATION_RANGE_PERCENTILE,
        "frontend_range_percentile": FRONTEND_RANGE_PERCENTILE,
        "pwl_split": {"yt": SPLIT_YT} if can_split(model) else None,
        "per_tensor": args.per_tensor,
        "output_step_per_class": class_logit_max is not None,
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
            val_metrics = validate_models(model, tmp_path, rep_data_gen_val)
            all_metrics.append(val_metrics)

        # Aggregate metrics across runs. Input manifests are deterministic, so
        # repeated runs measure runtime repeatability rather than resampling.
        if n_runs > 1:
            print(f"\n--- Batch validation summary ({n_runs} runs) ---")
            for key in ["cosine_mean", "cosine_p05", "mse_mean", "mae_mean", "pearson_mean"]:
                vals = [m[key] for m in all_metrics]
                worst = min(vals) if "cosine" in key or "pearson" in key else max(vals)
                mean = np.mean(vals)
                print(f"  {key}: mean={mean:.6f}  worst={worst:.6f}")
            report["batch_validation"] = {"n_runs": n_runs, "all_metrics": all_metrics}
            val_metrics = dict(all_metrics[0])
            val_metrics["cosine_mean"] = min(m["cosine_mean"] for m in all_metrics)
            val_metrics["cosine_p05"] = min(m["cosine_p05"] for m in all_metrics)
        else:
            val_metrics = all_metrics[0]
        report["validation"] = val_metrics

        failures = []
        cos_mean = val_metrics["cosine_mean"]
        cos_p05 = val_metrics["cosine_p05"]
        if args.min_cosine_sim > 0 and cos_mean < args.min_cosine_sim:
            failures.append(f"mean cosine {cos_mean:.6f} < {args.min_cosine_sim:.4f}")
        if args.min_cosine_p05 > 0 and cos_p05 < args.min_cosine_p05:
            failures.append(f"p05 cosine {cos_p05:.6f} < {args.min_cosine_p05:.4f}")
        if failures:
            report["quality_gate_failures"] = failures
            _write_report(args.report_json, report)
            raise RuntimeError("Quantization quality check failed: " + "; ".join(failures))

        report["quality_gate_passed"] = True
        os.replace(tmp_path, args.output_path)
        tmp_path = ""
        print(f"TFLite model validated and saved to {args.output_path}")

        # A config beside the model, so a bundle carries how it must be driven:
        # the frontend, the input geometry, and whether it emits logits.
        config_path = os.path.splitext(args.output_path)[0] + "_model_config.json"
        ModelConfig.from_dict(cfg).save(config_path)
        print(f"Model config saved to {config_path}")

        # Save validation data
        # Save labels only for a model that passed the gate.
        if cfg.get("class_names"):
            labels_path = os.path.splitext(args.output_path)[0] + "_labels.txt"
            with open(labels_path, "w", encoding="utf-8") as handle:
                handle.writelines(f"{name}\n" for name in cfg["class_names"])
            print(f"Labels saved to {labels_path}")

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

        # ONNX export
        if args.export_onnx:
            onnx_path = os.path.splitext(args.output_path)[0] + ".onnx"
            report["onnx_validation"] = _export_and_validate_onnx(model, onnx_path, rep_data_gen_val)
            report["onnx_path"] = onnx_path
            print(f"ONNX model validated and saved to {onnx_path}")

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
