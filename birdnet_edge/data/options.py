"""Loader settings from command-line options, the same for ``train``, ``train --qat`` and ``finetune-head``.

The three steps fit the same model one after the other. Reading an option in one place keeps their targets and their
draw of the files the same.
"""

from __future__ import annotations

import argparse

from birdnet_edge.data.sidecar import load_field_table, load_label_sidecar


def target_settings(args: argparse.Namespace, classes: list[str]) -> dict:
    """How a chunk is chosen and labeled: ``load_dataset`` arguments."""
    return {
        "crop_policy": args.crop_policy,
        "teacher_cache": args.teacher_cache or None,
        "teacher_weight": args.teacher_weight,
        "teacher_background": args.teacher_weight > 0,  # the background-bird rule, wherever teacher targets are used
        "label_sidecar": load_label_sidecar(args.label_sidecar, classes) if args.label_sidecar else None,
    }


def draw_settings(args: argparse.Namespace) -> dict | None:
    """Which files a pass draws: ``ClassCappedPasses`` arguments, or ``None`` for every file (no class cap)."""
    if args.class_cap_per_epoch <= 0:
        return None
    return {
        "cap": args.class_cap_per_epoch,
        "floor": args.class_floor_per_epoch,
        "field": load_field_table(args.field_table) if args.field_table else None,
        "field_share": args.field_share,
        "per_recording": args.field_per_recording,
        "set_cap": args.field_set_cap,
        "empty_cap": args.field_empty_cap,
    }
