"""CLI entry point that cuts a converted model down to a species list or to the species of a place.

Non-bird classes are always kept. The config marks them (``class_is_bird``). Without the mark they are the labels in
``ALWAYS_KEPT`` and, in the label form ``<scientific>_<common>``, those that repeat one name.
"""

import argparse
import re
from pathlib import Path

import numpy as np

from birdnet_edge.conversion.select_classes import select_outputs
from birdnet_edge.training.config import ModelConfig

ALWAYS_KEPT = {"homo_sapiens", "canis_familiaris", "human", "dog", "engine", "power_tools", "siren", "gun", "noise"}
WEEKS = 48  # the geomodel counts four weeks per month


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        prog="python -m birdnet_edge select-classes",
        description="Cut an INT8 model down to a species list, to the most likely species of a place, or to a list "
        "filled up with the latter. Nothing is retrained and every kept score stays the same.",
    )
    p.add_argument("--model_path", required=True, help="INT8 .tflite model, or the classifier half of a split one")
    p.add_argument("--model_config", required=True, help="The model's _model_config.json")
    p.add_argument("--output_path", required=True, help="Output .tflite; its config and labels are written next to it")
    p.add_argument(
        "--species_list", help="Species to keep, one per line: the model's label, or a scientific or common name"
    )
    p.add_argument("--geomodel", help="BirdNET+ Geomodel .tflite; needs --location")
    p.add_argument("--geomodel_labels", help="Its labels file; default: the one next to it")
    p.add_argument(
        "--location",
        type=float,
        nargs=2,
        action="append",
        metavar=("LAT", "LON"),
        help="Place in decimal degrees; repeat it for several places, their scores are averaged",
    )
    p.add_argument(
        "--weeks", type=int, nargs="+", help=f"Weeks of the year to average, 1 to {WEEKS} (default: the whole year)"
    )
    p.add_argument("--num_species", type=int, default=300, help="Number of species to reach with --geomodel")
    args = p.parse_args()
    if not args.species_list and not args.geomodel:
        p.error("pass --species_list, --geomodel or both")
    if args.geomodel and not args.location:
        p.error("--geomodel needs at least one --location")
    if args.weeks and not all(1 <= w <= WEEKS for w in args.weeks):
        p.error(f"--weeks are 1 to {WEEKS}")
    return args


def _key(name: str) -> str:
    """A name without case, spaces and punctuation, as in the machine labels (``northern_cardinal``)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _keys(label: str) -> set[str]:
    """All names a label answers to: itself and, for ``<scientific>_<common>``, both halves."""
    halves = label.split("_", 1)
    return {_key(label), *(map(_key, halves) if " " in label or halves[0] == halves[-1] else ())}


def _one_name(label: str) -> bool:
    """Whether a ``<scientific>_<common>`` label repeats its name, as those of sounds without a species name do."""
    first, _, rest = label.partition("_")
    return first == rest


def listed(names: list[str], path: str) -> list[int]:
    """Indices of the outputs named in a species list."""
    index = {key: i for i, name in reversed(list(enumerate(names))) for key in _keys(name)}
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if unknown := [line for line in lines if _key(line) not in index]:
        raise SystemExit(f"{len(unknown)} listed species are not in the model, e.g. {unknown[:5]}")
    return sorted({index[_key(line)] for line in lines})


def geomodel_scores(args: argparse.Namespace, names: list[str]) -> np.ndarray:
    """Mean geomodel score of every output over the places and weeks; -1 for outputs the geomodel does not know."""
    from birdnet_edge.models.runners import allocated_interpreter

    interpreter = allocated_interpreter(model_path=args.geomodel)
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    total: np.ndarray | float = 0.0
    points = [(lat, lon, week) for lat, lon in args.location for week in args.weeks or range(1, WEEKS + 1)]
    for point in points:
        interpreter.set_tensor(inp["index"], np.array([point], np.float32))
        interpreter.invoke()
        total = total + interpreter.get_tensor(out["index"])[0]
    labels = args.geomodel_labels or re.sub(r"_(FP32|FP16)\.tflite$", "_Labels.txt", args.geomodel)
    score_of: dict[str, float] = {}
    rows = [line.split("\t") for line in Path(labels).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != np.size(total):
        raise SystemExit(f"{labels} has {len(rows)} labels, the geomodel {np.size(total)} outputs")
    for (_, scientific, common), score in zip(rows, np.asarray(total) / len(points), strict=True):
        score_of.setdefault(_key(common), float(score))
        score_of[_key(scientific)] = float(score)
    return np.array([max((score_of.get(key, -1.0) for key in _keys(name)), default=-1.0) for name in names])


def always_kept(names: list[str], is_bird: list[bool]) -> list[int]:
    """Indices of the non-bird outputs: by the config's mark, or by the labels when it is empty."""
    if is_bird:
        return [i for i, bird in enumerate(is_bird) if not bird]
    return [i for i, name in enumerate(names) if _keys(name) & ALWAYS_KEPT or _one_name(name)]


def select(names: list[str], args: argparse.Namespace, is_bird: list[bool]) -> list[int]:
    """Indices of the outputs to keep, in the model's order."""
    always = always_kept(names, is_bird)
    keep = [i for i in listed(names, args.species_list) if i not in always] if args.species_list else []
    if args.geomodel:
        scores = geomodel_scores(args, names)
        ranked = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
        fill = [i for i in ranked if i not in set(always) | set(keep)][: max(0, args.num_species - len(keep))]
        if fill:
            print(f"Geomodel: {len(fill)} species, mean score {scores[fill[0]]:.3f} to {scores[fill[-1]]:.4f}")
        keep += fill
    return sorted({*always, *keep})


def main() -> None:
    """Write the smaller model with its config and labels."""
    args = get_args()
    cfg = ModelConfig.load(args.model_config).to_dict()
    names = cfg["class_names"]
    keep = select(names, args, cfg["class_is_bird"])
    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(select_outputs(Path(args.model_path).read_bytes(), keep))
    cfg["num_classes"] = len(keep)
    for key in ("class_names", "class_is_bird", "class_logit_max"):
        cfg[key] = [cfg[key][i] for i in keep] if cfg[key] else []
    ModelConfig.from_dict(cfg).save(out.with_name(out.stem + "_model_config.json"))
    out.with_name(out.stem + "_labels.txt").write_text("".join(f"{names[i]}\n" for i in keep), encoding="utf-8")
    print(f"Saved {out} with {len(keep)} of {len(names)} outputs ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
