"""CLI entry point for birdnet-edge.

Usage:
    python -m birdnet_edge detect ...
    python -m birdnet_edge select-classes ...
    python -m birdnet_edge train ...
    python -m birdnet_edge finetune-head ...
    python -m birdnet_edge equalize ...
    python -m birdnet_edge convert ...
    python -m birdnet_edge evaluate ...
    python -m birdnet_edge measure-operational ...
    python -m birdnet_edge deploy ...
    python -m birdnet_edge board-test ...

``detect`` and ``deploy`` run on the base install; the other commands need an extra (``EXTRA_OF``).
"""

import importlib
import os
import sys

COMMANDS = (
    "detect",
    "select-classes",
    "train",
    "finetune-head",
    "equalize",
    "convert",
    "evaluate",
    "measure-operational",
    "deploy",
    "board-test",
)

# The extra of pyproject.toml that brings a module the base install does not have.
EXTRA_OF = {
    "tensorflow": "train",
    "keras": "train",
    "sklearn": "train",
    "matplotlib": "train",
    "tqdm": "train",
    "pandas": "train",
    "serial": "deploy",
    "tf2onnx": "release",
    "onnx": "release",
    "onnxruntime": "release",
    "sounddevice": "microphone",
}


def main():
    """Dispatch to the appropriate CLI subcommand."""
    usage = f"Usage: birdnet-edge {{{','.join(COMMANDS)}}}"
    if len(sys.argv) < 2:
        print(usage)
        sys.exit(1)

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"Unknown command: {command}")
        print(usage)
        sys.exit(1)
    # Remove the subcommand from argv so argparse in each module sees correct args
    sys.argv = [f"birdnet-edge {command}"] + sys.argv[2:]

    if command in ("train", "finetune-head"):
        # Must precede the first numpy import. Training forks loader workers from
        # a process that later runs numpy BLAS itself (the mel projection in
        # file-level validation); with a multithreaded OpenBLAS pool that main
        # process can deadlock after the fork. TensorFlow does not use
        # OpenBLAS, so one BLAS thread costs training nothing. The embedding
        # pass of finetune-head forks loader workers too.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        if command == "train":
            os.environ.setdefault("OMP_NUM_THREADS", "1")

    try:
        importlib.import_module(f"birdnet_edge.cli.{command.replace('-', '_')}").main()
    except ModuleNotFoundError as exc:
        module = (exc.name or "").partition(".")[0]
        if module not in EXTRA_OF:
            raise
        extra = EXTRA_OF[module]
        sys.exit(
            f"Error: '{command}' needs the package '{module}'; install it with: pip install \"birdnet-edge[{extra}]\""
        )


if __name__ == "__main__":
    main()
