"""CLI entry point for birdnet-stm32.

Usage:
    python -m birdnet_stm32 detect ...
    python -m birdnet_stm32 select-classes ...
    python -m birdnet_stm32 train ...
    python -m birdnet_stm32 finetune-head ...
    python -m birdnet_stm32 equalize ...
    python -m birdnet_stm32 convert ...
    python -m birdnet_stm32 evaluate ...
    python -m birdnet_stm32 measure-operational ...
    python -m birdnet_stm32 deploy ...
    python -m birdnet_stm32 board-test ...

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
    usage = f"Usage: birdnet-stm32 {{{','.join(COMMANDS)}}}"
    if len(sys.argv) < 2:
        print(usage)
        sys.exit(1)

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"Unknown command: {command}")
        print(usage)
        sys.exit(1)
    # Remove the subcommand from argv so argparse in each module sees correct args
    sys.argv = [f"birdnet-stm32 {command}"] + sys.argv[2:]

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
        importlib.import_module(f"birdnet_stm32.cli.{command.replace('-', '_')}").main()
    except ModuleNotFoundError as exc:
        module = (exc.name or "").partition(".")[0]
        if module not in EXTRA_OF:
            raise
        extra = EXTRA_OF[module]
        sys.exit(
            f"Error: '{command}' needs the package '{module}'; install it with: pip install \"birdnet-stm32[{extra}]\""
        )


if __name__ == "__main__":
    main()
