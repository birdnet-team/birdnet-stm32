"""BirdNET Edge: small INT8 bird sound models for PCs, single-board computers and microcontroller NPUs."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("birdnet-stm32")
except PackageNotFoundError:
    __version__ = "2.6.0"  # fallback when not installed
