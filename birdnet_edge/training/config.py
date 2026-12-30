"""Model configuration dataclass with JSON serialization and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Fields of the 2.6 config that carry a fixed value now, and the value a config must have to load.
_FIXED_FIELDS = {
    "audio_frontend": "raw",
    "mag_scale": "pwl",
    "raw_magnitude": "l1",
    "raw_overlap": 2,
    "raw_bank": "fused",
    "raw_exposure_gain": 16.0,
    "raw_exposure_mode": "compress",
    "head_pooling": "gap",
    "frontend_trainable": False,
}
_UNSUPPORTED = "This config describes a model that this version does not build ({reason}); use release 2.6 of the repository for it."


@dataclass
class ModelConfig:
    """Model configuration for training, conversion, and deployment.

    Attributes:
        sample_rate: Audio sample rate in Hz.
        num_mels: Number of frontend bands.
        spec_width: Frontend frames per chunk.
        chunk_duration: Audio chunk duration in seconds.
        output_activation: What the converted model emits: 'sigmoid'
            probabilities or raw 'logit' scores. A logit model leaves
            the sigmoid to the caller, which keeps the output off the INT8
            1/256 probability grid; see docs/inference.md.
        embeddings_size: Channels of the backbone's top conv (the pooled embedding).
        backbone: 'efficientnet_b0_n6' (N6-B0) or 'efficientnet_b0_n6w' (that with wider bottlenecks).
        b0_blocks: The backbone's stage table when it is not the backbone's own (expand,
            kernel, repeats, channels, first stride per stage); empty for the default table.
        dropout_rate: Dropout rate before classifier head.
        learned_filterbank: Whether the frontend's filters have a learned frequency spread. The checkpoint holds
            them as plain taps, so such a model is evaluated and converted like any other.
        num_classes: Number of output classes.
        class_names: Ordered list of class label strings.
        class_is_bird: Whether each class is a bird; ``select-classes`` always keeps the others. Empty when it
            is not known (configs up to 2.6), which leaves ``select-classes`` with the labels.
        class_logit_max: Highest training logit per class, written by ``finetune-head``; ``convert`` turns it
            into an output step per class. Empty without it.
    """

    # Audio
    sample_rate: int = 24000
    num_mels: int = 128
    spec_width: int = 448
    chunk_duration: float = 2.5
    output_activation: str = "sigmoid"

    # Model architecture
    embeddings_size: int = 1280
    backbone: str = "efficientnet_b0_n6"
    b0_blocks: list[list[int]] = field(default_factory=list)
    dropout_rate: float = 0.5
    learned_filterbank: bool = False

    # Classes
    num_classes: int = 0
    class_names: list[str] = field(default_factory=list)
    class_is_bird: list[bool] = field(default_factory=list)
    class_logit_max: list[float] = field(default_factory=list)

    # -- Validation ----------------------------------------------------------

    _VALID_OUTPUT_ACTIVATIONS = frozenset({"sigmoid", "logit"})
    _VALID_BACKBONES = frozenset({"efficientnet_b0_n6", "efficientnet_b0_n6w"})

    def __post_init__(self) -> None:
        """Validate field values after initialization."""
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.num_mels <= 0:
            raise ValueError(f"num_mels must be positive, got {self.num_mels}")
        if self.spec_width <= 0:
            raise ValueError(f"spec_width must be positive, got {self.spec_width}")
        if self.chunk_duration <= 0:
            raise ValueError(f"chunk_duration must be positive, got {self.chunk_duration}")
        if self.output_activation not in self._VALID_OUTPUT_ACTIVATIONS:
            raise ValueError(
                f"output_activation '{self.output_activation}' not in {sorted(self._VALID_OUTPUT_ACTIVATIONS)}"
            )
        if self.backbone not in self._VALID_BACKBONES:
            raise ValueError(f"backbone '{self.backbone}' not in {sorted(self._VALID_BACKBONES)}")
        if any(len(b) != 5 for b in self.b0_blocks):
            raise ValueError(
                f"b0_blocks stages must be (expand, kernel, repeats, channels, stride), got {self.b0_blocks}"
            )
        if not 0 <= self.dropout_rate < 1:
            raise ValueError(f"dropout_rate must be in [0, 1), got {self.dropout_rate}")
        if self.num_classes < 0:
            raise ValueError(f"num_classes must be >= 0, got {self.num_classes}")
        if self.class_names and len(self.class_names) != self.num_classes:
            raise ValueError(f"class_names length ({len(self.class_names)}) != num_classes ({self.num_classes})")
        for name in ("class_is_bird", "class_logit_max"):
            if (values := getattr(self, name)) and len(values) != self.num_classes:
                raise ValueError(f"{name} length ({len(values)}) != num_classes ({self.num_classes})")

    # -- Serialization -------------------------------------------------------

    def to_dict(self) -> dict:
        """Convert to a plain dict suitable for JSON serialization."""
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """Write config to a JSON file.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        """Create a ModelConfig from a dict.

        Configs of 2.6 carry fields that have a fixed value now (the frontend's design, the DS-CNN
        sizes, ``fft_length``); they are checked and dropped.

        Args:
            data: Dictionary of config values.

        Returns:
            Validated ModelConfig instance.

        Raises:
            ValueError: The config describes a model that this version does not build.
        """
        if data.get("backbone") not in cls._VALID_BACKBONES:
            raise ValueError(_UNSUPPORTED.format(reason=f"backbone {data.get('backbone')!r}"))
        for key, fixed in _FIXED_FIELDS.items():
            if key in data and data[key] != fixed:
                raise ValueError(_UNSUPPORTED.format(reason=f"{key} is {data[key]!r}, not {fixed!r}"))
        if data.get("input_compression", "none") != "none":
            raise ValueError(_UNSUPPORTED.format(reason=f"input_compression is {data['input_compression']!r}"))
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})

    @classmethod
    def load(cls, path: str | Path) -> ModelConfig:
        """Load config from a JSON file.

        Args:
            path: Path to JSON config file.

        Returns:
            Validated ModelConfig instance.

        Raises:
            FileNotFoundError: If path does not exist.
            ValueError: The config describes a model that this version does not build.
        """
        path = Path(path)
        data = json.loads(path.read_text())
        return cls.from_dict(data)
