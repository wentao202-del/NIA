"""Explicit experiment settings; no machine-specific paths."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from model import ModelConfig


@dataclass
class DataConfig:
    sampling_rate: int = 250
    full_channels: int = 63
    selected_channels: list[str] | None = None
    visual_depths: list[int] = field(default_factory=lambda: [33, 66, 100])
    train_concepts: int = 1654
    train_images: int = 10
    train_repetitions: int = 4
    test_concepts: int = 200
    test_images: int = 1
    test_repetitions: int = 80
    normalization: str = "mvnn"


@dataclass
class TrainingConfig:
    epochs: int = 200
    batch_size: int = 1024
    learning_rate: float = 8e-4
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (.9, .999)
    checkpoint_selection: str = "test_top1"
    workers: int = 0
    drop_last: bool = True

    def __post_init__(self):
        self.betas = tuple(self.betas)
        if min(self.epochs, self.batch_size, self.learning_rate) <= 0:
            raise ValueError("Epochs, batch size, and learning rate must be positive")
        if self.checkpoint_selection not in {"test_top1", "last"}:
            raise ValueError("checkpoint_selection must be test_top1 or last")


@dataclass
class ExperimentConfig:
    name: str
    dataset: str
    protocol: str
    subjects: list[int]
    seeds: list[int]
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig

    def __post_init__(self):
        if self.dataset not in {"things_eeg", "things_meg"} or self.protocol not in {"intra", "inter"}:
            raise ValueError("Use a THINGS EEG/MEG intra/inter protocol")
        if not self.subjects or len(set(self.subjects)) != len(self.subjects):
            raise ValueError("Participant identifiers must be nonempty and unique")
        if self.protocol == "inter" and len(self.subjects) < 2:
            raise ValueError("Inter-subject training requires at least two participants")
        if len(self.data.visual_depths) != self.model.levels:
            raise ValueError("Select one frozen visual feature depth per hierarchy level")
        if self.data.selected_channels is not None:
            if len(set(self.data.selected_channels)) != len(self.data.selected_channels):
                raise ValueError("Selected channels must be unique")
            expected = len(self.data.selected_channels)
        else:
            expected = self.data.full_channels
        if self.model.channels != expected:
            raise ValueError("Model sensor count differs from the data selection")
        if self.data.test_images != 1:
            raise ValueError("The retrieval benchmark uses one test image per concept")

    @classmethod
    def from_dict(cls, values):
        return cls(**{**values, "data": DataConfig(**values["data"]),
                      "model": ModelConfig(**values["model"]),
                      "training": TrainingConfig(**values["training"])})

    def to_dict(self):
        return asdict(self)

    def train_subjects(self, test_subject):
        if test_subject not in self.subjects:
            raise ValueError(f"Participant {test_subject} is outside this protocol")
        return [test_subject] if self.protocol == "intra" else [s for s in self.subjects if s != test_subject]


def load_config(path):
    return ExperimentConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
