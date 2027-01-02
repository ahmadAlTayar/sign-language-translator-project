"""Training configuration, filled from configs/train.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.data.config import PROJECT_ROOT, _resolve

DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"


@dataclass
class ModelConfig:
    pretrained: str = "t5-small"
    part_dim: int = 128
    conv_layers: int = 2
    dropout: float = 0.1
    motion: bool = True
    hand_shape: bool = True


@dataclass
class OptimConfig:
    epochs: int = 60
    lr: float = 1e-4
    frontend_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    precision: str = "bf16"
    monitor: str = "val_loss"
    patience: int = 10
    log_every: int = 100
    seed: int = 0

    def __post_init__(self) -> None:
        if self.precision not in ("bf16", "fp32"):
            raise ValueError(f'training.precision must be "bf16" or "fp32", got {self.precision!r}')
        if self.monitor not in ("val_loss", "val_bleu"):
            raise ValueError(f'training.monitor must be "val_loss" or "val_bleu", got {self.monitor!r}')


@dataclass
class EvalConfig:
    batch_size: int = 64
    max_new_tokens: int = 128
    num_beams: int = 1
    num_examples: int = 5


@dataclass
class TrainConfig:
    run_name: str = "t5small_v2"
    data_config: Path = PROJECT_ROOT / "configs" / "data.yaml"
    output_dir: Path = PROJECT_ROOT / "outputs" / "runs"
    model: ModelConfig = field(default_factory=ModelConfig)
    training: OptimConfig = field(default_factory=OptimConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        self.data_config = _resolve(self.data_config)
        self.output_dir = _resolve(self.output_dir)
        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)
        if isinstance(self.training, dict):
            self.training = OptimConfig(**self.training)
        if isinstance(self.evaluation, dict):
            self.evaluation = EvalConfig(**self.evaluation)

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_name


def load_train_config(path: str | Path = DEFAULT_TRAIN_CONFIG) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return TrainConfig(**raw)
