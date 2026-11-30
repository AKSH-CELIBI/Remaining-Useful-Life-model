from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    window_size: int = 30
    feature_count: int = 15
    d_model: int = 128
    n_heads: int = 4
    num_layers: int = 3
    dropout: float = 0.1
    max_rul: float = 125.0
    seed: int = 42
    batch_size: int = 256
    epochs: int = 30
    learning_rate: float = 1e-3

    def __post_init__(self) -> None:
        if self.window_size < 1 or self.feature_count < 1:
            raise ValueError("window_size and feature_count must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
