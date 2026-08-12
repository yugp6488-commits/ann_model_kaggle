from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class Config:
    data_dir: Path
    output_dir: Path = Path("artifacts")
    seed: int = 42
    holdout_fraction: float = 0.30
    windows: tuple = (5, 15, 30)
    match_window: int = 25
    match_stride: int = 8
    batch_size: int = 1024
    # Every tenth post-PS point from every well provides enough variation for
    # the ANN while keeping the all-well CPU fit practical.
    train_row_stride: int = 10
    epochs: int = 35
    lr: float = 1e-3
    dropout: float = 0.15
    hidden_sizes: tuple = (256, 128, 64, 32)
    patience: int = 12
    max_plots: int = 6
