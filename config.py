from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    languages: List[str] = field(default_factory=lambda: ["English", "Swahili", "Luganda", "Runyankore"])
    pivot: str = "English"
    bridge: str = "Luganda"          # related language used to repair drift
    repair_target: str = "Runyankore"
    # features
    char_ngram: tuple = (2, 5)
    max_features: int = 6000
    min_df: int = 2
    svd_dim: int = 128
    # alignment
    train_frac: float = 0.7
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    sinkhorn_reg: float = 0.05
    sinkhorn_iters: int = 50
    clspa_rounds: int = 5
    budgets: List[int] = field(default_factory=lambda: [100, 250, 500, 1000, 1500, 2000])
    # repair
    repair_ngram: tuple = (2, 4)
    repair_gap: float = 0.02
    repair_quantile: float = 0.90
    # LES
    richness_cap: float = 1.5
    bootstrap: int = 1000
    # topics
    n_topics: int = 12
