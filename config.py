"""
Module for global configuration and hyperparameters of the gold forecasting project.
Contains settings for data collection, preprocessing, feature engineering, LSTM baseline model,
and placeholders for PSO and DE metaheuristic algorithms.
"""

from dataclasses import dataclass, field
from typing import List

@dataclass
class ModelConfig:
    # Data Collection Configuration
    ticker: str = "GC=F"
    interval: str = "1h"
    start_date: str = "2024-06-25"
    data_dir: str = "data"
    raw_data_path: str = "data/gold_raw.csv"
    
    # Feature Engineering Configuration
    ema_periods: List[int] = field(default_factory=lambda: [21, 55])
    rsi_period: int = 14
    fibonacci_ratios: List[float] = field(
        default_factory=lambda: [0.0, 0.236, 0.382, 0.5, 0.618, 0.764, 1.0, 1.618, 2.618]
    )
    fibonacci_window: int = 120  # Lookback window for Fibonacci Min/Max levels (e.g., 5 days/120 hours)
    
    # Sequence Processing Configuration
    lookback: int = 24  # Input window size (hours)
    horizon: int = 24   # Forecasting horizon size (hours)
    target_col: str = "Close"
    
    # LSTM Model Configuration
    hidden_size: int = 50
    dropout: float = 0.2
    learning_rate: float = 0.001
    epochs: int = 100
    batch_size: int = 32
    patience: int = 10
    
    # Output Directory & Paths
    outputs_dir: str = "outputs"
    best_model_path: str = "outputs/best_model.keras"
    metrics_csv_path: str = "outputs/evaluation_metrics.csv"
    metrics_png_path: str = "outputs/evaluation_metrics.png"
    
    # PSO (Particle Swarm Optimization) Placeholders for Future Implementation
    pso_enabled: bool = False
    pso_num_particles: int = 10
    pso_max_iter: int = 15
    pso_c1: float = 1.5
    pso_c2: float = 1.5
    pso_w: float = 0.5
    
    # DE (Differential Evolution) Placeholders for Future Implementation
    de_enabled: bool = False
    de_pop_size: int = 10
    de_max_iter: int = 15
    de_cr: float = 0.9
    de_f: float = 0.8
