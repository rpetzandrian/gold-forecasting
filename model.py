"""
Module for LSTM model architecture.
Defines the baseline LSTM model using tf.keras.Sequential,
and lists physical devices for explicit hardware management (CPU/GPU/MPS).
Also provides a parameterized factory function for future metaheuristic optimization (PSO/DE).
"""

from typing import Tuple
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from config import ModelConfig

def check_devices() -> None:
    """
    Checks and logs physical devices available to TensorFlow (CPU, GPU, MPS, etc.)
    for explicit hardware visibility.
    """
    print("\n--- Hardware Configuration ---")
    devices = tf.config.list_physical_devices()
    for dev in devices:
        print(f"Detected physical device: {dev.name} ({dev.device_type})")
        
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"Total GPUs detected: {len(gpus)}. TensorFlow will automatically target GPU/Metal.")
    else:
        print("No GPU detected. Running on CPU.")
    print("------------------------------\n")

def build_lstm_model(config: ModelConfig, input_shape: Tuple[int, int]) -> Sequential:
    """
    Builds and compiles the default LSTM baseline model using configuration parameters.

    Args:
        config (ModelConfig): Configuration object containing hyperparameters.
        input_shape (Tuple[int, int]): Input feature shape (lookback, num_features).

    Returns:
        Sequential: Compiled tf.keras Sequential model.
    """
    check_devices()
    
    model = Sequential([
        # LSTM input shape: (lookback_steps, num_features)
        LSTM(units=config.hidden_size, input_shape=input_shape, name="LSTM_Layer"),
        Dropout(rate=config.dropout, name="Dropout_Layer"),
        # Output is forecasting horizon (predictions for next N steps)
        Dense(units=config.horizon, name="Dense_Output")
    ], name="LSTM_Gold_Baseline")
    
    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss="mse",
        metrics=["mae"]
    )
    
    print("LSTM Baseline Model built successfully.")
    model.summary()
    return model

def build_lstm_from_params(
    units: int,
    dropout: float,
    learning_rate: float,
    input_shape: Tuple[int, int],
    output_size: int
) -> Sequential:
    """
    Factory function to construct a custom LSTM model with arbitrary parameters.
    Used for PSO (Particle Swarm Optimization) and DE (Differential Evolution) parameter searches.

    Args:
        units (int): Number of hidden units in LSTM.
        dropout (float): Dropout probability.
        learning_rate (float): Adam learning rate.
        input_shape (Tuple[int, int]): Input feature shape (lookback, num_features).
        output_size (int): Output size (forecasting horizon).

    Returns:
        Sequential: Compiled tf.keras Sequential model.
    """
    model = Sequential([
        LSTM(units=units, input_shape=input_shape, name="LSTM_Layer"),
        Dropout(rate=dropout, name="Dropout_Layer"),
        Dense(units=output_size, name="Dense_Output")
    ], name="LSTM_Gold_Custom")
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"]
    )
    
    return model
