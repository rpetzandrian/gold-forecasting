"""
Module for dataset preparation.
Implements the sliding window method to generate input sequences and corresponding target horizons.
"""

from typing import Tuple
import numpy as np
import pandas as pd

def create_sequences(
    data: pd.DataFrame, target_col_name: str, lookback: int = 24, horizon: int = 24
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates sequences for multi-step time series forecasting using a sliding window approach.

    Args:
        data (pd.DataFrame): Normalized feature DataFrame.
        target_col_name (str): Column name of the target variable to predict.
        lookback (int): Number of history time steps to use as inputs (X).
        horizon (int): Number of future time steps to predict (y).

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - X: Input features, shape (N, lookback, num_features)
            - y: Target sequences, shape (N, horizon)
    """
    # Find column index of target variable
    if target_col_name not in data.columns:
        raise KeyError(f"Target column '{target_col_name}' not found in data columns: {data.columns.tolist()}")
        
    target_col_idx = data.columns.get_loc(target_col_name)
    data_arr = data.values
    
    X, y = [], []
    num_rows = len(data_arr)
    
    # Slide window across the data rows
    # Stop when the remaining data is smaller than lookback + horizon
    limit = num_rows - lookback - horizon + 1
    
    for i in range(limit):
        # Extract features for lookback window
        X.append(data_arr[i : i + lookback, :])
        # Extract target values for horizon window
        y.append(data_arr[i + lookback : i + lookback + horizon, target_col_idx])
        
    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    
    print(f"Created sequences via sliding window:")
    print(f"  Input shape (X): {X_arr.shape}")
    print(f"  Target shape (y): {y_arr.shape}")
    
    return X_arr, y_arr
