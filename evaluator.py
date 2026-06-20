"""
Module for evaluating model performance.
Calculates key regression metrics (MAE, RMSE, MAPE, R2) on actual USD prices,
prints them in a formatted table to the terminal, and saves them to a CSV file.
"""

import os
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculates regression evaluation metrics: MAE, RMSE, MAPE, and R2 score.
    Metrics are computed on flat arrays to assess overall prediction performance.

    Args:
        y_true (np.ndarray): Actual values, shape (N, horizon) or flat.
        y_pred (np.ndarray): Predicted values, shape (N, horizon) or flat.

    Returns:
        Dict[str, float]: Dictionary containing MAE, RMSE, MAPE, and R2 metrics.
    """
    # Flatten arrays to compute global metrics
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mse)
    
    # Calculate Mean Absolute Percentage Error (MAPE)
    # y_true is gold price (~$2000+), so division by zero is not an issue, but we use safety epsilon
    mape = np.mean(np.abs((y_true_flat - y_pred_flat) / (y_true_flat + 1e-8))) * 100.0
    
    r2 = r2_score(y_true_flat, y_pred_flat)
    
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "R2": float(r2)
    }

def print_metrics_table(metrics_dict: Dict[str, float], model_name: str) -> None:
    """
    Prints a formatted table of metrics in the terminal.

    Args:
        metrics_dict (Dict[str, float]): Metrics dictionary.
        model_name (str): Name of the model.
    """
    border = "+" + "-" * 15 + "+" + "-" * 18 + "+"
    print("\n" + "=" * 36)
    print(f" EVALUATION METRICS: {model_name}")
    print("=" * 36)
    print(border)
    print(f"| {'Metric':<13} | {'Value (USD)':<16} |")
    print(border)
    print(f"| {'MAE':<13} | {metrics_dict['MAE']:>12.4f} USD |")
    print(f"| {'RMSE':<13} | {metrics_dict['RMSE']:>12.4f} USD |")
    print(f"| {'MAPE':<13} | {metrics_dict['MAPE']:>12.4f} %   |")
    print(f"| {'R2 Score':<13} | {metrics_dict['R2']:>12.4f}     |")
    print(border)
    print("=" * 36 + "\n")

def save_metrics_to_csv(metrics_dict: Dict[str, float], model_name: str, path: str) -> None:
    """
    Saves the metrics to a CSV file. If the file exists, appends or updates the model row.

    Args:
        metrics_dict (Dict[str, float]): Metrics dictionary.
        model_name (str): Name of the model.
        path (str): Target CSV file path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # Prepare row data
    row_data = {
        "Model": model_name,
        "MAE": metrics_dict["MAE"],
        "RMSE": metrics_dict["RMSE"],
        "MAPE": metrics_dict["MAPE"],
        "R2": metrics_dict["R2"]
    }
    new_row_df = pd.DataFrame([row_data])
    
    # Read existing CSV or start fresh
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            # Remove existing row for this model if it exists to avoid duplication
            df = df[df["Model"] != model_name]
            df = pd.concat([df, new_row_df], ignore_index=True)
        except Exception as e:
            print(f"Warning: Could not read existing CSV at {path} ({e}). Creating new.")
            df = new_row_df
    else:
        df = new_row_df
        
    df.to_csv(path, index=False)
    print(f"Saved evaluation metrics to {path}")
