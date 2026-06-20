"""
Module for data visualization.
Implements functions to plot training history, multi-step predictions,
overall price trends (in actual USD), and renders the evaluation metrics table as an image.
Uses seaborn-v0_8 style or seaborn theme styling for professional aesthetics.
"""

import os
from typing import Dict, Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set professional theme
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16
})

def plot_training_history(history: Any, save_path: str) -> None:
    """
    Plots the training and validation loss curves.

    Args:
        history: Keras history object or dict containing 'loss' and 'val_loss'.
        save_path (str): File path to save the generated plot.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Retrieve loss history
    if hasattr(history, "history"):
        loss = history.history["loss"]
        val_loss = history.history["val_loss"]
    else:
        loss = history["loss"]
        val_loss = history["val_loss"]
        
    epochs = range(1, len(loss) + 1)
    
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, loss, label="Training Loss", color="#1f77b4", linewidth=2)
    plt.plot(epochs, val_loss, label="Validation Loss", color="#ff7f0e", linewidth=2, linestyle="--")
    
    plt.title("Model Loss Curve (MSE)", pad=15)
    plt.xlabel("Epochs")
    plt.ylabel("Loss (MSE)")
    plt.legend(frameon=True)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved training history plot to {save_path}")

def plot_multistep_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, sample_index: int, save_path: str
) -> None:
    """
    Plots a specific sample of multi-step predictions against its ground truth.

    Args:
        y_true (np.ndarray): Actual values, shape (N, horizon).
        y_pred (np.ndarray): Predicted values, shape (N, horizon).
        sample_index (int): Index of the sample to plot.
        save_path (str): File path to save the generated plot.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Ensure sample index is valid
    if sample_index < 0 or sample_index >= len(y_true):
        raise IndexError(f"Sample index {sample_index} is out of bounds for data of size {len(y_true)}")
        
    actual = y_true[sample_index]
    predicted = y_pred[sample_index]
    horizon = len(actual)
    steps = np.arange(1, horizon + 1)
    
    plt.figure(figsize=(10, 5))
    plt.plot(steps, actual, label="Actual USD Price", color="#2ca02c", marker="o", linewidth=2)
    plt.plot(steps, predicted, label="Predicted USD Price", color="#d62728", marker="x", linewidth=2, linestyle="-.")
    
    plt.title(f"Multi-step Forecasting (Sample #{sample_index}) — Next {horizon} Hours", pad=15)
    plt.xlabel("Forecasting Steps (Hours)")
    plt.ylabel("Gold Price (USD)")
    plt.xticks(steps)
    plt.legend(frameon=True)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved multi-step sample #{sample_index} prediction plot to {save_path}")

def plot_overall_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, save_path: str, num_samples: int = 200
) -> None:
    """
    Plots the overall prediction trend compared to the actual trend in the test set.
    For visual clarity, this plots the 1-step-ahead prediction (the first forecast step of each window)
    over a subset of the test data.

    Args:
        y_true (np.ndarray): Actual target sequence array, shape (N, horizon).
        y_pred (np.ndarray): Predicted target sequence array, shape (N, horizon).
        save_path (str): File path to save the generated plot.
        num_samples (int): Number of final test samples to display.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Extract the first step from each horizon to form a continuous series
    # y_true[:, 0] is the true Close price at t+1 for each lookback window
    y_true_1step = y_true[:, 0]
    y_pred_1step = y_pred[:, 0]
    
    # Subset to the last 'num_samples' elements for readability
    plot_len = min(num_samples, len(y_true_1step))
    actual_subset = y_true_1step[-plot_len:]
    pred_subset = y_pred_1step[-plot_len:]
    
    time_indices = np.arange(plot_len)
    
    plt.figure(figsize=(12, 6))
    plt.plot(time_indices, actual_subset, label="Actual Close (t+1)", color="#1f77b4", linewidth=1.5)
    plt.plot(time_indices, pred_subset, label="Predicted Close (t+1)", color="#e377c2", linewidth=1.5, linestyle="--")
    
    plt.title(f"Overall Gold Price Trend: Actual vs Predicted (Last {plot_len} Test Samples)", pad=15)
    plt.xlabel("Chronological Test Step Samples (Hours)")
    plt.ylabel("Gold Price (USD)")
    plt.legend(frameon=True)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved overall prediction trend plot to {save_path}")

def plot_metrics_table(metrics_dict: Dict[str, float], model_name: str, save_path: str) -> None:
    """
    Renders the evaluation metrics table as a clean and professional image.

    Args:
        metrics_dict (Dict[str, float]): Dictionary containing MAE, RMSE, MAPE, R2.
        model_name (str): Name of the evaluated model.
        save_path (str): File path to save the generated table image.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axis("off")
    
    # Format metrics into table rows
    table_data = [
        ["Mean Absolute Error (MAE)", f"{metrics_dict['MAE']:.4f} USD"],
        ["Root Mean Squared Error (RMSE)", f"{metrics_dict['RMSE']:.4f} USD"],
        ["Mean Absolute Percentage Error (MAPE)", f"{metrics_dict['MAPE']:.4f} %"],
        ["Coefficient of Determination (R²)", f"{metrics_dict['R2']:.4f}"]
    ]
    
    # Create the table
    table = ax.table(
        cellText=table_data,
        colLabels=["Metric Name", "Value"],
        loc="center",
        cellLoc="left",
        colColours=["#2b5c8f", "#2b5c8f"]
    )
    
    # Style table headers and cells
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.8)  # Expand row heights
    
    # Highlight headers in white text
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
            cell.get_text().set_horizontalalignment("center")
            cell.set_facecolor("#2b5c8f")
        else:
            # Alternating background colors for rows
            if row % 2 == 0:
                cell.set_facecolor("#f2f5f9")
            else:
                cell.set_facecolor("#ffffff")
                
    # Add title
    plt.title(f"Model Evaluation Metrics:\n{model_name}", fontsize=13, weight="bold", pad=15, color="#1a1a1a")
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved evaluation metrics image to {save_path}")

def plot_comparison_metrics(comparison_df: pd.DataFrame, save_path: str) -> None:
    """
    Plots comparative bar charts of MAE, RMSE, and MAPE metrics for the models.

    Args:
        comparison_df (pd.DataFrame): DataFrame comparing metrics.
                                      Must have columns: 'Model', 'MAE', 'RMSE', 'MAPE', 'R2'.
        save_path (str): File path to save the generated plot.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics = ["MAE", "RMSE", "MAPE"]
    titles = ["Mean Absolute Error (Lower is Better)", 
              "Root Mean Squared Error (Lower is Better)", 
              "Mean Absolute Percentage Error (Lower is Better)"]
    ylabels = ["MAE (USD)", "RMSE (USD)", "MAPE (%)"]
    
    for idx, metric in enumerate(metrics):
        sns.barplot(
            x="Model",
            y=metric,
            data=comparison_df,
            ax=axes[idx],
            palette="viridis",
            hue="Model",
            legend=False
        )
        axes[idx].set_title(titles[idx], fontsize=11, weight="bold", pad=10)
        axes[idx].set_xlabel("Model Architecture")
        axes[idx].set_ylabel(ylabels[idx])
        
        # Add values on top of bars
        for container in axes[idx].containers:
            axes[idx].bar_label(container, fmt="%.4f", padding=3, fontsize=9)
            
    plt.suptitle("Hyperparameter Optimization Comparative Analysis (Actual USD Prices)", weight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved comparison metrics bar charts to {save_path}")

def plot_comparison_predictions(
    y_true: np.ndarray, y_preds_dict: Dict[str, np.ndarray], save_path: str, num_samples: int = 200
) -> None:
    """
    Plots overall predictions for all models compared against ground truth (t+1 Close price).

    Args:
        y_true (np.ndarray): Actual target sequence array, shape (N, horizon).
        y_preds_dict (Dict[str, np.ndarray]): Dict mapping model name to predicted arrays of shape (N, horizon).
        save_path (str): File path to save the generated plot.
        num_samples (int): Number of final test samples to display.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    y_true_1step = y_true[:, 0]
    plot_len = min(num_samples, len(y_true_1step))
    actual_subset = y_true_1step[-plot_len:]
    time_indices = np.arange(plot_len)
    
    plt.figure(figsize=(14, 7))
    plt.plot(time_indices, actual_subset, label="Actual Close (t+1)", color="#2c3e50", linewidth=2.0)
    
    model_styles = {
        "Baseline": {"color": "#e74c3c", "linestyle": "--", "alpha": 0.8},
        "LSTM-PSO": {"color": "#3498db", "linestyle": "-.", "alpha": 0.9},
        "LSTM-DE": {"color": "#2ecc71", "linestyle": ":", "alpha": 0.9}
    }
    
    for model_name, y_pred in y_preds_dict.items():
        y_pred_1step = y_pred[:, 0]
        pred_subset = y_pred_1step[-plot_len:]
        style = model_styles.get(model_name, {"color": None, "linestyle": "-", "alpha": 0.8})
        
        plt.plot(
            time_indices,
            pred_subset,
            label=f"{model_name} Prediction (t+1)",
            color=style["color"],
            linestyle=style["linestyle"],
            alpha=style["alpha"],
            linewidth=1.8
        )
        
    plt.title(f"Model Forecasting Comparison: Actual vs Optimized Predictions (Last {plot_len} Hours of Test Data)", pad=15)
    plt.xlabel("Chronological Test Step Samples (Hours)")
    plt.ylabel("Gold Price (USD)")
    plt.legend(frameon=True)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved comparison predictions plot to {save_path}")

def plot_comparison_metrics_table(comparison_df: pd.DataFrame, save_path: str) -> None:
    """
    Renders the comparison metrics DataFrame as a styled table image.

    Args:
        comparison_df (pd.DataFrame): DataFrame comparing metrics.
        save_path (str): File path to save the generated image.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axis("off")
    
    # Format table data
    table_data = []
    for _, row in comparison_df.iterrows():
        table_data.append([
            row["Model"],
            f"{row['MAE']:.4f} USD",
            f"{row['RMSE']:.4f} USD",
            f"{row['MAPE']:.4f} %",
            f"{row['R2']:.4f}"
        ])
        
    headers = ["Model Name", "MAE", "RMSE", "MAPE", "R² Score"]
    
    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        colColours=["#2c3e50"] * len(headers)
    )
    
    # Style table headers and cells
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)
    
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
            cell.set_facecolor("#2c3e50")
        else:
            if row % 2 == 0:
                cell.set_facecolor("#f8f9fa")
            else:
                cell.set_facecolor("#ffffff")
                
    plt.title("LSTM Baseline vs Optimized Models Comparison Table (USD)", fontsize=13, weight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison metrics table image to {save_path}")
