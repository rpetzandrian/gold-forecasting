"""
Main execution script for the XAU/USD Gold Price Forecasting pipeline.
Orchestrates data collection, feature engineering, preprocessing, sequence building,
LSTM model training, prediction, metric evaluation, and visualization.
"""

import os
import sys
import pandas as pd
import numpy as np

# Import pipeline modules
from config import ModelConfig
from data_collector import download_gold_data
from preprocessing import handle_missing_values, split_data, normalize_data
from feature_engineering import add_all_features
from dataset import create_sequences
from model import build_lstm_model
from trainer import train_model, predict
from evaluator import calculate_metrics, print_metrics_table, save_metrics_to_csv
import visualizer

def run_pipeline():
    print("=" * 60)
    print("      XAU/USD GOLD FORECASTING: LSTM BASELINE PIPELINE")
    print("=" * 60)
    
    # Step 1: Load config
    print("\n[Step 1/13] Loading configurations...")
    config = ModelConfig()
    
    # Step 2: Download/load data
    print("\n[Step 2/13] Fetching gold data...")
    raw_df = download_gold_data(config, force_download=False)
    
    # Step 3: Handle missing values
    print("\n[Step 3/13] Preprocessing (Handling missing values)...")
    clean_df = handle_missing_values(raw_df)
    
    # Step 4: Feature engineering
    print("\n[Step 4/13] Preprocessing (Feature engineering)...")
    feat_df = add_all_features(clean_df, config)
    
    # Step 5: Split train/test (80/20 chronological)
    print("\n[Step 5/13] Splitting data into train and test sets...")
    train_df, test_df = split_data(feat_df, test_size=0.2)
    
    # Step 6: MinMax scaling (fit on train only)
    print("\n[Step 6/13] Normalizing datasets...")
    scaler, train_scaled, test_scaled = normalize_data(train_df, test_df)
    
    # Step 7: Create sliding window sequences (numpy arrays)
    print("\n[Step 7/13] Constructing sequential dataset sliding windows...")
    X_train, y_train = create_sequences(
        train_scaled, config.target_col, lookback=config.lookback, horizon=config.horizon
    )
    X_test, y_test = create_sequences(
        test_scaled, config.target_col, lookback=config.lookback, horizon=config.horizon
    )
    
    # Step 8: Build and compile Keras Sequential model
    print("\n[Step 8/13] Building LSTM baseline architecture...")
    input_shape = (config.lookback, X_train.shape[2])  # (24, 17)
    model = build_lstm_model(config, input_shape)
    
    # Step 9: Train model with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    print("\n[Step 9/13] Fitting model on training data...")
    history = train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        config=config
    )
    
    # Step 10: Generate predictions on test data
    print("\n[Step 10/13] Running inference on testing dataset...")
    y_pred_scaled = predict(model, X_test)
    
    # Step 11: Manual Inverse Transform (Scaling back to actual USD)
    print("\n[Step 11/13] Inverse-scaling predicted and true prices to actual USD...")
    target_idx = feat_df.columns.get_loc(config.target_col)
    min_val = scaler.data_min_[target_idx]
    range_val = scaler.data_range_[target_idx]
    
    # Convert back: actual = scaled * range + min
    y_pred_usd = y_pred_scaled * range_val + min_val
    y_true_usd = y_test * range_val + min_val
    
    print(f"Inverse transform complete.")
    print(f"  Target column '{config.target_col}' scale range: {min_val:.2f} to {min_val + range_val:.2f} USD")
    print(f"  Sample predictions shape: {y_pred_usd.shape}")
    
    # Step 12: Evaluate metrics (MAE, RMSE, MAPE, R2)
    print("\n[Step 12/13] Calculating performance metrics on USD prices...")
    metrics = calculate_metrics(y_true_usd, y_pred_usd)
    print_metrics_table(metrics, "LSTM Baseline")
    save_metrics_to_csv(metrics, "LSTM Baseline", config.metrics_csv_path)
    
    # Step 13: Generate & save visualizations
    print("\n[Step 13/13] Rendering visualization plots and saving to disk...")
    # Loss curves
    history_png = os.path.join(config.outputs_dir, "training_history.png")
    visualizer.plot_training_history(history, history_png)
    
    # Multi-step prediction start sample (Sample #0)
    multistep_start_png = os.path.join(config.outputs_dir, "multistep_pred_start.png")
    visualizer.plot_multistep_predictions(y_true_usd, y_pred_usd, 0, multistep_start_png)
    
    # Multi-step prediction middle sample
    mid_sample_idx = len(y_true_usd) // 2
    multistep_mid_png = os.path.join(config.outputs_dir, "multistep_pred_mid.png")
    visualizer.plot_multistep_predictions(y_true_usd, y_pred_usd, mid_sample_idx, multistep_mid_png)
    
    # Overall prediction line chart
    overall_png = os.path.join(config.outputs_dir, "overall_pred.png")
    visualizer.plot_overall_predictions(y_true_usd, y_pred_usd, overall_png, num_samples=200)
    
    # Render and save metrics table
    visualizer.plot_metrics_table(metrics, "LSTM Baseline", config.metrics_png_path)
    
    print("\n" + "=" * 60)
    print("      PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print(f"      Check results and plots in the '{config.outputs_dir}/' folder.")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as e:
        print(f"\n[FATAL ERROR] Pipeline execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
