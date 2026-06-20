"""
Main execution script for the XAU/USD Gold Price Forecasting pipeline.
Orchestrates data collection, feature engineering, preprocessing, sequence building,
and comparative evaluations between Baseline LSTM, LSTM optimized with Particle Swarm Optimization (LSTM-PSO),
and LSTM optimized with Differential Evolution (LSTM-DE).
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
from model import build_lstm_model, build_lstm_from_params
from trainer import train_model, predict
from evaluator import calculate_metrics, print_metrics_table, save_metrics_to_csv
import visualizer

def run_pipeline():
    print("=" * 70)
    print("      XAU/USD GOLD FORECASTING: LSTM BASELINE & OPTIMIZATION PIPELINE")
    print("=" * 70)
    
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
    
    input_shape = (config.lookback, X_train.shape[2])  # (24, 15)
    
    # Get parameters for manual inverse-scaling target Close price back to USD
    target_idx = feat_df.columns.get_loc(config.target_col)
    min_val = scaler.data_min_[target_idx]
    range_val = scaler.data_range_[target_idx]
    y_true_usd = y_test * range_val + min_val
    
    # Storage for comparison
    comparison_data = []
    y_preds_dict = {}
    
    # ==========================================
    # MODEL 1: BASELINE LSTM
    # ==========================================
    print("\n" + "=" * 50)
    print(" RUNNING BASELINE MODEL PIPELINE")
    print("=" * 50)
    
    print("\n[Step 8/13] Building LSTM baseline architecture...")
    baseline_model = build_lstm_model(config, input_shape)
    
    print("\n[Step 9/13] Fitting baseline model on training data...")
    baseline_history = train_model(
        model=baseline_model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        config=config,
        checkpoint_path=config.best_model_path
    )
    
    print("\n[Step 10/13] Running inference on testing dataset (Baseline)...")
    y_pred_baseline_scaled = predict(baseline_model, X_test)
    y_pred_baseline_usd = y_pred_baseline_scaled * range_val + min_val
    y_preds_dict["Baseline"] = y_pred_baseline_usd
    
    print("\n[Step 11/13] Calculating baseline performance metrics on USD prices...")
    baseline_metrics = calculate_metrics(y_true_usd, y_pred_baseline_usd)
    print_metrics_table(baseline_metrics, "LSTM Baseline")
    save_metrics_to_csv(baseline_metrics, "LSTM Baseline", config.metrics_csv_path)
    
    # Store in comparison
    comparison_data.append({
        "Model": "Baseline",
        "MAE": baseline_metrics["MAE"],
        "RMSE": baseline_metrics["RMSE"],
        "MAPE": baseline_metrics["MAPE"],
        "R2": baseline_metrics["R2"]
    })
    
    # Visualizing baseline-specific plots
    history_png = os.path.join(config.outputs_dir, "training_history.png")
    visualizer.plot_training_history(baseline_history, history_png)
    
    multistep_start_png = os.path.join(config.outputs_dir, "multistep_pred_start.png")
    visualizer.plot_multistep_predictions(y_true_usd, y_pred_baseline_usd, 0, multistep_start_png)
    
    mid_sample_idx = len(y_true_usd) // 2
    multistep_mid_png = os.path.join(config.outputs_dir, "multistep_pred_mid.png")
    visualizer.plot_multistep_predictions(y_true_usd, y_pred_baseline_usd, mid_sample_idx, multistep_mid_png)
    
    overall_png = os.path.join(config.outputs_dir, "overall_pred.png")
    visualizer.plot_overall_predictions(y_true_usd, y_pred_baseline_usd, overall_png, num_samples=200)
    
    visualizer.plot_metrics_table(baseline_metrics, "LSTM Baseline", config.metrics_png_path)
    
    # Split training set for PSO/DE fitness evaluation (90% training, 10% validation)
    # This prevents evaluating fitness on test set data.
    split_val_idx = int(len(X_train) * 0.9)
    X_train_opt, y_train_opt = X_train[:split_val_idx], y_train[:split_val_idx]
    X_val_opt, y_val_opt = X_train[split_val_idx:], y_train[split_val_idx:]
    
    # ==========================================
    # MODEL 2: LSTM-PSO OPTIMIZED
    # ==========================================
    if config.pso_enabled:
        print("\n" + "=" * 50)
        print(" RUNNING PSO OPTIMIZATION PIPELINE")
        print("=" * 50)
        
        # Run Particle Swarm Optimization
        from optimizers import pso_optimize
        pso_best_params, pso_best_fitness = pso_optimize(
            X_train_opt, y_train_opt, X_val_opt, y_val_opt, input_shape, config
        )
        
        # Train final PSO model with best hyperparams
        print(f"Training final LSTM-PSO model with parameters: {pso_best_params}")
        pso_model = build_lstm_from_params(
            units=pso_best_params["hidden_size"],
            dropout=pso_best_params["dropout"],
            learning_rate=pso_best_params["learning_rate"],
            input_shape=input_shape,
            output_size=config.horizon
        )
        
        pso_checkpoint_path = os.path.join(config.outputs_dir, "pso_best_model.keras")
        pso_history = train_model(
            model=pso_model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=config,
            checkpoint_path=pso_checkpoint_path
        )
        
        # Inference
        y_pred_pso_scaled = predict(pso_model, X_test)
        y_pred_pso_usd = y_pred_pso_scaled * range_val + min_val
        y_preds_dict["LSTM-PSO"] = y_pred_pso_usd
        
        # Evaluation
        pso_metrics = calculate_metrics(y_true_usd, y_pred_pso_usd)
        print_metrics_table(pso_metrics, "LSTM-PSO Optimized")
        
        comparison_data.append({
            "Model": "LSTM-PSO",
            "MAE": pso_metrics["MAE"],
            "RMSE": pso_metrics["RMSE"],
            "MAPE": pso_metrics["MAPE"],
            "R2": pso_metrics["R2"]
        })
        
        # Save loss history for PSO
        visualizer.plot_training_history(
            pso_history, os.path.join(config.outputs_dir, "pso_training_history.png")
        )
        
    # ==========================================
    # MODEL 3: LSTM-DE OPTIMIZED
    # ==========================================
    if config.de_enabled:
        print("\n" + "=" * 50)
        print(" RUNNING DE OPTIMIZATION PIPELINE")
        print("=" * 50)
        
        # Run Differential Evolution
        from optimizers import de_optimize
        de_best_params, de_best_fitness = de_optimize(
            X_train_opt, y_train_opt, X_val_opt, y_val_opt, input_shape, config
        )
        
        # Train final DE model with best hyperparams
        print(f"Training final LSTM-DE model with parameters: {de_best_params}")
        de_model = build_lstm_from_params(
            units=de_best_params["hidden_size"],
            dropout=de_best_params["dropout"],
            learning_rate=de_best_params["learning_rate"],
            input_shape=input_shape,
            output_size=config.horizon
        )
        
        de_checkpoint_path = os.path.join(config.outputs_dir, "de_best_model.keras")
        de_history = train_model(
            model=de_model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=config,
            checkpoint_path=de_checkpoint_path
        )
        
        # Inference
        y_pred_de_scaled = predict(de_model, X_test)
        y_pred_de_usd = y_pred_de_scaled * range_val + min_val
        y_preds_dict["LSTM-DE"] = y_pred_de_usd
        
        # Evaluation
        de_metrics = calculate_metrics(y_true_usd, y_pred_de_usd)
        print_metrics_table(de_metrics, "LSTM-DE Optimized")
        
        comparison_data.append({
            "Model": "LSTM-DE",
            "MAE": de_metrics["MAE"],
            "RMSE": de_metrics["RMSE"],
            "MAPE": de_metrics["MAPE"],
            "R2": de_metrics["R2"]
        })
        
        # Save loss history for DE
        visualizer.plot_training_history(
            de_history, os.path.join(config.outputs_dir, "de_training_history.png")
        )
        
    # ==========================================
    # SAVE & PLOT COMPARISON REPORTS
    # ==========================================
    print("\n" + "=" * 50)
    print(" GENERATING COMPARATIVE REPORT & PLOTS")
    print("=" * 50)
    
    # Save CSV comparison
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv(config.comparison_metrics_csv_path, index=False)
    print(f"Saved comparative metrics to CSV at {config.comparison_metrics_csv_path}")
    
    # Generate bar charts comparing metrics
    comparison_charts_path = os.path.join(config.outputs_dir, "comparison_charts.png")
    visualizer.plot_comparison_metrics(comparison_df, comparison_charts_path)
    
    # Generate table image comparing metrics
    visualizer.plot_comparison_metrics_table(comparison_df, config.comparison_metrics_png_path)
    
    # Generate overlay line plot of actual vs all predictions
    visualizer.plot_comparison_predictions(y_true_usd, y_preds_dict, config.comparison_pred_png_path, num_samples=200)
    
    print("\n" + "=" * 70)
    print("      PIPELINE EXECUTION & COMPARISON COMPLETED SUCCESSFULLY!")
    print(f"      Verify output comparison reports in the '{config.outputs_dir}/' folder:")
    print(f"      - {config.comparison_metrics_csv_path}")
    print(f"      - {config.comparison_metrics_png_path}")
    print(f"      - {comparison_charts_path}")
    print(f"      - {config.comparison_pred_png_path}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as e:
        print(f"\n[FATAL ERROR] Pipeline execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
