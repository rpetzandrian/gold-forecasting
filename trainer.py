"""
Module for training and predicting with the LSTM model.
Implements model.fit() wrapped with Keras Callbacks (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau).
"""

import os
from typing import Any, Tuple
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from config import ModelConfig

def train_model(
    model: Sequential,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: ModelConfig
) -> tf.keras.callbacks.History:
    """
    Trains the LSTM model using model.fit() with dynamic callbacks.

    Args:
        model (Sequential): Compiled Keras Sequential model.
        X_train (np.ndarray): Training inputs, shape (N_train, lookback, num_features).
        y_train (np.ndarray): Training targets, shape (N_train, horizon).
        X_test (np.ndarray): Validation inputs, shape (N_test, lookback, num_features).
        y_test (np.ndarray): Validation targets, shape (N_test, horizon).
        config (ModelConfig): Configuration settings.

    Returns:
        tf.keras.callbacks.History: History object containing training losses.
    """
    # Ensure outputs directory exists
    output_dir = os.path.dirname(config.best_model_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"Starting model training for up to {config.epochs} epochs (batch_size={config.batch_size})...")
    
    # 1. EarlyStopping: Stop training when validation loss stops improving, restore best weights
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        restore_best_weights=True,
        verbose=1
    )
    
    # 2. ModelCheckpoint: Save the best model dynamically to disk
    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=config.best_model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
    
    # 3. ReduceLROnPlateau: Reduce learning rate when validation loss has plateaud (patience=5, factor=0.5)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=5,
        factor=0.5,
        min_lr=1e-6,
        verbose=1
    )
    
    callbacks = [early_stopping, model_checkpoint, reduce_lr]
    
    history = model.fit(
        x=X_train,
        y=y_train,
        validation_data=(X_test, y_test),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"Model training finished. Best model weights saved to {config.best_model_path}")
    return history

def predict(model: Sequential, X: np.ndarray) -> np.ndarray:
    """
    Generates predictions using the trained model.

    Args:
        model (Sequential): Trained Keras model.
        X (np.ndarray): Input sequences, shape (N, lookback, num_features).

    Returns:
        np.ndarray: Predicted outputs, shape (N, horizon).
    """
    print(f"Running inference on {len(X)} samples...")
    predictions = model.predict(X)
    return predictions
