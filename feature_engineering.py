"""
Module for feature engineering.
Calculates technical indicators: Exponential Moving Averages (EMA),
Relative Strength Index (RSI), and Fibonacci Retracement proximity levels.
Constructs a final dataset containing 17 features.
"""

import pandas as pd
import numpy as np
from config import ModelConfig

def calculate_ema(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculates Exponential Moving Average (EMA) for the given period.
    Formula: EMA_t = (Close_t - EMA_{t-1}) * (2 / (n + 1)) + EMA_{t-1}

    Args:
        df (pd.DataFrame): Input DataFrame.
        period (int): Lookback period for EMA.

    Returns:
        pd.Series: Calculated EMA series.
    """
    return df["Close"].ewm(span=period, adjust=False).mean()

def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculates the Relative Strength Index (RSI) using Wilder's EMA smoothing technique.
    Formula: RSI = 100 - (100 / (1 + RS))

    Args:
        df (pd.DataFrame): Input DataFrame.
        period (int): Lookback period for RSI.

    Returns:
        pd.Series: Calculated RSI series.
    """
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    
    # Wilder's moving average (using alpha = 1 / period)
    avg_gain = gain.ewm(alpha=1.0/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0/period, adjust=False).mean()
    
    # Avoid division by zero
    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi

def calculate_fibonacci_proximity(df: pd.DataFrame, window: int, ratios: list) -> pd.DataFrame:
    """
    Calculates distance (proximity) to Fibonacci Retracement levels over a rolling window.
    Level formula: fib_level = High_rolling - ratio * (High_rolling - Low_rolling)
    Proximity formula: Close - fib_level

    Args:
        df (pd.DataFrame): Input DataFrame.
        window (int): Rolling window size to identify high and low bounds.
        ratios (list): List of Fibonacci ratios.

    Returns:
        pd.DataFrame: DataFrame containing proximity features.
    """
    prox_df = pd.DataFrame(index=df.index)
    
    # Find rolling high and low
    rolling_high = df["High"].rolling(window=window, min_periods=1).max()
    rolling_low = df["Low"].rolling(window=window, min_periods=1).min()
    rolling_range = rolling_high - rolling_low
    
    # Calculate proximity to each ratio level
    for ratio in ratios:
        fib_level = rolling_high - ratio * rolling_range
        # Proximity is the difference between current close and the level
        col_name = f"Fib_Prox_{ratio}"
        prox_df[col_name] = df["Close"] - fib_level
        
    return prox_df

def add_all_features(df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """
    Wrapper function to calculate all indicators and clean up the dataset.
    Ensures exactly 17 features are present and drops NaN rows created by rolling/diff steps.

    Args:
        df (pd.DataFrame): Input DataFrame with raw OHLCV.
        config (ModelConfig): Configuration object.

    Returns:
        pd.DataFrame: Feature-engineered DataFrame.
    """
    print("Calculating technical indicators & Fibonacci proximity...")
    feat_df = df.copy()
    
    # Calculate EMAs
    for period in config.ema_periods:
        feat_df[f"EMA_{period}"] = calculate_ema(feat_df, period)
        
    # Calculate RSI
    feat_df[f"RSI_{config.rsi_period}"] = calculate_rsi(feat_df, config.rsi_period)
    
    # Calculate Fibonacci Proximity
    fib_df = calculate_fibonacci_proximity(feat_df, config.fibonacci_window, config.fibonacci_ratios)
    feat_df = pd.concat([feat_df, fib_df], axis=1)
    
    # Define exact columns to keep (17 features)
    features_to_keep = [
        "Open", "High", "Low", "Close", "Volume",
        f"EMA_{config.ema_periods[0]}", f"EMA_{config.ema_periods[1]}",
        f"RSI_{config.rsi_period}"
    ] + [f"Fib_Prox_{ratio}" for ratio in config.fibonacci_ratios]
    
    feat_df = feat_df[features_to_keep]
    
    # Drop rows with NaN values resulting from calculations (like RSI diff and rolling bounds)
    initial_len = len(feat_df)
    feat_df = feat_df.dropna()
    print(f"Dropped {initial_len - len(feat_df)} rows containing NaN. Final dataset length: {len(feat_df)}")
    print(f"Total features created: {feat_df.shape[1]}")
    
    return feat_df

if __name__ == "__main__":
    # Test feature engineering
    import yfinance as yf
    config = ModelConfig()
    # Download tiny data for testing
    print("Running quick feature engineering test...")
    df = yf.download(config.ticker, period="5d", interval="1h")
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs(config.ticker, axis=1, level=1)
    df.columns = [col.strip().capitalize() for col in df.columns]
    
    try:
        feat_df = add_all_features(df, config)
        print("Feature engineering successful! Shape:", feat_df.shape)
        print("Columns list:", feat_df.columns.tolist())
    except Exception as e:
        print("Test failed:", e)
