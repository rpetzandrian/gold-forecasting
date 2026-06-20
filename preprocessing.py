"""
Module for data preprocessing.
Contains functions to handle missing values, split data chronologically into train and test sets,
and normalize data using MinMaxScaler fitted only on the training set.
"""

from typing import Tuple
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values in the DataFrame using forward fill followed by backward fill.

    Args:
        df (pd.DataFrame): Input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with missing values handled.
    """
    df_clean = df.copy()
    # Log missing values count
    missing_count = df_clean.isnull().sum().sum()
    if missing_count > 0:
        print(f"Handling {missing_count} missing values via forward and backward fill...")
        df_clean = df_clean.ffill().bfill()
    else:
        print("No missing values detected.")
    return df_clean

def split_data(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the DataFrame chronologically into training and testing sets.

    Args:
        df (pd.DataFrame): Cleaned input DataFrame.
        test_size (float): Proportion of the dataset to include in the test split.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Train and test DataFrames.
    """
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"Data split chronologically (test_size={test_size}):")
    print(f"  Train: {train_df.index[0]} to {train_df.index[-1]} ({len(train_df)} rows)")
    print(f"  Test:  {test_df.index[0]} to {test_df.index[-1]} ({len(test_df)} rows)")
    
    return train_df, test_df

def normalize_data(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[MinMaxScaler, pd.DataFrame, pd.DataFrame]:
    """
    Normalizes training and testing DataFrames using MinMaxScaler.
    The scaler is fitted ONLY on the training data.

    Args:
        train_df (pd.DataFrame): Training DataFrame.
        test_df (pd.DataFrame): Testing DataFrame.

    Returns:
        Tuple[MinMaxScaler, pd.DataFrame, pd.DataFrame]: Scaler object, normalized train and test DataFrames.
    """
    scaler = MinMaxScaler()
    
    # Fit scaler on train and transform both
    train_scaled = scaler.fit_transform(train_df)
    test_scaled = scaler.transform(test_df)
    
    # Re-create DataFrames to retain column names and indexes
    train_scaled_df = pd.DataFrame(train_scaled, columns=train_df.columns, index=train_df.index)
    test_scaled_df = pd.DataFrame(test_scaled, columns=test_df.columns, index=test_df.index)
    
    print("Data normalization complete.")
    return scaler, train_scaled_df, test_scaled_df
