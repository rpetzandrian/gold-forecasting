"""
Module for data collection.
Downloads XAU/USD (GC=F) price data from Yahoo Finance and caches it to a local CSV file.
Handles MultiIndex column outputs from yfinance and performs validation.
"""

import os
import pandas as pd
import yfinance as yf
from config import ModelConfig

def download_gold_data(config: ModelConfig, force_download: bool = False) -> pd.DataFrame:
    """
    Downloads historical hourly gold futures data (GC=F) from Yahoo Finance or loads
    it from a local cache CSV if available.

    Args:
        config (ModelConfig): Configuration object containing data settings.
        force_download (bool): If True, downloads data even if cache exists.

    Returns:
        pd.DataFrame: Cleaned DataFrame with Datetime index and OHLCV columns.
    """
    # Check cache first
    if not force_download and os.path.exists(config.raw_data_path):
        print(f"Loading cached gold data from {config.raw_data_path}")
        df = pd.read_csv(config.raw_data_path, index_col=0, parse_dates=True)
        if not df.empty:
            print(f"Loaded {len(df)} rows from cache.")
            return df
        print("Cached data was empty, downloading fresh data...")

    print(f"Downloading data for ticker {config.ticker} starting from {config.start_date}...")
    
    # Download GC=F (XAU/USD Futures) hourly data
    df = yf.download(
        tickers=config.ticker,
        start=config.start_date,
        interval=config.interval,
        auto_adjust=False,
        prepost=False
    )
    
    if df.empty:
        raise ValueError(
            f"Downloaded DataFrame is empty. Please check the ticker '{config.ticker}', "
            f"start date '{config.start_date}', or internet connection."
        )
        
    # Handle MultiIndex columns (yfinance often returns MultiIndex even for a single ticker in recent versions)
    if isinstance(df.columns, pd.MultiIndex):
        # Check if the ticker name is in the second level
        if config.ticker in df.columns.get_level_values(1):
            df = df.xs(config.ticker, axis=1, level=1)
        else:
            # Flatten by taking the first level of column names (e.g. 'Close', 'Open', etc.)
            df.columns = df.columns.get_level_values(0)
            
    # Clean up column names by stripping spaces and standardizing capitalization
    df.columns = [col.strip().capitalize() for col in df.columns]
    
    # Ensure Datetime index timezone is consistent (or timezone-naive)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
        
    # Ensure critical columns exist
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Missing required column '{col}' in downloaded data. Columns found: {df.columns.tolist()}")

    # Ensure output directory exists and save to CSV
    os.makedirs(config.data_dir, exist_ok=True)
    df.to_csv(config.raw_data_path)
    print(f"Saved {len(df)} rows of raw data to cache at {config.raw_data_path}")
    
    return df

if __name__ == "__main__":
    # Test execution
    config = ModelConfig()
    try:
        data = download_gold_data(config, force_download=False)
        print("Columns:", data.columns.tolist())
        print("Data shape:", data.shape)
        print(data.head())
    except Exception as e:
        print("Error during test run:", e)
