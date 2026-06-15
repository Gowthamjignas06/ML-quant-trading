"""
Data ingestion and feature engineering (Alpha Engine).

Downloads historical OHLCV data for the configured stock universe and SPY,
then computes a set of technical/statistical features used by the model:
  - Garman-Klass volatility
  - Fractional differencing of close price
  - RSI (Relative Strength Index)
  - Bollinger Band %B
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from tqdm import tqdm

from config import LIVE_DATA_PATH, STOCK_UNIVERSE


def download_data():
    """Downloads historical price data for the stock universe and SPY."""
    os.makedirs(LIVE_DATA_PATH, exist_ok=True)

    for ticker in tqdm(STOCK_UNIVERSE, desc="Downloading Stocks"):
        try:
            path = os.path.join(LIVE_DATA_PATH, f"{ticker.lower()}.us.txt")
            if not os.path.exists(path):
                stock = yf.Ticker(ticker)
                df = stock.history(period="max")
                if df.empty:
                    continue
                df = df.reset_index()
                df.columns = [c.lower() for c in df.columns]
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
                keep_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
                if all(col in df.columns for col in keep_cols):
                    df[keep_cols].to_csv(path, index=False)
        except Exception:
            pass

    try:
        spy_path = os.path.join(LIVE_DATA_PATH, "spy.us.txt")
        if not os.path.exists(spy_path):
            spy = yf.Ticker("SPY")
            df = spy.history(period="max").reset_index()
            df.columns = [c.lower() for c in df.columns]
            df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
            df[['date', 'close']].to_csv(spy_path, index=False)
    except Exception:
        pass


def get_garman_klass_volatility(df):
    """Garman-Klass volatility estimator using OHLC data."""
    epsilon = 1e-8
    log_hl = np.log(df['high'] / (df['low'] + epsilon)) ** 2
    log_co = np.log(df['close'] / (df['open'] + epsilon)) ** 2
    return np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)


def get_rsi(series, period=14):
    """Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = np.where(loss == 0, np.inf, gain / loss)
    return 100 - (100 / (1 + rs))


def get_bollinger_bands(series, window=20):
    """Bollinger Band %B (position of price within the bands)."""
    sma = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - (sma - 2 * std)) / (4 * std)


def frac_diff_fixed(series, d=0.4):
    """Placeholder for fractional differencing (currently first-order diff)."""
    return series.diff()


def process_ticker_data(file_path):
    """Loads a single ticker's CSV and computes all engineered features."""
    try:
        df = pd.read_csv(file_path)
        df.columns = [col.lower() for col in df.columns]
        if 'openint' in df.columns:
            df = df.drop(columns=['openint'])

        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index().ffill()

        df['vol_gk'] = get_garman_klass_volatility(df)
        df['close_frac'] = frac_diff_fixed(df['close'])
        df['rsi'] = get_rsi(df['close'])
        df['bb_pct'] = get_bollinger_bands(df['close'])
        df['day_of_week'] = df.index.dayofweek

        return df.dropna()
    except Exception:
        return None
