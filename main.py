"""
Main entry point.

Run with:
    python main.py

This will:
  1. Download historical price data for the stock universe + SPY (cached locally)
  2. Engineer features and train an XGBoost model per ticker under Purged K-Fold CV
  3. Run a weekly-rebalanced, regime-gated, long-only rotation backtest
  4. Print a performance tear sheet
  5. Generate research plots (saved as PNG/PDF)
  6. Generate next-day live trading signals (long + short)
"""

import warnings
import os

import matplotlib
matplotlib.use('Agg')


from data_pipeline import download_data
from backtest_engine import run_v21_simulation

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


if __name__ == "__main__":
    print("Initializing Quant Lab V21.1 with 15 stocks and Long/Short signal logic...")
    download_data()
    run_v21_simulation()
