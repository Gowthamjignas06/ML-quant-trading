"""
Tear Sheet: computes and prints key performance/risk metrics for the
strategy's equity curve relative to the SPY benchmark.
"""

import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import yfinance as yf

from config import LIVE_DATA_PATH


def generate_tear_sheet(equity_curve, benchmark_ticker="SPY"):
    """Calculates and prints key performance metrics (Tear Sheet)."""
    print("\n" + "=" * 60)
    print("INSTITUTIONAL TEAR SHEET (STRATEGY V21.1)")
    print("=" * 60)

    returns = equity_curve.pct_change().dropna()

    try:
        spy_df = pd.read_csv(os.path.join(LIVE_DATA_PATH, "spy.us.txt"))
        spy_df['date'] = pd.to_datetime(spy_df['date'])
        spy_df = spy_df.set_index('date').sort_index()
        bench_ret = spy_df['close'].pct_change().dropna()
    except Exception:
        bench = yf.Ticker(benchmark_ticker).history(
            start=equity_curve.index[0], end=equity_curve.index[-1]
        )
        bench_ret = bench['Close'].pct_change().dropna()

    common_idx = returns.index.intersection(bench_ret.index)
    returns = returns.loc[common_idx]
    bench_ret = bench_ret.loc[common_idx]

    # Core stats
    total_ret = (equity_curve.loc[returns.index[-1]] / equity_curve.loc[returns.index[0]]) - 1
    ann_ret = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)

    cum_ret = (1 + returns).cumprod()
    drawdown = (cum_ret - cum_ret.cummax()) / cum_ret.cummax()
    max_dd = drawdown.min()

    # Sharpe calculation
    risk_free_rate = 0.04
    excess_ret = ann_ret - risk_free_rate

    gross_sharpe = ann_ret / ann_vol if ann_vol != 0 else 0
    excess_sharpe = excess_ret / ann_vol if ann_vol != 0 else 0

    downside_vol = returns[returns < 0].std() * np.sqrt(252)
    sortino = excess_ret / downside_vol if downside_vol != 0 else 0
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0

    slope, intercept, r_value, p_value, std_err = stats.linregress(bench_ret.values, returns.values)
    beta = slope
    alpha = intercept * 252

    print(f"{'METRIC':<25} | {'VALUE':<15}")
    print("-" * 45)
    print(f"{'Total Return':<25} | {total_ret:.2%}")
    print(f"{'Annualized Return':<25} | {ann_ret:.2%}")
    print(f"{'Annualized Volatility':<25} | {ann_vol:.2%}")
    print(f"{'Max Drawdown':<25} | {max_dd:.2%}")
    print("-" * 45)
    print(f"{'Sharpe Ratio (GROSS)':<25} | {gross_sharpe:.2f}")
    print(f"{'Sharpe Ratio (Excess)':<25} | {excess_sharpe:.2f}")
    print(f"{'Sortino Ratio':<25} | {sortino:.2f}")
    print(f"{'Calmar Ratio':<25} | {calmar:.2f}")
    print("-" * 45)
    print(f"{'Alpha (vs SPY)':<25} | {alpha:.2%}")
    print(f"{'Beta (vs SPY)':<25} | {beta:.2f}")
