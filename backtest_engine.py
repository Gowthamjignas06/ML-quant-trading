"""
Portfolio Simulation: runs the end-to-end pipeline across the stock universe
- feature engineering, model training/prediction, and a weekly-rebalanced
long-only rotation backtest gated by a market regime filter.
"""

import os
import glob
import pandas as pd
from tqdm import tqdm

from config import LIVE_DATA_PATH, STOCK_UNIVERSE, TOP_K, P_BUY_THRESHOLD
from data_pipeline import process_ticker_data
from ml_model import run_ml_backtest_prob
from tear_sheet import generate_tear_sheet
from research_plots import generate_research_plots
from live_signals import generate_live_signals


def run_v21_simulation():
    """Runs the data processing, ML prediction, and portfolio simulation."""
    print("\n" + "=" * 60)
    print("RUNNING STRATEGY V21.1 (LONG-ONLY ROTATION)")
    print("=" * 60)

    all_probs = {}
    all_prices = {}
    last_features = {}

    for ticker in tqdm(STOCK_UNIVERSE, desc="Analyzing Stocks"):
        pattern = os.path.join(LIVE_DATA_PATH, f"{ticker.lower()}*.txt")
        files = glob.glob(pattern)

        if not files:
            continue

        df = process_ticker_data(files[0])
        if df is None or len(df) < 500:
            continue

        ml_result = run_ml_backtest_prob(df)

        if ml_result is None:
            continue

        probs, model, X_last = ml_result

        df = df.loc[probs.index]
        all_probs[ticker] = probs['p_buy']
        all_prices[ticker] = df['close']

        last_features[ticker] = (model, X_last)

    prob_df = pd.DataFrame(all_probs).ffill()
    price_df = pd.DataFrame(all_prices).ffill()

    # Market regime filter (bull/bear via SPY vs its 200-day SMA)
    spy_regime = None
    try:
        spy = pd.read_csv(os.path.join(LIVE_DATA_PATH, "spy.us.txt"))
        spy['date'] = pd.to_datetime(spy['date'])
        spy = spy.set_index('date').sort_index()
        spy['sma_200'] = spy['close'].rolling(200).mean()
        spy_regime = (spy['close'] > spy['sma_200']).astype(int)

        common_idx = prob_df.index.intersection(spy_regime.index)
        prob_df = prob_df.loc[common_idx]
        price_df = price_df.loc[common_idx]
        spy_regime = spy_regime.loc[common_idx]
    except Exception:
        spy_regime = None

    capital = 1.0
    equity_curve = [capital]
    holdings = []
    pos_history = pd.DataFrame(0.0, index=prob_df.index, columns=prob_df.columns)

    print("Simulating Portfolio...")

    for i in range(1, len(prob_df)):
        date = prob_df.index[i]

        if holdings:
            day_rets = price_df.iloc[i][holdings] / price_df.iloc[i - 1][holdings] - 1
            port_ret = day_rets.mean()
            capital = capital * (1 + port_ret)

        # Rebalance weekly (every Friday)
        if date.dayofweek == 4:
            is_bull = True
            if spy_regime is not None:
                is_bull = (spy_regime.iloc[i] == 1)

            if is_bull:
                row_probs = prob_df.iloc[i]
                valid_cands = row_probs[row_probs > P_BUY_THRESHOLD].sort_values(ascending=False)

                if not valid_cands.empty:
                    holdings = valid_cands.head(TOP_K).index.tolist()
                else:
                    holdings = []
            else:
                holdings = []

        if holdings:
            w = 1.0 / len(holdings)
            pos_history.iloc[i][holdings] = w
        else:
            pos_history.iloc[i] = 0.0

        equity_curve.append(capital)

    equity_series = pd.Series(equity_curve, index=prob_df.index)
    daily_turnover = pos_history.diff().abs().sum(axis=1).mean()
    ann_turnover = daily_turnover * 252

    print(f"\n[V21.1 SUMMARY]")
    print(f"Annual Turnover: {ann_turnover:.2f}x")

    generate_tear_sheet(equity_series)
    generate_research_plots(equity_series, prob_df, price_df, pos_history, spy_regime)
    generate_live_signals(last_features, spy_regime)
