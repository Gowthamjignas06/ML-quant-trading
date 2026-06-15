"""
Live Signal Generation: produces a next-day trading signal table for all
qualifying stocks, including both Trend (Long) and Mean-Reversion (Short)
signals based on model conviction.
"""

import numpy as np
import pandas as pd

from config import P_BUY_THRESHOLD, P_MIN_LEV, P_MAX_LEV


def generate_live_signals(last_features, spy_regime):
    """
    Generates a 'tomorrow' (next-day) trading signal table for all
    qualifying stocks, tagging each as a Trend (Long) or
    MeanReversion (Short) signal.
    """
    print("\n" + "=" * 60)
    print("[LIVE SIGNALS] Generating Orders for 'Tomorrow'...")

    live_signals = []

    if spy_regime is not None and not spy_regime.empty:
        signal_date_str = spy_regime.index.strftime('%Y-%m-%d')[-1]
    else:
        signal_date_str = pd.Timestamp.today().strftime('%Y-%m-%d')

    print("-" * 60)

    for ticker, (model, features) in last_features.items():

        X_live = features.to_frame().T

        # Predicted probabilities for the next day: [p_sell, p_neutral, p_buy]
        live_prob = model.predict_proba(X_live)[0]
        p_sell = live_prob[0]
        p_buy = live_prob[2]

        dominant_prob = 0
        strategy_type = "None"
        signal = 0
        action = "HOLD (Neutral)"

        if p_buy > p_sell:
            if p_buy > P_BUY_THRESHOLD:
                dominant_prob = p_buy
                signal = 1
                action = "BUY (Long)"
                strategy_type = "Trend"

        elif p_sell >= p_buy:
            if p_sell > P_BUY_THRESHOLD:
                dominant_prob = p_sell
                signal = -1
                action = "SELL (Short)"
                strategy_type = "MeanRev"

        if dominant_prob > 0:
            scaled_prob = np.clip(dominant_prob, P_MIN_LEV, P_MAX_LEV)
            lev = (scaled_prob - P_MIN_LEV) / (P_MAX_LEV - P_MIN_LEV)

            live_signals.append({
                'TICKER': ticker,
                'STRATEGY': strategy_type,
                'SIGNAL': signal,
                'LEV': f"{lev:.2f}x",
                'ACTION': action,
                'PROB': dominant_prob
            })

    if live_signals:
        signal_df = pd.DataFrame(live_signals).sort_values(by='PROB', ascending=False).drop(columns='PROB')

        print(f"{'TICKER':<10} | {'STRATEGY':<10} | {'SIGNAL':<8} | {'LEV':<6} | {'ACTION':<20}")
        print("-" * 60)

        for _, row in signal_df.iterrows():
            print(f"{row['TICKER']:<10} | {row['STRATEGY']:<10} | {row['SIGNAL']:<8} | {row['LEV']:<6} | {row['ACTION']:<20}")

        print("-" * 60)
        print(f"Signal Date: {signal_date_str}")
    else:
        print("NO VALID LONG OR SHORT SIGNALS GENERATED.")
        print("-" * 60)
