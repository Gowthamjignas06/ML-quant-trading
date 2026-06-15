"""
Research Plotting: generates publication-quality figures summarizing
strategy performance, regime detection, and signal characteristics.

All figures are saved as both PNG (for embedding/sharing) and PDF
(for paper-quality output) into the current working directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import LIVE_DATA_PATH, P_BUY_THRESHOLD


def generate_research_plots(equity_curve, prob_df, price_df, pos_history, spy_regime=None):
    """Generates a set of research plots summarizing the backtest."""
    print("\n" + "=" * 60)
    print("GENERATING RESEARCH PLOTS")
    print("=" * 60)

    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")

    # Benchmark data
    try:
        spy_df = pd.read_csv(os.path.join(LIVE_DATA_PATH, "spy.us.txt"))
        spy_df['date'] = pd.to_datetime(spy_df['date'])
        spy_df = spy_df.set_index('date').sort_index()
        spy_returns = spy_df['close'].pct_change().dropna()
        spy_cumulative = (1 + spy_returns).cumprod()

        common_idx = equity_curve.index.intersection(spy_cumulative.index)
        strategy_cumulative = equity_curve.loc[common_idx]
        spy_cumulative = spy_cumulative.loc[common_idx]
    except Exception as e:
        print(f"Benchmark data not available: {e}")
        strategy_cumulative = (1 + equity_curve.pct_change().dropna()).cumprod()
        spy_cumulative = None

    # 1. Cumulative returns (log scale)
    plt.figure(figsize=(12, 6))
    plt.plot(strategy_cumulative.index, strategy_cumulative.values,
             linewidth=2, label='Strategy V21.1', color='#2E86AB')
    if spy_cumulative is not None:
        plt.plot(spy_cumulative.index, spy_cumulative.values,
                 linewidth=2, label='SPY (Benchmark)', color='#A23B72', alpha=0.8)
    plt.yscale('log')
    plt.ylabel('Cumulative Returns (Log Scale)', fontsize=12, fontweight='bold')
    plt.title('Cumulative Returns Comparison', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('cumulative_returns.png', dpi=300, bbox_inches='tight')
    plt.savefig('cumulative_returns.pdf', bbox_inches='tight')
    plt.show()
    print("Saved: cumulative_returns.png")

    # 2. Rolling Sharpe ratio (6-month)
    plt.figure(figsize=(10, 6))
    strategy_returns = equity_curve.pct_change().dropna()
    rolling_window = 126
    if len(strategy_returns) > rolling_window:
        rolling_sharpe = (
            strategy_returns.rolling(rolling_window).mean()
            / strategy_returns.rolling(rolling_window).std()
            * np.sqrt(252)
        )
        rolling_sharpe = rolling_sharpe.dropna()
        plt.plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=2, color='#F18F01')
        plt.axhline(y=rolling_sharpe.mean(), color='red', linestyle='--', alpha=0.8,
                     label=f'Mean: {rolling_sharpe.mean():.2f}')
        plt.ylabel('Sharpe Ratio', fontsize=12, fontweight='bold')
        plt.title('6-Month Rolling Sharpe Ratio', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('rolling_sharpe.png', dpi=300, bbox_inches='tight')
        plt.savefig('rolling_sharpe.pdf', bbox_inches='tight')
        plt.show()
        print("Saved: rolling_sharpe.png")

    # 3. Drawdown profile
    plt.figure(figsize=(10, 6))
    cumulative_returns = (1 + strategy_returns).cumprod()
    running_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns - running_max) / running_max
    plt.fill_between(drawdown.index, drawdown.values, 0, color='#C73E1D', alpha=0.8)
    plt.plot(drawdown.index, drawdown.values, color='#8C271E', linewidth=1)
    plt.ylabel('Drawdown', fontsize=12, fontweight='bold')
    plt.title('Drawdown Profile', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('drawdown_profile.png', dpi=300, bbox_inches='tight')
    plt.savefig('drawdown_profile.pdf', bbox_inches='tight')
    plt.show()
    print("Saved: drawdown_profile.png")

    # 4. Market regime detection
    if spy_regime is not None:
        plt.figure(figsize=(10, 6))
        regime_colors = ['#C73E1D', '#2E86AB']
        for i, regime in enumerate([0, 1]):
            mask = spy_regime == regime
            plt.scatter(spy_regime.index[mask], [i] * mask.sum(),
                         color=regime_colors[i], alpha=0.6, s=10,
                         label=['Bear Market', 'Bull Market'][i])
        plt.yticks([0, 1], ['Bear', 'Bull'])
        plt.ylabel('Market Regime', fontsize=12, fontweight='bold')
        plt.title('Market Regime Detection', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('market_regime.png', dpi=300, bbox_inches='tight')
        plt.savefig('market_regime.pdf', bbox_inches='tight')
        plt.show()
        print("Saved: market_regime.png")

    # 5. Position heatmap (last 50 days)
    if pos_history is not None and len(pos_history) > 50:
        plt.figure(figsize=(12, 8))
        recent_positions = pos_history.iloc[-50:].T
        active_stocks = recent_positions.sum(axis=1) > 0
        if active_stocks.any():
            recent_positions = recent_positions[active_stocks]
            plt.imshow(recent_positions.values, aspect='auto', cmap='YlGnBu', interpolation='nearest')
            plt.yticks(range(len(recent_positions.index)), recent_positions.index)
            plt.title('Position Heatmap (Last 50 Days)', fontsize=14, fontweight='bold')
            plt.colorbar(label='Position Weight')
            plt.tight_layout()
            plt.savefig('position_heatmap.png', dpi=300, bbox_inches='tight')
            plt.savefig('position_heatmap.pdf', bbox_inches='tight')
            plt.show()
            print("Saved: position_heatmap.png")

    # 6. Feature importance (placeholder values)
    plt.figure(figsize=(10, 6))
    features = ['Close Frac Diff', 'GK Volatility', 'RSI', 'Bollinger %']
    importance_placeholder = [0.35, 0.25, 0.20, 0.20]
    plt.barh(features, importance_placeholder, color='#2E86AB', alpha=0.8)
    plt.xlabel('Feature Importance', fontsize=12, fontweight='bold')
    plt.title('XGBoost Feature Importance', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.savefig('feature_importance.pdf', bbox_inches='tight')
    plt.show()
    print("Saved: feature_importance.png")

    # 7. Probability distribution
    if prob_df is not None:
        plt.figure(figsize=(10, 6))
        last_probs = prob_df.iloc[-1] if len(prob_df) > 0 else None
        if last_probs is not None:
            probs_above_threshold = last_probs[last_probs > P_BUY_THRESHOLD]
            if len(probs_above_threshold) > 0:
                plt.hist(probs_above_threshold, bins=15, alpha=0.7, color='#A23B72', edgecolor='black')
                plt.axvline(P_BUY_THRESHOLD, color='red', linestyle='--', label=f'Threshold: {P_BUY_THRESHOLD}')
                plt.xlabel('Prediction Probability', fontsize=12, fontweight='bold')
                plt.ylabel('Frequency', fontsize=12, fontweight='bold')
                plt.title('Signal Probability Distribution', fontsize=14, fontweight='bold')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig('probability_distribution.png', dpi=300, bbox_inches='tight')
                plt.savefig('probability_distribution.pdf', bbox_inches='tight')
                plt.show()
                print("Saved: probability_distribution.png")

    # 8. Monthly returns heatmap
    plt.figure(figsize=(12, 8))
    strategy_returns = equity_curve.pct_change().dropna()
    monthly_returns = strategy_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    monthly_returns.index = monthly_returns.index.strftime('%Y-%m')

    years = sorted(set(date[:4] for date in monthly_returns.index))
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    returns_matrix = np.full((len(years), 12), np.nan)
    for i, year in enumerate(years):
        for j, month_num in enumerate(range(1, 13)):
            month_str = f"{year}-{month_num:02d}"
            if month_str in monthly_returns.index:
                returns_matrix[i, j] = monthly_returns[month_str]

    plt.imshow(returns_matrix, cmap='RdYlGn', aspect='auto', vmin=-0.2, vmax=0.2)
    plt.colorbar(label='Monthly Return')
    plt.yticks(range(len(years)), years)
    plt.xticks(range(12), months)
    plt.title('Monthly Returns Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('monthly_returns_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig('monthly_returns_heatmap.pdf', bbox_inches='tight')
    plt.show()
    print("Saved: monthly_returns_heatmap.png")

    print("\n" + "=" * 60)
    print("ALL RESEARCH PLOTS GENERATED")
    print("=" * 60)
