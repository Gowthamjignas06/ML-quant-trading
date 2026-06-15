# ML-Driven Quant Trading Signal Engine

A machine learning pipeline for generating long/short equity trading signals using **XGBoost**, the **Triple Barrier labeling method**, and **Purged K-Fold cross-validation** to avoid lookahead bias. Includes a regime-gated portfolio backtest and a full institutional-style performance tear sheet.

## Overview

This project builds an end-to-end research pipeline for a multi-asset equity strategy:

1. **Data Ingestion** — downloads historical OHLCV data for a 15-stock universe (AAPL, MSFT, AMZN, GOOGL, TSLA, NVDA, META, JNJ, KO, WMT, MCD, DIS, XOM, BA, F) plus SPY as a benchmark, via `yfinance`.
2. **Feature Engineering ("Alpha Engine")** — computes Garman-Klass volatility, RSI, Bollinger %B, fractional differencing of price, and day-of-week.
3. **Labeling** — applies the **Triple Barrier Method** (profit-take / stop-loss / time-limit) to generate 3-class labels (buy / neutral / sell).
4. **Model Training** — trains an `XGBClassifier` per ticker under **Purged K-Fold cross-validation**, which removes training samples whose label windows overlap the test period — a critical fix for the label leakage that standard K-Fold CV introduces on financial time series.
5. **Backtest** — simulates a weekly-rebalanced, long-only, top-K rotation strategy, gated by a market regime filter (SPY price vs. its 200-day SMA).
6. **Tear Sheet** — reports total/annualized return, volatility, max drawdown, Sharpe, Sortino, Calmar, and alpha/beta vs. SPY.
7. **Research Plots** — generates cumulative return curves, rolling Sharpe, drawdown profile, regime detection, position heatmaps, and monthly return heatmaps.
8. **Live Signals** — produces a next-day trading signal table for all qualifying stocks, tagged as **Trend (Long)** or **Mean-Reversion (Short)**, scaled by model conviction into a leverage multiplier.

## Key Methodology Highlights

- **Purged K-Fold CV**: standard cross-validation on time series with overlapping label windows leaks future information into training folds. This implementation purges any training sample whose label-determination window extends past the start of the test fold.
- **Triple Barrier Labeling**: rather than a fixed-horizon return label, each sample is labeled based on which of three barriers (profit target, stop loss, or time limit) is hit first — a standard approach in quantitative finance (Lopez de Prado, *Advances in Financial Machine Learning*).
- **Regime-Gated Allocation**: the backtest only takes long positions when SPY is above its 200-day moving average (bull regime), reducing exposure during sustained downtrends.

## Results

> - Total Return: 17935.50%
> - Annualized Return / Volatility: 17.16% / 17.68%
> - Sharpe / Sortino / Calmar: 0.97 / 0.93 / 0.60
> - Alpha / Beta vs. SPY: 12.37% / 0.40

![Cumulative Returns](images/cumulative_returns.png)
![Drawdown Profile](images/drawdown_profile.png)

## Project Structure

```
.
├── main.py              # Entry point — runs the full pipeline
├── config.py            # Strategy parameters (universe, thresholds, paths)
├── data_pipeline.py      # Data download + feature engineering
├── ml_model.py          # Triple Barrier labeling, Purged K-Fold CV, XGBoost training
├── backtest_engine.py    # Portfolio simulation / rotation backtest
├── tear_sheet.py         # Performance metrics report
├── research_plots.py     # Plotting / figure generation
├── live_signals.py       # Next-day signal generation
├── notebooks/
│   └── quant_lab_v21.ipynb  # Original research notebook with explanations
├── images/               # Saved output plots
├── requirements.txt
└── README.md
```

## Getting Started

### Installation
```bash
git clone https://github.com/Gowthamjignas06/ML-quant-trading.git
cd ML-quant-trading
pip install -r requirements.txt
```

### Run
```bash
python main.py
```

This will download data into `Live_Data/` (gitignored), train models, run the backtest, print the tear sheet, save research plots, and print live trading signals.

## Tech Stack

`Python` · `pandas` · `numpy` · `XGBoost` · `scikit-learn` · `yfinance` · `matplotlib` · `seaborn` · `scipy`

## Disclaimer

This project is for educational and research purposes only. It does not constitute financial advice, and the strategy has not been validated for live trading. Past backtest performance is not indicative of future results.

## License

MIT — see [LICENSE](LICENSE).
