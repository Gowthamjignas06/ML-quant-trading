"""
Central configuration for the strategy: stock universe, signal thresholds,
and file paths.
"""

LIVE_DATA_PATH = "Live_Data"

STOCK_UNIVERSE = [
    'AAPL', 'MSFT', 'AMZN', 'GOOGL', 'TSLA', 'NVDA', 'META',
    'JNJ', 'KO', 'WMT', 'MCD', 'DIS', 'XOM', 'BA', 'F'
]

# Number of top-ranked stocks held in the long-only backtest
TOP_K = 3

# Minimum predicted probability for a signal to be considered actionable
P_BUY_THRESHOLD = 0.40

# Probability bounds used to scale position leverage by model conviction
P_MIN_LEV = 0.40
P_MAX_LEV = 0.90
