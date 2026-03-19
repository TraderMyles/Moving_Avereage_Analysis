"""
config.py
=========
Central configuration for the Moving Average Strategy Backtester.
Edit this file to change tickers, MA windows, costs, and all other settings.
"""

import datetime
from typing import Dict, List, Tuple

# ─── Asset Universe ────────────────────────────────────────────────────────────
# Organised by group for reporting; edit freely.
ASSETS: Dict[str, List[str]] = {
    "crypto":  ["BTC-USD", "ETH-USD"],
    "indices": ["SPY", "^GDAXI", "^N225"],
    "gold":    ["GC=F"],
    "stocks":  ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA"],
}

# Flat list used for bulk operations
ALL_TICKERS: List[str] = [t for tickers in ASSETS.values() for t in tickers]

# SPY is used as a cross-asset benchmark overlay
BENCHMARK_TICKER: str = "SPY"

# ─── Data Settings ─────────────────────────────────────────────────────────────
LOOKBACK_YEARS: int = 10
START_DATE: str = (
    datetime.datetime.today() - datetime.timedelta(days=365 * LOOKBACK_YEARS)
).strftime("%Y-%m-%d")
END_DATE: str = datetime.datetime.today().strftime("%Y-%m-%d")

DATA_DIR: str = "data"
OUTPUT_DIR: str = "output"

# "daily" or "weekly"
TIMEFRAME: str = "daily"

# ─── Strategy Settings ─────────────────────────────────────────────────────────
# Switch between "SMA" and "EMA" for single-MA regime filter
MA_TYPE: str = "SMA"

# Single moving average windows to test
SINGLE_MA_WINDOWS: List[int] = [20, 50, 100, 200]

# Dual SMA crossover pairs: (fast_window, slow_window)
DUAL_SMA_PAIRS: List[Tuple[int, int]] = [
    (20,  50),
    (50,  100),
    (50,  200),
    (100, 200),
]

# Dual EMA crossover pairs: (fast_span, slow_span)
DUAL_EMA_PAIRS: List[Tuple[int, int]] = [
    (12, 26),
    (20, 50),
    (50, 200),
]

# ─── Backtest Settings ─────────────────────────────────────────────────────────
# One-way transaction cost as a fraction (0.001 = 0.1%)
TRANSACTION_COST: float = 0.001

# One-way slippage as a fraction (0.0005 = 0.05%)
SLIPPAGE: float = 0.0005

INITIAL_CAPITAL: float = 10_000.0

# Annualisation factor
TRADING_DAYS_PER_YEAR: int = 252

# Risk-free rate (annualised); cash earns 0% by default
RISK_FREE_RATE: float = 0.0

# ─── Optimisation Settings ─────────────────────────────────────────────────────
# Range for single-MA sweep: (min_window, max_window)
OPT_SINGLE_RANGE: Tuple[int, int] = (10, 250)

# Range for dual-MA sweep
OPT_FAST_RANGE: Tuple[int, int] = (5, 100)
OPT_SLOW_RANGE: Tuple[int, int] = (20, 300)

# Step size for parameter grids
OPT_STEP: int = 5

# In-sample / out-of-sample split ratio
IN_SAMPLE_RATIO: float = 0.70

# Transaction-cost levels for sensitivity analysis
SENSITIVITY_COSTS: List[float] = [0.0, 0.0005, 0.001, 0.002, 0.005]
