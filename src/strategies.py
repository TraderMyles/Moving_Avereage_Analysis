"""
strategies.py
=============
Signal-generation functions for each strategy type.

Convention
----------
- Each function returns a pd.Series of RAW signals: 1 = long, 0 = flat.
- The signal on bar t is computed from data *available at the close of bar t*.
- The backtester shifts signals by 1 bar before applying positions,
  ensuring no lookahead bias.
"""

import pandas as pd

from src.indicators import ma, sma, ema


# ─── Baseline ─────────────────────────────────────────────────────────────────

def buy_and_hold(close: pd.Series) -> pd.Series:
    """Always fully invested — the baseline benchmark."""
    return pd.Series(1, index=close.index, name="BuyAndHold", dtype=int)


# ─── Single moving average regime filter ──────────────────────────────────────

def single_ma_regime(
    close: pd.Series,
    window: int,
    ma_type: str = "SMA",
) -> pd.Series:
    """
    Long when Close > MA(window), flat otherwise.

    Parameters
    ----------
    close : pd.Series
    window : int
        Look-back window for the moving average.
    ma_type : str
        "SMA" or "EMA".
    """
    moving_avg = ma(close, window, ma_type)
    signal = (close > moving_avg).astype(int)
    return signal.rename(f"{ma_type}{window}")


# ─── Dual moving average crossover ────────────────────────────────────────────

def dual_ma_crossover(
    close: pd.Series,
    fast: int,
    slow: int,
    ma_type: str = "SMA",
) -> pd.Series:
    """
    Long when the fast MA is above the slow MA, flat otherwise.

    Parameters
    ----------
    close : pd.Series
    fast : int
        Look-back window for the faster moving average.
    slow : int
        Look-back window for the slower moving average.
    ma_type : str
        "SMA" or "EMA".
    """
    if fast >= slow:
        raise ValueError(f"fast ({fast}) must be < slow ({slow})")
    fast_ma = ma(close, fast, ma_type)
    slow_ma = ma(close, slow, ma_type)
    signal = (fast_ma > slow_ma).astype(int)
    return signal.rename(f"{ma_type}{fast}_{slow}")


# ─── Strategy catalogue ───────────────────────────────────────────────────────

def get_all_signals(close: pd.Series) -> dict:
    """
    Build the full catalogue of signals for a price series using the
    windows / pairs defined in config.py.

    Returns
    -------
    dict of {strategy_name: signal_series}
    """
    from config import (
        DUAL_EMA_PAIRS,
        DUAL_SMA_PAIRS,
        SINGLE_MA_WINDOWS,
    )

    signals: dict = {}

    # Buy & Hold
    signals["BuyAndHold"] = buy_and_hold(close)

    # Single SMA regime
    for w in SINGLE_MA_WINDOWS:
        key = f"SMA{w}"
        signals[key] = single_ma_regime(close, w, "SMA")

    # Dual SMA crossover
    for fast, slow in DUAL_SMA_PAIRS:
        key = f"SMA{fast}_{slow}"
        signals[key] = dual_ma_crossover(close, fast, slow, "SMA")

    # Dual EMA crossover
    for fast, slow in DUAL_EMA_PAIRS:
        key = f"EMA{fast}_{slow}"
        signals[key] = dual_ma_crossover(close, fast, slow, "EMA")

    return signals
