"""
indicators.py
=============
Pure technical indicator functions.

All functions take a pandas Series (or DataFrame for OHLCV-based indicators)
and return a pandas Series.  No side-effects, no lookahead bias introduced
here — lookahead prevention (signal shifting) is the responsibility of the
calling strategy layer.
"""

import numpy as np
import pandas as pd


# ─── Moving averages ──────────────────────────────────────────────────────────

def sma(series: pd.Series, window: int) -> pd.Series:
    """
    Simple moving average.

    Requires `window` complete observations before returning a non-NaN value
    (min_periods=window), preventing partial averages at the start of the
    series from producing misleading signals.
    """
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """
    Exponential moving average (Wilder-style: adjust=False).

    `min_periods=span` ensures the first value is computed from a full window,
    consistent with how SMA is treated.
    """
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def ma(series: pd.Series, window: int, ma_type: str = "SMA") -> pd.Series:
    """Dispatcher: returns SMA or EMA depending on `ma_type`."""
    if ma_type.upper() == "EMA":
        return ema(series, window)
    return sma(series, window)


# ─── Volatility / risk ────────────────────────────────────────────────────────

def rolling_std(series: pd.Series, window: int) -> pd.Series:
    """Rolling standard deviation of a return series."""
    return series.rolling(window=window, min_periods=window).std()


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Average True Range over `window` bars.

    Uses the standard definition:
        TR = max(High-Low, |High-PrevClose|, |Low-PrevClose|)
        ATR = SMA(TR, window)
    """
    high = df["High"]
    low  = df["Low"]
    prev = df["Close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


# ─── Rolling performance ──────────────────────────────────────────────────────

def rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    risk_free_daily: float = 0.0,
) -> pd.Series:
    """
    Rolling annualised Sharpe ratio.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    window : int
        Look-back window in bars.
    risk_free_daily : float
        Daily risk-free rate (annualised / 252).
    """
    excess = returns - risk_free_daily
    roll_mean = excess.rolling(window=window, min_periods=window).mean()
    roll_std  = excess.rolling(window=window, min_periods=window).std()
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(roll_std > 0, roll_mean / roll_std * np.sqrt(252), np.nan)
    return pd.Series(sharpe, index=returns.index)


def rolling_drawdown(equity: pd.Series) -> pd.Series:
    """
    Rolling drawdown from the expanding peak (always ≤ 0).

    Returns a Series of fractional drawdown values.
    """
    peak = equity.cummax()
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, (equity - peak) / peak, 0.0)
    return pd.Series(dd, index=equity.index)
