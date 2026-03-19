"""
metrics.py
==========
Performance metric calculations for backtest results.

All metrics are computed from the DataFrame returned by backtester.backtest().
"""

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

TDY = TRADING_DAYS_PER_YEAR  # shorthand


# ─── Individual metric functions ──────────────────────────────────────────────

def _total_return(equity: pd.Series) -> float:
    """Fractional total return over the full period."""
    if len(equity) < 2:
        return np.nan
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def _cagr(equity: pd.Series) -> float:
    """Compound Annual Growth Rate."""
    n_bars = len(equity)
    if n_bars < 2 or equity.iloc[0] <= 0:
        return np.nan
    n_years = n_bars / TDY
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0)


def _annualized_vol(returns: pd.Series) -> float:
    """Annualised standard deviation of daily log returns."""
    return float(returns.std() * np.sqrt(TDY))


def _sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio (using RISK_FREE_RATE from config)."""
    rf_daily = RISK_FREE_RATE / TDY
    excess = returns - rf_daily
    std = excess.std()
    if std == 0 or np.isnan(std):
        return np.nan
    return float((excess.mean() / std) * np.sqrt(TDY))


def _max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative fraction, e.g. -0.35)."""
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min())


def _calmar(cagr: float, max_dd: float) -> float:
    """Calmar ratio = CAGR / |MaxDrawdown|."""
    if max_dd == 0 or np.isnan(max_dd):
        return np.nan
    return float(cagr / abs(max_dd))


def _trade_stats(position: pd.Series, strat_ret: pd.Series):
    """
    Compute trade-level statistics.

    A "trade" is a contiguous block of bars where position == 1.

    Returns
    -------
    win_rate : float        Fraction of trades with positive total return.
    n_trades : int          Total number of completed (or active) trade blocks.
    avg_trade_ret : float   Mean log return per trade.
    """
    in_trade = position == 1
    if not in_trade.any():
        return np.nan, 0, np.nan

    # Label each contiguous block with a unique ID
    block_id = (in_trade != in_trade.shift(1)).cumsum()
    block_id = block_id[in_trade]

    trade_returns = strat_ret[in_trade].groupby(block_id).sum()
    n_trades = len(trade_returns)
    win_rate = float((trade_returns > 0).mean())
    avg_return = float(trade_returns.mean())
    return win_rate, n_trades, avg_return


def _exposure(position: pd.Series) -> float:
    """Fraction of bars where position == 1 (time in market)."""
    return float(position.mean())


# ─── Main compute function ────────────────────────────────────────────────────

def compute_metrics(bt: pd.DataFrame, strategy_name: str) -> Dict[str, Any]:
    """
    Compute the full performance scorecard for one backtest result.

    Parameters
    ----------
    bt : pd.DataFrame
        Output of backtester.backtest().
    strategy_name : str
        Label for this strategy.

    Returns
    -------
    dict mapping metric names → values.
    """
    eq       = bt["equity"].dropna()
    bah_eq   = bt["bah_equity"].dropna()
    ret      = bt["strat_ret"].dropna()
    pos      = bt["position"].dropna()

    cagr_val  = _cagr(eq)
    bah_cagr  = _cagr(bah_eq)
    vol       = _annualized_vol(ret)
    sharpe    = _sharpe(ret)
    mdd       = _max_drawdown(eq)
    calmar    = _calmar(cagr_val, mdd)
    tot_ret   = _total_return(eq)
    bah_tot   = _total_return(bah_eq)
    excess    = tot_ret - bah_tot if not (np.isnan(tot_ret) or np.isnan(bah_tot)) else np.nan
    win_rate, n_trades, avg_trade = _trade_stats(pos, ret)
    exposure  = _exposure(pos)

    def _r(v, dp=4):
        return round(float(v), dp) if not np.isnan(v) else np.nan

    return {
        "strategy":        strategy_name,
        "total_return":    _r(tot_ret),
        "cagr":            _r(cagr_val),
        "annualized_vol":  _r(vol),
        "sharpe":          _r(sharpe),
        "max_drawdown":    _r(mdd),
        "calmar":          _r(calmar),
        "win_rate":        _r(win_rate),
        "n_trades":        int(n_trades),
        "avg_trade_return": _r(avg_trade, 6),
        "exposure_pct":    _r(exposure),
        "bah_total_return": _r(bah_tot),
        "bah_cagr":        _r(bah_cagr),
        "excess_return":   _r(excess),
    }


def compute_all_metrics(bt_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Run compute_metrics for every strategy in bt_results.

    Returns a DataFrame indexed by strategy name.
    """
    rows = []
    for name, bt in bt_results.items():
        try:
            rows.append(compute_metrics(bt, name))
        except Exception as exc:
            logger.warning(f"Metrics failed for '{name}': {exc}")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("strategy")
    return df
