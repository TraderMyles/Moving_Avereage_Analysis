"""
backtester.py
=============
Vectorised backtesting engine.

No-lookahead convention
-----------------------
    signal[t]   = computed from data available at close of bar t
    position[t] = signal[t-1]   ← one-bar lag (shift(1))

So if a crossover fires on Tuesday's close, we enter at Wednesday's close.
This is conservative and avoids the "today's signal, today's fill" error.

Transaction costs
-----------------
Applied whenever the position *changes* (both on entry and exit).
Each change incurs:  (transaction_cost + slippage)  as a fractional loss.
This is expressed in log-return space to be composable with log returns.

Round-trip cost for a complete buy→sell cycle:
    2 × (transaction_cost + slippage)

Cash return
-----------
Flat periods earn 0% (configurable via RISK_FREE_RATE in config.py but
not applied here by default).
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

from config import SLIPPAGE, TRANSACTION_COST

logger = logging.getLogger(__name__)


def backtest(
    close: pd.Series,
    signal: pd.Series,
    transaction_cost: float = TRANSACTION_COST,
    slippage: float = SLIPPAGE,
) -> pd.DataFrame:
    """
    Run a single-asset, single-strategy backtest.

    Parameters
    ----------
    close : pd.Series
        Adjusted daily close prices (DatetimeIndex).
    signal : pd.Series
        Raw position signal aligned to close (1 = long, 0 = flat).
    transaction_cost : float
        One-way cost fraction (e.g. 0.001 = 10 bps).
    slippage : float
        One-way slippage fraction (e.g. 0.0005 = 5 bps).

    Returns
    -------
    pd.DataFrame with columns:
        close       – original price
        signal      – raw signal (same index)
        position    – lagged signal (what we actually hold)
        trade       – 1 whenever position changes, 0 otherwise
        daily_ret   – log return of the underlying asset
        gross_ret   – position × daily_ret (pre-cost)
        cost        – log-space transaction cost (≤ 0)
        strat_ret   – net strategy log return
        equity      – cumulative strategy equity (starts at 1.0)
        bah_equity  – buy-and-hold equity for comparison
    """
    df = pd.DataFrame(index=close.index)
    df["close"] = close

    # Align signal to close index; fill any missing bars with 0 (flat)
    df["signal"] = signal.reindex(close.index).ffill().fillna(0).astype(int)

    # ── Apply one-bar lag: signal on t → position from t+1 ───────────────
    df["position"] = df["signal"].shift(1).fillna(0).astype(int)

    # Trade occurs whenever position changes (entry or exit)
    df["trade"] = df["position"].diff().abs().fillna(0)

    # ── Returns ───────────────────────────────────────────────────────────
    df["daily_ret"] = np.log(df["close"] / df["close"].shift(1))

    # Gross strategy return = position × asset log return
    df["gross_ret"] = df["position"] * df["daily_ret"]

    # Transaction cost expressed in log space: log(1 - cost)
    one_way_cost = transaction_cost + slippage
    df["cost"] = np.log1p(-one_way_cost * df["trade"]).fillna(0)

    df["strat_ret"] = df["gross_ret"] + df["cost"]

    # ── Cumulative equity (normalised to 1.0 at first bar) ───────────────
    df["equity"]     = np.exp(df["strat_ret"].cumsum())
    df["bah_equity"] = np.exp(df["daily_ret"].cumsum())

    # Drop the very first bar (NaN daily_ret)
    df = df.dropna(subset=["daily_ret"])

    # Normalise equity curves so they start at exactly 1.0
    df["equity"]     = df["equity"] / df["equity"].iloc[0]
    df["bah_equity"] = df["bah_equity"] / df["bah_equity"].iloc[0]

    return df


def run_all_strategies(
    close: pd.Series,
    signals: Dict[str, pd.Series],
    transaction_cost: float = TRANSACTION_COST,
    slippage: float = SLIPPAGE,
) -> Dict[str, pd.DataFrame]:
    """
    Run backtest for every signal in the catalogue.

    Parameters
    ----------
    close : pd.Series
    signals : dict of {name: signal_series}
    transaction_cost, slippage : float

    Returns
    -------
    dict of {strategy_name: backtest_DataFrame}
    """
    results: Dict[str, pd.DataFrame] = {}
    for name, sig in signals.items():
        try:
            results[name] = backtest(close, sig, transaction_cost, slippage)
        except Exception as exc:
            logger.warning(f"Backtest failed for '{name}': {exc}")
    return results
