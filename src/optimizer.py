"""
optimizer.py
============
Parameter sweep, in/out-of-sample evaluation, and sensitivity analysis.

Overfitting warning
-------------------
Parameter optimisation on historical data is prone to overfitting.
The in/out-of-sample split gives a *rough* indication of robustness, but it
is not a substitute for walk-forward validation or live-trading evaluation.
Strong in-sample Sharpe does NOT guarantee future edge.
"""

import logging
from itertools import product
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    IN_SAMPLE_RATIO,
    OPT_FAST_RANGE,
    OPT_SINGLE_RANGE,
    OPT_SLOW_RANGE,
    OPT_STEP,
    SENSITIVITY_COSTS,
    SLIPPAGE,
    TRANSACTION_COST,
)
from src.backtester import backtest
from src.metrics import compute_metrics
from src.strategies import dual_ma_crossover, single_ma_regime

logger = logging.getLogger(__name__)


# ─── Data split ───────────────────────────────────────────────────────────────

def split_series(
    close: pd.Series,
    in_sample_ratio: float = IN_SAMPLE_RATIO,
) -> Tuple[pd.Series, pd.Series]:
    """Split a price series into in-sample and out-of-sample portions."""
    n = int(len(close) * in_sample_ratio)
    return close.iloc[:n], close.iloc[n:]


# ─── Single-MA sweep ──────────────────────────────────────────────────────────

def sweep_single_ma(
    close: pd.Series,
    ma_type: str = "SMA",
    min_w: int = OPT_SINGLE_RANGE[0],
    max_w: int = OPT_SINGLE_RANGE[1],
    step: int = OPT_STEP,
    tc: float = TRANSACTION_COST,
    slippage: float = SLIPPAGE,
) -> pd.DataFrame:
    """
    Test every single-MA regime window from min_w to max_w in steps of `step`.

    Returns
    -------
    pd.DataFrame with one row per window, columns = metric names + "window".
    """
    rows = []
    windows = range(min_w, max_w + 1, step)
    total = len(range(min_w, max_w + 1, step))
    logger.info(f"Single {ma_type} sweep: {total} windows ({min_w}→{max_w}, step {step})")

    for w in windows:
        try:
            sig = single_ma_regime(close, w, ma_type)
            bt  = backtest(close, sig, tc, slippage)
            m   = compute_metrics(bt, f"{ma_type}{w}")
            m["window"] = w
            rows.append(m)
        except Exception as exc:
            logger.debug(f"Window {w}: {exc}")

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ─── Dual-MA sweep ────────────────────────────────────────────────────────────

def sweep_dual_ma(
    close: pd.Series,
    ma_type: str = "SMA",
    fast_range: Tuple[int, int] = OPT_FAST_RANGE,
    slow_range: Tuple[int, int] = OPT_SLOW_RANGE,
    step: int = OPT_STEP,
    tc: float = TRANSACTION_COST,
    slippage: float = SLIPPAGE,
) -> pd.DataFrame:
    """
    Grid search over all (fast, slow) combinations where fast < slow.

    Returns
    -------
    pd.DataFrame with columns [strategy, fast, slow, <metrics>].
    """
    fast_wins = list(range(fast_range[0], fast_range[1] + 1, step))
    slow_wins = list(range(slow_range[0], slow_range[1] + 1, step))
    combos = [(f, s) for f, s in product(fast_wins, slow_wins) if f < s]
    logger.info(f"Dual {ma_type} sweep: {len(combos)} combinations")

    rows = []
    for fast, slow in combos:
        try:
            sig = dual_ma_crossover(close, fast, slow, ma_type)
            bt  = backtest(close, sig, tc, slippage)
            m   = compute_metrics(bt, f"{ma_type}{fast}_{slow}")
            m["fast"] = fast
            m["slow"] = slow
            rows.append(m)
        except Exception as exc:
            logger.debug(f"({fast},{slow}): {exc}")

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ─── In / out-of-sample evaluation ───────────────────────────────────────────

def run_in_out_sample(
    close: pd.Series,
    sweep_fn,
    top_n: int = 10,
    **sweep_kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Run a parameter sweep on the in-sample portion, then evaluate the
    top `top_n` parameter sets on the out-of-sample portion.

    Parameters
    ----------
    close : pd.Series
        Full price history.
    sweep_fn : callable
        One of sweep_single_ma or sweep_dual_ma.
    top_n : int
        How many top in-sample parameter sets to evaluate OOS.
    **sweep_kwargs
        Forwarded to sweep_fn (e.g. ma_type, step, tc, slippage).

    Returns
    -------
    in_df : pd.DataFrame   — full in-sample sweep results, ranked by Sharpe.
    out_df : pd.DataFrame  — OOS results for top_n in-sample candidates.
    split_date : pd.Timestamp — date where the split occurs.
    """
    in_close, out_close = split_series(close)
    split_date = in_close.index[-1]

    logger.info(
        f"In-sample : {in_close.index[0].date()} → {split_date.date()} "
        f"({len(in_close)} bars)"
    )
    logger.info(
        f"Out-sample: {out_close.index[0].date()} → {out_close.index[-1].date()} "
        f"({len(out_close)} bars)"
    )

    in_df = sweep_fn(in_close, **sweep_kwargs)
    if in_df.empty:
        return pd.DataFrame(), pd.DataFrame(), split_date

    in_ranked = in_df.sort_values("sharpe", ascending=False)

    # Determine sweep type from columns
    is_dual = "fast" in in_df.columns

    ma_type = sweep_kwargs.get("ma_type", "SMA")
    tc       = sweep_kwargs.get("tc", TRANSACTION_COST)
    slippage = sweep_kwargs.get("slippage", SLIPPAGE)

    out_rows = []
    for _, row in in_ranked.head(top_n).iterrows():
        try:
            if is_dual:
                sig = dual_ma_crossover(out_close, int(row["fast"]), int(row["slow"]), ma_type)
                label = f"{ma_type}{int(row['fast'])}_{int(row['slow'])}_OOS"
            else:
                sig = single_ma_regime(out_close, int(row["window"]), ma_type)
                label = f"{ma_type}{int(row['window'])}_OOS"

            bt = backtest(out_close, sig, tc, slippage)
            m  = compute_metrics(bt, label)
            if is_dual:
                m["fast"] = row["fast"]
                m["slow"] = row["slow"]
            else:
                m["window"] = row["window"]
            out_rows.append(m)
        except Exception as exc:
            logger.debug(f"OOS eval failed: {exc}")

    out_df = pd.DataFrame(out_rows) if out_rows else pd.DataFrame()
    return in_ranked, out_df, split_date


# ─── Sensitivity analysis ─────────────────────────────────────────────────────

def sensitivity_analysis(
    close: pd.Series,
    signals: Dict[str, pd.Series],
    cost_levels: list = SENSITIVITY_COSTS,
    slippage: float = SLIPPAGE,
) -> pd.DataFrame:
    """
    Evaluate all strategies across a range of transaction cost assumptions.

    Returns
    -------
    Long-form pd.DataFrame with columns [strategy, cost_pct, <metrics>].
    """
    rows = []
    for cost in cost_levels:
        for name, sig in signals.items():
            try:
                bt = backtest(close, sig, cost, slippage)
                m  = compute_metrics(bt, name)
                m["cost_pct"] = round(cost * 100, 3)
                m["strategy"] = name
                rows.append(m)
            except Exception as exc:
                logger.debug(f"Sensitivity {name} @ {cost}: {exc}")

    return pd.DataFrame(rows) if rows else pd.DataFrame()
