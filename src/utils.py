"""
utils.py
========
Shared utility functions: directory management, exports, summary tables.
"""

import logging
import os
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)


# ─── Filesystem ───────────────────────────────────────────────────────────────

def safe_ticker_dir(ticker: str) -> str:
    """Convert a ticker symbol to a filesystem-safe string."""
    return (
        ticker
        .replace("^", "IDX_")
        .replace("=", "_EQ")
        .replace("-", "_")
    )


def ensure_dirs(*dirs: str) -> None:
    """Create directories if they do not already exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


# ─── Export functions ─────────────────────────────────────────────────────────

def export_csv(df: pd.DataFrame, path: str) -> None:
    """Save a DataFrame as CSV, creating parent directories as needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path)
    logger.info(f"CSV saved → {path}")


def export_excel(sheets: Dict[str, pd.DataFrame], path: str) -> None:
    """
    Write multiple DataFrames to an Excel workbook, one per sheet.

    Parameters
    ----------
    sheets : dict of {sheet_name: DataFrame}
    path : str
        Full path to the .xlsx file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            # Excel sheet names are capped at 31 characters
            truncated = sheet_name[:31]
            df.to_excel(writer, sheet_name=truncated)
    logger.info(f"Excel workbook saved → {path}")


# ─── Summary helpers ──────────────────────────────────────────────────────────

def build_summary(all_metrics: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine per-asset metrics DataFrames into one flat summary table.

    Parameters
    ----------
    all_metrics : dict of {ticker: metrics_df}
        Each metrics_df is indexed by strategy name.

    Returns
    -------
    pd.DataFrame with columns [ticker, strategy, <metric columns>...]
    """
    frames = []
    for ticker, df in all_metrics.items():
        tmp = df.copy().reset_index()
        tmp.insert(0, "ticker", ticker)
        frames.append(tmp)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def best_strategy_per_asset(
    summary: pd.DataFrame,
    metric: str = "sharpe",
) -> pd.DataFrame:
    """
    Return the row with the highest `metric` value for each ticker.

    Excludes BuyAndHold from the comparison (it's the benchmark).
    """
    active = summary[summary["strategy"] != "BuyAndHold"]
    if active.empty:
        return pd.DataFrame()
    idx = active.groupby("ticker")[metric].idxmax()
    return active.loc[idx].set_index("ticker")


def print_summary_table(summary: pd.DataFrame) -> None:
    """Pretty-print a condensed view of the summary to stdout."""
    cols = [
        "ticker", "strategy", "total_return", "cagr",
        "sharpe", "max_drawdown", "n_trades", "excess_return",
    ]
    available = [c for c in cols if c in summary.columns]
    print(summary[available].to_string(index=False))


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with a consistent format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
