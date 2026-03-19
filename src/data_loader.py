"""
data_loader.py
==============
Download and cache OHLCV data via yfinance.

Cache policy
------------
- First call  → download from Yahoo Finance, save to /data/<safe_ticker>.csv
- Subsequent  → read from CSV (fast). Use force_download=True to bypass.
- Weekly mode → resample daily data to Friday-close bars after loading.
"""

import logging
import os
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from config import DATA_DIR, END_DATE, START_DATE, TIMEFRAME

logger = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _safe_filename(ticker: str) -> str:
    """Map a ticker symbol to a filesystem-safe CSV filename."""
    return (
        ticker
        .replace("^", "IDX_")
        .replace("=", "_EQ")
        .replace("-", "_")
        + ".csv"
    )


def _resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV to weekly (Friday close) bars."""
    return (
        df.resample("W-FRI")
        .agg({"Open": "first", "High": "max", "Low": "min",
              "Close": "last", "Volume": "sum"})
        .dropna(subset=["Close"])
    )


# ─── Core loaders ─────────────────────────────────────────────────────────────

def load_ticker(
    ticker: str,
    start: str = START_DATE,
    end: str = END_DATE,
    timeframe: str = TIMEFRAME,
    force_download: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Load OHLCV data for a single ticker.

    Returns a DataFrame with columns [Open, High, Low, Close, Volume]
    indexed by date, or None if loading fails or data is too sparse.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol.
    start, end : str
        ISO date strings for the data window.
    timeframe : str
        "daily" or "weekly".
    force_download : bool
        Skip cache and re-download from Yahoo Finance.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = os.path.join(DATA_DIR, _safe_filename(ticker))

    df: Optional[pd.DataFrame] = None

    # ── Try cache first ────────────────────────────────────────────────────
    if not force_download and os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            logger.info(f"[cache] {ticker}: {len(df)} rows")
        except Exception as exc:
            logger.warning(f"Cache read error for {ticker}: {exc} — re-downloading")
            df = None

    # ── Download from Yahoo Finance ────────────────────────────────────────
    if df is None or df.empty:
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=True,   # use adjusted prices
                progress=False,
                threads=False,
            )
            if raw.empty:
                logger.warning(f"[yfinance] No data returned for {ticker}")
                return None

            # Flatten MultiIndex columns produced by some yfinance versions
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.to_csv(cache_path)
            logger.info(f"[download] {ticker}: {len(df)} rows → {cache_path}")
        except Exception as exc:
            logger.error(f"Download failed for {ticker}: {exc}")
            return None

    # ── Filter to requested date range ────────────────────────────────────
    df = df.loc[start:end].dropna(subset=["Close"])

    # ── Resample if weekly ────────────────────────────────────────────────
    if timeframe == "weekly":
        df = _resample_weekly(df)

    if len(df) < 60:
        logger.warning(f"{ticker}: only {len(df)} bars after filtering — skipping")
        return None

    return df


def load_all_tickers(
    tickers: List[str],
    start: str = START_DATE,
    end: str = END_DATE,
    timeframe: str = TIMEFRAME,
    force_download: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Load data for a list of tickers, silently skipping any that fail.

    Returns
    -------
    dict of {ticker: DataFrame}
    """
    result: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = load_ticker(
            ticker,
            start=start,
            end=end,
            timeframe=timeframe,
            force_download=force_download,
        )
        if df is not None and not df.empty:
            result[ticker] = df
        else:
            logger.warning(f"Skipping {ticker} — no usable data")
    return result
