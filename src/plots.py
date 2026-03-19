"""
plots.py
========
All chart generation for the MA strategy backtester.

Charts are saved as PNG files under output/<ticker>/.
A non-interactive Agg backend is used so the module works in headless
environments (servers, CI, notebooks).
"""

import logging
import os
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # must be set before importing pyplot

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_DIR, SINGLE_MA_WINDOWS
from src.indicators import rolling_drawdown, rolling_sharpe, sma
from src.utils import safe_ticker_dir

logger = logging.getLogger(__name__)

# Colour palette for overlaid strategy lines
PALETTE = [
    "#2196F3", "#FF9800", "#4CAF50", "#F44336", "#9C27B0",
    "#00BCD4", "#FF5722", "#607D8B", "#E91E63", "#795548",
    "#3F51B5", "#8BC34A", "#FFC107", "#009688", "#673AB7",
]


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _ticker_outdir(ticker: str, output_dir: str = OUTPUT_DIR) -> str:
    path = os.path.join(output_dir, safe_ticker_dir(ticker))
    os.makedirs(path, exist_ok=True)
    return path


def _save(fig: plt.Figure, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Chart saved → {path}")


def _year_fmt(ax) -> None:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")


def _color_cycle(n: int):
    """Yield n colours, cycling through the palette."""
    for i in range(n):
        yield PALETTE[i % len(PALETTE)]


# ─── Chart 1: Price with moving averages ──────────────────────────────────────

def plot_price_with_mas(
    ticker: str,
    df: pd.DataFrame,
    output_dir: str = OUTPUT_DIR,
) -> None:
    """
    Candlestick-style close price with all configured SMA windows overlaid.
    """
    close = df["Close"]
    outdir = _ticker_outdir(ticker, output_dir)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(close.index, close.values, label="Close", color="black", lw=1.2, zorder=5)

    colors = ["#1565C0", "#E65100", "#2E7D32", "#AD1457"]
    for i, w in enumerate(SINGLE_MA_WINDOWS):
        ma_vals = sma(close, w)
        ax.plot(
            ma_vals.index, ma_vals.values,
            label=f"SMA {w}",
            lw=1.0,
            alpha=0.85,
            color=colors[i % len(colors)],
        )

    ax.set_title(f"{ticker} — Close Price & Simple Moving Averages", fontsize=13, fontweight="bold")
    ax.set_ylabel("Price (adjusted close)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    _year_fmt(ax)
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "01_price_mas.png"))


# ─── Chart 2: Equity curves ───────────────────────────────────────────────────

def plot_equity_curves(
    ticker: str,
    bt_results: Dict[str, pd.DataFrame],
    output_dir: str = OUTPUT_DIR,
) -> None:
    """
    Log-scale equity curve for every strategy plus buy-and-hold.
    """
    outdir = _ticker_outdir(ticker, output_dir)
    fig, ax = plt.subplots(figsize=(14, 7))

    # Buy-and-hold as thick black reference
    if "BuyAndHold" in bt_results:
        bah = bt_results["BuyAndHold"]
        ax.plot(bah.index, bah["bah_equity"], label="Buy & Hold",
                color="black", lw=2.2, zorder=5)

    colors = _color_cycle(len(bt_results))
    for name, bt in bt_results.items():
        if name == "BuyAndHold":
            continue
        ax.plot(bt.index, bt["equity"], label=name,
                lw=1.1, alpha=0.85, color=next(colors))

    ax.set_yscale("log")
    ax.set_title(f"{ticker} — Equity Curves (log scale)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(alpha=0.3, which="both")
    _year_fmt(ax)
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "02_equity_curves.png"))


# ─── Chart 3: Drawdown ────────────────────────────────────────────────────────

def plot_drawdowns(
    ticker: str,
    bt_results: Dict[str, pd.DataFrame],
    output_dir: str = OUTPUT_DIR,
) -> None:
    """
    Rolling drawdown (%) for every strategy.
    Buy-and-hold is filled in grey as a reference.
    """
    outdir = _ticker_outdir(ticker, output_dir)
    fig, ax = plt.subplots(figsize=(14, 6))

    if "BuyAndHold" in bt_results:
        bah = bt_results["BuyAndHold"]
        dd = rolling_drawdown(bah["bah_equity"]) * 100
        ax.fill_between(dd.index, dd.values, 0,
                        label="Buy & Hold", alpha=0.25, color="black")
        ax.plot(dd.index, dd.values, color="black", lw=0.8, alpha=0.6)

    colors = _color_cycle(len(bt_results))
    for name, bt in bt_results.items():
        if name == "BuyAndHold":
            continue
        dd = rolling_drawdown(bt["equity"]) * 100
        ax.plot(dd.index, dd.values, label=name,
                lw=1.0, alpha=0.8, color=next(colors))

    ax.set_title(f"{ticker} — Drawdown (%)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.grid(alpha=0.3)
    _year_fmt(ax)
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "03_drawdowns.png"))


# ─── Chart 4: Signal overlay ──────────────────────────────────────────────────

def plot_signal_overlay(
    ticker: str,
    bt: pd.DataFrame,
    strategy_name: str,
    output_dir: str = OUTPUT_DIR,
) -> None:
    """
    Two-panel chart:
      Top    — close price shaded green when long, with entry/exit markers.
      Bottom — position bar (0 = flat, 1 = long).
    """
    outdir = _ticker_outdir(ticker, output_dir)
    close = bt["close"]
    pos   = bt["position"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ax1.plot(close.index, close.values, color="black", lw=1.0, label="Close")

    # Green shading when long
    ax1.fill_between(
        close.index, close.min(), close.max(),
        where=(pos == 1).values, alpha=0.12, color="green", label="Long period",
    )

    # Entry / exit markers
    entries = pos[(pos == 1) & (pos.shift(1).fillna(0) == 0)]
    exits   = pos[(pos == 0) & (pos.shift(1).fillna(1) == 1)]

    if not entries.empty:
        ax1.scatter(entries.index, close.loc[entries.index],
                    marker="^", color="green", s=55, zorder=6, label="Entry")
    if not exits.empty:
        ax1.scatter(exits.index, close.loc[exits.index],
                    marker="v", color="red", s=55, zorder=6, label="Exit")

    ax1.set_title(f"{ticker} — {strategy_name}: Signal Overlay", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Price")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # Position panel
    ax2.fill_between(pos.index, pos.values, 0, alpha=0.5, color="#4CAF50")
    ax2.set_ylabel("Position")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Flat", "Long"])
    ax2.set_ylim(-0.1, 1.4)
    ax2.grid(alpha=0.3)
    _year_fmt(ax2)

    fig.tight_layout()
    safe_name = strategy_name.replace("/", "_")
    _save(fig, os.path.join(outdir, f"04_signal_{safe_name}.png"))


# ─── Chart 5: Rolling Sharpe ──────────────────────────────────────────────────

def plot_rolling_sharpe(
    ticker: str,
    bt_results: Dict[str, pd.DataFrame],
    window: int = 252,
    output_dir: str = OUTPUT_DIR,
) -> None:
    """Rolling annualised Sharpe ratio (1-year window) for all strategies."""
    outdir = _ticker_outdir(ticker, output_dir)
    fig, ax = plt.subplots(figsize=(14, 5))

    colors = _color_cycle(len(bt_results))
    for name, bt in bt_results.items():
        rs = rolling_sharpe(bt["strat_ret"], window=window)
        color = "black" if name == "BuyAndHold" else next(colors)
        lw    = 2.0     if name == "BuyAndHold" else 1.0
        ax.plot(rs.index, rs.values, label=name,
                color=color, lw=lw, alpha=0.85)

    ax.axhline(0, color="red", lw=0.8, ls="--", alpha=0.6)
    ax.set_title(f"{ticker} — Rolling {window}-Day Sharpe Ratio",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Sharpe ratio")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    _year_fmt(ax)
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "05_rolling_sharpe.png"))


# ─── Chart 6: Sensitivity to transaction costs ────────────────────────────────

def plot_sensitivity(
    ticker: str,
    sensitivity_df: pd.DataFrame,
    output_dir: str = OUTPUT_DIR,
) -> None:
    """
    Two-panel bar/line chart: Sharpe and CAGR vs transaction cost level,
    one line per strategy.
    """
    outdir = _ticker_outdir(ticker, output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    strategies = sensitivity_df["strategy"].unique()
    colors = list(_color_cycle(len(strategies)))
    strategy_colors = dict(zip(strategies, colors))

    for ax, metric, ylabel in zip(
        axes,
        ["sharpe", "cagr"],
        ["Sharpe Ratio", "CAGR"],
    ):
        for strat in strategies:
            sub = sensitivity_df[sensitivity_df["strategy"] == strat].copy()
            sub = sub.sort_values("cost_pct")
            color = "black" if strat == "BuyAndHold" else strategy_colors[strat]
            lw    = 2.0     if strat == "BuyAndHold" else 1.0
            ax.plot(sub["cost_pct"], sub[metric],
                    marker="o", ms=4, label=strat, color=color, lw=lw)

        ax.set_title(f"{ticker} — {ylabel} vs Transaction Cost")
        ax.set_xlabel("Transaction Cost (%, one-way)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)

    fig.suptitle(f"{ticker} — Sensitivity Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "06_sensitivity.png"))


# ─── Chart 7: Optimisation heatmap ───────────────────────────────────────────

def plot_heatmap(
    ticker: str,
    pivot: pd.DataFrame,
    metric: str,
    ma_type: str = "SMA",
    output_dir: str = OUTPUT_DIR,
) -> None:
    """
    Colour-coded heatmap of a parameter sweep result.

    Parameters
    ----------
    pivot : pd.DataFrame
        pivot_table with fast windows as index and slow windows as columns.
    metric : str
        Name of the metric shown (used for title / filename).
    """
    outdir = _ticker_outdir(ticker, output_dir)
    fig, ax = plt.subplots(figsize=(14, 8))

    vals = pivot.values.astype(float)
    vmin = np.nanpercentile(vals, 5)
    vmax = np.nanpercentile(vals, 95)

    im = ax.imshow(
        vals, aspect="auto", cmap="RdYlGn", origin="lower",
        vmin=vmin, vmax=vmax,
    )
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=7)
    ax.set_xlabel("Slow window")
    ax.set_ylabel("Fast window")
    ax.set_title(f"{ticker} — {ma_type} Dual MA Sweep: {metric}",
                 fontsize=13, fontweight="bold")

    fig.tight_layout()
    _save(fig, os.path.join(outdir, f"opt_heatmap_{ma_type}_{metric}.png"))


# ─── Chart 8: Rolling outperformance vs buy-and-hold ─────────────────────────

def plot_rolling_outperformance(
    ticker: str,
    bt_results: Dict[str, pd.DataFrame],
    window: int = 252,
    output_dir: str = OUTPUT_DIR,
) -> None:
    """
    Rolling return differential: strategy equity return − B&H equity return
    over a rolling `window`-bar period.
    """
    if "BuyAndHold" not in bt_results:
        return

    outdir = _ticker_outdir(ticker, output_dir)
    bah_eq = bt_results["BuyAndHold"]["bah_equity"]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axhline(0, color="black", lw=0.8, ls="--")

    colors = _color_cycle(len(bt_results))
    for name, bt in bt_results.items():
        if name == "BuyAndHold":
            continue
        # rolling total return difference
        strat_roll = bt["equity"].pct_change(window)
        bah_roll   = bah_eq.reindex(bt.index).pct_change(window)
        diff       = (strat_roll - bah_roll) * 100

        ax.plot(diff.index, diff.values, label=name,
                lw=1.0, alpha=0.8, color=next(colors))

    ax.set_title(f"{ticker} — Rolling {window}-Day Outperformance vs Buy & Hold (%)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Return difference (%)")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    _year_fmt(ax)
    fig.tight_layout()
    _save(fig, os.path.join(outdir, "07_rolling_outperformance.png"))
