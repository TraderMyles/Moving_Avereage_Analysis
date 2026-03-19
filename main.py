"""
main.py
=======
Moving Average Strategy Backtester — entry point.

Usage examples
--------------
    # Analyse all assets (default)
    python main.py

    # Analyse a single ticker
    python main.py --ticker AAPL

    # Run with an interactive menu
    python main.py --menu

    # Run optimization sweep in addition to standard analysis
    python main.py --optimize

    # Re-download all data (bypass cache)
    python main.py --force-download

    # Skip chart generation (faster, useful for CI / quick runs)
    python main.py --no-plots
"""

import argparse
import logging
import os
import sys

import pandas as pd

from config import (
    ALL_TICKERS,
    OUTPUT_DIR,
    DATA_DIR,
    SENSITIVITY_COSTS,
    SLIPPAGE,
    TRANSACTION_COST,
)
from src.backtester import run_all_strategies
from src.data_loader import load_all_tickers, load_ticker
from src.metrics import compute_all_metrics
from src.optimizer import (
    run_in_out_sample,
    sensitivity_analysis,
    sweep_dual_ma,
    sweep_single_ma,
)
from src.plots import (
    plot_drawdowns,
    plot_equity_curves,
    plot_heatmap,
    plot_price_with_mas,
    plot_rolling_outperformance,
    plot_rolling_sharpe,
    plot_sensitivity,
    plot_signal_overlay,
)
from src.strategies import get_all_signals
from src.utils import (
    best_strategy_per_asset,
    build_summary,
    ensure_dirs,
    export_csv,
    export_excel,
    print_summary_table,
    safe_ticker_dir,
    setup_logging,
)

logger = logging.getLogger(__name__)


# ─── Per-ticker analysis pipeline ────────────────────────────────────────────

def analyse_ticker(
    ticker: str,
    price_data: dict,
    generate_plots: bool = True,
    run_opt: bool = False,
) -> dict:
    """
    Run the full analysis pipeline for a single ticker.

    Steps
    -----
    1. Generate all strategy signals.
    2. Run backtest for each signal.
    3. Compute performance metrics.
    4. Export per-ticker CSV.
    5. Generate charts (optional).
    6. Run sensitivity analysis.
    7. Run parameter optimisation (optional).

    Returns
    -------
    dict with keys "bt_results" and "metrics".
    """
    if ticker not in price_data:
        logger.warning(f"No data for {ticker} — skipping")
        return {}

    df    = price_data[ticker]
    close = df["Close"]

    ticker_dir = os.path.join(OUTPUT_DIR, safe_ticker_dir(ticker))
    ensure_dirs(ticker_dir)

    logger.info("")
    logger.info("=" * 60)
    logger.info(
        f"  {ticker}  |  {len(close)} bars  "
        f"({close.index[0].date()} → {close.index[-1].date()})"
    )
    logger.info("=" * 60)

    # 1. Signals
    signals = get_all_signals(close)

    # 2. Backtests
    bt_results = run_all_strategies(close, signals, TRANSACTION_COST, SLIPPAGE)

    # 3. Metrics
    metrics_df = compute_all_metrics(bt_results)

    # 4. Per-ticker CSV
    export_csv(metrics_df.reset_index(), os.path.join(ticker_dir, "metrics.csv"))

    # 5. Charts
    if generate_plots:
        _generate_charts(ticker, df, bt_results, ticker_dir)

    # 6. Sensitivity analysis
    try:
        sens_df = sensitivity_analysis(close, signals, SENSITIVITY_COSTS, SLIPPAGE)
        export_csv(sens_df, os.path.join(ticker_dir, "sensitivity.csv"))
        if generate_plots:
            plot_sensitivity(ticker, sens_df)
    except Exception as exc:
        logger.warning(f"Sensitivity analysis failed for {ticker}: {exc}")

    # 7. Optimisation (optional)
    if run_opt:
        _run_optimisation(ticker, close, ticker_dir)

    return {"bt_results": bt_results, "metrics": metrics_df}


def _generate_charts(ticker, df, bt_results, ticker_dir):
    """Generate all standard charts for a ticker, logging any failures."""
    chart_fns = [
        ("price + MAs",          lambda: plot_price_with_mas(ticker, df)),
        ("equity curves",        lambda: plot_equity_curves(ticker, bt_results)),
        ("drawdowns",            lambda: plot_drawdowns(ticker, bt_results)),
        ("rolling Sharpe",       lambda: plot_rolling_sharpe(ticker, bt_results)),
        ("rolling outperf.",     lambda: plot_rolling_outperformance(ticker, bt_results)),
    ]
    for label, fn in chart_fns:
        try:
            fn()
        except Exception as exc:
            logger.warning(f"Chart '{label}' failed for {ticker}: {exc}")

    # Signal overlay for best strategy by Sharpe
    try:
        metrics_df = compute_all_metrics(bt_results)
        active = metrics_df.drop(index="BuyAndHold", errors="ignore")
        if not active.empty:
            best_name = active["sharpe"].idxmax()
            if best_name in bt_results:
                plot_signal_overlay(ticker, bt_results[best_name], best_name)
    except Exception as exc:
        logger.warning(f"Signal overlay failed for {ticker}: {exc}")


def _run_optimisation(ticker: str, close: pd.Series, ticker_dir: str):
    """Run in/out-of-sample sweep for both SMA and EMA."""
    logger.info(f"  Running parameter optimisation for {ticker}...")

    for ma_type in ["SMA", "EMA"]:
        # ── Single-MA sweep ──────────────────────────────────────────────
        try:
            in_df, out_df, split_date = run_in_out_sample(
                close, sweep_single_ma, top_n=10, ma_type=ma_type
            )
            if not in_df.empty:
                export_csv(in_df, os.path.join(ticker_dir, f"opt_single_{ma_type}_insample.csv"))
                logger.info(f"  Top 5 single {ma_type} (in-sample, by Sharpe):")
                logger.info(in_df[["window", "sharpe", "cagr"]].head().to_string())
            if not out_df.empty:
                export_csv(out_df, os.path.join(ticker_dir, f"opt_single_{ma_type}_oos.csv"))
                logger.info(f"  Top 5 single {ma_type} (out-of-sample):")
                logger.info(out_df[["window", "sharpe", "cagr"]].head().to_string())
        except Exception as exc:
            logger.warning(f"Single {ma_type} sweep failed for {ticker}: {exc}")

        # ── Dual-MA sweep ────────────────────────────────────────────────
        try:
            in_df, out_df, split_date = run_in_out_sample(
                close, sweep_dual_ma, top_n=10, ma_type=ma_type
            )
            if not in_df.empty:
                export_csv(in_df, os.path.join(ticker_dir, f"opt_dual_{ma_type}_insample.csv"))
                logger.info(f"  Top 5 dual {ma_type} (in-sample, by Sharpe):")
                logger.info(in_df[["fast", "slow", "sharpe", "cagr"]].head().to_string())
                # Heatmap
                try:
                    pivot_sharpe = in_df.pivot_table(index="fast", columns="slow", values="sharpe")
                    plot_heatmap(ticker, pivot_sharpe, "Sharpe", ma_type)
                    pivot_cagr = in_df.pivot_table(index="fast", columns="slow", values="cagr")
                    plot_heatmap(ticker, pivot_cagr, "CAGR", ma_type)
                except Exception as exc:
                    logger.warning(f"Heatmap failed for {ticker} {ma_type}: {exc}")
            if not out_df.empty:
                export_csv(out_df, os.path.join(ticker_dir, f"opt_dual_{ma_type}_oos.csv"))
        except Exception as exc:
            logger.warning(f"Dual {ma_type} sweep failed for {ticker}: {exc}")


# ─── Excel workbook ───────────────────────────────────────────────────────────

def build_excel_workbook(
    all_results: dict,
    summary: pd.DataFrame,
) -> None:
    """Assemble a multi-sheet Excel workbook summarising all results."""
    sheets: dict = {}

    # Summary of all assets × strategies
    sheets["Summary"] = summary.reset_index(drop=True)

    # Best strategy per asset (by Sharpe)
    best_sharpe = best_strategy_per_asset(summary, "sharpe")
    if not best_sharpe.empty:
        sheets["Best_by_Sharpe"] = best_sharpe.reset_index()

    # Best strategy per asset (by CAGR)
    best_cagr = best_strategy_per_asset(summary, "cagr")
    if not best_cagr.empty:
        sheets["Best_by_CAGR"] = best_cagr.reset_index()

    # Buy-and-Hold baseline for each asset
    bah_rows = summary[summary["strategy"] == "BuyAndHold"].copy()
    if not bah_rows.empty:
        sheets["BuyAndHold_Baseline"] = bah_rows.reset_index(drop=True)

    # Per-ticker detail sheets
    for ticker, res in all_results.items():
        if "metrics" not in res:
            continue
        sheet_name = safe_ticker_dir(ticker)[:31]
        sheets[sheet_name] = res["metrics"].reset_index()

    export_excel(sheets, os.path.join(OUTPUT_DIR, "ma_analysis_results.xlsx"))


# ─── CLI menu ─────────────────────────────────────────────────────────────────

def interactive_menu() -> str:
    """Print an interactive menu and return the user's choice."""
    print()
    print("=" * 55)
    print("   Moving Average Strategy Backtester")
    print("=" * 55)
    print("  1  Run all assets (full analysis)")
    print("  2  Run a single asset")
    print("  3  Optimisation sweep only")
    print("  4  Sensitivity analysis only")
    print("  q  Quit")
    print("=" * 55)
    return input("Select option: ").strip().lower()


# ─── Entry point ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Moving Average Strategy Backtester",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--ticker",          type=str,  default=None,
                   help="Single ticker to analyse (e.g. AAPL)")
    p.add_argument("--optimize",        action="store_true",
                   help="Also run parameter optimisation sweep")
    p.add_argument("--no-plots",        action="store_true",
                   help="Skip chart generation")
    p.add_argument("--force-download",  action="store_true",
                   help="Re-download data, bypassing cache")
    p.add_argument("--menu",            action="store_true",
                   help="Launch interactive CLI menu")
    p.add_argument("--verbose",         action="store_true",
                   help="Enable DEBUG-level logging")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    ensure_dirs(DATA_DIR, OUTPUT_DIR)

    generate_plots = not args.no_plots
    run_opt        = args.optimize
    tickers        = ALL_TICKERS

    # ── Interactive menu ──────────────────────────────────────────────────
    if args.menu:
        choice = interactive_menu()

        if choice == "1":
            tickers = ALL_TICKERS

        elif choice == "2":
            raw = input("Ticker symbol: ").strip().upper()
            tickers = [raw] if raw else ALL_TICKERS

        elif choice == "3":
            raw = input("Ticker symbol (or Enter for all): ").strip().upper()
            tickers = [raw] if raw else ALL_TICKERS
            price_data = load_all_tickers(tickers, force_download=args.force_download)
            for t, df in price_data.items():
                _run_optimisation(t, df["Close"],
                                  os.path.join(OUTPUT_DIR, safe_ticker_dir(t)))
            return

        elif choice == "4":
            raw = input("Ticker symbol (or Enter for all): ").strip().upper()
            tickers = [raw] if raw else ALL_TICKERS
            price_data = load_all_tickers(tickers, force_download=args.force_download)
            for t, df in price_data.items():
                signals = get_all_signals(df["Close"])
                sens_df = sensitivity_analysis(df["Close"], signals)
                export_csv(sens_df,
                           os.path.join(OUTPUT_DIR, safe_ticker_dir(t), "sensitivity.csv"))
                if generate_plots:
                    plot_sensitivity(t, sens_df)
            return

        else:
            print("Exiting.")
            return

    # ── CLI overrides ─────────────────────────────────────────────────────
    if args.ticker:
        tickers = [args.ticker.upper()]

    # ── Load data ─────────────────────────────────────────────────────────
    logger.info(f"Loading data for {len(tickers)} ticker(s)…")
    price_data = load_all_tickers(tickers, force_download=args.force_download)
    if not price_data:
        logger.error("No data loaded — check your tickers and internet connection.")
        sys.exit(1)
    logger.info(f"Data ready for {len(price_data)} ticker(s).")

    # ── Run analysis ──────────────────────────────────────────────────────
    all_results = {}
    for ticker in price_data:
        result = analyse_ticker(
            ticker, price_data,
            generate_plots=generate_plots,
            run_opt=run_opt,
        )
        if result:
            all_results[ticker] = result

    # ── Build aggregate outputs ───────────────────────────────────────────
    all_metrics = {t: r["metrics"] for t, r in all_results.items() if "metrics" in r}
    summary = build_summary(all_metrics)

    if summary.empty:
        logger.warning("No results to summarise.")
        return

    # Console summary
    print()
    print("=" * 70)
    print("  SUMMARY TABLE — all assets × strategies")
    print("=" * 70)
    print_summary_table(summary)

    print()
    print("=" * 70)
    print("  BEST STRATEGY PER ASSET (by Sharpe, excluding Buy & Hold)")
    print("=" * 70)
    best = best_strategy_per_asset(summary, "sharpe")
    if not best.empty:
        cols = ["strategy", "sharpe", "cagr", "max_drawdown", "n_trades", "excess_return"]
        available = [c for c in cols if c in best.columns]
        print(best[available].to_string())

    # File exports
    export_csv(summary, os.path.join(OUTPUT_DIR, "summary_all_assets.csv"))
    build_excel_workbook(all_results, summary)

    logger.info("")
    logger.info("Analysis complete. All outputs saved to: %s/", OUTPUT_DIR)

    # Disclaimer
    print()
    print("=" * 70)
    print("  DISCLAIMER")
    print("  Past backtest performance does not guarantee future results.")
    print("  In-sample optimisation is subject to overfitting. Always")
    print("  validate strategies out-of-sample before committing capital.")
    print("=" * 70)


if __name__ == "__main__":
    main()
