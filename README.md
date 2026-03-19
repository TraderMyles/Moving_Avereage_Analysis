# Moving Average Strategy Backtester

A production-quality Python tool that tests whether **simple and exponential moving average strategies** can outperform buy-and-hold across a diversified multi-asset universe — after realistic transaction costs.

---

## What This Project Does

1. Downloads 10 years of adjusted daily (or weekly) OHLCV data for each asset via `yfinance`.
2. Generates trading signals for a catalogue of MA strategies.
3. Backtests every signal against buy-and-hold with configurable transaction costs and slippage.
4. Computes a full performance scorecard (Sharpe, CAGR, max drawdown, Calmar, win rate, etc.).
5. Produces publication-quality charts and a multi-sheet Excel workbook.
6. Optionally sweeps a wide parameter grid and evaluates results in/out-of-sample.

---

## Asset Universe

| Group   | Tickers                                          |
|---------|--------------------------------------------------|
| Crypto  | BTC-USD, ETH-USD                                 |
| Indices | SPY (S&P 500), ^GDAXI (DAX 40), ^N225 (Nikkei) |
| Gold    | GC=F (Gold Futures)                              |
| Stocks  | AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA       |

All tickers are editable in a single file: **`config.py`**.

---

## Strategies Tested

### A. Buy & Hold
Fully invested from day 1 — the benchmark everything else is compared against.

### B. Single MA Regime Filter
Long when `Close > MA(n)`, flat (cash) otherwise.
Windows tested: **20, 50, 100, 200**.

### C. Dual SMA Crossover
Long when fast SMA > slow SMA, flat otherwise.
Pairs tested: **20/50 · 50/100 · 50/200 · 100/200**.

### D. Dual EMA Crossover
Same logic but using exponential moving averages.
Pairs tested: **12/26 · 20/50 · 50/200**.

---

## Project Structure

```
Moving_Avereage_Analysis/
│
├── main.py              # Entry point — run from here
├── config.py            # All settings in one place
├── requirements.txt
├── README.md
│
├── data/                # Cached CSV downloads (auto-created)
├── output/              # All results (auto-created)
│   ├── summary_all_assets.csv
│   ├── ma_analysis_results.xlsx
│   └── <TICKER>/
│       ├── metrics.csv
│       ├── sensitivity.csv
│       ├── 01_price_mas.png
│       ├── 02_equity_curves.png
│       ├── 03_drawdowns.png
│       ├── 04_signal_<best_strategy>.png
│       ├── 05_rolling_sharpe.png
│       ├── 06_sensitivity.png
│       ├── 07_rolling_outperformance.png
│       └── opt_heatmap_*.png  (if --optimize)
│
└── src/
    ├── data_loader.py   # yfinance download + CSV caching
    ├── indicators.py    # SMA, EMA, ATR, rolling Sharpe/drawdown
    ├── strategies.py    # Signal generation functions
    ├── backtester.py    # Vectorised backtesting engine
    ├── metrics.py       # Performance metric calculations
    ├── plots.py         # All chart generation (Matplotlib)
    ├── optimizer.py     # Parameter sweeps & sensitivity analysis
    └── utils.py         # Directory management, exports, summaries
```

---

## Installation

```bash
# 1. Clone / navigate to the project
cd Moving_Avereage_Analysis

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**Dependencies:** `yfinance`, `pandas`, `numpy`, `matplotlib`, `openpyxl`
No obscure quant libraries required.

---

## Running the Backtester

### Full analysis — all assets
```bash
python main.py
```

### Single asset
```bash
python main.py --ticker AAPL
python main.py --ticker BTC-USD
```

### Interactive menu
```bash
python main.py --menu
```
Options:
- `1` — all assets
- `2` — pick one asset
- `3` — optimisation sweep only
- `4` — sensitivity analysis only

### Include parameter optimisation
```bash
python main.py --optimize
```
This runs a full grid search (SMA 10→250 single; 5→100 / 20→300 dual) and evaluates the top 10 parameter sets out-of-sample.

### Skip charts (faster, useful for scripting)
```bash
python main.py --no-plots
```

### Force re-download all data
```bash
python main.py --force-download
```

---

## How the Backtest Works

### Signal generation
Signals are computed from information available at the **close of bar t**.

- **Single MA:** `signal[t] = 1 if close[t] > SMA(close, n)[t] else 0`
- **Dual MA:**   `signal[t] = 1 if fast_MA[t] > slow_MA[t] else 0`

### Lookahead prevention
The signal generated at the close of day t is **shifted by one bar** before being applied as a position:

```
position[t] = signal[t-1]
```

So a crossover that fires on Tuesday's close results in a position held from Wednesday's close onward. This is conservative and realistic — it models entering at the next available open/close.

### Return calculation
The backtester uses **log returns** throughout:

```
daily_ret[t]  = log(close[t] / close[t-1])          # asset return
gross_ret[t]  = position[t] × daily_ret[t]           # strategy gross return
cost[t]       = log(1 - (tc + slippage)) × |Δposition[t]|   # cost when trade occurs
strat_ret[t]  = gross_ret[t] + cost[t]               # net return
equity[t]     = exp(cumsum(strat_ret))                # normalised to 1.0
```

Transaction costs are applied on **every position change** (both entry and exit). A complete buy→sell cycle costs `2 × (transaction_cost + slippage)`.

### Comparing strategies vs buy-and-hold
Every backtest run also computes the **buy-and-hold equity curve** for the same asset over the same period. The key comparison metrics are:

| Metric           | Description                                           |
|------------------|-------------------------------------------------------|
| `excess_return`  | Strategy total return minus B&H total return         |
| `bah_cagr`       | B&H compound annual growth rate (benchmark)          |
| Chart 02         | Log-scale equity curves — all strategies vs B&H     |
| Chart 07         | Rolling 252-day return differential vs B&H           |

---

## Output Explained

### CSV / Excel
| File | Contents |
|------|----------|
| `summary_all_assets.csv` | All assets × strategies, all metrics, flat table |
| `ma_analysis_results.xlsx` | Multi-sheet workbook: Summary, Best_by_Sharpe, Best_by_CAGR, BuyAndHold_Baseline, per-ticker sheets |
| `<TICKER>/metrics.csv` | Per-ticker strategy scorecard |
| `<TICKER>/sensitivity.csv` | Metrics across cost levels |

### Performance metrics

| Metric | Meaning |
|--------|---------|
| `total_return` | Fractional total return over the full period |
| `cagr` | Compound Annual Growth Rate |
| `annualized_vol` | Annualised standard deviation of daily returns |
| `sharpe` | Annualised Sharpe ratio (risk-free = 0%) |
| `max_drawdown` | Largest peak-to-trough decline (negative) |
| `calmar` | CAGR ÷ \|Max Drawdown\| |
| `win_rate` | % of individual trades with positive return |
| `n_trades` | Total number of round-trip trades |
| `avg_trade_return` | Mean log return per trade block |
| `exposure_pct` | Fraction of time invested (not in cash) |
| `bah_total_return` | Buy-and-hold return for the same period |
| `bah_cagr` | Buy-and-hold CAGR |
| `excess_return` | Strategy return − buy-and-hold return |

### Charts
| File | Content |
|------|---------|
| `01_price_mas.png` | Close price with SMA 20/50/100/200 |
| `02_equity_curves.png` | Log-scale equity curves, all strategies |
| `03_drawdowns.png` | Rolling drawdown (%), all strategies vs B&H |
| `04_signal_<name>.png` | Entry/exit overlaid on price for best strategy |
| `05_rolling_sharpe.png` | Rolling 252-day Sharpe ratio |
| `06_sensitivity.png` | Sharpe & CAGR vs transaction cost level |
| `07_rolling_outperformance.png` | Rolling return vs buy-and-hold |
| `opt_heatmap_*.png` | Parameter sweep heatmaps (with --optimize) |

---

## Editing Tickers, Windows, and Costs

Everything lives in **`config.py`**:

```python
# Add or remove tickers
ASSETS = {
    "crypto":  ["BTC-USD", "ETH-USD"],
    "stocks":  ["AAPL", "MSFT", ...],
}

# Change MA windows
SINGLE_MA_WINDOWS = [20, 50, 100, 200]
DUAL_SMA_PAIRS    = [(20, 50), (50, 200), ...]
DUAL_EMA_PAIRS    = [(12, 26), (50, 200), ...]

# Use EMA instead of SMA for the single-MA regime filter
MA_TYPE = "EMA"   # or "SMA"

# Adjust costs (fractions, e.g. 0.001 = 0.1%)
TRANSACTION_COST = 0.001
SLIPPAGE         = 0.0005

# Switch to weekly bars
TIMEFRAME = "weekly"   # or "daily"

# Lookback period
LOOKBACK_YEARS = 10
```

---

## Key Limitations

1. **Backtest ≠ live trading.** Slippage, market impact, and execution quality in live markets are higher than modelled here, especially for illiquid assets.

2. **Overfitting risk.** The parameter optimisation (`--optimize`) searches hundreds of combinations. High in-sample Sharpe may reflect curve-fitting, not a genuine edge. Always examine out-of-sample results critically.

3. **No short selling.** Strategies are long-only; flat periods earn 0%. Adding short exposure or a risk-free yield would change results.

4. **Survivorship bias.** The stock basket is hand-picked large-caps that exist today. Backtesting a basket of "current winners" over-states expected returns.

5. **Single path of history.** One 10-year period is a single market regime sample. Results would differ over different economic cycles.

6. **Tax and regulatory costs** are not modelled.

---

## Suggested Next Improvements

- **Walk-forward validation** — rolling in/out windows instead of a single split
- **Short-selling** — add `-1` signal when below the MA
- **Risk-free return** in flat periods (e.g. T-bill rate)
- **Position sizing** — volatility targeting or Kelly-fraction instead of binary
- **Multi-asset portfolio** — combine signals across assets with correlation-aware weights
- **Execution modelling** — fill at next open instead of next close
- **Live-data mode** — pull today's signals and email/Slack alerts
- **Machine learning overlay** — use MA signals as features in an ML model

---

## Disclaimer

**This project is for educational and research purposes only. It does not constitute financial advice. Past backtest performance does not guarantee future results. Always conduct your own due diligence before committing capital to any strategy.**
