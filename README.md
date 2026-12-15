# NSE Quant Bot (`nse_quant_bot`)

Production-grade, modular **research / backtesting / paper-trading** platform for Indian NSE equities. It is built for **audit-grade telemetry** and risk-controlled experimentation with **₹5,00,000 virtual capital** before any real-money integration.

> **Safety note:** This project defaults to paper trading and local simulation. A real Upstox delivery adapter exists now, but it is **sandbox-first and hard-locked for live money** (see “Real-money path (Upstox delivery, ₹5,000 risk cap)” below). Do not connect real money without your own compliance, static-IP/OAuth setup, sandbox validation, and broker/exchange approvals. Nothing here guarantees profit; a ₹5,000 risk per trade can lose ₹5,000.

## What it includes

- Event-driven pipeline: `MarketEvent -> FeatureEvent -> SignalEvent -> MLFilterEvent -> RiskEvent -> OrderEvent -> FillEvent -> TelemetryEvent` (implemented as decoupled modules with an event bus).
- NSE-aware session handling (IST), MIS 15:15 square-off, holiday config.
- yfinance market data fetch (`.NS` symbols) with retry/backoff, auto-adjusted prices, local Parquet/DuckDB cache.
- Data validation (NaN/duplicate/zero-volume/price-spike guards).
- Indicators: EMA/SMA/RSI/MACD/Bollinger/ATR/ADX/Supertrend/VWAP/OBV/Z-Score/Relative Strength vs `^NSEI`.
- Regime detection: `TRENDING_UP`, `TRENDING_DOWN`, `RANGING`, `HIGH_VOLATILITY`.
- Lightweight headline sentiment gate (RSS/Yahoo Finance + keyword polarity) to block extreme negative news.
- Strategies: Trend Momentum, Mean Reversion (RANGING-only), ORB+VWAP, VWAP Pullback, Pairs Stat-Arb, Quality Growth (long-only CNC), Ensemble router.
- Quant research layer: cross-sectional factor scorecard (momentum, trend quality, low-vol, optional value/quality/growth/safety fundamentals), ATR-based delivery trade planner, Kelly/expected-value/risk-of-ruin math.
- ML meta-label filter: triple-barrier labels + RandomForest classifier + purged walk-forward / embargo training.
- Risk: ATR-based sizing (1% risk), vol targeting, half-Kelly cap, max 20% per position, sector/correlation/portfolio-heat guards.
- Exits: hard SL/TP, breakeven at +1R, ATR trailing, time-stop, EOD MIS square-off.
- Circuit breakers: daily profit-target halt (+2%), daily max-loss kill (-1.5%), consecutive-loss pause, panic kill.
- Indian cost model: brokerage cap, STT (MIS/CNC), exchange txn, SEBI fee, stamp duty, GST.
- Slippage model: ATR% + participation impact.
- Execution realism: next-bar fill (no lookahead), MPP/limit-protected orders (no raw market), rate limit (<10/sec), idempotent client order IDs.
- Telemetry: SQLite + CSV logs for trades, orders, fills, equity, ML scores, and **rejected signals with reason codes**.
- Analytics: Sharpe/Sortino/Calmar/CAGR/Max DD & duration, win rate, PF, expectancy (R), MAE/MFE, alpha vs `^NSEI` buy-and-hold.
- Stress tests: walk-forward OOS, Monte Carlo trade reshuffle, friction sensitivity (1x/2x/3x).
- Reporter: Rich CLI summary + standalone HTML tear sheet (equity, drawdown, monthly P&L, attribution, rejections).
- Local Streamlit dashboard for monitoring paper runs.

## Project layout

```text
nse_quant_bot/
  config/
    settings.yaml
    universe.yaml
    strategies.yaml
  src/
    core/         # models, event bus, NSE calendar, state store, config
    data/         # feed, validator, cache, indicators, regime, sentiment
    strategies/   # 6 strategies (incl. quality_growth) + ensemble router
    quant/        # factor scorecard, risk math, delivery trade planner
    ml/           # features, triple-barrier labels, purged walk-forward
    risk/         # sizing, portfolio guard, exits, breakers
    execution/    # Indian costs, slippage, order manager, paper broker, Upstox v2 adapter
    analytics/    # telemetry DB, metrics, stress tests, HTML reporter
    alerts/       # Telegram/Discord webhook notifier (optional)
    dashboard/    # Streamlit dashboard
    backtest/     # event-driven backtest engine
  tests/
main.py
README.md
```

## Installation

```bash
cd /Users/samarthsingh/finance
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# or: pip install -e '.[dev]'
```

## Configuration

### `config/settings.yaml`
- `capital.initial`: virtual capital (default `500000`)
- `market.*`: IST session windows and holidays
- `execution.*`: max orders/sec, MPP buffer, default product
- `risk.*`: risk per trade, max position/sector/heat/correlation, breaker thresholds, trailing/time-stop
- `costs.*`: Indian fee schedule (brokerage/STT/exchange/SEBI/stamp/GST)
- `data.*`: cache + state + telemetry paths
- `alerts.*`: optional Telegram/Discord webhooks (disabled by default)

### `config/universe.yaml`
- Watchlists (`nifty50`, `banks`, `it`, etc.)
- `pairs` for stat-arb
- `sector_map` for sector exposure caps
- `benchmark` (default `^NSEI`)

### `config/strategies.yaml`
- Per-strategy params
- Regime-to-strategy allocation weights
- Ensemble settings
- Defaults: `profit_stop_mode`, `use_ml_filter`, `ml_prob_threshold`

## Quick start

### 1) Fetch data (cached locally)

```bash
source .venv/bin/activate
python main.py fetch --universe nifty50 --intervals 5m,15m,1d --days 60
```

### 2) Train ML meta-filter (optional, leak-safe)

```bash
python main.py train-ml --strategy ensemble --symbol RELIANCE.NS --interval 15m --splits 5 --embargo-bars 10
```

Saves a model under `nse_quant_bot/models/`.

### 3) Run backtest (real cached market data)

```bash
python main.py backtest \
  --strategy ensemble \
  --universe nifty50 \
  --interval 15m \
  --capital 500000 \
  --profit-mode FLATTEN_AND_HALT \
  --profit-target 2.0 \
  --max-loss 1.5 \
  --use-ml \
  --ml-model nse_quant_bot/models/ensemble_reliance_15m_meta.joblib
```

Outputs:
- Rich summary in terminal (incl. alpha vs `^NSEI`)
- `nse_quant_bot/reports/tear_sheet.html`
- `nse_quant_bot/state/telemetry.db` (equity, trades, fills, rejections)

### 4) Dry run with sample capital (quick P/L proof)

```bash
./run_dry_run.sh
# or
CAPITAL=500000 UNIVERSE=RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS INTERVAL=15m BARS=500 ./run_dry_run.sh
```

Shows starting capital, ending equity, net/gross P/L, fees, win/loss counts, and writes `nse_quant_bot/reports/dry_run_tear_sheet.html`.

### 5) Start UI dashboard (graphs)

```bash
./run_ui.sh
# or
streamlit run nse_quant_bot/src/dashboard/app.py
```

Dashboard shows delivery trade plans, equity curve, drawdown, cumulative/per-trade P/L, strategy/symbol attribution, trades, fills, and rejection reasons (from `nse_quant_bot/state/telemetry.db` / reports).
- `nse_quant_bot/reports/trades.csv`
- `nse_quant_bot/reports/rejected_signals.csv`
- `nse_quant_bot/state/telemetry.db` (SQLite)

To use a saved ML model:

```bash
python main.py backtest --universe nifty50 --use-ml true --ml-model nse_quant_bot/models/ensemble_reliance_15m_meta.joblib
```

### 4) Stress test

```bash
python main.py stress-test --strategy ensemble --universe nifty50 --monte-carlo 1000 --friction-multipliers 1,2,3
```

Produces Monte Carlo equity/DD percentiles, friction sensitivity, and a `stress_tear_sheet.html`.

### 5) Paper-live polling loop (no real broker)

```bash
python main.py paper-live --strategy ensemble --universe nifty50 --interval 5m --poll-seconds 60 --dashboard
```

In another terminal (optional dashboard):

```bash
streamlit run nse_quant_bot/src/dashboard/app.py
```

## Profit-target halt modes

Configured via `--profit-mode` / `config/strategies.yaml`:

- `FLATTEN_AND_HALT` (default): when daily realized+unrealized P&L >= `+2.0%` of session-start equity, flatten open positions (MPP/limit-protected), block new entries, halt for the day (`HALTED_DAILY_PROFIT_TARGET`).
- `BLOCK_NEW_AND_TRAIL`: block new entries but keep winners open and tighten trailing stop to `0.5 * ATR`.

Daily max-loss kill switch at `-1.5%` flattens and halts (`HALTED_DAILY_MAX_LOSS`). Consecutive-loss pause and panic kill are also supported.

## Telemetry & rejection codes

Rejected signals are logged to SQLite/CSV with structured reasons, including:
- `REJECTED_REGIME_MISMATCH`
- `REJECTED_ML_LOW_PROB`
- `REJECTED_NEWS_SENTIMENT`
- `REJECTED_SECTOR_CAP`
- `REJECTED_CORRELATION`
- `REJECTED_PORTFOLIO_HEAT`
- `REJECTED_POSITION_LIMIT`
- `REJECTED_SIZING_ZERO`
- `REJECTED_RATE_LIMIT`
- `HALTED_DAILY_PROFIT_TARGET`
- `HALTED_DAILY_MAX_LOSS`
- `HALTED_CONSECUTIVE_LOSSES`
- `HALTED_PANIC_KILL_SWITCH`

This is the primary diagnostic output for understanding why capital was deployed or withheld.

## Execution realism & compliance-minded guards

- **No lookahead:** signals on bar `t` close are queued and filled on bar `t+1` open (+ slippage) only.
- **No raw market orders:** orders are converted to MPP-style protected limits (`±order_price_protection_pct`).
- **Rate limit:** local throttle enforces `<10 orders/sec` (default 9/sec).
- **Idempotency:** deterministic client order IDs prevent duplicate submissions.
- **MIS safety:** 15:15 IST square-off.
- **Audit logs:** orders/fills/trades/rejections/equity/ML probabilities persisted.

## Tests

The tests run offline using synthetic OHLCV fixtures (no network).

```bash
source .venv/bin/activate
python -m pytest -q nse_quant_bot/tests
```

Covered by tests:
- Indian cost model (MIS vs CNC, STT/stamp/GST)
- Circuit breakers + crash-recovery state persistence
- No-lookahead feature lagging and next-bar execution
- Order throttle (<=9/sec) and MPP limit pricing

## Real-money path (Upstox delivery, ₹5,000 risk cap)

The intended real-money workflow is **semi-automated delivery (CNC)**, not an unsupervised intraday bot:

```bash
# 1) Build a reviewable factor-ranked delivery plan (no orders)
./run_bot.sh plan
# or: python main.py plan --universe RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS \
#       --interval 15m --capital 500000 --risk 5000 --top 10 --min-score 0.40 --offline

# 2) Verify Upstox credentials/funds/instrument mapping (sandbox, no orders)
export UPSTOX_ACCESS_TOKEN="..."      # never commit or paste into git
./run_bot.sh upstox-check
python main.py upstox-check --refresh-instruments   # first time only

# 3) Dry-run the saved plan (prints order table, sends nothing)
./run_bot.sh execute-plan

# 4) Sandbox order placement (only after 1–3 look right)
python main.py execute-plan --execute --sandbox --order-type LIMIT
```

`plan` writes `nse_quant_bot/reports/trade_plan.csv` / `.json`, logs rows in the `trade_plans` SQLite table, and prints a risk summary. Each plan is long-only, uses a 2-ATR stop and 4-ATR target, and is sized so **rupee risk ≤ ₹5,000** and **notional ≤ 10% of capital** (and ≤ the adapter's ₹50,000 order-value cap).

Safety gates in `src/execution/upstox_broker.py`:
- **Sandbox default:** base URL is `https://sandbox.upstox.com/v2`. Live (`https://api-hft.upstox.com/v2`) requires `--live` / `sandbox=False`.
- **Explicit live lock:** live orders also require `UPSTOX_LIVE_TRADING=I_UNDERSTAND_THE_RISK` in the environment. Without it, every live order raises `LiveTradingDisabled`.
- **Hard risk cap:** every BUY must carry a stop loss; risk = `qty × |reference − stop|` must be ≤ `UPSTOX_MAX_RISK_INR` (default ₹5,000), and notional ≤ `UPSTOX_MAX_ORDER_VALUE_INR` (default ₹50,000).
- **Instrument resolution:** NSE symbols are resolved from Upstox's NSE instrument master (`NSE_EQ|ISIN`); unknown symbols fail closed.
- **Audit-friendly tagging:** `X-Algo-Name` header when `UPSTOX_ALGO_NAME` is set, plus an order `tag`.
- **Broker-side stop after fill:** the adapter sends the entry BUY; you must place the stop-loss/GTT in Upstox (or cancel manually). It is a semi-automated workflow, not a guaranteed bracket order.

### SEBI / Upstox compliance checklist (verify before live)

SEBI's retail-algo framework (circular dated Feb 4, 2025; effective Aug 1, 2025, universal from Apr 1, 2026) and broker requirements mean you must confirm current rules yourself:
- Static IP / registered VPS for API order placement, whitelisted with Upstox.
- OAuth + 2FA login flow and secure token storage/rotation (never commit tokens).
- Algo registration/tagging with the broker/exchange where applicable; use the broker-approved `X-Algo-Name`; keep an audit trail of orders, signals, and timestamps.
- Rate limits (≤10 orders/sec; this bot defaults to 9/sec in backtests) and broker API terms.
- Reconciliation of fills/positions, a kill switch, and manual review before any live order.
- Tax/accounting review for delivery trades (STT, stamp duty, brokerage, capital gains).

### Honest risk math

- Risking ₹5,000 per trade with a 1:2 reward:risk target means a winner is about ₹10,000 before costs and a loser is about ₹5,000. A 45% win rate at 2R has positive *expected value* per trade only if the edge is real after costs; the included `summarize_plan_risk()` explicitly shows the assumed win rate, payoff, and Monte Carlo risk of a 20% drawdown before a 20% gain. Those assumptions are inputs, not predictions.
- Backtests on the small cached Nifty sample have shown **negative** net P/L after costs. Do not treat any strategy here as a proven money-maker or a path to a guaranteed passive income.

## Extending to live trading (other brokers)

`src/execution/broker_adapters/` contains a clean `BrokerAdapter` interface and stub adapters for Zerodha Kite, Dhan, and Angel One. Before any live deployment you must add:
- real authentication/session refresh + secure secret storage
- exchange-approved algo IDs/tags and broker-specific constraints
- static-IP/VPS deployment as required by broker/exchange
- robust reconciliation, kill switches, and monitored order/position state
- regulatory/compliance review (SEBI algo rules, taxation, audit requirements)

## Disclaimer

This software is for educational/research use. Market data, slippage, fills, and corporate-action handling can differ from live conditions. Past backtest performance is not indicative of future results.

## How P/L is calculated (real-data backtest)

- Data source: yfinance NSE (`.NS`) OHLCV bars, adjusted prices, cached locally in `data_cache/` as Parquet.
- Backtest realism: signal on bar close (`t`), fill at next bar open (`t+1`) + slippage model; MPP/limit protection; SEBI-style rate limit; idempotent client order IDs.
- Costs included (Indian equities): brokerage cap, STT (MIS/CNC aware), exchange txn, SEBI fee, stamp duty, GST.
- P/L:
  - `gross_pnl = (exit - entry) * qty * side_sign`
  - `net_pnl = gross_pnl - fees` (fees include modeled charges/slippage impact)
  - Equity curve is marked from simulated cash + positions; metrics include max drawdown, Sharpe/Sortino/Calmar, PF, expectancy, and alpha vs `^NSEI` buy-and-hold.
- This is a **paper simulation** on real historical bars, not a guarantee of live performance.

## "Big-firm style" safeguards included

- Event-driven pipeline and audit logs (orders/fills/rejections/equity in SQLite + CSV)
- Purged walk-forward + embargo for ML meta-labeling (leakage control)
- Risk engine: 1% risk sizing, ATR stops, vol targeting, Kelly cap, sector/correlation/heat limits
- Circuit breakers: daily +2% profit halt, -1.5% max-loss halt, consecutive-loss pause, panic kill
- Execution realism: next-bar fills, MPP limit protection, rate limit, idempotent order IDs
- Stress tests: Monte Carlo trade reshuffle + friction sensitivity (1x/2x/3x costs)
