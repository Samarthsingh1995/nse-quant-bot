#!/usr/bin/env bash
set -euo pipefail

# Run NSE Quant Bot (paper/research only). 
# Usage:
#   ./run_bot.sh setup
#   ./run_bot.sh fetch
#   ./run_bot.sh train
#   ./run_bot.sh backtest
#   ./run_bot.sh backtest-fast   # quick cached-data P/L on 5 symbols
#   ./run_bot.sh stress
#   ./run_bot.sh paper
#   ./run_bot.sh plan            # factor-ranked delivery (CNC) trade plans, no orders
#   ./run_bot.sh upstox-check    # Upstox sandbox preflight, no orders
#   ./run_bot.sh execute-plan    # dry-run saved plan (no orders)
#   ./run_bot.sh ui              # Streamlit graphs dashboard
#   ./run_bot.sh all        # setup+fetch+train+backtest+stress (no paper loop)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv"
PY="$VENV/bin/python"

log() { printf "\n\033[1;32m==> %s\033[0m\n" "$*"; }

ensure_venv() {
  if [ ! -d "$VENV" ]; then
    log "Creating virtual environment (.venv)"
    python3 -m venv "$VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
}

setup() {
  ensure_venv
  log "Installing dependencies"
  pip install -r requirements.txt
}

fetch() {
  ensure_venv
  log "Fetching market data (NIFTY50 universe)"
  "$PY" main.py fetch --universe nifty50 --intervals 5m,15m,1d --days 60
}

train() {
  ensure_venv
  log "Training ML meta-filter (RELIANCE 15m example)"
  "$PY" main.py train-ml --strategy ensemble --symbol RELIANCE.NS --interval 15m --splits 5 --embargo-bars 10
}

backtest() {
  ensure_venv
  log "Running backtest (ensemble, 5L virtual capital)"
  "$PY" main.py backtest \
    --strategy ensemble \
    --universe nifty50 \
    --interval 15m \
    --capital 500000 \
    --profit-mode FLATTEN_AND_HALT \
    --profit-target 2.0 \
    --max-loss 1.5 \
    --use-ml \
    --ml-model nse_quant_bot/models/ensemble_reliance_15m_meta.joblib
}

backtest_fast() {
  ensure_venv
  log "Running quick backtest on cached real data (5 symbols, no network fetch)"
  "$PY" main.py backtest \
    --strategy ensemble \
    --universe RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS \
    --interval 15m \
    --capital 500000 \
    --profit-mode FLATTEN_AND_HALT \
    --profit-target 2.0 \
    --max-loss 1.5 \
    --offline \
    --bars 600 \
    --use-ml \
    --ml-model nse_quant_bot/models/ensemble_reliance_15m_meta.joblib
}

stress() {
  ensure_venv
  log "Running stress test"
  "$PY" main.py stress-test \
    --strategy ensemble \
    --universe nifty50 \
    --interval 15m \
    --monte-carlo 1000 \
    --friction-multipliers 1,2,3 \
    --capital 500000 \
    --days 60
}

paper() {
  ensure_venv
  log "Starting paper-live polling loop (Ctrl+C to stop). No real broker orders."
  "$PY" main.py paper-live --strategy ensemble --universe nifty50 --interval 5m --poll-seconds 60 --dashboard
}

plan_cmd() {
  ensure_venv
  log "Building reviewable delivery (CNC) trade plans — no orders are sent"
  "$PY" main.py plan \
    --universe RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS \
    --interval 15m \
    --capital 500000 \
    --risk 5000 \
    --top 10 \
    --min-score 0.40 \
    --offline
}

upstox_check() {
  ensure_venv
  log "Upstox sandbox preflight (no orders). Set UPSTOX_ACCESS_TOKEN first."
  "$PY" main.py upstox-check --sandbox
}

execute_plan() {
  ensure_venv
  log "Dry-running saved trade plan — no orders are sent"
  "$PY" main.py execute-plan
}

usage() {
  cat <<'EOF'
Usage: ./run_bot.sh <command>

Commands:
  setup      Create .venv and install requirements
  fetch      Download/cache NSE data (yfinance)
  train      Train ML meta-label model (purged walk-forward)
  backtest      Run full Nifty50 backtest + HTML tear sheet
  backtest-fast Quick cached-data P/L backtest (5 symbols; recommended first)
  stress        Run Monte Carlo + friction sensitivity stress test
  paper         Run paper-live polling loop (safe, no real orders)
  plan          Build factor-ranked CNC delivery trade plans (saves reports/trade_plan.*)
  upstox-check  Verify Upstox sandbox token/profile/funds (no orders)
  execute-plan  Dry-run saved trade plan (no orders); live is separately gated
  ui            Launch Streamlit dashboard with graphs
  all           Run setup, fetch, train, backtest, stress

Notes:
- Requires Python 3.11+ and internet access for yfinance fetch.
- Outputs: nse_quant_bot/reports/tear_sheet.html, trades/rejections CSVs, telemetry DB.
- Edit nse_quant_bot/config/*.yaml for universe, risk, and strategy settings.
EOF
}

cmd="${1:-all}"
case "$cmd" in
  setup)    setup ;;
  fetch)    fetch ;;
  train)    train ;;
  backtest) backtest ;;
  backtest-fast) backtest_fast ;;
  stress)   stress ;;
  paper)    paper ;;
  plan)     plan_cmd ;;
  upstox-check) upstox_check ;;
  execute-plan) execute_plan ;;
  ui)       exec "$ROOT/run_ui.sh" ;;
  all)      setup; fetch; train; backtest; stress ;;
  -h|--help|help) usage ;;
  *) echo "Unknown command: $cmd"; usage; exit 1 ;;
esac
