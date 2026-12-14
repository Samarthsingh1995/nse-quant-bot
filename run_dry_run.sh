#!/usr/bin/env bash
set -euo pipefail

# Dry-run backtest on cached data with sample capital (paper only, no real orders).
# Produces P/L summary + tear sheet.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q -r requirements.txt

log() { printf "\n\033[1;32m==> %s\033[0m\n" "$*"; }

CAPITAL="${CAPITAL:-500000}"
UNIVERSE="${UNIVERSE:-RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS}"
INTERVAL="${INTERVAL:-15m}"
BARS="${BARS:-500}"

log "Dry run (sample): capital=₹${CAPITAL} universe=${UNIVERSE} interval=${INTERVAL} bars=${BARS}"

"$PY" - <<PY
from nse_quant_bot.src.core.config import AppConfig
from nse_quant_bot.src.data.cache_store import CacheStore
from nse_quant_bot.src.analytics.telemetry_db import TelemetryDB
from nse_quant_bot.src.analytics.reporter import Reporter
from nse_quant_bot.src.backtest.engine import BacktestEngine, BacktestConfig
from nse_quant_bot.src.core.models import ProfitStopMode

capital = float("${CAPITAL}")
symbols = [s.strip() for s in "${UNIVERSE}".split(",") if s.strip()]
interval = "${INTERVAL}"
bars = int("${BARS}")

cfg = AppConfig.load('nse_quant_bot/config')
cache = CacheStore(cfg.settings.get('data',{}).get('cache_dir','data_cache'))
data = {}
for s in symbols:
    df = cache.load(s, interval)
    if not df.empty:
        data[s] = df.tail(bars).reset_index(drop=True)
if not data:
    raise SystemExit("No cached data found. Run: ./run_bot.sh fetch")

bench = cache.load('^NSEI','1d')
settings = dict(cfg.settings)
settings['risk'] = dict(settings.get('risk', {}))
# Demo-friendly risk so the sample actually shows fills; adjust in config for strict mode.
settings['risk']['max_sector_exposure_pct'] = 100.0
settings['risk']['max_concurrent_positions'] = max(5, len(data))
settings['risk']['max_portfolio_heat_pct'] = 10.0
settings['risk']['max_pairwise_correlation'] = 0.99

engine = BacktestEngine(settings, cfg.universe, cfg.strategies)
engine.sentiment_gate.assess = lambda symbol, now=None, use_cache_minutes=10: type('S', (), {'blocked': False, 'reason': '', 'score': 0.0})()

result = engine.run(
    data_by_symbol=data,
    benchmark_df=bench,
    cfg=BacktestConfig(capital=capital, use_ml=False, profit_mode=ProfitStopMode.FLATTEN_AND_HALT, profit_target_pct=2.0, max_loss_pct=1.5),
    model=None,
    telemetry=TelemetryDB('nse_quant_bot/state/dryrun_demo.db', 'nse_quant_bot/reports'),
)
reporter = Reporter('nse_quant_bot/reports')
reporter.print_summary(result.metrics, benchmark_name='^NSEI')
path = reporter.write_html_tear_sheet(result.metrics, result.equity_curve, result.trades, result.rejections, filename='dry_run_tear_sheet.html')

t = result.trades.copy()
total_net = float(t['net_pnl'].sum()) if not t.empty else 0.0
gross = float(t['gross_pnl'].sum()) if not t.empty else 0.0
fees = float(t['fees'].sum()) if not t.empty else 0.0
wins = int((t['net_pnl'] > 0).sum()) if not t.empty else 0
losses = int((t['net_pnl'] <= 0).sum()) if not t.empty else 0
ending = capital + total_net

print("\n" + "="*56)
print("DRY RUN P/L SUMMARY (PAPER / SIMULATED)")
print("="*56)
print(f"Starting capital : INR {capital:,.2f}")
print(f"Ending equity    : INR {ending:,.2f}")
print(f"Net P/L          : INR {total_net:,.2f}")
print(f"Gross P/L        : INR {gross:,.2f}")
print(f"Total fees/costs : INR {fees:,.2f}")
print(f"Trades           : {len(t)} (wins={wins}, losses={losses})")
print(f"Rejections       : {len(result.rejections)}")
print(f"Tear sheet       : {path}")
print("="*56)
if not t.empty:
    cols=['symbol','side','entry_time','exit_time','entry_price','exit_price','quantity','net_pnl','fees','exit_reason','strategy']
    print("\nTrade log:")
    print(t[cols].to_string(index=False))
else:
    print("\nNo trades were taken in this sample window (risk/filters held). Try different UNIVERSE/BARS/INTERVAL.")
PY
