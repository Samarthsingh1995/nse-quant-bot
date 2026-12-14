from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich import print

from nse_quant_bot.src.core.config import AppConfig
from nse_quant_bot.src.core.models import ProfitStopMode, Product
from nse_quant_bot.src.data.market_feed import MarketFeed
from nse_quant_bot.src.data.cache_store import CacheStore
from nse_quant_bot.src.data.data_validator import DataValidator
from nse_quant_bot.src.data.sentiment_gate import SentimentResult
from nse_quant_bot.src.analytics.telemetry_db import TelemetryDB
from nse_quant_bot.src.analytics.reporter import Reporter
from nse_quant_bot.src.analytics.stress_tester import StressTester
from nse_quant_bot.src.backtest.engine import BacktestEngine, BacktestConfig
from nse_quant_bot.src.ml.purged_cv import PurgedWalkForward
from nse_quant_bot.src.ml.meta_labeler import MetaLabeler

app = typer.Typer(add_completion=False, help="NSE Quant Bot CLI")


def _cfg() -> AppConfig:
    return AppConfig.load("nse_quant_bot/config")


def _feed() -> MarketFeed:
    cfg = _cfg()
    cache = CacheStore(cfg.settings.get("data", {}).get("cache_dir", "data_cache"))
    return MarketFeed(cache=cache, validator=DataValidator())


def _symbols_for_universe(universe: str, cfg: AppConfig) -> list[str]:
    wl = cfg.universe.get("watchlists", {})
    if universe in wl:
        return list(wl[universe])
    if universe == "all":
        syms = []
        for v in wl.values():
            syms.extend(v)
        return sorted(set(syms))
    # comma-separated tickers
    return [s.strip() for s in universe.split(",") if s.strip()]


@app.command()
def fetch(universe: str = "nifty50", intervals: str = "5m,15m,1d", days: int = 60):
    """Fetch and cache market data for a universe."""
    cfg = _cfg()
    feed = _feed()
    syms = _symbols_for_universe(universe, cfg)
    ints = [i.strip() for i in intervals.split(",") if i.strip()]
    print(f"[bold]Fetching[/bold] {len(syms)} symbols x {ints} for {days} days")
    for sym in syms:
        for interval in ints:
            try:
                df = feed.fetch(sym, interval=interval, days=days, use_cache=True)
                print(f"  [green]ok[/green] {sym} {interval} rows={len(df)}")
            except Exception as e:
                print(f"  [yellow]skip[/yellow] {sym} {interval}: {e}")


@app.command("train-ml")
def train_ml(strategy: str = "ensemble", symbol: str = "RELIANCE.NS", interval: str = "15m", splits: int = 5, embargo_bars: int = 10):
    """Train meta-label ML filter with purged walk-forward evaluation."""
    cfg = _cfg()
    feed = _feed()
    df = feed.cache.load(symbol, interval)
    if df.empty:
        print(f"[red]No cached data for {symbol} {interval}. Run fetch first.[/red]")
        raise typer.Exit(1)
    cv = PurgedWalkForward(n_splits=splits, embargo_bars=embargo_bars)
    model, results = cv.train(df)
    out = Path("nse_quant_bot/models")
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / f"{strategy}_{symbol.replace('.NS','').lower()}_{interval}_meta.joblib"
    model.save(str(model_path))
    print(f"[green]Saved model:[/green] {model_path}")
    for r in results:
        print(r)


@app.command()
def backtest(
    strategy: str = "ensemble",
    universe: str = "nifty50",
    interval: str = "15m",
    capital: float = 500000,
    profit_mode: str = "FLATTEN_AND_HALT",
    profit_target: float = 2.0,
    max_loss: float = 1.5,
    use_ml: bool = False,
    ml_model: Optional[str] = None,
    days: int = 60,
    bars: int = 0,
    offline: bool = False,
):
    """Run event-driven backtest and generate tear sheet.

    bars > 0 limits each symbol to its last N cached bars (fast smoke test).
    offline skips network sentiment and cache-miss fetching (cached data only).
    """
    cfg = _cfg()
    feed = _feed()
    symbols = _symbols_for_universe(universe, cfg)
    # Load data (cached preferred)
    data: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = feed.cache.load(sym, interval)
        if df.empty and not offline:
            try:
                df = feed.fetch(sym, interval=interval, days=days, use_cache=True)
            except Exception:
                continue
        if df.empty:
            continue
        if bars > 0 and len(df) > bars:
            df = df.tail(bars).reset_index(drop=True)
        data[sym] = df
    bench = feed.cache.load(cfg.universe.get("benchmark", "^NSEI"), "1d")
    if bench.empty and not offline:
        try:
            bench = feed.fetch(cfg.universe.get("benchmark", "^NSEI"), interval="1d", days=max(days, 120), use_cache=True)
        except Exception:
            bench = pd.DataFrame()

    model = MetaLabeler.load(ml_model) if (use_ml and ml_model) else (MetaLabeler() if use_ml else None)
    # if use_ml and no model path provided, train quick model on benchmark symbol data if available
    if use_ml and ml_model is None and data:
        first_sym = next(iter(data))
        try:
            model, _ = PurgedWalkForward(n_splits=3, embargo_bars=5).train(data[first_sym])
            print(f"[yellow]Trained quick in-memory ML model on {first_sym} (no model path provided).[/yellow]")
        except Exception as e:
            print(f"[yellow]ML training skipped ({e}); using neutral probabilities.[/yellow]")
            model = MetaLabeler()

    telemetry = TelemetryDB("nse_quant_bot/state/telemetry.db", "nse_quant_bot/reports")
    engine = BacktestEngine(cfg.settings, cfg.universe, cfg.strategies)
    if offline:
        # Skip RSS/network calls entirely for deterministic offline backtests.
        engine.sentiment_gate.assess = lambda symbol, now=None, use_cache_minutes=10: SentimentResult(
            symbol=symbol, score=0.0, label="neutral", headlines=[], blocked=False, reason="OFFLINE"
        )
    result = engine.run(
        data_by_symbol=data,
        benchmark_df=bench,
        cfg=BacktestConfig(
            capital=capital,
            profit_mode=ProfitStopMode(profit_mode),
            profit_target_pct=profit_target,
            max_loss_pct=max_loss,
            use_ml=use_ml,
            ml_prob_threshold=float(cfg.strategies.get("defaults", {}).get("ml_prob_threshold", 0.55)),
            max_orders_per_second=int(cfg.settings.get("execution", {}).get("max_orders_per_second", 9)),
            mpp_buffer_pct=float(cfg.settings.get("execution", {}).get("order_price_protection_pct", 0.25)),
        ),
        model=model,
        telemetry=telemetry,
    )
    reporter = Reporter("nse_quant_bot/reports")
    reporter.print_summary(result.metrics, benchmark_name=cfg.universe.get("benchmark", "^NSEI"))
    report_path = reporter.write_html_tear_sheet(result.metrics, result.equity_curve, result.trades, result.rejections, filename="tear_sheet.html")
    print(f"[bold green]Tear sheet:[/bold green] {report_path}")
    print(f"Trades: {len(result.trades)} | Rejections: {len(result.rejections)}")


@app.command("stress-test")
def stress_test(strategy: str = "ensemble", universe: str = "nifty50", interval: str = "15m", monte_carlo: int = 1000, friction_multipliers: str = "1,2,3", capital: float = 500000, days: int = 60):
    """Run backtest then Monte Carlo + friction sensitivity stress tests."""
    cfg = _cfg()
    feed = _feed()
    symbols = _symbols_for_universe(universe, cfg)
    data = {}
    for sym in symbols:
        df = feed.cache.load(sym, interval)
        if df.empty:
            try:
                df = feed.fetch(sym, interval=interval, days=days, use_cache=True)
            except Exception:
                continue
        data[sym] = df
    bench = feed.cache.load(cfg.universe.get("benchmark", "^NSEI"), "1d")
    if bench.empty:
        try:
            bench = feed.fetch(cfg.universe.get("benchmark", "^NSEI"), interval="1d", days=max(days, 120), use_cache=True)
        except Exception:
            bench = pd.DataFrame()
    engine = BacktestEngine(cfg.settings, cfg.universe, cfg.strategies)
    result = engine.run(data, bench, BacktestConfig(capital=capital, use_ml=False))
    st = StressTester()
    mults = [float(x) for x in friction_multipliers.split(",") if x.strip()]
    mc = st.monte_carlo_trade_reshuffle(result.trades, capital, runs=monte_carlo)
    fr = st.friction_sensitivity(result.trades, capital, mults)
    oos = st.walk_forward_oos(result.equity_curve)
    stress = {"monte_carlo": mc.summary, "friction_sensitivity": fr.summary, "walk_forward_oos": oos.summary}
    reporter = Reporter("nse_quant_bot/reports")
    reporter.print_summary(result.metrics)
    path = reporter.write_html_tear_sheet(result.metrics, result.equity_curve, result.trades, result.rejections, stress=stress, filename="stress_tear_sheet.html")
    print(json.dumps(stress, indent=2, default=str))
    print(f"[bold green]Stress tear sheet:[/bold green] {path}")


@app.command("paper-live")
def paper_live(strategy: str = "ensemble", universe: str = "nifty50", interval: str = "5m", poll_seconds: int = 60, dashboard: bool = False):
    """Run a polling paper-trading loop (safe by default, no real broker orders)."""
    import time as _time
    from nse_quant_bot.src.alerts.notifier import Notifier, AlertConfig

    cfg = _cfg()
    feed = _feed()
    symbols = _symbols_for_universe(universe, cfg)
    alerts = AlertConfig(**cfg.settings.get("alerts", {}))
    notifier = Notifier(alerts)
    telemetry = TelemetryDB(cfg.settings.get("data", {}).get("sqlite_path", "nse_quant_bot/state/trading_state.db").replace("trading_state.db", "telemetry.db"), "nse_quant_bot/reports")
    engine = BacktestEngine(cfg.settings, cfg.universe, cfg.strategies)

    if dashboard:
        print("[yellow]Dashboard is a separate process.[/yellow] Run: streamlit run nse_quant_bot/src/dashboard/app.py")

    print("[bold]Starting paper-live loop (Ctrl+C to stop).[/bold] No real orders will be sent.")
    try:
        while True:
            data = {}
            for sym in symbols:
                try:
                    data[sym] = feed.fetch(sym, interval=interval, days=5, use_cache=True)
                except Exception:
                    cached = feed.cache.load(sym, interval)
                    if not cached.empty:
                        data[sym] = cached
            bench_sym = cfg.universe.get("benchmark", "^NSEI")
            try:
                bench = feed.fetch(bench_sym, interval="1d", days=30, use_cache=True)
            except Exception:
                bench = feed.cache.load(bench_sym, "1d")
            if data:
                # run a lightweight backtest over recent window to produce decisions/telemetry
                result = engine.run(data, bench, BacktestConfig(capital=float(cfg.settings.get("capital", {}).get("initial", 500000)), use_ml=False), telemetry=telemetry)
                last_eq = float(result.equity_curve["equity"].iloc[-1]) if not result.equity_curve.empty else float(cfg.settings.get("capital", {}).get("initial", 500000))
                print(f"poll complete | symbols={len(data)} trades={len(result.trades)} rejections={len(result.rejections)} equity={last_eq:.2f}")
                if result.metrics.get("halt_reason"):
                    notifier.halt(str(result.metrics.get("halt_reason")), last_eq)
            _time.sleep(max(5, poll_seconds))
    except KeyboardInterrupt:
        print("Stopped paper-live loop.")


if __name__ == "__main__":
    app()
