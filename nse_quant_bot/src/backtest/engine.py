from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, date
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..core.models import (
    Signal, Order, Side, Product, Regime, RejectReason, RejectedSignal, ProfitStopMode, Position, TradeLog,
)
from ..core.calendar_nse import MarketSession, parse_holidays
from ..core.state_store import StateStore
from ..data.indicators import add_core_indicators
from ..data.regime_detector import RegimeDetector
from ..data.sentiment_gate import SentimentGate
from ..strategies.base import StrategyContext
from ..strategies.ensemble_router import EnsembleRouter
from ..ml.feature_pipeline import FeaturePipeline
from ..ml.meta_labeler import MetaLabeler, TripleBarrierConfig
from ..ml.purged_cv import PurgedWalkForward
from ..risk.position_sizer import PositionSizer
from ..risk.portfolio_guard import PortfolioGuard
from ..risk.exit_manager import ExitManager
from ..risk.circuit_breakers import CircuitBreakers
from ..execution.cost_model_in import IndiaCostModel
from ..execution.slippage_sim import SlippageSimulator
from ..execution.order_manager import OrderManager, RateLimitExceeded
from ..execution.paper_broker import PaperBroker
from ..analytics.telemetry_db import TelemetryDB
from ..analytics.metrics import compute_metrics
from ..analytics.reporter import Reporter
from ..analytics.stress_tester import StressTester


@dataclass
class BacktestConfig:
    capital: float = 500000.0
    product: Product = Product.MIS
    profit_mode: ProfitStopMode = ProfitStopMode.FLATTEN_AND_HALT
    profit_target_pct: float = 2.0
    max_loss_pct: float = 1.5
    use_ml: bool = True
    ml_prob_threshold: float = 0.55
    max_orders_per_second: int = 9
    mpp_buffer_pct: float = 0.25
    strategies: Optional[list[str]] = None


@dataclass
class BacktestResult:
    metrics: dict[str, Any]
    trades: pd.DataFrame
    equity_curve: pd.DataFrame
    rejections: pd.DataFrame
    stress: dict[str, Any] = field(default_factory=dict)
    report_path: Optional[str] = None


class BacktestEngine:
    def __init__(self, settings: dict[str, Any], universe: dict[str, Any], strategies_cfg: dict[str, Any]) -> None:
        self.settings = settings
        self.universe = universe
        self.strategies_cfg = strategies_cfg
        self.session = MarketSession(
            timezone=settings.get("market", {}).get("timezone", "Asia/Kolkata"),
        )
        self.holidays = parse_holidays(settings.get("market", {}).get("holidays", []))
        self.regime_detector = RegimeDetector()
        self.sentiment_gate = SentimentGate()
        self.sector_map = universe.get("sector_map", {})
        self.benchmark = universe.get("benchmark", "^NSEI")

    def _make_router(self, only: Optional[list[str]] = None) -> EnsembleRouter:
        return EnsembleRouter(
            strategy_params=self.strategies_cfg.get("strategies", {}),
            regime_allocations=self.strategies_cfg.get("regime_allocations", {}),
            min_weight=float(
                self.strategies_cfg.get("ensemble", {}).get(
                    "min_strategy_weight",
                    self.strategies_cfg.get("ensemble", {}).get("min_strategy_window", 0.05),
                ) or 0.05
            ),
            only=only,
        )

    def _prepare_df(self, df: pd.DataFrame, benchmark_df: pd.DataFrame | None = None) -> pd.DataFrame:
        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"]).astype("datetime64[ns]")
        out = out.sort_values("timestamp").reset_index(drop=True)
        if benchmark_df is not None and not benchmark_df.empty:
            b = benchmark_df[["timestamp", "close"]].copy()
            b["timestamp"] = pd.to_datetime(b["timestamp"]).astype("datetime64[ns]")
            b = b.rename(columns={"close": "benchmark_close"}).sort_values("timestamp")
            out = pd.merge_asof(out, b, on="timestamp", direction="backward")
            out["benchmark_close"] = out["benchmark_close"].ffill()
        else:
            out["benchmark_close"] = out["close"]
        out = add_core_indicators(out, benchmark_close=out["benchmark_close"])
        out["regime"] = self.regime_detector.classify_frame(out)
        return out

    def run(
        self,
        data_by_symbol: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame,
        cfg: BacktestConfig,
        model: MetaLabeler | None = None,
        telemetry: TelemetryDB | None = None,
    ) -> BacktestResult:
        router = self._make_router(cfg.strategies)
        broker = PaperBroker(cfg.capital, cost_model=IndiaCostModel(**self.settings.get("costs", {})),
                             slippage=SlippageSimulator(
                                 atr_pct_impact=self.settings.get("risk", {}).get("slippage_atr_pct", 0.10),
                                 volume_impact_pct=self.settings.get("risk", {}).get("slippage_volume_impact_pct", 0.05),
                             ))
        sizer = PositionSizer(
            risk_per_trade_pct=self.settings.get("risk", {}).get("risk_per_trade_pct", 1.0),
            max_position_equity_pct=self.settings.get("risk", {}).get("max_position_equity_pct", 20.0),
            atr_period=self.settings.get("risk", {}).get("atr_period", 14),
        )
        guard = PortfolioGuard(
            max_concurrent_positions=self.settings.get("risk", {}).get("max_concurrent_positions", 5),
            max_sector_exposure_pct=self.settings.get("risk", {}).get("max_sector_exposure_pct", 30.0),
            max_pairwise_correlation=self.settings.get("risk", {}).get("max_pairwise_correlation", 0.75),
            max_portfolio_heat_pct=self.settings.get("risk", {}).get("max_portfolio_heat_pct", 5.0),
            sector_map=self.sector_map,
        )
        exits = ExitManager(
            breakeven_r=self.settings.get("risk", {}).get("breakeven_r", 1.0),
            trailing_atr_mult=self.settings.get("risk", {}).get("trailing_atr_mult", 2.0),
            time_stop_bars=self.settings.get("risk", {}).get("time_stop_bars", 12),
        )
        breakers = CircuitBreakers(
            daily_profit_target_pct=cfg.profit_target_pct,
            daily_max_loss_pct=cfg.max_loss_pct,
            max_consecutive_losses=self.settings.get("risk", {}).get("max_consecutive_losses", 3),
            profit_stop_mode=cfg.profit_mode,
        )
        om = OrderManager(max_orders_per_second=cfg.max_orders_per_second, mpp_buffer_pct=cfg.mpp_buffer_pct)

        prepared: dict[str, pd.DataFrame] = {}
        for sym, df in data_by_symbol.items():
            if df is None or df.empty:
                continue
            prepared[sym] = self._prepare_df(df, benchmark_df)
        if not prepared:
            raise ValueError("No usable symbol data for backtest")

        # common timeline from intersection/union of timestamps; use union for simplicity
        all_ts = sorted(set().union(*[set(map(pd.Timestamp, d["timestamp"])) for d in prepared.values()]))
        pending: list[tuple[Order, str]] = []  # (order, symbol)
        rejections: list[RejectedSignal] = []
        equity_rows: list[dict[str, Any]] = []
        daily_state = None
        prev_day: date | None = None

        for i, ts in enumerate(all_ts):
            ts_dt = pd.Timestamp(ts).to_pydatetime()
            day = ts_dt.date()
            mark_prices = {s: float(df.loc[df["timestamp"] == ts, "close"].iloc[-1]) for s, df in prepared.items() if (df["timestamp"] == ts).any()}
            equity_now = broker.equity(mark_prices)

            # New day reset
            if prev_day != day:
                daily_state = type("DS", (), {})()  # lightweight object
                from ..core.models import DailyState
                daily_state = DailyState(trading_date=day, session_start_equity=equity_now)
                om = OrderManager(max_orders_per_second=cfg.max_orders_per_second, mpp_buffer_pct=cfg.mpp_buffer_pct)  # reset per-second counter window naturally; idempotency kept per day
                prev_day = day

            # 1) Fill pending orders on this bar open (t+1 execution)
            still_pending = []
            for order, sym in pending:
                if (prepared[sym]["timestamp"] == ts).any():
                    row = prepared[sym].loc[prepared[sym]["timestamp"] == ts].iloc[-1]
                    fill = broker.try_fill_order(order, float(row["open"]), float(row["high"]), float(row["low"]), float(row.get("volume", 0)), float(row.get("atr_14", 0.0) or 0.0), ts_dt)
                    if fill is None:
                        # keep one-bar TTL; drop if not filled
                        continue
                    if telemetry:
                        telemetry.log_order(order)
                        telemetry.log_fill(fill)
            pending = still_pending

            # 2) Update positions / exits
            for sym, pos in list(broker.positions.items()):
                if not (prepared.get(sym) is not None and (prepared[sym]["timestamp"] == ts).any()):
                    continue
                row = prepared[sym].loc[prepared[sym]["timestamp"] == ts].iloc[-1]
                atr = float(row.get("atr_14", 0.0) or 0.0)
                # Do not evaluate an exit on the same bar the position was opened.
                # The fill happens at this bar's open; using the same bar's full
                # high/low to trail or stop would leak future information.
                if pd.Timestamp(pos.entry_time) == pd.Timestamp(ts_dt):
                    continue
                # EOD MIS squareoff
                if pos.product == Product.MIS and self.session.should_squareoff_mis(ts_dt):
                    exit_order_side = Side.SELL if pos.side == Side.BUY else Side.BUY
                    sig = Signal(symbol=sym, timestamp=ts_dt, side=exit_order_side, strategy=pos.strategy, confidence=1.0, entry_price=float(row["close"]), reason="EOD_SQUAREOFF", product=pos.product)
                    try:
                        order = om.create_order_from_signal(sig, pos.quantity, float(row["close"]), product=pos.product, now=ts_dt)
                        order.meta["stop_loss"] = pos.stop_loss
                        order.meta["take_profit"] = pos.take_profit
                        fill = broker.try_fill_order(order, float(row["close"]), float(row["high"]), float(row["low"]), float(row.get("volume", 10**9)), atr, ts_dt)
                        if fill and telemetry:
                            telemetry.log_order(order); telemetry.log_fill(fill)
                    except Exception:
                        broker.flatten_position(sym, float(row["close"]), ts_dt, "EOD_SQUAREOFF_FORCED")
                    continue

                decision = exits.check_exit(pos, float(row["high"]), float(row["low"]), float(row["close"]), ts_dt)
                if decision.should_exit:
                    exit_side = Side.SELL if pos.side == Side.BUY else Side.BUY
                    sig = Signal(symbol=sym, timestamp=ts_dt, side=exit_side, strategy=pos.strategy, confidence=1.0, entry_price=decision.exit_price or float(row["close"]), reason=decision.reason, product=pos.product)
                    try:
                        order = om.create_order_from_signal(sig, pos.quantity, decision.exit_price or float(row["close"]), product=pos.product, now=ts_dt)
                        order.meta["stop_loss"] = pos.stop_loss
                        order.meta["take_profit"] = pos.take_profit
                        fill = broker.try_fill_order(order, decision.exit_price or float(row["open"]), float(row["high"]), float(row["low"]), float(row.get("volume", 10**9)), atr, ts_dt)
                        if fill and telemetry:
                            telemetry.log_order(order); telemetry.log_fill(fill)
                        elif fill is None:
                            broker.flatten_position(sym, decision.exit_price or float(row["close"]), ts_dt, decision.reason)
                    except Exception:
                        broker.flatten_position(sym, decision.exit_price or float(row["close"]), ts_dt, decision.reason)
                    continue

                # Update trailing/breakeven only after the exit decision, using
                # this bar's close for the *next* bar's protection.
                exits.update_position(pos, float(row["high"]), float(row["low"]), float(row["close"]), atr)

            equity_now = broker.equity(mark_prices)

            # 3) Circuit breakers
            br = breakers.evaluate(daily_state, equity_now)
            if br.reason and br.reason in {RejectReason.HALTED_DAILY_PROFIT_TARGET, RejectReason.HALTED_DAILY_MAX_LOSS}:
                daily_state.halted = True
                daily_state.halt_reason = br.reason
            if br.force_flatten:
                for sym, pos in list(broker.positions.items()):
                    px = mark_prices.get(sym, pos.last_price or pos.avg_entry_price)
                    broker.flatten_position(sym, px, ts_dt, br.reason.value if br.reason else "FORCE_FLATTEN")
                equity_now = broker.equity(mark_prices)

            # 4) Generate new signals at bar close (execute next bar)
            if br.allow_new_entries and not self.session.should_squareoff_mis(ts_dt):
                for sym, df in prepared.items():
                    if not (df["timestamp"] == ts).any():
                        continue
                    row = df.loc[df["timestamp"] == ts].iloc[-1]
                    hist = df[df["timestamp"] <= ts].tail(120)
                    ctx = StrategyContext(symbol=sym, regime=Regime(str(row.get("regime", Regime.RANGING.value))), df_5m=hist, df_15m=hist)
                    # Sentiment gate
                    sent = self.sentiment_gate.assess(sym, now=ts_dt)
                    if sent.blocked:
                        rej = RejectedSignal(timestamp=ts_dt, symbol=sym, side=None, strategy="ensemble", reason=RejectReason.REJECTED_NEWS_SENTIMENT, details=sent.reason, regime=ctx.regime, meta={"score": sent.score})
                        rejections.append(rej)
                        if telemetry: telemetry.log_rejection(rej)
                        continue
                    candidates = router.generate(ctx)
                    for signal, weight in candidates:
                        if daily_state.halted and daily_state.halt_reason:
                            rej = RejectedSignal(timestamp=ts_dt, symbol=sym, side=signal.side, strategy=signal.strategy, reason=daily_state.halt_reason, details="halted", regime=ctx.regime)
                            rejections.append(rej)
                            if telemetry: telemetry.log_rejection(rej)
                            continue
                        # ML filter
                        ml_prob = None
                        if cfg.use_ml and model is not None:
                            fp = FeaturePipeline()
                            fdf = fp.build(hist)
                            X = fdf[fp.feature_columns].tail(1)
                            ml_prob = float(model.predict_proba(X).iloc[-1])
                            accepted = ml_prob >= cfg.ml_prob_threshold
                            if telemetry: telemetry.log_ml_score(ts_dt, sym, signal.strategy, ml_prob, accepted)
                            if not accepted:
                                rej = RejectedSignal(timestamp=ts_dt, symbol=sym, side=signal.side, strategy=signal.strategy, reason=RejectReason.REJECTED_ML_LOW_PROB, details=f"ml_prob={ml_prob:.3f}", regime=ctx.regime, ml_prob=ml_prob)
                                rejections.append(rej)
                                if telemetry: telemetry.log_rejection(rej)
                                continue
                        elif cfg.use_ml and model is None:
                            ml_prob = 0.5
                        # Sizing
                        atr = float(row.get("atr_14", 0.0) or 0.0)
                        stop = signal.stop_loss if signal.stop_loss is not None else (float(row["close"]) - 1.5 * atr)
                        size = sizer.size(equity_now, float(row["close"]), float(stop), atr=atr)
                        if size.quantity <= 0:
                            rej = RejectedSignal(timestamp=ts_dt, symbol=sym, side=signal.side, strategy=signal.strategy, reason=RejectReason.REJECTED_SIZING_ZERO, details=size.reason, regime=ctx.regime, ml_prob=ml_prob)
                            rejections.append(rej)
                            if telemetry: telemetry.log_rejection(rej)
                            continue
                        # Portfolio guard
                        price_history = {s: d.set_index("timestamp")["close"] for s, d in prepared.items()}
                        decision = guard.can_open(
                            signal,
                            broker.positions,
                            equity_now,
                            size.risk_amount,
                            price_history,
                            proposed_notional=size.quantity * float(row["close"]),
                        )
                        if not decision.allowed:
                            rej = RejectedSignal(timestamp=ts_dt, symbol=sym, side=signal.side, strategy=signal.strategy, reason=decision.reason or RejectReason.REJECTED_POSITION_LIMIT, details=decision.details, regime=ctx.regime, ml_prob=ml_prob)
                            rejections.append(rej)
                            if telemetry: telemetry.log_rejection(rej)
                            continue
                        # Create next-bar order
                        try:
                            order = om.create_order_from_signal(signal, size.quantity, float(row["close"]), product=cfg.product, now=ts_dt)
                        except RateLimitExceeded:
                            rej = RejectedSignal(timestamp=ts_dt, symbol=sym, side=signal.side, strategy=signal.strategy, reason=RejectReason.REJECTED_RATE_LIMIT, details=">max_orders_per_second", regime=ctx.regime, ml_prob=ml_prob)
                            rejections.append(rej)
                            if telemetry: telemetry.log_rejection(rej)
                            continue
                        order.meta["stop_loss"] = signal.stop_loss
                        order.meta["take_profit"] = signal.take_profit
                        order.meta["ml_prob"] = ml_prob
                        pending.append((order, sym))
                        # only one order per symbol per bar to keep deterministic
                        break

            # record equity
            realized = sum(t.net_pnl for t in broker.trade_logs)
            unreal = equity_now - cfg.capital - realized
            peak = max([r["equity"] for r in equity_rows], default=equity_now)
            peak = max(peak, equity_now)
            dd = ((equity_now / peak) - 1.0) * 100.0 if peak else 0.0
            equity_rows.append({
                "timestamp": ts_dt,
                "equity": equity_now,
                "cash": broker.cash(),
                "realized_pnl": realized,
                "unrealized_pnl": unreal,
                "drawdown_pct": dd,
            })
            if telemetry:
                telemetry.log_equity(ts_dt, equity_now, broker.cash(), realized, unreal, dd)

        equity_df = pd.DataFrame(equity_rows)
        trades_df = pd.DataFrame([t.model_dump() for t in broker.trade_logs])
        rejections_df = pd.DataFrame([r.model_dump() for r in rejections])
        if not trades_df.empty:
            trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"])
            trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"])

        # benchmark equity over same timestamps
        bench_eq = None
        if benchmark_df is not None and not benchmark_df.empty and not equity_df.empty:
            b = benchmark_df.copy()
            b["timestamp"] = pd.to_datetime(b["timestamp"]).astype("datetime64[ns]")
            b = b.sort_values("timestamp")
            eq_ts = equity_df[["timestamp"]].copy()
            eq_ts["timestamp"] = pd.to_datetime(eq_ts["timestamp"]).astype("datetime64[ns]")
            merged = pd.merge_asof(eq_ts.sort_values("timestamp"), b[["timestamp", "close"]].sort_values("timestamp"), on="timestamp", direction="backward")
            if not merged.empty and merged["close"].notna().any():
                base = float(merged["close"].dropna().iloc[0])
                bench_eq = (merged["close"].ffill() / base) * cfg.capital

        metrics = compute_metrics(equity_df, trades_df, benchmark_equity=bench_eq)
        # Add benchmark return explicitly
        if bench_eq is not None and len(bench_eq):
            metrics["benchmark_return_pct"] = round((float(bench_eq.iloc[-1]) / cfg.capital - 1.0) * 100.0, 4)
        else:
            metrics["benchmark_return_pct"] = 0.0
        metrics["profit_target_hit"] = bool(daily_state.profit_target_hit) if daily_state else False
        metrics["max_loss_hit"] = bool(daily_state.max_loss_hit) if daily_state else False
        metrics["halt_reason"] = (daily_state.halt_reason.value if daily_state and daily_state.halt_reason else None)

        if telemetry:
            for t in broker.trade_logs:
                telemetry.log_trade(t)

        return BacktestResult(metrics=metrics, trades=trades_df, equity_curve=equity_df, rejections=rejections_df)
