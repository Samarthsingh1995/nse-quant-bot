from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nse_quant_bot.src.core.models import Order, OrderType, Product, Regime, Side, Signal
from nse_quant_bot.src.execution.cost_model_in import IndiaCostModel
from nse_quant_bot.src.execution.paper_broker import PaperBroker
from nse_quant_bot.src.execution.slippage_sim import SlippageSimulator
from nse_quant_bot.src.risk.portfolio_guard import PortfolioGuard
from nse_quant_bot.src.strategies.base import StrategyContext
from nse_quant_bot.src.strategies.quality_growth import QualityGrowthStrategy


ZERO_COSTS = IndiaCostModel(
    brokerage_pct=0.0, brokerage_flat_max=0.0, stt_intraday_sell_pct=0.0, stt_delivery_pct=0.0,
    exchange_txn_pct=0.0, sebi_turnover_pct=0.0, stamp_duty_buy_pct=0.0, gst_pct=0.0,
)


def _order(side: Side, quantity: int, limit_price: float, ts: datetime, order_id: str, product: Product = Product.CNC) -> Order:
    return Order(
        order_id=order_id, client_order_id=order_id, symbol="X.NS", side=side, quantity=quantity,
        order_type=OrderType.MPP, limit_price=limit_price, product=product, created_at=ts,
        strategy="test", signal_timestamp=ts,
    )


def test_paper_broker_equity_marks_open_long_at_market_value():
    broker = PaperBroker(
        100000,
        cost_model=ZERO_COSTS,
        slippage=SlippageSimulator(atr_pct_impact=0.0, volume_impact_pct=0.0),
    )
    ts = datetime(2026, 1, 1, 9, 30)
    fill = broker.try_fill_order(_order(Side.BUY, 100, 200.0, ts, "b1"), 100.0, 101.0, 99.0, 1_000_000, 0.0, ts)
    assert fill is not None
    # Cash is down by 10,000, but the position is worth 10,000: equity is flat.
    assert broker.equity({"X.NS": 100.0}) == pytest.approx(100000.0)
    assert broker.equity({"X.NS": 105.0}) == pytest.approx(100500.0)

    ts2 = datetime(2026, 1, 1, 10, 30)
    fill2 = broker.try_fill_order(_order(Side.SELL, 100, 50.0, ts2, "s1"), 110.0, 111.0, 109.0, 1_000_000, 0.0, ts2)
    assert fill2 is not None
    assert broker.equity({"X.NS": 110.0}) == pytest.approx(101000.0)
    assert broker.trade_logs[-1].net_pnl == pytest.approx(1000.0)


def test_open_position_no_longer_false_triggers_sector_cap():
    guard = PortfolioGuard(
        max_concurrent_positions=5, max_sector_exposure_pct=30.0,
        max_pairwise_correlation=1.0, max_portfolio_heat_pct=100.0, sector_map={"X.NS": "TEST"},
    )
    signal = Signal(
        symbol="X.NS", timestamp=datetime(2026, 1, 1), side=Side.BUY, strategy="test",
        confidence=0.8, entry_price=100.0, stop_loss=99.9,
    )
    # Actual sized notional is 10% of equity -> allowed.
    assert guard.can_open(signal, {}, 500000.0, 5000.0, proposed_notional=50000.0).allowed is True
    # The legacy fallback inferred a 50x larger notional from the tight stop.
    assert guard.can_open(signal, {}, 500000.0, 5000.0).allowed is False


def test_quality_growth_emits_long_delivery_signal_on_steady_uptrend():
    n = 200
    close = 100.0 * (1.002 ** np.arange(n))
    ts = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(n)]
    df = pd.DataFrame({
        "timestamp": ts, "symbol": "TEST.NS", "open": close * 0.999,
        "high": close * 1.004, "low": close * 0.996, "close": close,
        "volume": np.full(n, 100_000.0),
    })
    ctx = StrategyContext(symbol="TEST.NS", regime=Regime.TRENDING_UP, df_5m=df, df_15m=df)
    # A perfectly smooth exponential sits several tiny-ATR units above its EMA;
    # relax the anti-chase cap for this deterministic series.
    signal = QualityGrowthStrategy({"max_extension_atr": 5.0}).generate_signal(ctx)
    assert signal is not None
    assert signal.side == Side.BUY
    assert signal.product == Product.CNC
    assert signal.stop_loss < signal.entry_price < signal.take_profit
    assert 0.0 <= signal.confidence <= 1.0
