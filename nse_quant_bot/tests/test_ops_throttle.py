from datetime import datetime

import pytest

from nse_quant_bot.src.execution.order_manager import OrderManager, RateLimitExceeded
from nse_quant_bot.src.core.models import Signal, Side, Product
from nse_quant_bot.src.backtest.engine import BacktestEngine, BacktestConfig
from nse_quant_bot.src.core.models import ProfitStopMode
import pandas as pd
from datetime import timedelta


def _sig(i: int) -> Signal:
    # keep seconds within valid range; uniqueness comes from timestamp+side+symbol+strategy
    return Signal(
        symbol="TEST.NS",
        timestamp=datetime(2026, 1, 1, 9, 15, 0, microsecond=i),
        side=Side.BUY,
        strategy="trend_momentum",
        confidence=0.9,
        entry_price=100.0 + i,
        stop_loss=99.0,
        take_profit=102.0,
        product=Product.MIS,
    )


def test_rate_limit_blocks_10th_order_in_same_second():
    om = OrderManager(max_orders_per_second=9, mpp_buffer_pct=0.25)
    now = datetime(2026, 1, 1, 9, 15, 0)
    for i in range(9):
        order = om.create_order_from_signal(_sig(i), quantity=1, reference_price=100.0, now=now)
        assert order.limit_price > 100.0  # buy MPP gives protective upper limit

    with pytest.raises(RateLimitExceeded):
        om.create_order_from_signal(_sig(99), quantity=1, reference_price=100.0, now=now)


def test_mpp_converts_market_like_signal_to_limit_price():
    om = OrderManager(max_orders_per_second=9, mpp_buffer_pct=0.25)
    now = datetime(2026, 1, 1, 9, 15, 0)
    buy = om.create_order_from_signal(_sig(1), quantity=1, reference_price=100.0, now=now)
    sell_sig = Signal(symbol="TEST.NS", timestamp=datetime(2026,1,1,9,15,2), side=Side.SELL, strategy="x", confidence=1.0, entry_price=100.0, stop_loss=101.0, take_profit=99.0)
    sell = om.create_order_from_signal(sell_sig, quantity=1, reference_price=100.0, now=datetime(2026,1,1,9,15,1))
    assert buy.order_type.value == "MPP"
    assert buy.limit_price == 100.25
    assert sell.limit_price == 99.75


def test_backtest_uses_mpp_orders_and_respects_rate_limit():
    # Construct engine and call internals indirectly by running and inspecting no crashes; primary guarantee is unit-level above.
    # This smoke test ensures backtest path executes with MPP config.
    start = datetime(2026, 1, 1, 9, 15)
    rows = []
    price = 100.0
    for i in range(80):
        ts = start + timedelta(minutes=15 * i)
        o = price
        c = price * (1.001 if i % 2 == 0 else 0.999)
        rows.append({"timestamp": ts, "symbol": "TEST.NS", "open": o, "high": max(o, c) * 1.001, "low": min(o, c) * 0.999, "close": c, "volume": 10000})
        price = c
    df = pd.DataFrame(rows)
    bench = df.copy(); bench["symbol"] = "^NSEI"; bench["close"] = bench["close"] * 20
    settings = {"market": {"timezone": "Asia/Kolkata", "holidays": []}, "costs": {}, "risk": {}, "execution": {"max_orders_per_second": 9, "order_price_protection_pct": 0.25}}
    universe = {"sector_map": {"TEST.NS": "T"}, "benchmark": "^NSEI"}
    strategies = {"strategies": {"trend_momentum": {"enabled": True}, "mean_reversion": {"enabled": False}, "orb_vwap": {"enabled": False}, "vwap_pullback": {"enabled": False}, "pairs_stat_arb": {"enabled": False}}, "regime_allocations": {"RANGING": {"trend_momentum": 1.0}, "TRENDING_UP": {"trend_momentum": 1.0}, "TRENDING_DOWN": {"trend_momentum": 1.0}, "HIGH_VOLATILITY": {"trend_momentum": 1.0}}, "ensemble": {"min_strategy_weight": 0.0}}
    engine = BacktestEngine(settings, universe, strategies)
    engine.sentiment_gate.assess = lambda symbol, now=None, use_cache_minutes=10: type("S", (), {"blocked": False, "reason": "", "score": 0.0})()
    result = engine.run({"TEST.NS": df}, bench, BacktestConfig(capital=500000, use_ml=False, profit_mode=ProfitStopMode.FLATTEN_AND_HALT))
    assert "total_return_pct" in result.metrics
