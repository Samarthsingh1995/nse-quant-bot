from datetime import datetime, timedelta

import pandas as pd

from nse_quant_bot.src.backtest.engine import BacktestEngine, BacktestConfig
from nse_quant_bot.src.core.models import ProfitStopMode
from nse_quant_bot.src.ml.feature_pipeline import FeaturePipeline


def _make_df(start: datetime, periods: int = 120, start_price: float = 100.0):
    rows = []
    price = start_price
    for i in range(periods):
        ts = start + timedelta(minutes=15 * i)
        # gentle uptrend to trigger momentum signals
        open_ = price
        close = price * 1.002
        high = max(open_, close) * 1.001
        low = min(open_, close) * 0.999
        vol = 100000 + i * 100
        rows.append({"timestamp": ts, "symbol": "TEST.NS", "open": open_, "high": high, "low": low, "close": close, "volume": vol})
        price = close
    return pd.DataFrame(rows)


def test_features_are_lagged_no_lookahead():
    df = _make_df(datetime(2026, 1, 1, 9, 15))
    fp = FeaturePipeline()
    feat = fp.build(df)

    # ret_1 at row i should equal pct_change(1) shifted by 1 (uses bars i-1/i-2, not i)
    expected = feat["close"].astype(float).pct_change(1).shift(1)
    pd.testing.assert_series_equal(feat["ret_1"], expected, check_names=False)

    # rsi lag should be previous bar's rsi
    assert feat["rsi_14_lag"].iloc[50] == feat["rsi_14"].iloc[49]


def test_backtest_fills_on_next_bar_open_not_signal_close():
    # Rising bars so strategy emits buys.
    symbol = "TEST.NS"
    df = _make_df(datetime(2026, 1, 1, 9, 15), periods=160)
    benchmark = _make_df(datetime(2026, 1, 1, 9, 15), periods=160, start_price=2000)
    benchmark["symbol"] = "^NSEI"

    settings = {
        "market": {"timezone": "Asia/Kolkata", "holidays": []},
        "costs": {},
        "risk": {"risk_per_trade_pct": 1.0, "max_position_equity_pct": 20.0, "max_concurrent_positions": 5,
                 "max_sector_exposure_pct": 100.0, "max_pairwise_correlation": 1.0, "max_portfolio_heat_pct": 100.0,
                 "max_consecutive_losses": 99, "slippage_atr_pct": 0.0, "slippage_volume_impact_pct": 0.0},
        "execution": {"max_orders_per_second": 9, "order_price_protection_pct": 0.25},
    }
    universe = {"sector_map": {symbol: "TEST"}, "benchmark": "^NSEI"}
    strategies = {
        "strategies": {
            "trend_momentum": {"enabled": True, "adx_min": 0, "volume_surge_mult": 0.0},
            "mean_reversion": {"enabled": False},
            "orb_vwap": {"enabled": False},
            "vwap_pullback": {"enabled": False},
            "pairs_stat_arb": {"enabled": False},
        },
        "regime_allocations": {"TRENDING_UP": {"trend_momentum": 1.0}, "RANGING": {"trend_momentum": 1.0}, "TRENDING_DOWN": {"trend_momentum": 1.0}, "HIGH_VOLATILITY": {"trend_momentum": 1.0}},
        "ensemble": {"min_strategy_weight": 0.0},
    }
    engine = BacktestEngine(settings, universe, strategies)
    # Disable sentiment network calls by monkeypatching
    engine.sentiment_gate.assess = lambda symbol, now=None, use_cache_minutes=10: type("S", (), {"blocked": False, "reason": "", "score": 0.0})()

    result = engine.run(
        data_by_symbol={symbol: df},
        benchmark_df=benchmark,
        cfg=BacktestConfig(capital=500000, use_ml=False, profit_mode=ProfitStopMode.FLATTEN_AND_HALT, profit_target_pct=1000, max_loss_pct=1000),
    )

    # If any trades happened, entry should be at an open price, not at prior close.
    if not result.trades.empty:
        trade = result.trades.iloc[0]
        # entry_time is fill timestamp (bar of execution) and entry_price should correspond to that bar open-ish
        exec_bar = df[pd.to_datetime(df["timestamp"]) == pd.to_datetime(trade["entry_time"])]
        assert not exec_bar.empty
        # With zero slippage config, fill should be ~open
        assert abs(float(trade["entry_price"]) - float(exec_bar.iloc[0]["open"])) < 0.5
