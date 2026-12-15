from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nse_quant_bot.src.quant.factors import (
    build_scorecard,
    composite_price_score,
    kelly_fraction,
    position_size,
    price_momentum,
    trade_plan,
    trend_quality,
    winsorize,
    zscore,
)
from nse_quant_bot.src.quant.planner import plan_trades, summarize_plan_risk
from nse_quant_bot.src.quant.risk_math import expected_value, risk_of_ruin


def _frame(close: np.ndarray, volume: np.ndarray | None = None) -> pd.DataFrame:
    n = len(close)
    ts = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(n)]
    close = np.asarray(close, dtype=float)
    high = close * 1.004
    low = close * 0.996
    open_ = close * 0.999
    vol = volume if volume is not None else np.full(n, 100_000.0)
    return pd.DataFrame({"timestamp": ts, "symbol": "TEST.NS", "open": open_, "high": high, "low": low, "close": close, "volume": vol})


def test_winsorize_and_zscore_basic():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    w = winsorize(s, 0.05, 0.95)
    assert w.max() <= 100.0
    z = zscore(pd.Series([1.0, 2.0, 3.0]))
    assert abs(float(z.mean())) < 1e-12
    assert abs(float(z.std(ddof=0)) - 1.0) < 1e-9


def test_price_momentum_skips_recent_bars():
    close = pd.Series([100.0, 110.0, 120.0, 130.0])
    assert price_momentum(close, lookback=3, skip=0) == pytest.approx(0.30)
    # From t-3 (110) to t-1 (120), skipping the last bar (130).
    assert price_momentum(close, lookback=2, skip=1) == pytest.approx(120.0 / 110.0 - 1.0)


def test_trend_quality_high_for_smooth_uptrend():
    smooth = pd.Series(100.0 * (1.005 ** np.arange(120)))
    choppy = pd.Series(100.0 + 5.0 * np.sin(np.arange(120) * 1.7))
    assert trend_quality(smooth, window=120) > 0.95
    assert trend_quality(choppy, window=120) < 0.2


def test_kelly_fraction_is_capped_and_non_negative():
    assert kelly_fraction(0.5, 2.0, cap=0.25) == pytest.approx(0.25)
    assert kelly_fraction(0.4, 1.0) == 0.0
    assert kelly_fraction(0.6, 1.5, cap=0.10) == pytest.approx(0.10)


def test_position_size_respects_risk_and_weight_caps():
    qty, notional, risk = position_size(price=100.0, stop_loss=96.0, risk_inr=5000.0, capital=500000.0, max_weight=0.10)
    # Risk allows 1250 shares, but the 10% weight cap allows only 500.
    assert qty == 500
    assert notional == pytest.approx(50000.0)
    assert risk == pytest.approx(2000.0)
    assert risk <= 5000.0


def test_trade_plan_returns_none_when_weight_cap_too_small():
    plan = trade_plan(
        symbol="TEST.NS", price=2000.0, atr=20.0, score=0.9,
        risk_inr=5000.0, capital=10000.0, max_weight=0.10,
    )
    assert plan is None


def test_composite_score_and_rank_prefers_steady_uptrend():
    strong = _frame(100.0 * (1.003 ** np.arange(300)), volume=np.linspace(100_000, 300_000, 300))
    flat = _frame(100.0 + 0.2 * np.sin(np.arange(300)))
    scorecard = build_scorecard({"STRONG.NS": strong, "FLAT.NS": flat})
    assert list(scorecard["symbol"]) == ["STRONG.NS", "FLAT.NS"]
    assert int(scorecard.iloc[0]["rank"]) == 1
    assert scorecard.iloc[0]["score"] > scorecard.iloc[1]["score"]
    strong_score = composite_price_score(strong["close"], strong["volume"])
    assert strong_score["momentum"] > 0


def test_planner_sizes_within_rupee_cap():
    strong = _frame(100.0 * (1.003 ** np.arange(150)))
    flat = _frame(100.0 + 0.2 * np.sin(np.arange(150)))
    _scorecard, plans = plan_trades(
        {"STRONG.NS": strong, "FLAT.NS": flat},
        capital=500000.0, risk_inr=5000.0, top_n=5, min_score=0.0, max_weight=0.10,
    )
    assert not plans.empty
    assert (plans["risk_inr"] <= 5000.0 + 1e-6).all()
    assert (plans["notional"] <= 50000.0 + 1e-6).all()
    assert (plans["quantity"] > 0).all()
    summary = summarize_plan_risk(plans, capital=500000.0, n_sims=200, assumed_win_rate=0.45)
    assert summary["planned_trades"] == len(plans)
    assert summary["max_single_risk_inr"] <= 5000.0


def test_expected_value_and_risk_of_ruin_direction():
    assert expected_value(0.45, 200.0, 100.0) == pytest.approx(35.0)
    small = risk_of_ruin(0.45, 2.0, risk_fraction=0.01, n_sims=500, max_trades=500, seed=11)
    large = risk_of_ruin(0.45, 2.0, risk_fraction=0.20, n_sims=500, max_trades=500, seed=11)
    assert 0.0 <= small.p_ruin <= 1.0
    assert large.p_ruin >= small.p_ruin
    assert large.p_ruin > 0.5
