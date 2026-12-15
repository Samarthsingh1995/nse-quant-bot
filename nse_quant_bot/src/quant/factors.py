"""Cross-sectional factor math for NSE equities.

Design goals
------------
* Pure pandas/numpy functions: no network, no broker, no I/O. Easy to test offline.
* No look-ahead inside any helper: every function uses only rows up to the
  supplied frame's last row. Callers doing a historical backtest must pass a
  sliced frame (``df.iloc[:i]``) themselves.
* Factors are the ones with published evidence in Indian equities:
  price momentum (Agarwalla/Jacob/Varma), quality (IIMA QMJ), value and
  low-volatility, combined with Kelly/vol-target sizing.

This module is research tooling, not investment advice. Factors can and do
fail out of sample; see the out-of-sample warnings in README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

_TRADING_BARS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def winsorize(series: pd.Series, lower: float = 0.05, upper: float = 0.95) -> pd.Series:
    """Clip extreme values at the given quantiles."""
    s = pd.Series(series, dtype="float64").replace([np.inf, -np.inf], np.nan)
    if s.dropna().empty:
        return s
    lo, hi = s.quantile(lower), s.quantile(upper)
    return s.clip(lower=lo, upper=hi)


def zscore(series: pd.Series) -> pd.Series:
    """Cross-sectional z-score (mean 0, std 1), NaN-safe."""
    s = pd.Series(series, dtype="float64").replace([np.inf, -np.inf], np.nan)
    std = s.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def pct_rank(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Percentile rank in [0, 1]; 1 is best."""
    s = pd.Series(series, dtype="float64").replace([np.inf, -np.inf], np.nan)
    if s.dropna().empty:
        return pd.Series(0.5, index=s.index)
    ranked = s.rank(pct=True, ascending=ascending, na_option="keep")
    return ranked.fillna(0.5)


# ---------------------------------------------------------------------------
# Price-based factors
# ---------------------------------------------------------------------------

def price_momentum(close: pd.Series, lookback: int = 252, skip: int = 21) -> float:
    """12-1 momentum in India: return from t-lookback to t-skip.

    Skipping the most recent month avoids the short-term reversal effect that
    contaminates raw 12-month momentum.
    """
    s = pd.Series(close, dtype="float64").dropna()
    if len(s) <= lookback or skip < 0:
        return 0.0
    end = s.iloc[-skip - 1] if skip > 0 else s.iloc[-1]
    start = s.iloc[-lookback - 1] if len(s) > lookback else s.iloc[0]
    if not np.isfinite(start) or start <= 0:
        return 0.0
    return float(end / start - 1.0)


def short_momentum(close: pd.Series, lookback: int = 21) -> float:
    """One-month return, used for earnings/price momentum interaction."""
    s = pd.Series(close, dtype="float64").dropna()
    if len(s) <= lookback:
        return 0.0
    start = s.iloc[-lookback - 1]
    if not np.isfinite(start) or start <= 0:
        return 0.0
    return float(s.iloc[-1] / start - 1.0)


def realized_vol(close: pd.Series, window: int = 63, bars_per_year: int = _TRADING_BARS_PER_YEAR) -> float:
    """Annualised realised volatility from daily (or 15m rescaled) returns."""
    s = pd.Series(close, dtype="float64").dropna()
    if len(s) < 3:
        return 0.0
    r = np.log(s / s.shift(1)).dropna().tail(window)
    if len(r) < 2:
        return 0.0
    return float(r.std(ddof=1) * np.sqrt(bars_per_year))


def max_drawdown(close: pd.Series) -> float:
    """Maximum peak-to-trough drawdown as a negative fraction."""
    s = pd.Series(close, dtype="float64").dropna()
    if s.empty:
        return 0.0
    return float((s / s.cummax() - 1.0).min())


def trend_quality(close: pd.Series, window: int = 252) -> float:
    """R^2 of log-price regressed on time: 1 = smooth trend, 0 = chop.

    A "Jhunjhunwala-style" quality-growth tilt prefers a stock that has
    compounded steadily over one that arrived at the same price via wild swings.
    """
    s = pd.Series(close, dtype="float64").dropna().tail(window)
    if len(s) < 8:
        return 0.0
    y = np.log(s.to_numpy())
    x = np.arange(len(y), dtype="float64")
    coeffs = np.polyfit(x, y, 1)
    pred = np.polyval(coeffs, x)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot)))


def volume_trend(volume: pd.Series, short: int = 20, long: int = 60) -> float:
    """Log ratio of short to long average volume; positive = accumulating."""
    s = pd.Series(volume, dtype="float64").dropna()
    if len(s) < long:
        return 0.0
    short_avg = s.tail(short).mean()
    long_avg = s.tail(long).mean()
    if not np.isfinite(long_avg) or long_avg <= 0:
        return 0.0
    return float(np.log(short_avg / long_avg))


def composite_price_score(close: pd.Series, volume: pd.Series | None = None) -> dict[str, float]:
    """Price-only proxies when fundamentals are unavailable.

    Returns momentum, low volatility, trend quality, drawdown and volume trend
    as raw floats. Higher is better after normalisation in ``build_scorecard``.
    """
    return {
        "momentum": price_momentum(close),
        "short_momentum": short_momentum(close),
        "low_vol": -realized_vol(close),
        "trend_quality": trend_quality(close),
        "drawdown": -abs(max_drawdown(close)),
        "volume_trend": volume_trend(volume) if volume is not None else 0.0,
    }


# ---------------------------------------------------------------------------
# Fundamental factors (optional CSV)
# ---------------------------------------------------------------------------

FUNDAMENTAL_COLUMNS = {
    "value": ("pe", "pb", "dividend_yield"),
    "quality": ("roe", "roce", "debt_to_equity"),
    "growth": ("earnings_growth", "sales_growth"),
    "safety": ("interest_coverage", "promoter_holding"),
}


def fundamental_scores(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Normalise fundamental columns into value/quality/growth/safety scores.

    Expected CSV columns (missing ones are ignored, so a partial file works):

        symbol, pe, pb, dividend_yield, roe, roce, debt_to_equity,
        earnings_growth, sales_growth, interest_coverage, promoter_holding

    Lower P/E and P/B are better; higher everything else is better. Each
    column is winsorised, ranked cross-sectionally, then averaged into a group.
    """
    df = fundamentals.copy()
    if "symbol" not in df.columns:
        return pd.DataFrame()
    df = df.set_index("symbol")
    out = pd.DataFrame(index=df.index)
    higher_is_better = {
        "pe": False, "pb": False, "dividend_yield": True,
        "roe": True, "roce": True, "debt_to_equity": False,
        "earnings_growth": True, "sales_growth": True,
        "interest_coverage": True, "promoter_holding": True,
    }
    for col, is_good in higher_is_better.items():
        if col in df.columns:
            out[col] = pct_rank(winsorize(pd.to_numeric(df[col], errors="coerce")), ascending=is_good)
    for group, cols in FUNDAMENTAL_COLUMNS.items():
        present = [c for c in cols if c in out.columns]
        out[group] = out[present].mean(axis=1) if present else 0.5
    return out[[g for g in FUNDAMENTAL_COLUMNS if g in out.columns]]


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "momentum": 0.25,
    "trend_quality": 0.15,
    "low_vol": 0.10,
    "value": 0.15,
    "quality": 0.20,
    "growth": 0.10,
    "safety": 0.05,
}


def build_scorecard(
    price_data: Mapping[str, pd.DataFrame],
    fundamentals: pd.DataFrame | None = None,
    weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Rank symbols by a blended factor score (higher is better).

    ``price_data`` maps symbol -> OHLCV frame with at least ``close``.
    Fundamentals, when supplied, add value/quality/growth/safety tilts;
    otherwise price-only proxies are used and the score is explicitly marked.
    """
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    rows: list[dict[str, float]] = []
    for symbol, frame in price_data.items():
        if frame is None or frame.empty or "close" not in frame.columns:
            continue
        close = frame["close"]
        vol = frame["volume"] if "volume" in frame.columns else None
        row: dict[str, float] = {"symbol": symbol, **composite_price_score(close, vol)}
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["symbol", "score", "rank"])

    score = pd.DataFrame(rows).set_index("symbol")
    # Normalise price factors cross-sectionally; low_vol/drawdown already inverted.
    raw_to_col = {
        "momentum": "momentum",
        "short_momentum": "short_momentum",
        "low_vol": "low_vol",
        "trend_quality": "trend_quality",
        "drawdown": "drawdown",
        "volume_trend": "volume_trend",
    }
    norm = pd.DataFrame(index=score.index)
    for raw, col in raw_to_col.items():
        norm[col] = pct_rank(score[raw])

    if fundamentals is not None and not fundamentals.empty:
        fund = fundamental_scores(fundamentals)
        for col in fund.columns:
            norm[col] = fund[col].reindex(norm.index).fillna(0.5)
    else:
        # Without fundamentals, redistribute their weight to price proxies.
        fund_weight = sum(w.get(c, 0.0) for c in ("value", "quality", "growth", "safety"))
        for c in ("value", "quality", "growth", "safety"):
            w[c] = 0.0
        w["momentum"] = w.get("momentum", 0.0) + fund_weight * 0.6
        w["trend_quality"] = w.get("trend_quality", 0.0) + fund_weight * 0.4

    total = sum(v for v in w.values() if v > 0)
    norm["score"] = sum(norm.get(c, pd.Series(0.0, index=norm.index)) * weight for c, weight in w.items()) / total
    norm["rank"] = norm["score"].rank(ascending=False, method="first").astype(int)
    norm["has_fundamentals"] = fundamentals is not None and not fundamentals.empty
    return norm.reset_index().sort_values("rank")


# ---------------------------------------------------------------------------
# Sizing and trade planning
# ---------------------------------------------------------------------------

def kelly_fraction(win_rate: float, payoff_ratio: float, cap: float = 0.25) -> float:
    """Fractional Kelly with a hard cap.

    payoff_ratio = average win / average loss (positive numbers).
    Full Kelly is rarely safe with estimated probabilities; cap at 25% by
    default and use half-Kelly in production via ``fraction=0.5`` upstream.
    """
    if not 0 < win_rate < 1 or payoff_ratio <= 0:
        return 0.0
    q = 1.0 - win_rate
    f = win_rate - q / payoff_ratio
    return float(max(0.0, min(cap, f)))


def vol_target_scale(realized: float, target: float, cap: float = 1.5) -> float:
    """Scale exposure so portfolio vol approaches the target, capped."""
    if not np.isfinite(realized) or realized <= 0 or not np.isfinite(target) or target <= 0:
        return 0.0
    return float(min(cap, target / realized))


@dataclass(frozen=True)
class TradePlan:
    """A fully specified, human-reviewable delivery order plan."""

    symbol: str
    side: str            # BUY / SELL
    entry: float
    stop_loss: float
    target: float
    quantity: int
    notional: float
    risk_inr: float
    score: float
    reason: str


def position_size(
    price: float,
    stop_loss: float,
    risk_inr: float,
    capital: float,
    max_weight: float = 0.10,
) -> tuple[int, float, float]:
    """Size a long so that risk-to-stop is <= ``risk_inr`` and weight <= cap.

    Returns (quantity, notional, actual_risk_inr). Quantity is at least 1 only
    when the stop distance is valid and the resulting risk fits the budget.
    """
    if price <= 0 or stop_loss <= 0 or stop_loss >= price or risk_inr <= 0 or capital <= 0:
        return 0, 0.0, 0.0
    distance = price - stop_loss
    qty_by_risk = int(np.floor(risk_inr / distance))
    qty_by_weight = int(np.floor((capital * max_weight) / price))
    qty = max(0, min(qty_by_risk, qty_by_weight))
    notional = qty * price
    return qty, float(notional), float(qty * distance)


def trade_plan(
    symbol: str,
    price: float,
    atr: float,
    score: float,
    risk_inr: float,
    capital: float,
    max_weight: float = 0.10,
    stop_atr: float = 2.0,
    reward_atr: float = 4.0,
    reason: str = "factor_score",
) -> TradePlan | None:
    """Build a long-only delivery trade plan with a 2R/4R ATR structure.

    Uses 2 ATR stops and 4 ATR targets (1:2 reward:risk). If the plan cannot
    fit the risk budget or weight cap, returns None rather than forcing a trade.
    """
    if price <= 0 or not np.isfinite(atr) or atr <= 0:
        return None
    stop = price - stop_atr * atr
    target = price + reward_atr * atr
    qty, notional, actual_risk = position_size(price, stop, risk_inr, capital, max_weight)
    if qty <= 0:
        return None
    return TradePlan(
        symbol=symbol,
        side="BUY",
        entry=float(price),
        stop_loss=float(stop),
        target=float(target),
        quantity=qty,
        notional=float(notional),
        risk_inr=float(actual_risk),
        score=float(score),
        reason=reason,
    )
