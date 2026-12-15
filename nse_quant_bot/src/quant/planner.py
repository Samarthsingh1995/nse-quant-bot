"""Turn factor scores into reviewable delivery trade plans.

The planner is intentionally long-only and cash-only (CNC). It never sends an
order; it produces a plan with entry, stop, target, quantity and rupee risk so
a human (or the separately-gated executor) can review it first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from ..data.indicators import atr as atr_series
from .factors import TradePlan, build_scorecard, trade_plan
from .risk_math import expected_value, risk_of_ruin


def load_fundamentals(path: str | Path | None) -> pd.DataFrame:
    """Load an optional fundamentals CSV; return an empty frame if absent.

    Expected columns: ``symbol, pe, pb, dividend_yield, roe, roce,
    debt_to_equity, earnings_growth, sales_growth, interest_coverage,
    promoter_holding``. Partial files are fine.
    """
    if not path:
        return pd.DataFrame()
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(p)
    except Exception:
        return pd.DataFrame()
    if "symbol" not in df.columns:
        return pd.DataFrame()
    return df


def _align_fundamentals(fund: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    if fund.empty:
        return fund
    out = fund.copy()
    key_map = {s.upper(): s for s in symbols}
    key_map.update({s.replace(".NS", "").upper(): s for s in symbols})

    def normalise(value: object) -> str:
        raw = str(value).strip().upper()
        if raw in key_map:
            return key_map[raw]
        if f"{raw}.NS" in key_map:
            return key_map[f"{raw}.NS"]
        return str(value)

    out["symbol"] = out["symbol"].map(normalise)
    return out


def plan_trades(
    data_by_symbol: Mapping[str, pd.DataFrame],
    fundamentals: pd.DataFrame | None = None,
    capital: float = 500000.0,
    risk_inr: float = 5000.0,
    top_n: int = 10,
    min_score: float = 0.55,
    max_weight: float = 0.10,
    stop_atr: float = 2.0,
    reward_atr: float = 4.0,
    weights: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(scorecard, plans)`` as DataFrames.

    ``plans`` is empty when no symbol passes the score/ATR/risk filters. A
    missing plan is a valid outcome: the system should rather do nothing than
    force a trade that violates the risk budget.
    """
    fund = _align_fundamentals(fundamentals, list(data_by_symbol)) if fundamentals is not None else None
    scorecard = build_scorecard(data_by_symbol, fundamentals=fund, weights=weights)
    if scorecard.empty:
        return scorecard, pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, score_row in scorecard.iterrows():
        symbol = str(score_row["symbol"])
        frame = data_by_symbol.get(symbol)
        if frame is None or frame.empty or "close" not in frame.columns:
            continue
        df = frame.copy()
        df = df.sort_values("timestamp").reset_index(drop=True) if "timestamp" in df.columns else df.reset_index(drop=True)
        price = float(pd.to_numeric(df["close"], errors="coerce").dropna().iloc[-1])
        if price <= 0 or len(df) < 30:
            continue
        if not {"high", "low", "close"}.issubset(df.columns):
            continue
        atr_value = float(atr_series(df, 14).iloc[-1])
        if not np.isfinite(atr_value) or atr_value <= 0:
            continue
        plan: TradePlan | None = trade_plan(
            symbol=symbol,
            price=price,
            atr=atr_value,
            score=float(score_row["score"]),
            risk_inr=risk_inr,
            capital=capital,
            max_weight=max_weight,
            stop_atr=stop_atr,
            reward_atr=reward_atr,
            reason=f"factor_rank_{int(score_row['rank'])}",
        )
        if plan is None:
            continue
        rows.append({
            "symbol": plan.symbol,
            "score": round(plan.score, 4),
            "rank": int(score_row["rank"]),
            "price": round(plan.entry, 2),
            "atr": round(atr_value, 2),
            "atr_pct": round(atr_value / price * 100.0, 2),
            "stop_loss": round(plan.stop_loss, 2),
            "target": round(plan.target, 2),
            "quantity": plan.quantity,
            "notional": round(plan.notional, 2),
            "risk_inr": round(plan.risk_inr, 2),
            "risk_pct_of_capital": round(plan.risk_inr / capital * 100.0, 3) if capital else 0.0,
            "reward_risk": round((plan.target - plan.entry) / max(plan.entry - plan.stop_loss, 1e-9), 2),
            "reason": plan.reason,
            "momentum": round(float(score_row.get("momentum", 0.0)), 4),
            "trend_quality": round(float(score_row.get("trend_quality", 0.0)), 4),
            "low_vol": round(float(score_row.get("low_vol", 0.0)), 4),
            "has_fundamentals": bool(score_row.get("has_fundamentals", False)),
        })

    plans = pd.DataFrame(rows)
    if plans.empty:
        return scorecard, plans
    plans = plans[plans["score"] >= float(min_score)]
    plans = plans.sort_values(["score", "rank"], ascending=[False, True]).head(max(1, int(top_n))).reset_index(drop=True)
    return scorecard, plans


def summarize_plan_risk(
    plans: pd.DataFrame,
    capital: float,
    assumed_win_rate: float = 0.45,
    payoff_ratio: float = 2.0,
    ruin_dd: float = 0.20,
    target_gain: float = 0.20,
    n_sims: int = 3000,
) -> dict[str, float | int]:
    """Summarise the rupee risk of the current plan book.

    The win-rate/payoff assumptions are *explicit inputs*, not fitted promises.
    Change them to match your own validated out-of-sample results.
    """
    if plans is None or plans.empty:
        return {
            "planned_trades": 0, "total_risk_inr": 0.0, "max_single_risk_inr": 0.0,
            "avg_risk_inr": 0.0, "expected_value_per_trade_inr": 0.0,
            "assumed_win_rate": assumed_win_rate, "payoff_ratio": payoff_ratio,
            "p_ruin_20pct_before_20pct_gain": 0.0,
        }
    risk = pd.to_numeric(plans["risk_inr"], errors="coerce").fillna(0.0)
    avg_risk = float(risk.mean()) if len(risk) else 0.0
    risk_fraction = avg_risk / capital if capital > 0 else 0.0
    ev = expected_value(assumed_win_rate, payoff_ratio * avg_risk, avg_risk)
    ruin = risk_of_ruin(
        win_rate=assumed_win_rate,
        payoff_ratio=payoff_ratio,
        risk_fraction=risk_fraction,
        ruin_dd=ruin_dd,
        target_gain=target_gain,
        n_sims=n_sims,
    )
    return {
        "planned_trades": int(len(plans)),
        "total_risk_inr": round(float(risk.sum()), 2),
        "max_single_risk_inr": round(float(risk.max()), 2),
        "avg_risk_inr": round(avg_risk, 2),
        "expected_value_per_trade_inr": round(ev, 2),
        "assumed_win_rate": assumed_win_rate,
        "payoff_ratio": payoff_ratio,
        "p_ruin_20pct_before_20pct_gain": round(ruin.p_ruin, 4),
    }
