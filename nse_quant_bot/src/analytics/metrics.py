from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class MetricsResult:
    total_return_pct: float
    cagr_pct: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown_pct: float
    max_drawdown_duration_bars: int
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    avg_trade_net: float
    trades: int
    alpha_vs_benchmark_pct: float


def _max_drawdown(equity: pd.Series) -> tuple[float, int]:
    peak = equity.cummax()
    dd = (equity / peak - 1.0).fillna(0.0)
    max_dd = float(dd.min() * 100.0)
    # duration in bars
    duration = 0
    max_dur = 0
    for v in dd:
        if v < 0:
            duration += 1
            max_dur = max(max_dur, duration)
        else:
            duration = 0
    return max_dd, max_dur


def compute_metrics(equity_curve: pd.DataFrame, trades: pd.DataFrame, benchmark_equity: pd.Series | None = None, bars_per_year: int = 252 * 75) -> dict[str, Any]:
    if equity_curve is None or equity_curve.empty:
        return MetricsResult(0,0,0,0,0,0,0,0,0,0,0,0,0).__dict__
    eq = equity_curve["equity"].astype(float)
    rets = eq.pct_change().dropna()
    total_return_pct = float((eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0)
    n = max(len(eq), 2)
    years = max(n / bars_per_year, 1e-9)
    cagr_pct = float(((eq.iloc[-1] / max(eq.iloc[0], 1e-9)) ** (1 / years) - 1) * 100.0) if eq.iloc[0] > 0 else 0.0
    vol = float(rets.std(ddof=0)) if len(rets) else 0.0
    downside = rets[rets < 0]
    down_vol = float(downside.std(ddof=0)) if len(downside) else 0.0
    mean = float(rets.mean()) if len(rets) else 0.0
    sharpe = float((mean / vol) * np.sqrt(bars_per_year)) if vol > 0 else 0.0
    sortino = float((mean / down_vol) * np.sqrt(bars_per_year)) if down_vol > 0 else 0.0
    max_dd_pct, max_dd_dur = _max_drawdown(eq)
    calmar = float((cagr_pct / abs(max_dd_pct))) if max_dd_pct < 0 else 0.0

    if trades is None or trades.empty:
        win_rate = profit_factor = expectancy_r = avg_trade_net = 0.0
        trade_count = 0
    else:
        pnl = trades["net_pnl"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        win_rate = float((len(wins) / len(pnl)) * 100.0)
        gross_profit = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0
        if "r_multiple" in trades.columns and trades["r_multiple"].notna().any():
            expectancy_r = float(trades["r_multiple"].dropna().astype(float).mean())
        else:
            # fallback R from average loss
            avg_loss = float(abs(losses.mean())) if len(losses) else 0.0
            expectancy_r = float((pnl.mean() / avg_loss)) if avg_loss > 0 else 0.0
        avg_trade_net = float(pnl.mean())
        trade_count = int(len(pnl))

    alpha = 0.0
    if benchmark_equity is not None and len(benchmark_equity) == len(eq):
        b_ret = float((benchmark_equity.iloc[-1] / benchmark_equity.iloc[0] - 1.0) * 100.0)
        alpha = float(total_return_pct - b_ret)

    return MetricsResult(
        total_return_pct=round(total_return_pct, 4),
        cagr_pct=round(cagr_pct, 4),
        sharpe=round(sharpe, 4),
        sortino=round(sortino, 4),
        calmar=round(calmar, 4),
        max_drawdown_pct=round(max_dd_pct, 4),
        max_drawdown_duration_bars=max_dd_dur,
        win_rate_pct=round(win_rate, 4),
        profit_factor=round(profit_factor, 4) if np.isfinite(profit_factor) else 999.0,
        expectancy_r=round(expectancy_r, 4),
        avg_trade_net=round(avg_trade_net, 4),
        trades=trade_count,
        alpha_vs_benchmark_pct=round(alpha, 4),
    ).__dict__
