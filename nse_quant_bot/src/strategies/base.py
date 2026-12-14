from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..core.models import Signal, Regime


@dataclass
class StrategyContext:
    symbol: str
    regime: Regime
    df_5m: pd.DataFrame
    df_15m: Optional[pd.DataFrame] = None
    df_1h: Optional[pd.DataFrame] = None
    df_1d: Optional[pd.DataFrame] = None
    benchmark_df_1d: Optional[pd.DataFrame] = None


class BaseStrategy(ABC):
    name: str = "base"

    def __init__(self, params: dict | None = None) -> None:
        self.params = params or {}

    @abstractmethod
    def generate_signal(self, ctx: StrategyContext) -> Optional[Signal]:
        """Return a Signal for the latest completed bar in ctx.df_5m/df_15m or None."""

    def bias_from_higher_timeframe(self, ctx: StrategyContext) -> int:
        """+1 bullish, -1 bearish, 0 neutral based on 1h/1d context."""
        bias = 0
        if ctx.df_1d is not None and len(ctx.df_1d) >= 50:
            d = ctx.df_1d
            c = d["close"].iloc[-1]
            ema50 = d["close"].ewm(span=50, adjust=False).mean().iloc[-1]
            bias += 1 if c >= ema50 else -1
        if ctx.df_1h is not None and len(ctx.df_1h) >= 21:
            h = ctx.df_1h
            ema21 = h["close"].ewm(span=21, adjust=False).mean().iloc[-1]
            bias += 1 if h["close"].iloc[-1] >= ema21 else -1
        if bias > 0:
            return 1
        if bias < 0:
            return -1
        return 0

    def _latest(self, df: pd.DataFrame):
        if df is None or df.empty:
            return None
        return df.iloc[-1]
