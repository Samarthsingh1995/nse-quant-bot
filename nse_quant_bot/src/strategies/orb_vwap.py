from __future__ import annotations

from typing import Optional

import pandas as pd

from .base import BaseStrategy, StrategyContext
from ..core.models import Signal, Side, Regime
from ..data.indicators import add_core_indicators


class ORBVWAPStrategy(BaseStrategy):
    name = "orb_vwap"

    def generate_signal(self, ctx: StrategyContext) -> Optional[Signal]:
        df = ctx.df_15m if ctx.df_15m is not None and not ctx.df_15m.empty else ctx.df_5m
        if df is None or len(df) < 30:
            return None
        data = add_core_indicators(df).copy()
        data["timestamp"] = pd.to_datetime(data["timestamp"])
        data["date"] = data["timestamp"].dt.date
        day = data["date"].iloc[-1]
        day_df = data[data["date"] == day].copy()
        if len(day_df) < 3:
            return None

        opening_minutes = int(self.params.get("opening_range_minutes", 30))
        # Determine bars in opening range (assumes 15m bars => first 2 bars for 30m; or 5m => 6 bars)
        # Use timestamp-based: first opening_minutes from 09:15
        start_ts = day_df["timestamp"].iloc[0]
        cutoff = start_ts + pd.Timedelta(minutes=opening_minutes)
        or_df = day_df[day_df["timestamp"] < cutoff]
        if or_df.empty:
            or_df = day_df.iloc[:2]
        or_high = float(or_df["high"].max())
        or_low = float(or_df["low"].min())
        row = day_df.iloc[-1]
        prev = day_df.iloc[-2] if len(day_df) > 1 else row

        atr = float(row.get("atr_14", 0.0) or 0.0)
        atr_prev = float(prev.get("atr_14", atr) or atr)
        atr_expansion_mult = float(self.params.get("atr_expansion_mult", 1.0))
        atr_expanding = atr >= atr_prev * atr_expansion_mult
        if atr <= 0:
            return None

        # Only trade after opening range is formed
        if pd.to_datetime(row["timestamp"]) < cutoff:
            return None

        vwap_val = float(row.get("vwap", row["close"]))
        broke_above = float(prev["close"]) <= or_high and float(row["close"]) > or_high
        broke_below = float(prev["close"]) >= or_low and float(row["close"]) < or_low

        if broke_above and float(row["close"]) >= vwap_val and atr_expanding:
            conf = 0.6 + min(0.25, (float(row["close"]) - or_high) / max(atr, 1e-6) * 0.05)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.BUY,
                strategy=self.name,
                confidence=float(max(0, min(1, conf))),
                entry_price=float(row["close"]),
                stop_loss=float(max(or_low, row["close"] - 1.2 * atr)),
                take_profit=float(row["close"] + 2.0 * atr),
                regime=ctx.regime,
                reason=f"ORB_breakout_above+vwap+atr_expansion orh={or_high:.2f}",
                meta={"or_high": or_high, "or_low": or_low},
            )
        if broke_below and float(row["close"]) <= vwap_val and atr_expanding:
            conf = 0.6 + min(0.25, (or_low - float(row["close"])) / max(atr, 1e-6) * 0.05)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.SELL,
                strategy=self.name,
                confidence=float(max(0, min(1, conf))),
                entry_price=float(row["close"]),
                stop_loss=float(min(or_high, row["close"] + 1.2 * atr)),
                take_profit=float(row["close"] - 2.0 * atr),
                regime=ctx.regime,
                reason=f"ORB_breakdown_below+vwap+atr_expansion orl={or_low:.2f}",
                meta={"or_high": or_high, "or_low": or_low},
            )
        return None
