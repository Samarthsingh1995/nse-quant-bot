from __future__ import annotations

from typing import Optional

import pandas as pd

from .base import BaseStrategy, StrategyContext
from ..core.models import Signal, Side, Regime
from ..data.indicators import add_core_indicators


class MeanReversionStrategy(BaseStrategy):
    name = "mean_reversion"

    def generate_signal(self, ctx: StrategyContext) -> Optional[Signal]:
        # Active only in RANGING regime (hard gate)
        if ctx.regime != Regime.RANGING:
            return None
        df = ctx.df_15m if ctx.df_15m is not None and not ctx.df_15m.empty else ctx.df_5m
        if df is None or len(df) < 40:
            return None
        data = add_core_indicators(df)
        row = data.iloc[-1]
        atr = float(row.get("atr_14", 0.0) or 0.0)
        if atr <= 0:
            return None

        rsi_oversold = float(self.params.get("rsi_oversold", 30))
        rsi_overbought = float(self.params.get("rsi_overbought", 70))
        z_entry = float(self.params.get("zscore_entry", 2.0))

        long_ok = (
            float(row.get("close")) <= float(row.get("bb_lower", float("inf")))
            and float(row.get("rsi_14", 50)) <= rsi_oversold
            and float(row.get("zscore_20", 0)) <= -z_entry
        )
        short_ok = (
            float(row.get("close")) >= float(row.get("bb_upper", float("-inf")))
            and float(row.get("rsi_14", 50)) >= rsi_overbought
            and float(row.get("zscore_20", 0)) >= z_entry
        )

        if long_ok and not short_ok:
            conf = min(1.0, 0.55 + abs(float(row.get("zscore_20", 0))) * 0.08 + (rsi_oversold - float(row.get("rsi_14", rsi_oversold))) * 0.005)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.BUY,
                strategy=self.name,
                confidence=float(max(0.0, min(1.0, conf))),
                entry_price=float(row["close"]),
                stop_loss=float(row["close"] - 1.2 * atr),
                take_profit=float(row.get("bb_mid", row["close"] + 1.2 * atr)),
                regime=ctx.regime,
                reason="bb_lower+rsi_oversold+zscore_reversion",
            )
        if short_ok and not long_ok:
            conf = min(1.0, 0.55 + abs(float(row.get("zscore_20", 0))) * 0.08 + (float(row.get("rsi_14", rsi_overbought)) - rsi_overbought) * 0.005)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.SELL,
                strategy=self.name,
                confidence=float(max(0.0, min(1.0, conf))),
                entry_price=float(row["close"]),
                stop_loss=float(row["close"] + 1.2 * atr),
                take_profit=float(row.get("bb_mid", row["close"] - 1.2 * atr)),
                regime=ctx.regime,
                reason="bb_upper+rsi_overbought+zscore_reversion",
            )
        return None
