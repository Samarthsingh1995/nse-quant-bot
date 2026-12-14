from __future__ import annotations

from typing import Optional

import pandas as pd

from .base import BaseStrategy, StrategyContext
from ..core.models import Signal, Side, Regime
from ..data.indicators import add_core_indicators


class TrendMomentumStrategy(BaseStrategy):
    name = "trend_momentum"

    def generate_signal(self, ctx: StrategyContext) -> Optional[Signal]:
        if ctx.regime not in {Regime.TRENDING_UP, Regime.TRENDING_DOWN, Regime.HIGH_VOLATILITY}:
            # Can still trade mild trends, but router will weight it; allow TRENDING_* primarily.
            pass
        df = ctx.df_15m if ctx.df_15m is not None and not ctx.df_15m.empty else ctx.df_5m
        if df is None or len(df) < 60:
            return None
        data = add_core_indicators(df)
        row = data.iloc[-1]
        prev = data.iloc[-2]
        bias = self.bias_from_higher_timeframe(ctx)

        adx_min = float(self.params.get("adx_min", 25))
        vol_mult = float(self.params.get("volume_surge_mult", 1.5))
        atr = float(row.get("atr_14", 0.0) or 0.0)
        if atr <= 0 or pd.isna(row.get("ema_21")):
            return None

        long_ok = (
            row["close"] > row["ema_21"] > row["ema_50"]
            and row.get("supertrend_dir", -1) == 1
            and row.get("adx", 0) >= adx_min
            and row.get("volume_surge", 0) >= vol_mult
            and row.get("rs_vs_benchmark", 0) > 0
            and bias >= 0
        )
        short_ok = (
            row["close"] < row["ema_21"] < row["ema_50"]
            and row.get("supertrend_dir", 1) == -1
            and row.get("adx", 0) >= adx_min
            and row.get("volume_surge", 0) >= vol_mult
            and row.get("rs_vs_benchmark", 0) < 0
            and bias <= 0
        )

        if long_ok and not short_ok:
            conf = min(1.0, 0.55 + (float(row.get("adx", 0)) - adx_min) / 100 + min(float(row.get("volume_surge", 1)) - 1, 2) * 0.05)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.BUY,
                strategy=self.name,
                confidence=float(max(0.0, min(1.0, conf))),
                entry_price=float(row["close"]),
                stop_loss=float(row["close"] - 1.5 * atr),
                take_profit=float(row["close"] + 2.5 * atr),
                regime=ctx.regime,
                reason="ema_stack+supertrend+adx+volume+rs",
            )
        if short_ok and not long_ok:
            conf = min(1.0, 0.55 + (float(row.get("adx", 0)) - adx_min) / 100 + min(float(row.get("volume_surge", 1)) - 1, 2) * 0.05)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.SELL,
                strategy=self.name,
                confidence=float(max(0.0, min(1.0, conf))),
                entry_price=float(row["close"]),
                stop_loss=float(row["close"] + 1.5 * atr),
                take_profit=float(row["close"] - 2.5 * atr),
                regime=ctx.regime,
                reason="ema_stack_down+supertrend+adx+volume+rs",
            )
        return None
