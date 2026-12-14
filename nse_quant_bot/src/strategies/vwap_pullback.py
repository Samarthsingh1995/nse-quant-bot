from __future__ import annotations

from typing import Optional

import pandas as pd

from .base import BaseStrategy, StrategyContext
from ..core.models import Signal, Side, Regime
from ..data.indicators import add_core_indicators


class VWAPPullbackStrategy(BaseStrategy):
    name = "vwap_pullback"

    def generate_signal(self, ctx: StrategyContext) -> Optional[Signal]:
        df = ctx.df_15m if ctx.df_15m is not None and not ctx.df_15m.empty else ctx.df_5m
        if df is None or len(df) < 30:
            return None
        data = add_core_indicators(df)
        row = data.iloc[-1]
        prev = data.iloc[-2]
        atr = float(row.get("atr_14", 0.0) or 0.0)
        if atr <= 0 or pd.isna(row.get("vwap")):
            return None

        pullback_pct = float(self.params.get("vwap_pullback_pct", 0.3)) / 100.0
        vol_contraction = float(self.params.get("volume_contraction", 0.8))
        vol_expansion = float(self.params.get("volume_expansion", 1.2))
        bias = self.bias_from_higher_timeframe(ctx)

        vwap_val = float(row["vwap"])
        close = float(row["close"])
        prev_close = float(prev["close"])
        vol_ratio = float(row.get("volume_surge", 1.0) or 1.0)
        prev_vol_ratio = float(prev.get("volume_surge", 1.0) or 1.0)

        # Long: uptrend bias, pulled back near VWAP (within pct), volume contracted on pullback then expands on bounce
        near_vwap = abs(close - vwap_val) / vwap_val <= pullback_pct * 3  # within 0.9% by default
        bounced_up = close > vwap_val and prev_close <= float(prev.get("vwap", prev_close))
        pullback_then_bounce = (prev_vol_ratio <= vol_contraction + 0.3) and (vol_ratio >= vol_expansion or close > prev_close)

        long_ok = bias >= 0 and near_vwap and (bounced_up or (close > vwap_val and pullback_then_bounce)) and float(row.get("ema_21", close)) >= float(row.get("ema_50", close))
        short_ok = bias <= 0 and abs(close - vwap_val) / vwap_val <= pullback_pct * 3 and (close < vwap_val and prev_close >= float(prev.get("vwap", prev_close))) and (prev_vol_ratio <= vol_contraction + 0.3) and float(row.get("ema_21", close)) <= float(row.get("ema_50", close))

        if long_ok and not short_ok:
            conf = 0.58 + min(0.2, vol_ratio * 0.05)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.BUY,
                strategy=self.name,
                confidence=float(max(0, min(1, conf))),
                entry_price=close,
                stop_loss=float(min(vwap_val - 0.5 * atr, close - 1.0 * atr)),
                take_profit=float(close + 2.0 * atr),
                regime=ctx.regime,
                reason="vwap_pullback_bounce_long",
            )
        if short_ok and not long_ok:
            conf = 0.58 + min(0.2, vol_ratio * 0.05)
            return Signal(
                symbol=ctx.symbol,
                timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                side=Side.SELL,
                strategy=self.name,
                confidence=float(max(0, min(1, conf))),
                entry_price=close,
                stop_loss=float(max(vwap_val + 0.5 * atr, close + 1.0 * atr)),
                take_profit=float(close - 2.0 * atr),
                regime=ctx.regime,
                reason="vwap_pullback_bounce_short",
            )
        return None
