"""Quality-growth trend strategy (long-only, delivery friendly).

The idea is the public, well-documented one: own businesses that compound
(steady trend quality), are in an uptrend (momentum + EMA stack), and are not
priced for perfection relative to their own volatility (ATR extension filter).

It is *not* a clone of any investor and it is not a guarantee. On 15-minute
bars the "momentum" is a swing proxy, not the academic 12-1 month factor; the
planner applies the cross-sectional factor ranking separately.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategyContext
from ..core.models import Signal, Side, Product
from ..data.indicators import add_core_indicators, atr as atr_series
from ..quant.factors import price_momentum, realized_vol, trend_quality


def _bars_per_year(df: pd.DataFrame) -> int:
    """Infer annualisation from bar spacing (NSE session is ~375 minutes)."""
    if "timestamp" not in df.columns or len(df) < 3:
        return 252
    ts = pd.to_datetime(df["timestamp"])
    med_min = ts.diff().dt.total_seconds().median() / 60.0
    if not np.isfinite(med_min) or med_min <= 0:
        return 252
    if med_min < 6 * 60:
        bars_per_day = max(1.0, 375.0 / med_min)
        return int(252 * bars_per_day)
    return 252


class QualityGrowthStrategy(BaseStrategy):
    name = "quality_growth"

    def generate_signal(self, ctx: StrategyContext) -> Optional[Signal]:
        df = ctx.df_15m if ctx.df_15m is not None and not ctx.df_15m.empty else ctx.df_5m
        if df is None or len(df) < 80:
            return None
        data = df
        if not {"ema_21", "ema_50", "atr_14"}.issubset(data.columns):
            data = add_core_indicators(df)
        row = data.iloc[-1]
        close = float(row["close"])
        atr = float(row.get("atr_14", 0.0) or 0.0)
        if close <= 0 or not np.isfinite(atr) or atr <= 0:
            return None

        lookback = int(self.params.get("momentum_lookback", 120))
        skip = int(self.params.get("momentum_skip", 4))
        min_trend_r2 = float(self.params.get("min_trend_r2", 0.35))
        min_rs = float(self.params.get("min_rs", -0.01))
        max_vol_pct = float(self.params.get("max_vol_pct", 45.0))
        max_extension_atr = float(self.params.get("max_extension_atr", 2.0))
        stop_mult = float(self.params.get("atr_stop_mult", 2.0))
        target_mult = float(self.params.get("atr_target_mult", 4.0))

        close_series = pd.to_numeric(data["close"], errors="coerce").dropna()
        momentum = price_momentum(close_series, lookback=min(lookback, len(close_series) - 2), skip=skip)
        r2 = trend_quality(close_series, window=min(160, len(close_series)))
        vol = realized_vol(close_series, window=min(60, len(close_series) - 1), bars_per_year=_bars_per_year(data))
        rs = float(row.get("rs_vs_benchmark", 0.0) or 0.0)
        ema21 = float(row.get("ema_21", close) or close)
        ema50 = float(row.get("ema_50", close) or close)

        if momentum <= 0 or r2 < min_trend_r2:
            return None
        if max_vol_pct > 0 and vol * 100.0 > max_vol_pct:
            return None
        if rs < min_rs:
            return None
        if not (close > ema50 and ema21 > ema50):
            return None
        # Do not chase a name that is already stretched far above its mean.
        if close > ema21 + max_extension_atr * atr:
            return None

        confidence = 0.52
        confidence += 0.16 * min(1.0, max(0.0, momentum / 0.12))
        confidence += 0.14 * min(1.0, max(0.0, r2))
        confidence += 0.10 * min(1.0, max(0.0, rs / 0.05))
        confidence = float(max(0.50, min(0.95, confidence)))

        stop = close - stop_mult * atr
        target = close + target_mult * atr
        return Signal(
            symbol=ctx.symbol,
            timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
            side=Side.BUY,
            strategy=self.name,
            confidence=confidence,
            entry_price=close,
            stop_loss=float(stop),
            take_profit=float(target),
            product=Product.CNC,
            regime=ctx.regime,
            reason=(
                f"qg mom={momentum:.3f} r2={r2:.2f} vol={vol*100:.1f}% "
                f"rs={rs:.3f} ext={(close-ema21)/atr:.2f}ATR"
            ),
            meta={"momentum": momentum, "trend_r2": r2, "realized_vol": vol, "rs": rs},
        )
