from __future__ import annotations

import pandas as pd

from ..core.models import Regime
from .indicators import add_core_indicators


class RegimeDetector:
    """Classifies market state using benchmark/index trend and volatility."""

    def __init__(self, adx_trend_min: float = 22.0, high_vol_atr_pct: float = 2.5) -> None:
        self.adx_trend_min = adx_trend_min
        self.high_vol_atr_pct = high_vol_atr_pct

    def classify_frame(self, df: pd.DataFrame) -> pd.Series:
        data = df if "adx" in df.columns and "atr_14" in df.columns else add_core_indicators(df)
        atr_pct = (data["atr_14"] / data["close"].replace(0, pd.NA)) * 100.0
        regime = pd.Series(Regime.RANGING.value, index=data.index)

        trending_up = (data["adx"] >= self.adx_trend_min) & (data["close"] > data["ema_50"]) & (data["ema_21"] > data["ema_50"])
        trending_down = (data["adx"] >= self.adx_trend_min) & (data["close"] < data["ema_50"]) & (data["ema_21"] < data["ema_50"])
        high_vol = atr_pct >= self.high_vol_atr_pct

        regime = regime.mask(trending_up, Regime.TRENDING_UP.value)
        regime = regime.mask(trending_down, Regime.TRENDING_DOWN.value)
        # Volatility override takes precedence (risk-off / noisy)
        regime = regime.mask(high_vol, Regime.HIGH_VOLATILITY.value)
        return regime

    def classify_latest(self, df: pd.DataFrame) -> Regime:
        if df is None or df.empty:
            return Regime.RANGING
        series = self.classify_frame(df)
        return Regime(str(series.iloc[-1]))
