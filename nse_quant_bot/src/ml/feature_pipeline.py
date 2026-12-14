from __future__ import annotations

import pandas as pd
import numpy as np

from ..data.indicators import add_core_indicators


class FeaturePipeline:
    """Builds leak-safe features. All features are lagged/derived from past bars only."""

    def __init__(self, horizons: list[int] | None = None) -> None:
        self.horizons = horizons or [1, 3, 5]

    def build(self, df: pd.DataFrame, regime: pd.Series | None = None) -> pd.DataFrame:
        data = add_core_indicators(df).copy()
        close = data["close"].astype(float)

        # Returns (lagged)
        for h in self.horizons:
            data[f"ret_{h}"] = close.pct_change(h).shift(1)
        data["volatility_10"] = close.pct_change().rolling(10).std(ddof=0).shift(1)
        data["atr_pct"] = (data["atr_14"] / close.replace(0, np.nan)).shift(1)
        data["ema_gap_9_21"] = ((data["ema_9"] - data["ema_21"]) / close.replace(0, np.nan)).shift(1)
        data["ema_gap_21_50"] = ((data["ema_21"] - data["ema_50"]) / close.replace(0, np.nan)).shift(1)
        data["rsi_14_lag"] = data["rsi_14"].shift(1)
        data["adx_lag"] = data["adx"].shift(1)
        data["bb_pct_b_lag"] = data["bb_pct_b"].shift(1)
        data["zscore_20_lag"] = data["zscore_20"].shift(1)
        data["volume_surge_lag"] = data["volume_surge"].shift(1)
        data["vwap_dist_pct"] = ((close - data["vwap"]) / data["vwap"].replace(0, np.nan)).shift(1)
        data["supertrend_dir_lag"] = data["supertrend_dir"].shift(1)
        data["rs_vs_benchmark_lag"] = data.get("rs_vs_benchmark", pd.Series(0.0, index=data.index)).shift(1)

        # Time of day
        ts = pd.to_datetime(data["timestamp"])
        minutes = ts.dt.hour * 60 + ts.dt.minute
        data["tod_sin"] = np.sin(2 * np.pi * minutes / (24 * 60))
        data["tod_cos"] = np.cos(2 * np.pi * minutes / (24 * 60))
        # pandas 2.x uses dayofweek; 3.x uses day_of_week
        dow = ts.dt.day_of_week if hasattr(ts.dt, "day_of_week") else ts.dt.dayofweek
        data["day_of_week"] = dow.astype(float)

        if regime is not None:
            reg = regime.reindex(data.index).ffill().bfill()
        else:
            reg = pd.Series("RANGING", index=data.index)
        # one-hot regime (no leakage - based on prior known regime series)
        for name in ["TRENDING_UP", "TRENDING_DOWN", "RANGING", "HIGH_VOLATILITY"]:
            data[f"regime_{name}"] = (reg.astype(str) == name).astype(float)

        data = data.replace([np.inf, -np.inf], np.nan)
        return data

    @property
    def feature_columns(self) -> list[str]:
        cols = [
            "ret_1", "ret_3", "ret_5", "volatility_10", "atr_pct",
            "ema_gap_9_21", "ema_gap_21_50", "rsi_14_lag", "adx_lag",
            "bb_pct_b_lag", "zscore_20_lag", "volume_surge_lag", "vwap_dist_pct",
            "supertrend_dir_lag", "rs_vs_benchmark_lag", "tod_sin", "tod_cos", "day_of_week",
            "regime_TRENDING_UP", "regime_TRENDING_DOWN", "regime_RANGING", "regime_HIGH_VOLATILITY",
        ]
        return cols
