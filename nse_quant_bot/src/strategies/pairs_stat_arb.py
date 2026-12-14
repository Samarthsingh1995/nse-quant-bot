from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .base import BaseStrategy, StrategyContext
from ..core.models import Signal, Side, Regime


def _hedge_ratio(y: pd.Series, x: pd.Series) -> float:
    # OLS beta with intercept: y = a + b*x
    x = x.astype(float)
    y = y.astype(float)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0 or np.isnan(denom):
        return 1.0
    b = ((x - x_mean) * (y - y_mean)).sum() / denom
    return float(b)


class PairsStatArbStrategy(BaseStrategy):
    """Generates pair spread z-score signals.

    Expects ctx.df_15m/df_5m to contain both symbols merged as columns:
    close_y, close_x (set by ensemble/backtester for pairs). For single-symbol
    contexts this strategy returns None.
    """

    name = "pairs_stat_arb"

    def generate_signal(self, ctx: StrategyContext) -> Optional[Signal]:
        df = ctx.df_15m if ctx.df_15m is not None and not ctx.df_15m.empty else ctx.df_5m
        if df is None or len(df) < int(self.params.get("lookback", 60)) + 5:
            return None
        if not {"close_y", "close_x"}.issubset(df.columns):
            return None
        lookback = int(self.params.get("lookback", 60))
        entry_z = float(self.params.get("entry_z", 2.0))
        exit_z = float(self.params.get("exit_z", 0.5))
        window = df.tail(lookback)
        beta = _hedge_ratio(window["close_y"], window["close_x"])
        spread = df["close_y"] - beta * df["close_x"]
        mean = spread.rolling(lookback).mean()
        std = spread.rolling(lookback).std(ddof=0).replace(0, np.nan)
        z = (spread - mean) / std
        z_last = float(z.iloc[-1]) if not pd.isna(z.iloc[-1]) else 0.0

        # Trade the dependent leg (symbol) and report hedge in meta.
        atr = float(df["atr_14"].iloc[-1]) if "atr_14" in df.columns and not pd.isna(df["atr_14"].iloc[-1]) else float(df["close_y"].iloc[-1]) * 0.01
        ts = pd.to_datetime(df["timestamp"].iloc[-1]).to_pydatetime() if "timestamp" in df.columns else pd.Timestamp.utcnow().to_pydatetime()
        price = float(df["close_y"].iloc[-1])

        if z_last >= entry_z:
            # Spread rich: short Y, long X. Emit signal for Y.
            return Signal(
                symbol=ctx.symbol,
                timestamp=ts,
                side=Side.SELL,
                strategy=self.name,
                confidence=float(min(1.0, 0.55 + abs(z_last) * 0.1)),
                entry_price=price,
                stop_loss=price + 1.5 * atr,
                take_profit=price - 1.5 * atr,
                regime=ctx.regime,
                reason=f"pair_spread_zscore_short_y z={z_last:.2f}",
                meta={"zscore": z_last, "hedge_ratio": beta, "pair_role": "Y", "exit_z": exit_z},
            )
        if z_last <= -entry_z:
            return Signal(
                symbol=ctx.symbol,
                timestamp=ts,
                side=Side.BUY,
                strategy=self.name,
                confidence=float(min(1.0, 0.55 + abs(z_last) * 0.1)),
                entry_price=price,
                stop_loss=price - 1.5 * atr,
                take_profit=price + 1.5 * atr,
                regime=ctx.regime,
                reason=f"pair_spread_zscore_long_y z={z_last:.2f}",
                meta={"zscore": z_last, "hedge_ratio": beta, "pair_role": "Y", "exit_z": exit_z},
            )
        return None
