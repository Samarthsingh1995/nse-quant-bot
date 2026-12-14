from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SizingResult:
    quantity: int
    risk_amount: float
    stop_distance: float
    reason: str = ""


class PositionSizer:
    def __init__(
        self,
        risk_per_trade_pct: float = 1.0,
        max_position_equity_pct: float = 20.0,
        atr_period: int = 14,
        vol_target_pct: float = 1.5,
        kelly_fraction_cap: float = 0.5,
    ) -> None:
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_position_equity_pct = max_position_equity_pct
        self.atr_period = atr_period
        self.vol_target_pct = vol_target_pct
        self.kelly_fraction_cap = kelly_fraction_cap

    def size(
        self,
        equity: float,
        entry_price: float,
        stop_loss: float,
        atr: float | None = None,
        win_rate: float | None = None,
        reward_risk: float | None = None,
    ) -> SizingResult:
        if equity <= 0 or entry_price <= 0:
            return SizingResult(0, 0.0, 0.0, "invalid_equity_or_price")
        stop_distance = abs(entry_price - stop_loss)
        if stop_distance <= 0:
            # fallback to ATR
            if atr and atr > 0:
                stop_distance = 1.5 * atr
            else:
                return SizingResult(0, 0.0, 0.0, "invalid_stop_distance")

        risk_amount = equity * (self.risk_per_trade_pct / 100.0)

        # Volatility targeting (scale down when ATR% is high)
        if atr and atr > 0:
            atr_pct = (atr / entry_price) * 100.0
            if atr_pct > 0:
                vol_scale = min(1.0, self.vol_target_pct / atr_pct)
                risk_amount *= max(0.25, vol_scale)

        # Half-Kelly cap if edge stats provided
        if win_rate is not None and reward_risk is not None and reward_risk > 0:
            p = min(max(win_rate, 0.01), 0.99)
            b = reward_risk
            kelly = (p * b - (1 - p)) / b
            kelly = max(0.0, min(self.kelly_fraction_cap, kelly))
            if kelly > 0:
                risk_amount = min(risk_amount, equity * kelly)

        qty_risk = int(risk_amount // stop_distance)
        max_notional = equity * (self.max_position_equity_pct / 100.0)
        qty_cap = int(max_notional // entry_price)
        qty = max(0, min(qty_risk, qty_cap))
        if qty <= 0:
            return SizingResult(0, risk_amount, stop_distance, "size_rounded_to_zero")
        return SizingResult(qty, risk_amount, stop_distance, "ok")
