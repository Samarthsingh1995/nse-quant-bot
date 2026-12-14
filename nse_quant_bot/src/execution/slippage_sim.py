from __future__ import annotations

from dataclasses import dataclass

from ..core.models import Side


@dataclass
class SlippageResult:
    fill_price: float
    slippage_value: float
    slippage_pct: float


class SlippageSimulator:
    def __init__(self, atr_pct_impact: float = 0.10, volume_impact_pct: float = 0.05, max_slippage_pct: float = 0.75) -> None:
        self.atr_pct_impact = atr_pct_impact
        self.volume_impact_pct = volume_impact_pct
        self.max_slippage_pct = max_slippage_pct

    def estimate_pct(self, atr: float, price: float, order_qty: int, bar_volume: float) -> float:
        atr_component = (atr / price) * 100.0 * self.atr_pct_impact if price > 0 else 0.0
        participation = (order_qty / bar_volume) if bar_volume > 0 else 1.0
        vol_component = participation * 100.0 * self.volume_impact_pct
        pct = min(self.max_slippage_pct, max(0.0, atr_component + vol_component))
        return pct

    def apply(self, side: Side, reference_price: float, atr: float, order_qty: int, bar_volume: float) -> SlippageResult:
        pct = self.estimate_pct(atr, reference_price, order_qty, bar_volume)
        slip = reference_price * (pct / 100.0)
        if side == Side.BUY:
            fill = reference_price + slip
        else:
            fill = max(0.01, reference_price - slip)
        return SlippageResult(fill_price=round(fill, 4), slippage_value=round(slip, 4), slippage_pct=round(pct, 6))
