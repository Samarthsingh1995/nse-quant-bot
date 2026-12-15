from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..core.models import Position, Signal, RejectReason, Side


@dataclass
class GuardDecision:
    allowed: bool
    reason: Optional[RejectReason] = None
    details: str = ""


class PortfolioGuard:
    def __init__(
        self,
        max_concurrent_positions: int = 5,
        max_sector_exposure_pct: float = 30.0,
        max_pairwise_correlation: float = 0.75,
        max_portfolio_heat_pct: float = 5.0,
        sector_map: dict[str, str] | None = None,
    ) -> None:
        self.max_concurrent_positions = max_concurrent_positions
        self.max_sector_exposure_pct = max_sector_exposure_pct
        self.max_pairwise_correlation = max_pairwise_correlation
        self.max_portfolio_heat_pct = max_portfolio_heat_pct
        self.sector_map = sector_map or {}

    def _sector(self, symbol: str) -> str:
        return self.sector_map.get(symbol, "UNKNOWN")

    def can_open(
        self,
        signal: Signal,
        positions: dict[str, Position],
        equity: float,
        proposed_risk_amount: float,
        price_history: dict[str, pd.Series] | None = None,
        proposed_notional: float | None = None,
    ) -> GuardDecision:
        # already in position for symbol
        if signal.symbol in positions:
            return GuardDecision(False, RejectReason.REJECTED_POSITION_LIMIT, "symbol_already_open")

        if len(positions) >= self.max_concurrent_positions:
            return GuardDecision(False, RejectReason.REJECTED_POSITION_LIMIT, "max_concurrent_positions")

        sector = self._sector(signal.symbol)
        sector_exposure = 0.0
        for pos in positions.values():
            if self._sector(pos.symbol) == sector:
                sector_exposure += abs(pos.quantity * (pos.last_price or pos.avg_entry_price))
        # Use the actual sized notional when the caller provides it. The old
        # fallback inferred notional from risk/stop-distance, which exploded for
        # tight ATR stops and rejected every trade at the sector cap.
        if proposed_notional is None:
            stop_distance = max(
                abs((signal.entry_price or 1.0) - (signal.stop_loss or (signal.entry_price or 1.0) * 0.99)),
                1e-6,
            )
            proposed_notional = abs((signal.entry_price or 0.0) * (proposed_risk_amount / stop_distance))
        total_sector = sector_exposure + abs(proposed_notional)
        if equity > 0 and (total_sector / equity) * 100.0 > self.max_sector_exposure_pct:
            return GuardDecision(False, RejectReason.REJECTED_SECTOR_CAP, f"sector={sector} exposure>{self.max_sector_exposure_pct}%")

        # portfolio heat
        open_risk = 0.0
        for pos in positions.values():
            if pos.stop_loss and pos.last_price:
                stop_dist = abs(pos.avg_entry_price - pos.stop_loss)
                open_risk += stop_dist * pos.quantity
        if equity > 0 and ((open_risk + proposed_risk_amount) / equity) * 100.0 > self.max_portfolio_heat_pct:
            return GuardDecision(False, RejectReason.REJECTED_PORTFOLIO_HEAT, "portfolio_heat_cap")

        # correlation cap vs existing positions
        if price_history and signal.symbol in price_history:
            s = price_history[signal.symbol].pct_change().dropna().tail(60)
            for pos in positions.values():
                other = price_history.get(pos.symbol)
                if other is None:
                    continue
                o = other.pct_change().dropna().tail(60)
                joined = pd.concat([s.rename("s"), o.rename("o")], axis=1).dropna()
                if len(joined) < 20:
                    continue
                corr = float(joined["s"].corr(joined["o"]))
                # block same-direction highly correlated exposure
                if corr > self.max_pairwise_correlation and pos.side == signal.side:
                    return GuardDecision(False, RejectReason.REJECTED_CORRELATION, f"corr({signal.symbol},{pos.symbol})={corr:.2f}")

        return GuardDecision(True, None, "ok")
