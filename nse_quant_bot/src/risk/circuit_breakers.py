from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from ..core.models import DailyState, RejectReason, ProfitStopMode


@dataclass
class BreakerDecision:
    allow_new_entries: bool
    force_flatten: bool
    tighten_trailing: bool
    reason: Optional[RejectReason] = None


class CircuitBreakers:
    def __init__(
        self,
        daily_profit_target_pct: float = 2.0,
        daily_max_loss_pct: float = 1.5,
        max_consecutive_losses: int = 3,
        profit_stop_mode: ProfitStopMode = ProfitStopMode.FLATTEN_AND_HALT,
    ) -> None:
        self.daily_profit_target_pct = daily_profit_target_pct
        self.daily_max_loss_pct = daily_max_loss_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.profit_stop_mode = profit_stop_mode
        self.panic = False

    def trigger_panic(self) -> None:
        self.panic = True

    def reset_panic(self) -> None:
        self.panic = False

    def evaluate(self, state: DailyState, equity_now: float) -> BreakerDecision:
        if self.panic:
            return BreakerDecision(False, True, False, RejectReason.HALTED_PANIC_KILL_SWITCH)
        if state.halted and state.halt_reason:
            # If halted for profit target and mode is BLOCK_NEW_AND_TRAIL, keep no-new but don't force flatten
            if state.halt_reason == RejectReason.HALTED_DAILY_PROFIT_TARGET and self.profit_stop_mode == ProfitStopMode.BLOCK_NEW_AND_TRAIL:
                return BreakerDecision(False, False, True, state.halt_reason)
            return BreakerDecision(False, state.halt_reason in {RejectReason.HALTED_DAILY_MAX_LOSS, RejectReason.HALTED_PANIC_KILL_SWITCH}, False, state.halt_reason)

        start = state.session_start_equity
        if start <= 0:
            return BreakerDecision(True, False, False, None)
        pnl_pct = ((equity_now - start) / start) * 100.0
        loss_pct = -pnl_pct

        if pnl_pct >= self.daily_profit_target_pct:
            state.halted = True
            state.profit_target_hit = True
            state.halt_reason = RejectReason.HALTED_DAILY_PROFIT_TARGET
            if self.profit_stop_mode == ProfitStopMode.FLATTEN_AND_HALT:
                return BreakerDecision(False, True, False, RejectReason.HALTED_DAILY_PROFIT_TARGET)
            return BreakerDecision(False, False, True, RejectReason.HALTED_DAILY_PROFIT_TARGET)

        if loss_pct >= self.daily_max_loss_pct:
            state.halted = True
            state.max_loss_hit = True
            state.halt_reason = RejectReason.HALTED_DAILY_MAX_LOSS
            return BreakerDecision(False, True, False, RejectReason.HALTED_DAILY_MAX_LOSS)

        if state.consecutive_losses >= self.max_consecutive_losses:
            state.halted = True
            state.halt_reason = RejectReason.HALTED_CONSECUTIVE_LOSSES
            return BreakerDecision(False, False, False, RejectReason.HALTED_CONSECUTIVE_LOSSES)

        return BreakerDecision(True, False, False, None)
