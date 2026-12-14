from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..core.models import Position, Side


@dataclass
class ExitDecision:
    should_exit: bool
    reason: str = ""
    exit_price: float | None = None


class ExitManager:
    def __init__(
        self,
        breakeven_r: float = 1.0,
        trailing_atr_mult: float = 2.0,
        time_stop_bars: int = 12,
    ) -> None:
        self.breakeven_r = breakeven_r
        self.trailing_atr_mult = trailing_atr_mult
        self.time_stop_bars = time_stop_bars

    def update_position(self, pos: Position, bar_high: float, bar_low: float, bar_close: float, atr: float) -> None:
        pos.last_price = bar_close
        pos.bars_held += 1
        # MAE/MFE in INR
        if pos.side == Side.BUY:
            favorable = (bar_high - pos.avg_entry_price) * pos.quantity
            adverse = (pos.avg_entry_price - bar_low) * pos.quantity
        else:
            favorable = (pos.avg_entry_price - bar_low) * pos.quantity
            adverse = (bar_high - pos.avg_entry_price) * pos.quantity
        pos.mfe = max(pos.mfe, favorable)
        pos.mae = max(pos.mae, adverse)
        pos.unrealized_pnl = self._unrealized(pos, bar_close)

        # Breakeven lock at +1R
        r_dist = abs(pos.avg_entry_price - (pos.stop_loss or pos.avg_entry_price))
        if r_dist > 0 and not pos.breakeven_locked:
            if pos.side == Side.BUY and bar_high >= pos.avg_entry_price + self.breakeven_r * r_dist:
                pos.stop_loss = max(pos.stop_loss or -float("inf"), pos.avg_entry_price)
                pos.breakeven_locked = True
            if pos.side == Side.SELL and bar_low <= pos.avg_entry_price - self.breakeven_r * r_dist:
                pos.stop_loss = min(pos.stop_loss or float("inf"), pos.avg_entry_price)
                pos.breakeven_locked = True

        # ATR trailing / chandelier-style
        if atr and atr > 0:
            if pos.side == Side.BUY:
                trail = bar_close - self.trailing_atr_mult * atr
                pos.trailing_stop = max(pos.trailing_stop or -float("inf"), trail)
                # Never loosen above hard stop semantics for long; use tighter of explicit stop? no, trail should protect
                if pos.stop_loss is not None:
                    pos.stop_loss = max(pos.stop_loss, pos.trailing_stop)
                else:
                    pos.stop_loss = pos.trailing_stop
            else:
                trail = bar_close + self.trailing_atr_mult * atr
                pos.trailing_stop = min(pos.trailing_stop or float("inf"), trail)
                if pos.stop_loss is not None:
                    pos.stop_loss = min(pos.stop_loss, pos.trailing_stop)
                else:
                    pos.stop_loss = pos.trailing_stop

    def check_exit(self, pos: Position, bar_high: float, bar_low: float, bar_close: float, now: datetime | None = None) -> ExitDecision:
        # Stop / target checks with conservative intrabar assumption: stop before target
        if pos.side == Side.BUY:
            hit_stop = pos.stop_loss is not None and bar_low <= pos.stop_loss
            hit_tp = pos.take_profit is not None and bar_high >= pos.take_profit
        else:
            hit_stop = pos.stop_loss is not None and bar_high >= pos.stop_loss
            hit_tp = pos.take_profit is not None and bar_low <= pos.take_profit

        if hit_stop and hit_tp:
            return ExitDecision(True, "STOP_LOSS_AND_TP_SAME_BAR_STOP_FIRST", float(pos.stop_loss))
        if hit_stop:
            return ExitDecision(True, "STOP_LOSS_OR_TRAIL", float(pos.stop_loss))
        if hit_tp:
            return ExitDecision(True, "TAKE_PROFIT", float(pos.take_profit))

        if self.time_stop_bars > 0 and pos.bars_held >= self.time_stop_bars:
            # Exit stagnant/aged trades
            return ExitDecision(True, "TIME_STOP", float(bar_close))
        return ExitDecision(False, "")

    def _unrealized(self, pos: Position, price: float) -> float:
        if pos.side == Side.BUY:
            return (price - pos.avg_entry_price) * pos.quantity
        return (pos.avg_entry_price - price) * pos.quantity
