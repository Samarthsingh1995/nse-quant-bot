from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from ..core.models import Order, Fill, Position, Side, Product, TradeLog, Regime, OrderType
from .cost_model_in import IndiaCostModel
from .slippage_sim import SlippageSimulator


@dataclass
class Ledger:
    product: Product
    cash: float
    realized_pnl: float = 0.0
    fees_paid: float = 0.0


class PaperBroker:
    """Simulated exchange matching engine for MIS/CNC ledgers.

    Fills at next-bar open reference price plus slippage, but only if within
    the MPP limit price. (Simple and deterministic for backtests.)
    """

    def __init__(self, initial_capital: float, cost_model: IndiaCostModel | None = None, slippage: SlippageSimulator | None = None) -> None:
        self.cost_model = cost_model or IndiaCostModel()
        self.slippage = slippage or SlippageSimulator()
        # One capital pool. The second ledger starts at zero so equity is not
        # double-counted when both MIS and CNC products are used.
        self.ledgers = {
            Product.MIS: Ledger(Product.MIS, cash=initial_capital),
            Product.CNC: Ledger(Product.CNC, cash=0.0),
        }
        self.positions: dict[str, Position] = {}
        self.trade_logs: list[TradeLog] = []
        self.fills: list[Fill] = []

    def cash(self) -> float:
        """Total cash across product ledgers."""
        return float(sum(ledger.cash for ledger in self.ledgers.values()))

    def equity(self, mark_prices: dict[str, float] | None = None) -> float:
        """Mark-to-market equity.

        Cash already includes the cash paid/received for open positions, so we
        must add the *signed market value* of each position. Adding only
        unrealised P/L here would double-count the entry cost and make every
        new long look like an instant loss.
        """
        equity = self.cash()
        for pos in self.positions.values():
            px = (mark_prices or {}).get(pos.symbol, pos.last_price or pos.avg_entry_price)
            signed_value = px * pos.quantity if pos.side == Side.BUY else -px * pos.quantity
            equity += signed_value
        return float(equity)

    def try_fill_order(
        self,
        order: Order,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        bar_volume: float,
        atr: float,
        timestamp: datetime,
    ) -> Optional[Fill]:
        slip = self.slippage.apply(order.side, bar_open, atr, order.quantity, bar_volume)
        fill_price = slip.fill_price
        # MPP/limit protection: buy cannot exceed limit, sell cannot be below limit
        if order.side == Side.BUY and fill_price > order.limit_price:
            # try to fill at limit if market touched it
            if bar_low <= order.limit_price:
                fill_price = order.limit_price
            else:
                return None
        if order.side == Side.SELL and fill_price < order.limit_price:
            if bar_high >= order.limit_price:
                fill_price = order.limit_price
            else:
                return None

        costs = self.cost_model.estimate(order.side, fill_price, order.quantity, order.product)
        fill = Fill(
            fill_id=str(uuid.uuid4()),
            order_id=order.order_id,
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=round(fill_price, 4),
            timestamp=timestamp,
            product=order.product,
            slippage=round((fill_price - bar_open) if order.side == Side.BUY else (bar_open - fill_price), 4),
            fees=costs.total,
            strategy=order.strategy,
            meta={"cost_breakdown": costs.__dict__, "atr": atr},
        )
        self._apply_fill(fill, order)
        self.fills.append(fill)
        return fill

    def _apply_fill(self, fill: Fill, order: Order) -> None:
        ledger = self.ledgers[fill.product]
        ledger.fees_paid += fill.fees
        pos = self.positions.get(fill.symbol)

        if pos is None:
            # Open position
            sign = 1 if fill.side == Side.BUY else -1
            cash_delta = -sign * fill.price * fill.quantity - fill.fees
            ledger.cash += cash_delta
            self.positions[fill.symbol] = Position(
                symbol=fill.symbol,
                side=fill.side,
                quantity=fill.quantity,
                avg_entry_price=fill.price,
                entry_time=fill.timestamp,
                product=fill.product,
                stop_loss=order.meta.get("stop_loss"),
                take_profit=order.meta.get("take_profit"),
                strategy=fill.strategy,
                last_price=fill.price,
            )
            return

        # Same side -> average in (simple)
        if pos.side == fill.side:
            new_qty = pos.quantity + fill.quantity
            pos.avg_entry_price = ((pos.avg_entry_price * pos.quantity) + (fill.price * fill.quantity)) / new_qty
            pos.quantity = new_qty
            sign = 1 if fill.side == Side.BUY else -1
            ledger.cash += -sign * fill.price * fill.quantity - fill.fees
            return

        # Opposite side -> reduce/close (and optionally flip remainder)
        close_qty = min(pos.quantity, fill.quantity)
        rem_qty = fill.quantity - close_qty
        total_qty = max(fill.quantity, 1)
        close_fees = fill.fees * (close_qty / total_qty)
        rem_fees = fill.fees - close_fees
        if pos.side == Side.BUY:
            gross = (fill.price - pos.avg_entry_price) * close_qty
            # sell proceeds credited, close fees debited
            ledger.cash += fill.price * close_qty - close_fees
        else:
            gross = (pos.avg_entry_price - fill.price) * close_qty
            # buy cost debited, close fees debited
            ledger.cash += -fill.price * close_qty - close_fees
        net = gross - close_fees
        ledger.realized_pnl += net

        # Any quantity beyond the closed position opens a new opposite-side position.
        if rem_qty > 0:
            sign = 1 if fill.side == Side.BUY else -1
            ledger.cash += -sign * fill.price * rem_qty - rem_fees

        trade = TradeLog(
            trade_id=str(uuid.uuid4()),
            symbol=pos.symbol,
            side=pos.side,
            quantity=close_qty,
            entry_time=pos.entry_time,
            exit_time=fill.timestamp,
            entry_price=pos.avg_entry_price,
            exit_price=fill.price,
            gross_pnl=round(gross, 4),
            fees=round(close_fees, 4),
            net_pnl=round(net, 4),
            r_multiple=None,
            strategy=pos.strategy,
            product=pos.product,
            regime=None,
            ml_prob=None,
            exit_reason=order.reason or "EXIT",
            mae=pos.mae,
            mfe=pos.mfe,
            bars_held=pos.bars_held,
            meta={"entry_client_order_id": order.meta.get("entry_client_order_id")},
        )
        self.trade_logs.append(trade)

        remaining = pos.quantity - close_qty
        if remaining <= 0:
            del self.positions[fill.symbol]
            # if overfilled opposite direction (rare in this system), open remainder
            if fill.quantity > close_qty:
                rem = fill.quantity - close_qty
                self.positions[fill.symbol] = Position(
                    symbol=fill.symbol, side=fill.side, quantity=rem, avg_entry_price=fill.price,
                    entry_time=fill.timestamp, product=fill.product, strategy=fill.strategy, last_price=fill.price,
                )
        else:
            pos.quantity = remaining

    def flatten_position(self, symbol: str, price: float, timestamp: datetime, reason: str = "FLATTEN") -> Optional[TradeLog]:
        pos = self.positions.get(symbol)
        if not pos:
            return None
        # create synthetic opposing order/fill
        side = Side.SELL if pos.side == Side.BUY else Side.BUY
        order = Order(
            order_id=str(uuid.uuid4()), client_order_id=f"flatten:{symbol}:{timestamp.isoformat()}",
            symbol=symbol, side=side, quantity=pos.quantity, order_type=OrderType.MPP, limit_price=price,
            product=pos.product, status="NEW", created_at=timestamp, strategy=pos.strategy,
            signal_timestamp=timestamp, reason=reason,
            meta={"stop_loss": pos.stop_loss, "take_profit": pos.take_profit},
        )
        fill = self.try_fill_order(order, bar_open=price, bar_high=price, bar_low=price, bar_volume=10**9, atr=0.0, timestamp=timestamp)
        # Force fill if MPP blocked (flatten should be best-effort)
        if fill is None:
            costs = self.cost_model.estimate(side, price, pos.quantity, pos.product)
            fill = Fill(
                fill_id=str(uuid.uuid4()), order_id=order.order_id, client_order_id=order.client_order_id,
                symbol=symbol, side=side, quantity=pos.quantity, price=price, timestamp=timestamp,
                product=pos.product, slippage=0.0, fees=costs.total, strategy=pos.strategy, meta={"forced_flatten": True},
            )
            self._apply_fill(fill, order)
            self.fills.append(fill)
        return self.trade_logs[-1] if self.trade_logs else None
