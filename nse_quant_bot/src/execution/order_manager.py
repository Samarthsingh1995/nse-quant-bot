from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from ..core.models import Order, OrderType, OrderStatus, Product, Side, RejectReason, Signal


class RateLimitExceeded(Exception):
    pass


@dataclass
class RateLimiterState:
    second_epoch: int = 0
    count: int = 0


class OrderManager:
    """Idempotent order creation with SEBI-style local throttle and MPP pricing."""

    def __init__(self, max_orders_per_second: int = 9, mpp_buffer_pct: float = 0.25) -> None:
        self.max_orders_per_second = max_orders_per_second
        self.mpp_buffer_pct = mpp_buffer_pct
        self._seen_client_ids: set[str] = set()
        self._orders: dict[str, Order] = {}
        self._rate = RateLimiterState()

    def _check_rate_limit(self, now: Optional[datetime] = None) -> None:
        epoch = int(time.time()) if now is None else int(now.timestamp())
        if self._rate.second_epoch != epoch:
            self._rate.second_epoch = epoch
            self._rate.count = 0
        if self._rate.count >= self.max_orders_per_second:
            raise RateLimitExceeded(f"Rate limit exceeded: {self.max_orders_per_second}/sec")
        self._rate.count += 1

    def _mpp_limit_price(self, side: Side, reference_price: float) -> float:
        buf = reference_price * (self.mpp_buffer_pct / 100.0)
        if side == Side.BUY:
            return round(reference_price + buf, 4)
        return round(max(0.01, reference_price - buf), 4)

    def create_order_from_signal(
        self,
        signal: Signal,
        quantity: int,
        reference_price: float,
        product: Product = Product.MIS,
        now: Optional[datetime] = None,
        tag: str = "NQBOT",
    ) -> Order:
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        self._check_rate_limit(now)

        client_order_id = self.make_client_order_id(signal)
        if client_order_id in self._seen_client_ids:
            existing_id = self._client_id_to_order_id(client_order_id)
            return self._orders[existing_id]

        limit_price = self._mpp_limit_price(signal.side, reference_price)
        order = Order(
            order_id=str(uuid.uuid4()),
            client_order_id=client_order_id,
            symbol=signal.symbol,
            side=signal.side,
            quantity=quantity,
            order_type=OrderType.MPP,  # protected limit
            limit_price=limit_price,
            product=product,
            status=OrderStatus.NEW,
            created_at=now or datetime.now(timezone.utc),
            strategy=signal.strategy,
            signal_timestamp=signal.timestamp,
            tag=tag,
            reason=signal.reason,
            meta={"confidence": signal.confidence, "regime": signal.regime.value if signal.regime else None},
        )
        self._seen_client_ids.add(client_order_id)
        self._orders[order.order_id] = order
        return order

    def make_client_order_id(self, signal: Signal) -> str:
        ts = signal.timestamp.strftime("%Y%m%d%H%M%S")
        return f"{signal.strategy}:{signal.symbol}:{signal.side.value}:{ts}:{signal.product.value}"[:120]

    def _client_id_to_order_id(self, client_order_id: str) -> str:
        for oid, order in self._orders.items():
            if order.client_order_id == client_order_id:
                return oid
        raise KeyError(client_order_id)

    def mark_filled(self, order_id: str, avg_fill_price: float, filled_qty: int) -> Order:
        o = self._orders[order_id]
        o.avg_fill_price = avg_fill_price
        o.filled_qty = filled_qty
        o.status = OrderStatus.FILLED if filled_qty >= o.quantity else OrderStatus.PARTIALLY_FILLED
        return o

    def mark_rejected(self, order_id: str, reason: str) -> Order:
        o = self._orders[order_id]
        o.status = OrderStatus.REJECTED
        o.reason = reason
        return o

    def get(self, order_id: str) -> Order:
        return self._orders[order_id]

    @property
    def orders(self) -> list[Order]:
        return list(self._orders.values())
