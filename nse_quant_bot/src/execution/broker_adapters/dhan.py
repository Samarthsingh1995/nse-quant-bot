from __future__ import annotations

from typing import Any

from .base import BrokerAdapter
from ...core.models import Order


class DhanAdapter(BrokerAdapter):
    name = "dhan"

    def __init__(self, client_id: str = "", access_token: str = "") -> None:
        self.client_id = client_id
        self.access_token = access_token
        self.connected = False

    def connect(self) -> None:
        if not self.client_id or not self.access_token:
            raise RuntimeError("DhanAdapter stub: client_id/access_token not configured")
        self.connected = True

    def place_order(self, order: Order) -> dict[str, Any]:
        return {
            "status": "stubbed",
            "broker": self.name,
            "security_id": order.symbol.replace(".NS", ""),
            "transaction_type": order.side.value,
            "quantity": order.quantity,
            "order_type": "LIMIT",
            "price": order.limit_price,
            "product_type": "INTRADAY" if order.product.value == "MIS" else "CNC",
        }

    def cancel_order(self, broker_order_id: str) -> dict[str, Any]:
        return {"status": "stubbed", "broker": self.name, "order_id": broker_order_id}

    def get_positions(self) -> list[dict[str, Any]]:
        return []

    def get_quote(self, symbol: str) -> dict[str, Any]:
        return {"status": "stubbed", "symbol": symbol}
