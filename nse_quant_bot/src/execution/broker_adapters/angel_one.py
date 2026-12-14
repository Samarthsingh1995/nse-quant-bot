from __future__ import annotations

from typing import Any

from .base import BrokerAdapter
from ...core.models import Order


class AngelOneAdapter(BrokerAdapter):
    name = "angel_one"

    def __init__(self, api_key: str = "", client_code: str = "", password: str = "", totp_secret: str = "") -> None:
        self.api_key = api_key
        self.client_code = client_code
        self.password = password
        self.totp_secret = totp_secret
        self.connected = False

    def connect(self) -> None:
        if not self.api_key or not self.client_code:
            raise RuntimeError("AngelOneAdapter stub: credentials not configured")
        self.connected = True

    def place_order(self, order: Order) -> dict[str, Any]:
        return {
            "status": "stubbed",
            "broker": self.name,
            "symboltoken": None,
            "tradingsymbol": order.symbol.replace(".NS", "-EQ"),
            "transactiontype": order.side.value,
            "quantity": order.quantity,
            "ordertype": "LIMIT",
            "price": order.limit_price,
            "producttype": "INTRADAY" if order.product.value == "MIS" else "DELIVERY",
        }

    def cancel_order(self, broker_order_id: str) -> dict[str, Any]:
        return {"status": "stubbed", "broker": self.name, "order_id": broker_order_id}

    def get_positions(self) -> list[dict[str, Any]]:
        return []

    def get_quote(self, symbol: str) -> dict[str, Any]:
        return {"status": "stubbed", "symbol": symbol}
