from __future__ import annotations

from typing import Any

from .base import BrokerAdapter
from ...core.models import Order


class ZerodhaKiteAdapter(BrokerAdapter):
    name = "zerodha_kite"

    def __init__(self, api_key: str = "", access_token: str = "") -> None:
        self.api_key = api_key
        self.access_token = access_token
        self.connected = False

    def connect(self) -> None:
        # Stub: real impl would initialize KiteConnect(api_key) and set_access_token.
        if not self.api_key or not self.access_token:
            raise RuntimeError("ZerodhaKiteAdapter stub: api_key/access_token not configured")
        self.connected = True

    def place_order(self, order: Order) -> dict[str, Any]:
        # Stub payload showing intended mapping
        return {
            "status": "stubbed",
            "broker": self.name,
            "exchange": "NSE",
            "tradingsymbol": order.symbol.replace(".NS", ""),
            "transaction_type": order.side.value,
            "quantity": order.quantity,
            "order_type": "LIMIT",
            "price": order.limit_price,
            "product": order.product.value,
            "tag": order.tag,
        }

    def cancel_order(self, broker_order_id: str) -> dict[str, Any]:
        return {"status": "stubbed", "broker": self.name, "order_id": broker_order_id}

    def get_positions(self) -> list[dict[str, Any]]:
        return []

    def get_quote(self, symbol: str) -> dict[str, Any]:
        return {"status": "stubbed", "symbol": symbol}
