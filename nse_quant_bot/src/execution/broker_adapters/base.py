from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ...core.models import Order, Fill


class BrokerAdapter(ABC):
    """Abstract broker interface for future live deployment.

    Real implementations must enforce:
    - static IP whitelisting at infra level where required
    - exchange-approved algo IDs / tagging
    - order throttling and audit logs
    """

    name: str = "base"

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def place_order(self, order: Order) -> dict[str, Any]: ...

    @abstractmethod
    def cancel_order(self, broker_order_id: str) -> dict[str, Any]: ...

    @abstractmethod
    def get_positions(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def get_quote(self, symbol: str) -> dict[str, Any]: ...

    def normalize_fill(self, payload: dict[str, Any]) -> Fill | None:
        return None
