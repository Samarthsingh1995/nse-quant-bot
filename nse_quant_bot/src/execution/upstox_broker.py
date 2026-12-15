"""Upstox v2 broker adapter — sandbox-first, hard-gated for live money.

Safety model
------------
1. ``UpstoxConfig.sandbox`` defaults to ``True``. Sandbox orders never touch the
   live market.
2. Live orders require **both**:
   - ``sandbox=False`` (explicit), and
   - ``UPSTOX_LIVE_TRADING=I_UNDERSTAND_THE_RISK`` in the environment.
3. Every BUY order must carry a stop loss. The adapter rejects the order if the
   rupee risk (qty x |reference - stop|) exceeds ``max_risk_per_order_inr`` or
   the order value exceeds ``max_order_value_inr``.
4. Instrument tokens are resolved from Upstox's NSE instrument master; the
   adapter never guesses an ISIN.

This is still software, not a guarantee. Read README.md before using live mode.
"""

from __future__ import annotations

import gzip
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests

LIVE_BASE = "https://api-hft.upstox.com/v2"
SANDBOX_BASE = "https://sandbox.upstox.com/v2"
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
LIVE_CONFIRM_ENV = "UPSTOX_LIVE_TRADING"
LIVE_CONFIRM_VALUE = "I_UNDERSTAND_THE_RISK"
DEFAULT_INSTRUMENT_CACHE = "data_cache/upstox_instruments.json"


class UpstoxError(RuntimeError):
    """Base error for broker/network/validation failures."""


class LiveTradingDisabled(UpstoxError):
    """Raised when a live order is attempted without the explicit guard."""


class RiskLimitExceeded(UpstoxError):
    """Raised when an order breaches the rupee risk or notional cap."""


@dataclass
class UpstoxConfig:
    access_token: str = ""
    sandbox: bool = True
    algo_name: str = ""
    max_risk_per_order_inr: float = 5000.0
    max_order_value_inr: float = 50000.0
    timeout: int = 15

    @classmethod
    def from_env(cls) -> "UpstoxConfig":
        def _float(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, default))
            except (TypeError, ValueError):
                return default

        sandbox_raw = os.environ.get("UPSTOX_SANDBOX", "true").strip().lower()
        return cls(
            access_token=os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip(),
            sandbox=sandbox_raw not in {"false", "0", "no", "live"},
            algo_name=os.environ.get("UPSTOX_ALGO_NAME", "").strip(),
            max_risk_per_order_inr=_float("UPSTOX_MAX_RISK_INR", 5000.0),
            max_order_value_inr=_float("UPSTOX_MAX_ORDER_VALUE_INR", 50000.0),
            timeout=int(_float("UPSTOX_TIMEOUT", 15.0)),
        )


class InstrumentMaster:
    """Resolve ``RELIANCE.NS`` to an Upstox ``NSE_EQ|ISIN`` instrument token."""

    def __init__(self, cache_path: str | Path = DEFAULT_INSTRUMENT_CACHE, session: requests.Session | None = None) -> None:
        self.cache_path = Path(cache_path)
        self.session = session or requests.Session()
        self._cache: list[dict[str, Any]] | None = None

    def load(self) -> list[dict[str, Any]]:
        if self._cache is not None:
            return self._cache
        if not self.cache_path.exists():
            self._cache = []
            return self._cache
        try:
            raw = json.loads(self.cache_path.read_text())
        except Exception as exc:  # pragma: no cover - corrupt cache path
            raise UpstoxError(f"Could not read instrument cache {self.cache_path}: {exc}") from exc
        if isinstance(raw, dict):
            raw = raw.get("instruments", [])
        self._cache = list(raw) if isinstance(raw, list) else []
        return self._cache

    def refresh(self, timeout: int = 30) -> int:
        """Download and cache the NSE EQ instrument master. Returns row count."""
        response = self.session.get(INSTRUMENTS_URL, timeout=timeout)
        if getattr(response, "status_code", 200) >= 400:
            raise UpstoxError(f"Instrument download failed: HTTP {response.status_code}")
        content = response.content
        if content[:2] == b"\x1f\x8b":
            content = gzip.decompress(content)
        payload = json.loads(content)
        if isinstance(payload, dict):
            payload = payload.get("instruments", [])
        instruments = [
            row for row in payload
            if isinstance(row, dict)
            and str(row.get("segment", "")).upper() == "NSE_EQ"
            and str(row.get("instrument_type", "EQ")).upper() in {"EQ", ""}
        ]
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(instruments))
        self._cache = instruments
        return len(instruments)

    def token_for(self, symbol: str) -> str:
        raw = str(symbol).strip().upper()
        if raw.startswith("NSE_EQ|"):
            return raw
        base = raw[:-3] if raw.endswith(".NS") else raw
        for row in self.load():
            trading_symbol = str(row.get("trading_symbol", "")).upper()
            token = str(row.get("instrument_token", "")).upper()
            if trading_symbol == base or token == raw:
                return str(row.get("instrument_token") or f"NSE_EQ|{row.get('isin', '')}")
        raise UpstoxError(
            f"No Upstox instrument token for {symbol}. "
            "Run: python main.py upstox-check --refresh-instruments"
        )


class UpstoxBroker:
    """Thin, testable Upstox v2 REST client with hard risk guards."""

    def __init__(
        self,
        config: UpstoxConfig | None = None,
        session: requests.Session | None = None,
        instruments: InstrumentMaster | None = None,
    ) -> None:
        self.config = config or UpstoxConfig.from_env()
        self.session = session or requests.Session()
        self.instruments = instruments or InstrumentMaster(session=self.session)
        self.base_url = SANDBOX_BASE if self.config.sandbox else LIVE_BASE

    # ------------------------------------------------------------------ HTTP
    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.access_token}",
        }
        if self.config.algo_name:
            # Required by Upstox when the app has exchange-approved algo names.
            headers["X-Algo-Name"] = self.config.algo_name
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if not self.config.access_token:
            raise UpstoxError("Missing UPSTOX_ACCESS_TOKEN. Set it in your environment, never in git.")
        url = f"{self.base_url}{path}"
        response = self.session.request(method, url, headers=self._headers(), timeout=self.config.timeout, **kwargs)
        status = int(getattr(response, "status_code", 500))
        if status >= 400:
            try:
                body = response.json()
            except Exception:
                body = getattr(response, "text", "")
            raise UpstoxError(f"Upstox HTTP {status} on {method} {path}: {body}")
        if not getattr(response, "content", b""):
            return {}
        try:
            return response.json()
        except Exception:
            return {"raw": getattr(response, "text", "")}

    def profile(self) -> dict[str, Any]:
        return self._request("GET", "/user/profile")

    def funds(self) -> dict[str, Any]:
        return self._request("GET", "/user/get-funds-and-margin")

    def positions(self) -> dict[str, Any]:
        return self._request("GET", "/portfolio/short-term-positions")

    def holdings(self) -> dict[str, Any]:
        return self._request("GET", "/portfolio/long-term-holdings")

    def orders(self) -> dict[str, Any]:
        return self._request("GET", "/order/retrieve-all")

    def order_details(self, order_id: str) -> dict[str, Any]:
        return self._request("GET", "/order/details", params={"order_id": order_id})

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        return self._request("DELETE", "/order/cancel", params={"order_id": order_id})

    # -------------------------------------------------------------- ordering
    def _assert_live_allowed(self) -> None:
        if self.config.sandbox:
            return
        if os.environ.get(LIVE_CONFIRM_ENV, "") != LIVE_CONFIRM_VALUE:
            raise LiveTradingDisabled(
                "Live trading is locked. Set UPSTOX_LIVE_TRADING=I_UNDERSTAND_THE_RISK "
                "and UPSTOX_SANDBOX=false only after sandbox + paper validation."
            )

    def _validate_order(
        self,
        side: str,
        quantity: int,
        product: str,
        order_type: str,
        price: float,
        trigger_price: float,
        reference_price: Optional[float],
        stop_loss: Optional[float],
    ) -> float:
        if quantity <= 0:
            raise UpstoxError("quantity must be > 0")
        if side not in {"BUY", "SELL"}:
            raise UpstoxError("side must be BUY or SELL")
        if product not in {"D", "I", "MTF"}:
            raise UpstoxError("product must be D (delivery), I (intraday) or MTF")
        if order_type not in {"MARKET", "LIMIT", "SL", "SL-M"}:
            raise UpstoxError("order_type must be MARKET, LIMIT, SL or SL-M")
        if order_type in {"LIMIT", "SL"} and price <= 0:
            raise UpstoxError("LIMIT/SL orders require a positive price")
        if order_type in {"SL", "SL-M"} and trigger_price <= 0:
            raise UpstoxError("SL/SL-M orders require a positive trigger_price")

        reference = reference_price if reference_price is not None else (price or trigger_price)
        if reference <= 0:
            raise UpstoxError("reference_price is required to validate risk for market orders")
        order_value = quantity * reference
        if order_value > self.config.max_order_value_inr:
            raise RiskLimitExceeded(
                f"Order value ₹{order_value:,.2f} exceeds cap ₹{self.config.max_order_value_inr:,.2f}"
            )
        if side == "BUY":
            if stop_loss is None or stop_loss <= 0:
                raise UpstoxError("BUY orders require a positive stop_loss for risk validation")
            risk = quantity * abs(reference - stop_loss)
            if risk > self.config.max_risk_per_order_inr:
                raise RiskLimitExceeded(
                    f"Rupee risk ₹{risk:,.2f} exceeds cap ₹{self.config.max_risk_per_order_inr:,.2f}"
                )
        return reference

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        product: str = "D",
        order_type: str = "MARKET",
        price: float = 0.0,
        trigger_price: float = 0.0,
        stop_loss: Optional[float] = None,
        reference_price: Optional[float] = None,
        tag: Optional[str] = None,
        is_amo: bool = False,
    ) -> dict[str, Any]:
        """Place one order after guard + risk validation. Returns Upstox JSON."""
        self._assert_live_allowed()
        side = str(side).upper()
        product = str(product).upper()
        order_type = str(order_type).upper()
        self._validate_order(side, int(quantity), product, order_type, float(price), float(trigger_price), reference_price, stop_loss)

        instrument_token = self.instruments.token_for(symbol)
        order_tag = (tag or f"NQBOT{uuid.uuid4().hex[:8]}")[:20]
        payload: dict[str, Any] = {
            "quantity": int(quantity),
            "product": product,
            "validity": "DAY",
            "price": float(price) if order_type in {"LIMIT", "SL"} else 0.0,
            "tag": order_tag,
            "instrument_token": instrument_token,
            "order_type": order_type,
            "transaction_type": side,
            "disclosed_quantity": 0,
            "trigger_price": float(trigger_price) if order_type in {"SL", "SL-M"} else 0.0,
            "is_amo": bool(is_amo),
        }
        if order_type in {"MARKET", "SL-M"}:
            # -1 = exchange-mandated automatic market protection.
            payload["market_protection"] = -1
        return self._request("POST", "/order/place", json=payload)

    def place_plan(self, plan: dict[str, Any], order_type: str = "MARKET") -> dict[str, Any]:
        """Place a plan row produced by ``main.py plan`` (BUY + stop loss)."""
        required = {"symbol", "quantity", "stop_loss"}
        missing = required.difference(plan)
        if missing or ("entry" not in plan and "price" not in plan):
            raise UpstoxError(f"Plan is missing required fields: {sorted(missing) or ['price/entry']}")
        try:
            entry = float(plan["entry"] if "entry" in plan else plan["price"])
            quantity = int(plan["quantity"])
            stop_loss = float(plan["stop_loss"])
        except (TypeError, ValueError) as exc:
            raise UpstoxError(f"Plan contains non-numeric fields: {exc}") from exc
        return self.place_order(
            symbol=str(plan["symbol"]),
            side="BUY",
            quantity=quantity,
            product="D",
            order_type=order_type,
            price=entry if order_type == "LIMIT" else 0.0,
            stop_loss=stop_loss,
            reference_price=entry,
            tag=f"NQBOT{str(plan['symbol']).split('.')[0][:10]}",
        )

    # -------------------------------------------------------------- readiness
    def preflight(self) -> dict[str, Any]:
        guard = os.environ.get(LIVE_CONFIRM_ENV, "")
        return {
            "mode": "sandbox" if self.config.sandbox else "LIVE",
            "base_url": self.base_url,
            "token_present": bool(self.config.access_token),
            "algo_name": self.config.algo_name or "(not set)",
            "max_risk_per_order_inr": self.config.max_risk_per_order_inr,
            "max_order_value_inr": self.config.max_order_value_inr,
            "live_guard_env": guard or "(not set)",
            "live_guard_ok": self.config.sandbox or guard == LIVE_CONFIRM_VALUE,
            "instrument_cache": str(self.instruments.cache_path),
            "instrument_cache_exists": Path(self.instruments.cache_path).exists(),
        }
