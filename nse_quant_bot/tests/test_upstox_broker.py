from __future__ import annotations

import json

import pytest

from nse_quant_bot.src.execution.upstox_broker import (
    InstrumentMaster,
    LiveTradingDisabled,
    RiskLimitExceeded,
    UpstoxBroker,
    UpstoxConfig,
    UpstoxError,
)


class FakeResponse:
    def __init__(self, payload=None, status_code=200):
        self._payload = payload if payload is not None else {"status": "success", "data": {"order_id": "ORD123"}}
        self.status_code = status_code
        self.content = json.dumps(self._payload).encode()
        self.text = self.content.decode()

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, "kwargs": kwargs})
        return FakeResponse()


class FakeInstruments:
    cache_path = "fake_instruments.json"

    def token_for(self, symbol):
        return "NSE_EQ|INE002A01018"


def _config(**overrides):
    base = dict(
        access_token="test-token",
        sandbox=True,
        algo_name="NQBOT",
        max_risk_per_order_inr=5000.0,
        max_order_value_inr=50000.0,
        timeout=5,
    )
    base.update(overrides)
    return UpstoxConfig(**base)


def test_place_order_builds_upstox_payload_and_algo_header():
    session = FakeSession()
    broker = UpstoxBroker(_config(), session=session, instruments=FakeInstruments())
    response = broker.place_order(
        symbol="RELIANCE.NS", side="BUY", quantity=10, product="D", order_type="LIMIT",
        price=100.0, stop_loss=95.0, reference_price=100.0, tag="NQBOTTEST",
    )
    assert response["data"]["order_id"] == "ORD123"
    call = session.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://sandbox.upstox.com/v2/order/place"
    headers = call["kwargs"]["headers"]
    assert headers["X-Algo-Name"] == "NQBOT"
    assert headers["Authorization"] == "Bearer test-token"
    payload = call["kwargs"]["json"]
    assert payload["product"] == "D"
    assert payload["order_type"] == "LIMIT"
    assert payload["transaction_type"] == "BUY"
    assert payload["quantity"] == 10
    assert payload["price"] == 100.0
    assert payload["instrument_token"] == "NSE_EQ|INE002A01018"
    assert payload["tag"] == "NQBOTTEST"
    assert "market_protection" not in payload


def test_place_plan_market_order_has_protection_and_requires_stop():
    session = FakeSession()
    broker = UpstoxBroker(_config(), session=session, instruments=FakeInstruments())
    broker.place_plan({"symbol": "INFY.NS", "quantity": 5, "price": 1500.0, "stop_loss": 1450.0}, order_type="MARKET")
    payload = session.calls[0]["kwargs"]["json"]
    assert payload["order_type"] == "MARKET"
    assert payload["price"] == 0.0
    assert payload["market_protection"] == -1

    bad = {"symbol": "INFY.NS", "quantity": 5, "price": 1500.0}
    with pytest.raises(UpstoxError):
        broker.place_plan(bad)


def test_live_orders_blocked_without_env_guard(monkeypatch):
    monkeypatch.delenv("UPSTOX_LIVE_TRADING", raising=False)
    session = FakeSession()
    broker = UpstoxBroker(_config(sandbox=False), session=session, instruments=FakeInstruments())
    with pytest.raises(LiveTradingDisabled):
        broker.place_order("RELIANCE.NS", "BUY", 1, price=100.0, order_type="LIMIT", stop_loss=95.0, reference_price=100.0)
    assert session.calls == []


def test_live_orders_allowed_only_with_explicit_env(monkeypatch):
    monkeypatch.setenv("UPSTOX_LIVE_TRADING", "I_UNDERSTAND_THE_RISK")
    session = FakeSession()
    broker = UpstoxBroker(_config(sandbox=False), session=session, instruments=FakeInstruments())
    broker.place_order("RELIANCE.NS", "BUY", 1, price=100.0, order_type="LIMIT", stop_loss=95.0, reference_price=100.0)
    assert session.calls[0]["url"].startswith("https://api-hft.upstox.com/v2/order/place")


def test_rupee_risk_and_notional_caps_are_enforced():
    broker = UpstoxBroker(_config(), session=FakeSession(), instruments=FakeInstruments())
    with pytest.raises(RiskLimitExceeded):
        # 10 shares x (1000 - 400) = ₹6,000 risk > ₹5,000 cap.
        broker.place_order("RELIANCE.NS", "BUY", 10, order_type="LIMIT", price=1000.0, stop_loss=400.0, reference_price=1000.0)
    with pytest.raises(RiskLimitExceeded):
        # 100 shares x ₹1,000 = ₹1,00,000 notional > ₹50,000 cap.
        broker.place_order("RELIANCE.NS", "BUY", 100, order_type="LIMIT", price=1000.0, stop_loss=999.0, reference_price=1000.0)
    with pytest.raises(UpstoxError):
        broker.place_order("RELIANCE.NS", "BUY", 1, order_type="MARKET", reference_price=100.0)


def test_instrument_master_resolves_symbol_from_cache(tmp_path):
    path = tmp_path / "instruments.json"
    path.write_text(json.dumps([
        {"trading_symbol": "RELIANCE", "instrument_token": "NSE_EQ|INE002A01018", "segment": "NSE_EQ", "instrument_type": "EQ"},
        {"trading_symbol": "INFY", "instrument_token": "NSE_EQ|INE009A01021", "segment": "NSE_EQ", "instrument_type": "EQ"},
    ]))
    master = InstrumentMaster(cache_path=path, session=FakeSession())
    assert master.token_for("RELIANCE.NS") == "NSE_EQ|INE002A01018"
    assert master.token_for("infy") == "NSE_EQ|INE009A01021"
    assert master.token_for("NSE_EQ|INE002A01018") == "NSE_EQ|INE002A01018"
    with pytest.raises(UpstoxError):
        master.token_for("UNKNOWN.NS")


def test_preflight_reports_sandbox_and_live_guard_state(monkeypatch):
    monkeypatch.delenv("UPSTOX_LIVE_TRADING", raising=False)
    sandbox_broker = UpstoxBroker(_config(sandbox=True), session=FakeSession(), instruments=FakeInstruments())
    sandbox = sandbox_broker.preflight()
    assert sandbox["mode"] == "sandbox"
    assert sandbox["token_present"] is True
    assert sandbox["live_guard_ok"] is True

    live_broker = UpstoxBroker(_config(sandbox=False), session=FakeSession(), instruments=FakeInstruments())
    live = live_broker.preflight()
    assert live["mode"] == "LIVE"
    assert live["live_guard_ok"] is False
