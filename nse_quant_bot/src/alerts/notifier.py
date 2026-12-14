from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import requests


@dataclass
class AlertConfig:
    telegram_webhook: str = ""
    discord_webhook: str = ""
    enabled: bool = False
    timeout_seconds: int = 5


class Notifier:
    """Optional webhook alerts. Fails silently by design when unconfigured/unreachable."""

    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig()

    def send(self, title: str, message: str, payload: dict[str, Any] | None = None) -> None:
        if not self.config.enabled:
            return
        text = f"[{title}] {message}"
        body = {"text": text}
        if payload:
            body["payload"] = payload
        # Telegram bot webhook style (generic endpoint) or Discord webhook
        for url in [self.config.telegram_webhook, self.config.discord_webhook]:
            if not url:
                continue
            try:
                # Discord expects {"content": ...}; Telegram bot API expects different shape.
                # We send a best-effort generic JSON and also Discord-compatible content.
                data = {"content": text} if "discord" in url else {"text": text, "message": text, **(payload or {})}
                requests.post(url, json=data, timeout=self.config.timeout_seconds)
            except Exception:
                # fail silently
                continue

    def fill(self, symbol: str, side: str, qty: int, price: float) -> None:
        self.send("FILL", f"{side} {qty} {symbol} @ {price:.2f}")

    def halt(self, reason: str, equity: float) -> None:
        self.send("HALT", f"Trading halted: {reason} | equity={equity:.2f}")

    def eod_summary(self, summary: dict[str, Any]) -> None:
        self.send("EOD_SUMMARY", "Daily summary", summary)
