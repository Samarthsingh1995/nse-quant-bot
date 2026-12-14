from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, Optional
import re

import requests

try:
    import feedparser  # type: ignore
except Exception:  # pragma: no cover
    feedparser = None

NEGATIVE_KEYWORDS = {
    "fraud", "default", "downgrade", "probe", "investigation", "loss", "plunge", "crash",
    "scam", "penalty", "lawsuit", "ban", "resign", "fire", "raid", "warning", "misses",
    "weak", "slump", "cut", "delay", "bankrupt", "liquidity", "selloff",
}
POSITIVE_KEYWORDS = {
    "beat", "growth", "record", "surge", "profit", "upgrade", "strong", "expansion",
    "wins", "approval", "launch", "buyback", "dividend", "guidance raise",
}


@dataclass
class SentimentResult:
    symbol: str
    score: float  # -1..+1
    label: str    # negative/neutral/positive
    headlines: list[str]
    blocked: bool
    reason: str = ""


class SentimentGate:
    """Lightweight headline polarity gate.

    Uses Yahoo Finance RSS via feedparser when available. Fails open (no block)
    when network/feed is unavailable, but logs reason in result.
    """

    def __init__(self, block_threshold: float = -0.35, max_headlines: int = 8, timeout: int = 5) -> None:
        self.block_threshold = block_threshold
        self.max_headlines = max_headlines
        self.timeout = timeout
        self._cache: dict[str, tuple[datetime, SentimentResult]] = {}

    def _rss_url(self, symbol: str) -> str:
        # Yahoo Finance RSS per ticker
        return f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=IN&lang=en-IN"

    def _score_text(self, text: str) -> float:
        t = text.lower()
        # tiny built-in scorer (VADER optional dependency not required)
        neg = sum(1 for k in NEGATIVE_KEYWORDS if k in t)
        pos = sum(1 for k in POSITIVE_KEYWORDS if k in t)
        # punctuation/emphasis nudge
        exclam = t.count("!")
        score = (pos - neg) / max(3.0, (pos + neg))
        score = max(-1.0, min(1.0, score - 0.05 * exclam))
        return score

    def fetch_headlines(self, symbol: str) -> list[str]:
        url = self._rss_url(symbol)
        if feedparser is not None:
            feed = feedparser.parse(url)
            titles = [getattr(e, "title", "") for e in getattr(feed, "entries", [])]
            return [t for t in titles if t][: self.max_headlines]
        # Fallback: simple HTTP fetch and naive title scrape
        resp = requests.get(url, timeout=self.timeout, headers={"User-Agent": "nse-quant-bot/0.1"})
        resp.raise_for_status()
        titles = re.findall(r"<title><!\[CDATA\[(.*?)\]\]></title>|<title>(.*?)</title>", resp.text)
        flat = [a or b for (a, b) in titles]
        # first title is feed title
        return [t.strip() for t in flat[1 : self.max_headlines + 1] if t.strip()]

    def assess(self, symbol: str, now: Optional[datetime] = None, use_cache_minutes: int = 10) -> SentimentResult:
        now = now or datetime.utcnow()
        cached = self._cache.get(symbol)
        if cached and (now - cached[0]) <= timedelta(minutes=use_cache_minutes):
            return cached[1]

        try:
            headlines = self.fetch_headlines(symbol)
            if not headlines:
                result = SentimentResult(symbol, 0.0, "neutral", [], False, "no_headlines")
            else:
                scores = [self._score_text(h) for h in headlines]
                # Weight most recent headline slightly higher
                weights = [1.2] + [1.0] * (len(scores) - 1)
                score = sum(s * w for s, w in zip(scores, weights)) / sum(weights[: len(scores)])
                label = "negative" if score <= -0.15 else ("positive" if score >= 0.15 else "neutral")
                blocked = score <= self.block_threshold
                reason = "extreme_negative_news" if blocked else ""
                result = SentimentResult(symbol, float(score), label, headlines, blocked, reason)
        except Exception as e:
            # Fail-open: don't block trading just because sentiment feed is unavailable.
            result = SentimentResult(symbol, 0.0, "neutral", [], False, f"sentiment_unavailable:{type(e).__name__}")

        self._cache[symbol] = (now, result)
        return result
