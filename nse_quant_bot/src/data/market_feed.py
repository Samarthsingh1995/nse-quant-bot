from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from .cache_store import CacheStore
from .data_validator import DataValidator

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None


@dataclass
class FetchRequest:
    symbol: str
    interval: str
    days: int = 60


class MarketFeed:
    """yfinance-backed multi-timeframe fetcher with retry/backoff and caching."""

    def __init__(self, cache: CacheStore, validator: Optional[DataValidator] = None, max_retries: int = 3) -> None:
        self.cache = cache
        self.validator = validator or DataValidator()
        self.max_retries = max_retries

    def fetch(self, symbol: str, interval: str = "5m", days: int = 60, use_cache: bool = True) -> pd.DataFrame:
        if yf is None:
            # Offline fallback: return cached data only
            cached = self.cache.load(symbol, interval)
            if cached.empty:
                raise RuntimeError("yfinance is not installed and no cached data is available")
            return cached

        period_days = max(1, int(days))
        # yfinance constraints: intraday history limited; we use period for simplicity
        period = f"{period_days}d" if period_days <= 60 else "730d"
        interval_map = {"1d": "1d", "1h": "60m", "60m": "60m", "15m": "15m", "5m": "5m"}
        yf_interval = interval_map.get(interval, interval)

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                df = yf.download(
                    symbol,
                    period=period,
                    interval=yf_interval,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                if df is None or df.empty:
                    raise ValueError(f"No data returned for {symbol} {interval}")
                df = df.reset_index()
                # yfinance returns 'Datetime' or 'Date'
                ts_col = "Datetime" if "Datetime" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
                df = df.rename(columns={ts_col: "timestamp", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
                # Some yfinance versions return multi-index columns
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
                    df = df.rename(columns={ts_col: "timestamp", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
                df["symbol"] = symbol
                clean, _report = self.validator.validate(df, symbol=symbol)
                clean["interval"] = interval
                if use_cache:
                    return self.cache.upsert(symbol, interval, clean)
                return clean
            except Exception as e:  # pragma: no cover - network dependent
                last_err = e
                time.sleep(min(2 ** attempt, 8))

        if use_cache:
            cached = self.cache.load(symbol, interval)
            if not cached.empty:
                return cached
        raise RuntimeError(f"Failed to fetch {symbol} {interval}: {last_err}")

    def fetch_many(self, symbols: list[str], interval: str, days: int, use_cache: bool = True) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                out[sym] = self.fetch(sym, interval=interval, days=days, use_cache=use_cache)
            except Exception:
                # Keep going; caller can decide if missing symbol is fatal
                continue
        return out
