from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

try:
    import duckdb  # type: ignore
except Exception:  # pragma: no cover
    duckdb = None


class CacheStore:
    """Incremental local OHLCV cache.

    Uses Parquet files per symbol+interval for portability. DuckDB is used when
    available for fast reads/queries; Parquet remains the source of truth.
    """

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, symbol: str, interval: str) -> Path:
        safe = symbol.replace("/", "_").replace("^", "IDX_")
        return self.base_dir / f"{safe}__{interval}.parquet"

    def load(self, symbol: str, interval: str) -> pd.DataFrame:
        path = self._path(symbol, interval)
        if not path.exists():
            return pd.DataFrame(columns=["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        if duckdb is not None:
            con = duckdb.connect()
            try:
                df = con.execute("SELECT * FROM read_parquet(?) ORDER BY timestamp", [str(path)]).df()
            finally:
                con.close()
        else:
            df = pd.read_parquet(path)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def save(self, symbol: str, interval: str, df: pd.DataFrame) -> Path:
        path = self._path(symbol, interval)
        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"])
        out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
        out.to_parquet(path, index=False)
        return path

    def upsert(self, symbol: str, interval: str, new_df: pd.DataFrame) -> pd.DataFrame:
        existing = self.load(symbol, interval)
        if existing.empty:
            merged = new_df.copy()
        else:
            merged = pd.concat([existing, new_df], ignore_index=True)
        merged["timestamp"] = pd.to_datetime(merged["timestamp"])
        merged = merged.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
        self.save(symbol, interval, merged)
        return merged

    def query(self, symbol: str, interval: str, start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
        df = self.load(symbol, interval)
        if df.empty:
            return df
        if start:
            df = df[df["timestamp"] >= pd.to_datetime(start)]
        if end:
            df = df[df["timestamp"] <= pd.to_datetime(end)]
        return df.reset_index(drop=True)
