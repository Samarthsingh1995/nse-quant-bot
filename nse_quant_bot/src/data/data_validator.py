from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class ValidationReport:
    total_rows: int
    dropped_rows: int
    issues: list[str]


class DataValidator:
    def __init__(self, max_single_bar_pct: float = 0.20, min_volume: float = 0.0) -> None:
        self.max_single_bar_pct = max_single_bar_pct
        self.min_volume = min_volume

    def validate(self, df: pd.DataFrame, symbol: str = "") -> tuple[pd.DataFrame, ValidationReport]:
        issues: list[str] = []
        if df is None or df.empty:
            return pd.DataFrame(), ValidationReport(0, 0, ["empty_frame"])
        total = len(df)
        out = df.copy()
        # Normalize column names
        out.columns = [str(c).lower().strip() for c in out.columns]
        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(out.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        # Timestamp handling
        if "timestamp" not in out.columns:
            if isinstance(out.index, pd.DatetimeIndex):
                out = out.reset_index().rename(columns={"index": "timestamp"})
            else:
                raise ValueError("DataFrame must contain 'timestamp' column or DatetimeIndex")
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=False)
        if getattr(out["timestamp"].dt, "tz", None) is not None:
            # keep tz-aware but normalize to IST for NSE logic later
            out["timestamp"] = out["timestamp"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        out = out.sort_values("timestamp")

        # Coerce numeric
        for col in ["open", "high", "low", "close", "volume"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        before = len(out)
        out = out.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
        if len(out) < before:
            issues.append(f"dropped_nan_rows={before - len(out)}")

        # Zero/negative volume and price sanity
        before = len(out)
        out = out[(out["volume"] > self.min_volume) & (out["close"] > 0) & (out["open"] > 0)]
        if len(out) < before:
            issues.append(f"dropped_nonpositive_rows={before - len(out)}")

        # Duplicate timestamps
        before = len(out)
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
        if len(out) < before:
            issues.append(f"dropped_duplicate_timestamps={before - len(out)}")

        # Single-bar spike detection vs previous close
        out = out.sort_values("timestamp").reset_index(drop=True)
        pct = (out["close"] - out["close"].shift(1)).abs() / out["close"].shift(1)
        spike_mask = pct > self.max_single_bar_pct
        # allow first row NaN
        spike_count = int(spike_mask.fillna(False).sum())
        if spike_count:
            issues.append(f"dropped_price_spikes={spike_count}")
            out = out.loc[~spike_mask.fillna(False)].reset_index(drop=True)

        # OHLC consistency
        bad_ohlc = (out["high"] < out[["open", "close"]].max(axis=1)) | (
            out["low"] > out[["open", "close"]].min(axis=1)
        )
        bad_count = int(bad_ohlc.sum())
        if bad_count:
            issues.append(f"dropped_bad_ohlc={bad_count}")
            out = out.loc[~bad_ohlc].reset_index(drop=True)

        out["symbol"] = symbol or out.get("symbol", symbol)
        out = out[["timestamp", "symbol", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
        report = ValidationReport(total_rows=total, dropped_rows=total - len(out), issues=issues)
        return out, report
