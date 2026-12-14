from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, date, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class MarketSession:
    timezone: str = "Asia/Kolkata"
    pre_open_start: time = time(9, 0)
    market_open: time = time(9, 15)
    mis_squareoff: time = time(15, 15)
    market_close: time = time(15, 30)

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def is_trading_day(self, d: date, holidays: set[date] | None = None) -> bool:
        if d.weekday() >= 5:
            return False
        if holidays and d in holidays:
            return False
        return True

    def is_market_open(self, ts: datetime, holidays: set[date] | None = None) -> bool:
        local = self._to_local(ts)
        if not self.is_trading_day(local.date(), holidays):
            return False
        t = local.timetz().replace(tzinfo=None)
        return self.market_open <= t <= self.market_close

    def is_pre_open(self, ts: datetime, holidays: set[date] | None = None) -> bool:
        local = self._to_local(ts)
        if not self.is_trading_day(local.date(), holidays):
            return False
        t = local.timetz().replace(tzinfo=None)
        return self.pre_open_start <= t < self.market_open

    def should_squareoff_mis(self, ts: datetime) -> bool:
        local = self._to_local(ts)
        t = local.timetz().replace(tzinfo=None)
        return t >= self.mis_squareoff

    def session_bounds(self, d: date) -> tuple[datetime, datetime]:
        start = datetime.combine(d, self.market_open, tzinfo=self.tz)
        end = datetime.combine(d, self.market_close, tzinfo=self.tz)
        return start, end

    def minutes_since_open(self, ts: datetime) -> int:
        local = self._to_local(ts)
        start = datetime.combine(local.date(), self.market_open, tzinfo=self.tz)
        delta = local - start
        return max(0, int(delta.total_seconds() // 60))

    def _to_local(self, ts: datetime) -> datetime:
        if ts.tzinfo is None:
            # Assume naive timestamps are IST (common for NSE data feeds)
            return ts.replace(tzinfo=self.tz)
        return ts.astimezone(self.tz)


def parse_holidays(values: list[str] | None) -> set[date]:
    out: set[date] = set()
    for v in values or []:
        out.add(date.fromisoformat(v))
    return out
