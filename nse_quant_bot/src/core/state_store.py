from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, date, timezone
from pathlib import Path
from typing import Any, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

from .models import DailyState, Position, RejectReason


class StateStore:
    """SQLite-backed crash-recovery store for runtime state.

    Stores daily P&L/breaker flags and open positions so paper-live can resume.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self):
        from contextlib import contextmanager
        @contextmanager
        def _ctx():
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        return _ctx()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_state (
                    trading_date TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def set_kv(self, key: str, value: Any) -> None:
        payload = json.dumps(value, default=str)
        now = _utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO kv(key,value,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, payload, now),
            )

    def get_kv(self, key: str, default: Any = None) -> Any:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        if not row:
            return default
        return json.loads(row["value"])

    def save_position(self, position: Position) -> None:
        now = _utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO positions(symbol,payload,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(symbol) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (position.symbol, position.model_dump_json(), now),
            )

    def remove_position(self, symbol: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM positions WHERE symbol=?", (symbol,))

    def load_positions(self) -> list[Position]:
        with self._conn() as conn:
            rows = conn.execute("SELECT payload FROM positions ORDER BY symbol").fetchall()
        return [Position.model_validate_json(r["payload"]) for r in rows]

    def clear_positions(self) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM positions")

    def save_daily_state(self, state: DailyState) -> None:
        now = _utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO daily_state(trading_date,payload,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(trading_date) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (state.trading_date.isoformat(), state.model_dump_json(), now),
            )

    def load_daily_state(self, trading_date: date) -> Optional[DailyState]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload FROM daily_state WHERE trading_date=?",
                (trading_date.isoformat(),),
            ).fetchone()
        if not row:
            return None
        return DailyState.model_validate_json(row["payload"])

    def get_or_create_daily_state(self, trading_date: date, session_start_equity: float) -> DailyState:
        state = self.load_daily_state(trading_date)
        if state is None:
            state = DailyState(trading_date=trading_date, session_start_equity=session_start_equity)
            self.save_daily_state(state)
        return state

    def mark_halted(self, trading_date: date, reason: RejectReason, session_start_equity: float) -> DailyState:
        state = self.get_or_create_daily_state(trading_date, session_start_equity)
        state.halted = True
        state.halt_reason = reason
        if reason == RejectReason.HALTED_DAILY_PROFIT_TARGET:
            state.profit_target_hit = True
        if reason == RejectReason.HALTED_DAILY_MAX_LOSS:
            state.max_loss_hit = True
        self.save_daily_state(state)
        return state
