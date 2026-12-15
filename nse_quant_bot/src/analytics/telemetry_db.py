from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..core.models import TradeLog, Order, Fill, RejectedSignal


class TelemetryDB:
    def __init__(self, db_path: str | Path, csv_dir: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_dir = Path(csv_dir) if csv_dir else self.db_path.parent
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    symbol TEXT, side TEXT, quantity INTEGER,
                    entry_time TEXT, exit_time TEXT,
                    entry_price REAL, exit_price REAL,
                    gross_pnl REAL, fees REAL, net_pnl REAL,
                    r_multiple REAL, strategy TEXT, product TEXT, regime TEXT,
                    ml_prob REAL, exit_reason TEXT, mae REAL, mfe REAL, bars_held INTEGER,
                    meta_json TEXT
                );
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    client_order_id TEXT, created_at TEXT, symbol TEXT, side TEXT,
                    quantity INTEGER, order_type TEXT, limit_price REAL, product TEXT,
                    status TEXT, strategy TEXT, signal_timestamp TEXT, reason TEXT, meta_json TEXT
                );
                CREATE TABLE IF NOT EXISTS fills (
                    fill_id TEXT PRIMARY KEY,
                    order_id TEXT, client_order_id TEXT, timestamp TEXT, symbol TEXT, side TEXT,
                    quantity INTEGER, price REAL, product TEXT, slippage REAL, fees REAL,
                    strategy TEXT, meta_json TEXT
                );
                CREATE TABLE IF NOT EXISTS rejected_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT, symbol TEXT, side TEXT, strategy TEXT, reason TEXT,
                    details TEXT, regime TEXT, ml_prob REAL, meta_json TEXT
                );
                CREATE TABLE IF NOT EXISTS equity_curve (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT, equity REAL, cash REAL, realized_pnl REAL, unrealized_pnl REAL,
                    drawdown_pct REAL, note TEXT
                );
                CREATE TABLE IF NOT EXISTS ml_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT, symbol TEXT, strategy TEXT, ml_prob REAL, accepted INTEGER, meta_json TEXT
                );
                CREATE TABLE IF NOT EXISTS trade_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT, symbol TEXT, side TEXT, entry REAL, stop_loss REAL,
                    target REAL, quantity INTEGER, notional REAL, risk_inr REAL, score REAL,
                    reason TEXT, status TEXT DEFAULT 'PLANNED', meta_json TEXT
                );
                """
            )

    def log_trade(self, trade: TradeLog) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO trades
                   (trade_id,timestamp,symbol,side,quantity,entry_time,exit_time,entry_price,exit_price,gross_pnl,fees,net_pnl,r_multiple,strategy,product,regime,ml_prob,exit_reason,mae,mfe,bars_held,meta_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    trade.trade_id, trade.exit_time.isoformat(), trade.symbol, trade.side.value, trade.quantity,
                    trade.entry_time.isoformat(), trade.exit_time.isoformat(), trade.entry_price, trade.exit_price,
                    trade.gross_pnl, trade.fees, trade.net_pnl, trade.r_multiple, trade.strategy, trade.product.value,
                    trade.regime.value if trade.regime else None, trade.ml_prob, trade.exit_reason, trade.mae, trade.mfe,
                    trade.bars_held, json.dumps(trade.meta, default=str),
                ),
            )
        self._append_csv("trades.csv", trade.model_dump())

    def log_order(self, order: Order) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO orders
                   (order_id,client_order_id,created_at,symbol,side,quantity,order_type,limit_price,product,status,strategy,signal_timestamp,reason,meta_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    order.order_id, order.client_order_id, order.created_at.isoformat(), order.symbol, order.side.value,
                    order.quantity, order.order_type.value, order.limit_price, order.product.value, order.status.value,
                    order.strategy, order.signal_timestamp.isoformat(), order.reason, json.dumps(order.meta, default=str),
                ),
            )

    def log_fill(self, fill: Fill) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO fills
                   (fill_id,order_id,client_order_id,timestamp,symbol,side,quantity,price,product,slippage,fees,strategy,meta_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    fill.fill_id, fill.order_id, fill.client_order_id, fill.timestamp.isoformat(), fill.symbol,
                    fill.side.value, fill.quantity, fill.price, fill.product.value, fill.slippage, fill.fees,
                    fill.strategy, json.dumps(fill.meta, default=str),
                ),
            )

    def log_rejection(self, rej: RejectedSignal) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO rejected_signals(timestamp,symbol,side,strategy,reason,details,regime,ml_prob,meta_json)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    rej.timestamp.isoformat(), rej.symbol, rej.side.value if rej.side else None, rej.strategy,
                    rej.reason.value, rej.details, rej.regime.value if rej.regime else None, rej.ml_prob,
                    json.dumps(rej.meta, default=str),
                ),
            )
        self._append_csv("rejected_signals.csv", {
            "timestamp": rej.timestamp.isoformat(), "symbol": rej.symbol, "side": rej.side.value if rej.side else None,
            "strategy": rej.strategy, "reason": rej.reason.value, "details": rej.details,
            "regime": rej.regime.value if rej.regime else None, "ml_prob": rej.ml_prob,
        })

    def log_equity(self, timestamp: datetime, equity: float, cash: float, realized: float, unrealized: float, drawdown_pct: float, note: str = "") -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO equity_curve(timestamp,equity,cash,realized_pnl,unrealized_pnl,drawdown_pct,note)
                   VALUES (?,?,?,?,?,?,?)""",
                (timestamp.isoformat(), equity, cash, realized, unrealized, drawdown_pct, note),
            )

    def log_ml_score(self, timestamp: datetime, symbol: str, strategy: str, ml_prob: float, accepted: bool, meta: dict[str, Any] | None = None) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO ml_scores(timestamp,symbol,strategy,ml_prob,accepted,meta_json) VALUES (?,?,?,?,?,?)""",
                (timestamp.isoformat(), symbol, strategy, ml_prob, int(accepted), json.dumps(meta or {}, default=str)),
            )

    def log_trade_plan(self, plan: dict[str, Any], status: str = "PLANNED") -> None:
        """Persist a reviewable trade plan (no order is sent here)."""
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO trade_plans
                   (created_at,symbol,side,entry,stop_loss,target,quantity,notional,risk_inr,score,reason,status,meta_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(plan.get("created_at") or datetime.now().isoformat()),
                    plan.get("symbol"),
                    plan.get("side", "BUY"),
                    plan.get("entry", plan.get("price")),
                    plan.get("stop_loss"),
                    plan.get("target"),
                    plan.get("quantity"),
                    plan.get("notional"),
                    plan.get("risk_inr"),
                    plan.get("score"),
                    plan.get("reason"),
                    status,
                    json.dumps({k: v for k, v in plan.items() if k not in {"created_at", "symbol", "side", "entry", "price", "stop_loss", "target", "quantity", "notional", "risk_inr", "score", "reason"}}, default=str),
                ),
            )

    def _append_csv(self, name: str, row: dict[str, Any]) -> None:
        path = self.csv_dir / name
        exists = path.exists()
        # flatten values for csv
        flat = {}
        for k, v in row.items():
            if isinstance(v, (dict, list)):
                flat[k] = json.dumps(v, default=str)
            else:
                flat[k] = v
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(flat)

    def fetch_df(self, table: str):
        import pandas as pd
        with self._conn() as conn:
            return pd.read_sql_query(f"SELECT * FROM {table}", conn)
