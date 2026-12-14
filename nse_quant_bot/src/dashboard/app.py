from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

DB_DEFAULT = "nse_quant_bot/state/telemetry.db"
STATE_DEFAULT = "nse_quant_bot/state/trading_state.db"


def load_table(db_path: str, table: str) -> pd.DataFrame:
    p = Path(db_path)
    if not p.exists():
        return pd.DataFrame()
    with sqlite3.connect(p) as conn:
        try:
            return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT 500", conn)
        except Exception:
            return pd.DataFrame()


def main() -> None:
    st.set_page_config(page_title="NSE Quant Bot", layout="wide")
    st.title("NSE Quant Bot Dashboard")
    db_path = st.sidebar.text_input("Telemetry DB", DB_DEFAULT)
    state_path = st.sidebar.text_input("State DB", STATE_DEFAULT)
    st.sidebar.caption("Manual controls are local state flags (paper mode).")

    # Controls
    if st.sidebar.button("Pause (set kill switch flag)"):
        st.sidebar.warning("Set panic flag via CLI/state store in paper-live process. (UI placeholder)")
    if st.sidebar.button("Flatten All (request)"):
        st.sidebar.warning("Flatten request is handled by the running paper-live process. (UI placeholder)")

    col1, col2 = st.columns(2)
    equity = load_table(db_path, "equity_curve")
    with col1:
        st.subheader("Equity Curve")
        if not equity.empty:
            eq = equity.iloc[::-1].copy()
            eq["timestamp"] = pd.to_datetime(eq["timestamp"])
            st.line_chart(eq.set_index("timestamp")["equity"])
            st.metric("Latest Equity", f"{eq['equity'].iloc[-1]:.2f}")
        else:
            st.info("No equity data yet.")

    with col2:
        st.subheader("Recent Fills")
        fills = load_table(db_path, "fills")
        st.dataframe(fills.head(50), use_container_width=True)

    st.subheader("Open Positions (from state DB)")
    pos = load_table(state_path, "positions")
    if not pos.empty:
        st.dataframe(pos, use_container_width=True)
    else:
        st.info("No open positions.")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Rejected Signals")
        rejs = load_table(db_path, "rejected_signals")
        if not rejs.empty:
            st.dataframe(rejs.head(100), use_container_width=True)
            st.bar_chart(rejs["reason"].value_counts())
        else:
            st.info("No rejections logged.")
    with col4:
        st.subheader("Trades")
        trades = load_table(db_path, "trades")
        st.dataframe(trades.head(100), use_container_width=True)


if __name__ == "__main__":
    main()
