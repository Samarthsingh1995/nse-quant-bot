from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

DB_DEFAULT = "nse_quant_bot/state/telemetry.db"
REPORTS_DIR = Path("nse_quant_bot/reports")


def load_table(db_path: str, table: str, limit: int = 2000) -> pd.DataFrame:
    p = Path(db_path)
    if not p.exists():
        return pd.DataFrame()
    with sqlite3.connect(p) as conn:
        try:
            return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT {int(limit)}", conn)
        except Exception:
            return pd.DataFrame()


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def calc_drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return ((equity / peak) - 1.0) * 100.0


def main() -> None:
    st.set_page_config(page_title="NSE Quant Bot", layout="wide")
    st.title("NSE Quant Bot — Paper Trading / Backtest Dashboard")
    st.caption("Paper/research only. No real broker orders. Data shown from local telemetry/reports.")

    db_path = st.sidebar.text_input("Telemetry DB", DB_DEFAULT)
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Quick actions**")
    st.sidebar.code("python main.py plan --universe RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS --interval 15m --capital 500000 --risk 5000 --min-score 0.40", language="bash")
    st.sidebar.code("python main.py backtest --universe RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS --interval 15m --capital 500000 --product CNC", language="bash")
    st.sidebar.code("streamlit run nse_quant_bot/src/dashboard/app.py", language="bash")

    plans = load_table(db_path, "trade_plans", limit=500)
    if plans.empty:
        plans = load_csv(REPORTS_DIR / "trade_plan.csv")

    trades = load_table(db_path, "trades", limit=5000)
    equity = load_table(db_path, "equity_curve", limit=10000)
    fills = load_table(db_path, "fills", limit=2000)
    rejs = load_table(db_path, "rejected_signals", limit=5000)

    # If the main DB has no trades/fills, use the sample dry-run DB so P/L charts show data.
    demo_db = "nse_quant_bot/state/dryrun_demo.db"
    if equity.empty:
        equity = load_table(demo_db, "equity_curve", limit=10000)
    if trades.empty:
        trades = load_table(demo_db, "trades", limit=5000)
    if fills.empty:
        fills = load_table(demo_db, "fills", limit=2000)
    if rejs.empty:
        rejs = load_table(demo_db, "rejected_signals", limit=5000)

    # fallback to CSV reports if DB empty
    if trades.empty:
        trades = load_csv(REPORTS_DIR / "trades.csv")
    if rejs.empty:
        rejs = load_csv(REPORTS_DIR / "rejected_signals.csv")

    # Metrics summary
    st.subheader("P/L Summary (Real cached market data backtest)")
    if not trades.empty:
        t = trades.copy()
        if "net_pnl" in t.columns:
            t["net_pnl"] = pd.to_numeric(t["net_pnl"], errors="coerce").fillna(0.0)
        if "fees" in t.columns:
            t["fees"] = pd.to_numeric(t["fees"], errors="coerce").fillna(0.0)
        if "gross_pnl" in t.columns:
            t["gross_pnl"] = pd.to_numeric(t["gross_pnl"], errors="coerce").fillna(0.0)
        net = float(t["net_pnl"].sum()) if "net_pnl" in t.columns else 0.0
        gross = float(t["gross_pnl"].sum()) if "gross_pnl" in t.columns else 0.0
        fees = float(t["fees"].sum()) if "fees" in t.columns else 0.0
        wins = int((t["net_pnl"] > 0).sum()) if "net_pnl" in t.columns else 0
        losses = int((t["net_pnl"] <= 0).sum()) if "net_pnl" in t.columns else 0
        win_rate = (wins / len(t) * 100.0) if len(t) else 0.0
        start_cap = 500000.0
        end_eq = start_cap + net
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Starting Capital", f"₹{start_cap:,.0f}")
        c2.metric("Ending Equity", f"₹{end_eq:,.2f}", f"₹{net:,.2f}")
        c3.metric("Net P/L", f"₹{net:,.2f}")
        c4.metric("Fees/Costs", f"₹{fees:,.2f}")
        c5.metric("Trades", f"{len(t)}", f"W:{wins} L:{losses}")
        c6.metric("Win Rate", f"{win_rate:.1f}%")
    else:
        st.info("No trades found yet. Run a backtest first.")

    # Delivery trade plans (research output; no order is sent by `plan`)
    st.subheader("Delivery Trade Plans (CNC, research only)")
    if not plans.empty:
        p = plans.copy()
        if "created_at" in p.columns:
            p = p.sort_values("created_at", ascending=False)
        if "risk_inr" in p.columns and "quantity" in p.columns:
            p["risk_inr"] = pd.to_numeric(p["risk_inr"], errors="coerce").fillna(0.0)
        show_cols = [c for c in ["created_at", "symbol", "score", "entry", "price", "stop_loss", "target", "quantity", "notional", "risk_inr", "status", "reason"] if c in p.columns]
        st.caption("Each plan is long-only delivery with an ATR stop and sizing within the ₹5,000/trade risk cap. Review manually; place stops in the broker app after any fill.")
        st.dataframe(p[show_cols].head(100), width="stretch")
    else:
        st.info("No trade plans yet. Run: python main.py plan --universe RELIANCE.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS --interval 15m --min-score 0.40")

    # Equity / drawdown
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Equity Curve")
        if not equity.empty:
            eq = equity.iloc[::-1].copy()
            eq["timestamp"] = pd.to_datetime(eq["timestamp"], errors="coerce")
            eq["equity"] = pd.to_numeric(eq["equity"], errors="coerce")
            eq = eq.dropna(subset=["timestamp", "equity"]).set_index("timestamp")
            st.line_chart(eq["equity"])
        else:
            st.info("No equity curve in DB. (Backtest writes equity to telemetry DB; dry-run saves tear sheet too.)")

    with col2:
        st.subheader("Drawdown %")
        if not equity.empty:
            eq = equity.iloc[::-1].copy()
            eq["timestamp"] = pd.to_datetime(eq["timestamp"], errors="coerce")
            eq["equity"] = pd.to_numeric(eq["equity"], errors="coerce")
            eq = eq.dropna(subset=["timestamp", "equity"])
            dd = calc_drawdown(eq["equity"])
            dd.index = eq["timestamp"]
            st.area_chart(dd)
        else:
            st.info("No drawdown data yet.")

    # PnL charts
    st.subheader("Trade P/L Charts")
    if not trades.empty and "net_pnl" in trades.columns:
        t = trades.copy()
        t["net_pnl"] = pd.to_numeric(t["net_pnl"], errors="coerce").fillna(0.0)
        if "exit_time" in t.columns:
            t["exit_time"] = pd.to_datetime(t["exit_time"], errors="coerce")
            t = t.dropna(subset=["exit_time"]).sort_values("exit_time")
        t["cum_net_pnl"] = t["net_pnl"].cumsum()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Cumulative Net P/L (₹)**")
            if "exit_time" in t.columns:
                st.line_chart(t.set_index("exit_time")["cum_net_pnl"])
            else:
                st.line_chart(t["cum_net_pnl"])
        with c2:
            st.markdown("**Per-trade Net P/L (₹)**")
            st.bar_chart(t["net_pnl"])

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Strategy Attribution (Net P/L ₹)**")
            if "strategy" in t.columns:
                st.bar_chart(t.groupby("strategy")["net_pnl"].sum())
        with c4:
            st.markdown("**Symbol Attribution (Net P/L ₹)**")
            if "symbol" in t.columns:
                st.bar_chart(t.groupby("symbol")["net_pnl"].sum())
    else:
        st.info("Run a backtest to populate trade charts.")

    # Tables
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Recent Trades")
        st.dataframe(trades.head(200), width='stretch')
    with col4:
        st.subheader("Rejection Reasons")
        if not rejs.empty and "reason" in rejs.columns:
            st.bar_chart(rejs["reason"].value_counts().head(15))
            st.dataframe(rejs.head(200), width='stretch')
        else:
            st.info("No rejections logged.")

    st.subheader("Recent Fills")
    st.dataframe(fills.head(200), width='stretch')

    st.markdown("---")
    st.markdown("**Reports**")
    for name in ["tear_sheet.html", "dry_run_tear_sheet.html", "stress_tear_sheet.html"]:
        p = REPORTS_DIR / name
        if p.exists():
            st.write(f"- {p}")


if __name__ == "__main__":
    main()
