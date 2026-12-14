from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.table import Table


class Reporter:
    def __init__(self, out_dir: str | Path = "nse_quant_bot/reports") -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.console = Console()

    def print_summary(self, metrics: dict[str, Any], benchmark_name: str = "^NSEI") -> None:
        table = Table(title=f"Backtest Summary (vs {benchmark_name} Buy & Hold)")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        for k, v in metrics.items():
            table.add_row(k, str(v))
        self.console.print(table)

    def write_html_tear_sheet(
        self,
        metrics: dict[str, Any],
        equity_curve: pd.DataFrame,
        trades: pd.DataFrame,
        rejections: pd.DataFrame,
        stress: dict[str, Any] | None = None,
        filename: str = "tear_sheet.html",
    ) -> Path:
        # Basic charts with inline SVG (no JS deps)
        equity_svg = self._line_svg(equity_curve["equity"].astype(float).tolist() if not equity_curve.empty else [], width=900, height=240, stroke="#2e7d32")
        dd = self._drawdown_series(equity_curve["equity"].astype(float)) if not equity_curve.empty else []
        dd_svg = self._line_svg(dd, width=900, height=180, stroke="#c62828", fill_zero=True)

        monthly = self._monthly_heatmap_table(trades) if trades is not None and not trades.empty else "<p>No trades.</p>"
        strat_attr = self._strategy_attribution(trades)
        rej_tbl = rejections["reason"].value_counts().to_frame("count").to_html() if rejections is not None and not rejections.empty else "<p>No rejections logged.</p>"
        stress_html = f"<pre>{stress}</pre>" if stress else "<p>No stress test run.</p>"
        metrics_rows = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in metrics.items())
        trades_html = trades.tail(100).to_html(index=False) if trades is not None and not trades.empty else "<p>No trades.</p>"

        html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>NSE Quant Bot Tear Sheet</title>
<style>
body{{font-family:Arial,sans-serif;margin:24px;color:#222}} table{{border-collapse:collapse;margin:8px 0}} th,td{{border:1px solid #ddd;padding:6px 8px;font-size:13px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .card{{border:1px solid #ddd;padding:12px;border-radius:8px}}
svg{{max-width:100%;height:auto;background:#fafafa;border:1px solid #eee}}
pre{{white-space:pre-wrap}}
</style></head><body>
<h1>NSE Quant Bot - Tear Sheet</h1>
<div class='grid'>
  <div class='card'><h2>Metrics</h2><table>{metrics_rows}</table></div>
  <div class='card'><h2>Strategy Attribution</h2>{strat_attr}</div>
</div>
<div class='card'><h2>Equity Curve</h2>{equity_svg}</div>
<div class='card'><h2>Drawdown (%)</h2>{dd_svg}</div>
<div class='card'><h2>Monthly Returns Heatmap (net P&L)</h2>{monthly}</div>
<div class='card'><h2>Rejected Signals</h2>{rej_tbl}</div>
<div class='card'><h2>Stress Test</h2>{stress_html}</div>
<div class='card'><h2>Recent Trades</h2>{trades_html}</div>
</body></html>"""
        path = self.out_dir / filename
        path.write_text(html)
        return path

    def _line_svg(self, values: list[float], width: int = 800, height: int = 200, stroke: str = "#333", fill_zero: bool = False) -> str:
        if not values:
            return "<p>No data.</p>"
        mn, mx = min(values), max(values)
        if mx == mn:
            mx = mn + 1.0
        pad = 10
        def sx(i: int) -> float:
            return pad + i * (width - 2 * pad) / max(1, len(values) - 1)
        def sy(v: float) -> float:
            return height - pad - (v - mn) * (height - 2 * pad) / (mx - mn)
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(values))
        zero_y = sy(0.0) if mn <= 0 <= mx else None
        zero_line = f"<line x1='{pad}' y1='{zero_y:.1f}' x2='{width-pad}' y2='{zero_y:.1f}' stroke='#999' stroke-dasharray='4'/>" if zero_y is not None else ""
        return f"<svg viewBox='0 0 {width} {height}' width='{width}' height='{height}'><polyline fill='none' stroke='{stroke}' stroke-width='2' points='{pts}'/>{zero_line}</svg>"

    def _drawdown_series(self, equity: pd.Series) -> list[float]:
        peak = equity.cummax()
        dd = ((equity / peak) - 1.0) * 100.0
        return dd.fillna(0.0).tolist()

    def _monthly_heatmap_table(self, trades: pd.DataFrame) -> str:
        df = trades.copy()
        df["exit_time"] = pd.to_datetime(df["exit_time"])
        df["month"] = df["exit_time"].dt.to_period("M").astype(str)
        piv = df.groupby("month")["net_pnl"].sum().to_frame("net_pnl")
        # simple colored table
        rows = []
        for idx, row in piv.iterrows():
            val = float(row["net_pnl"])
            color = "#c8e6c9" if val >= 0 else "#ffcdd2"
            rows.append(f"<tr><td>{idx}</td><td style='background:{color}'>{val:.2f}</td></tr>")
        return "<table><tr><th>Month</th><th>Net P&L</th></tr>" + "".join(rows) + "</table>"

    def _strategy_attribution(self, trades: pd.DataFrame) -> str:
        if trades is None or trades.empty:
            return "<p>No trades.</p>"
        g = trades.groupby("strategy").agg(trades=("trade_id", "count"), net_pnl=("net_pnl", "sum"), avg_pnl=("net_pnl", "mean"))
        if "r_multiple" in trades.columns:
            g["avg_r"] = trades.groupby("strategy")["r_multiple"].mean()
        return g.reset_index().to_html(index=False)
