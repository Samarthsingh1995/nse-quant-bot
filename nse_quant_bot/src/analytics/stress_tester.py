from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .metrics import compute_metrics


@dataclass
class StressResult:
    kind: str
    summary: dict[str, Any]


class StressTester:
    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def monte_carlo_trade_reshuffle(self, trades: pd.DataFrame, initial_equity: float, runs: int = 1000) -> StressResult:
        if trades is None or trades.empty:
            return StressResult("monte_carlo", {"runs": runs, "note": "no_trades"})
        pnls = trades["net_pnl"].astype(float).to_numpy()
        endings = []
        max_dds = []
        for _ in range(runs):
            shuffled = self.rng.permutation(pnls)
            eq = initial_equity + np.cumsum(shuffled)
            peak = np.maximum.accumulate(eq)
            dd = (eq / peak - 1.0).min() * 100.0
            endings.append(float(eq[-1]))
            max_dds.append(float(dd))
        endings_arr = np.array(endings)
        dd_arr = np.array(max_dds)
        return StressResult(
            "monte_carlo",
            {
                "runs": runs,
                "ending_equity_p5": float(np.percentile(endings_arr, 5)),
                "ending_equity_p50": float(np.percentile(endings_arr, 50)),
                "ending_equity_p95": float(np.percentile(endings_arr, 95)),
                "max_dd_pct_p5": float(np.percentile(dd_arr, 5)),  # worse
                "max_dd_pct_p50": float(np.percentile(dd_arr, 50)),
                "prob_loss": float((endings_arr < initial_equity).mean() * 100.0),
            },
        )

    def friction_sensitivity(self, trades: pd.DataFrame, initial_equity: float, multipliers: list[float]) -> StressResult:
        rows = []
        if trades is None or trades.empty:
            return StressResult("friction_sensitivity", {"rows": rows, "note": "no_trades"})
        base_gross = trades["gross_pnl"].astype(float)
        base_fees = trades["fees"].astype(float)
        for m in multipliers:
            net = base_gross - (base_fees * m)
            eq = initial_equity + net.cumsum()
            equity_df = pd.DataFrame({"equity": [initial_equity] + eq.tolist()})
            metrics = compute_metrics(equity_df, pd.DataFrame({"net_pnl": net, "r_multiple": trades.get("r_multiple")}))
            rows.append({"multiplier": m, "total_return_pct": metrics["total_return_pct"], "max_drawdown_pct": metrics["max_drawdown_pct"], "profit_factor": metrics["profit_factor"], "ending_equity": float(eq.iloc[-1])})
        return StressResult("friction_sensitivity", {"rows": rows})

    def walk_forward_oos(self, equity_curve: pd.DataFrame, split_ratio: float = 0.7) -> StressResult:
        if equity_curve is None or len(equity_curve) < 20:
            return StressResult("walk_forward_oos", {"note": "insufficient_data"})
        split = int(len(equity_curve) * split_ratio)
        is_df = equity_curve.iloc[:split].reset_index(drop=True)
        oos_df = equity_curve.iloc[split:].reset_index(drop=True)
        # normalize OOS equity to start at same scale
        if not oos_df.empty:
            oos_norm = oos_df.copy()
            oos_norm["equity"] = oos_norm["equity"].astype(float) / float(oos_norm["equity"].iloc[0]) * float(is_df["equity"].iloc[0])
        else:
            oos_norm = oos_df
        return StressResult(
            "walk_forward_oos",
            {
                "in_sample": compute_metrics(is_df, pd.DataFrame()),
                "out_of_sample": compute_metrics(oos_norm, pd.DataFrame()) if not oos_norm.empty else {},
                "split_index": split,
            },
        )
