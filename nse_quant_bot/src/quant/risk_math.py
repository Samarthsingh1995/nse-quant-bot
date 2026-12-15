"""Risk mathematics used by the planner and reports.

These are deliberately conservative, assumption-explicit tools:

* ``expected_value`` is the per-trade edge in rupees.
* ``kelly_growth_rate`` is the theoretical log-growth rate of a fixed-fraction
  bet. It is an upper bound, not a promise.
* ``risk_of_ruin`` simulates a fixed-fraction sequence and reports how often a
  drawdown threshold is hit before a profit target. It makes the cost of
  over-sizing visible.

Nothing here predicts returns. Garbage assumptions in, garbage numbers out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def expected_value(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Expected rupee P/L per trade. ``avg_loss`` is a positive number."""
    if not 0.0 <= win_rate <= 1.0 or avg_win < 0 or avg_loss < 0:
        return 0.0
    return float(win_rate * avg_win - (1.0 - win_rate) * avg_loss)


def kelly_growth_rate(win_rate: float, payoff_ratio: float) -> float:
    """Theoretical log-growth per trade at full Kelly (0 if no edge)."""
    f = _kelly(win_rate, payoff_ratio)
    if f <= 0:
        return 0.0
    return float(win_rate * np.log(1.0 + f * payoff_ratio) + (1.0 - win_rate) * np.log(max(1e-12, 1.0 - f)))


def _kelly(win_rate: float, payoff_ratio: float) -> float:
    if not 0.0 < win_rate < 1.0 or payoff_ratio <= 0:
        return 0.0
    return max(0.0, win_rate - (1.0 - win_rate) / payoff_ratio)


@dataclass(frozen=True)
class RuinResult:
    p_ruin: float
    p_target: float
    p_neither: float
    median_trades_to_resolution: float
    ruin_dd_pct: float
    target_gain_pct: float
    risk_fraction_pct: float
    simulations: int


def risk_of_ruin(
    win_rate: float,
    payoff_ratio: float,
    risk_fraction: float,
    ruin_dd: float = 0.20,
    target_gain: float = 0.20,
    n_sims: int = 5000,
    max_trades: int = 3000,
    seed: int = 7,
) -> RuinResult:
    """Monte Carlo first-passage risk for a fixed-fraction long-only strategy.

    Parameters are fractions, not percentages: ``risk_fraction=0.01`` risks 1%
    of current equity per trade. The simulation stops at the first of:
    equity <= 1 - ruin_dd, equity >= 1 + target_gain, or max_trades.
    """
    if not 0.0 < win_rate < 1.0 or payoff_ratio <= 0 or not 0.0 < risk_fraction < 1.0:
        return RuinResult(0.0, 0.0, 1.0, float(max_trades), ruin_dd * 100, target_gain * 100, risk_fraction * 100, 0)
    if ruin_dd <= 0 or target_gain <= 0:
        raise ValueError("ruin_dd and target_gain must be positive fractions")

    rng = np.random.default_rng(seed)
    wins = rng.random((n_sims, max_trades)) < win_rate
    # Equity path: multiplicative, risk fraction of current equity per trade.
    steps = np.where(wins, 1.0 + risk_fraction * payoff_ratio, 1.0 - risk_fraction)
    equity = np.cumprod(steps, axis=1)

    ruin_level = 1.0 - ruin_dd
    target_level = 1.0 + target_gain
    hit_ruin = equity <= ruin_level
    hit_target = equity >= target_level

    first_ruin = np.where(hit_ruin.any(axis=1), hit_ruin.argmax(axis=1), max_trades)
    first_target = np.where(hit_target.any(axis=1), hit_target.argmax(axis=1), max_trades)
    # First passage: whichever threshold is crossed first.
    ruined = first_ruin < first_target
    targeted = first_target < first_ruin
    resolved = np.where(ruined | targeted, np.minimum(first_ruin, first_target) + 1, max_trades)

    return RuinResult(
        p_ruin=float(ruined.mean()),
        p_target=float(targeted.mean()),
        p_neither=float(1.0 - ruined.mean() - targeted.mean()),
        median_trades_to_resolution=float(np.median(resolved)),
        ruin_dd_pct=float(ruin_dd * 100.0),
        target_gain_pct=float(target_gain * 100.0),
        risk_fraction_pct=float(risk_fraction * 100.0),
        simulations=int(n_sims),
    )
