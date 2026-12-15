from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .base import StrategyContext, BaseStrategy
from .trend_momentum import TrendMomentumStrategy
from .mean_reversion import MeanReversionStrategy
from .orb_vwap import ORBVWAPStrategy
from .vwap_pullback import VWAPPullbackStrategy
from .pairs_stat_arb import PairsStatArbStrategy
from .quality_growth import QualityGrowthStrategy
from ..core.models import Regime, Signal


class EnsembleRouter:
    def __init__(
        self,
        strategy_params: dict[str, dict],
        regime_allocations: dict[str, dict[str, float]],
        min_weight: float = 0.05,
        only: list[str] | None = None,
    ) -> None:
        self.min_weight = min_weight
        self.regime_allocations = regime_allocations
        all_strategies: dict[str, BaseStrategy] = {
            "trend_momentum": TrendMomentumStrategy(strategy_params.get("trend_momentum", {})),
            "mean_reversion": MeanReversionStrategy(strategy_params.get("mean_reversion", {})),
            "orb_vwap": ORBVWAPStrategy(strategy_params.get("orb_vwap", {})),
            "vwap_pullback": VWAPPullbackStrategy(strategy_params.get("vwap_pullback", {})),
            "pairs_stat_arb": PairsStatArbStrategy(strategy_params.get("pairs_stat_arb", {})),
            "quality_growth": QualityGrowthStrategy(strategy_params.get("quality_growth", {})),
        }
        # Explicit strategy filter (CLI --strategy name1,name2).
        if only:
            wanted = {str(name).strip() for name in only if str(name).strip()}
            unknown = wanted.difference(all_strategies)
            if unknown:
                raise ValueError(f"Unknown strategy filter: {sorted(unknown)}")
            all_strategies = {name: strat for name, strat in all_strategies.items() if name in wanted}
        # Honour ``enabled: false`` in strategies.yaml instead of silently running it.
        self.strategies: dict[str, BaseStrategy] = {
            name: strat for name, strat in all_strategies.items()
            if bool(strategy_params.get(name, {}).get("enabled", True))
        }
        if not self.strategies:
            self.strategies = all_strategies

    def weights_for_regime(self, regime: Regime, performance: dict[str, float] | None = None) -> dict[str, float]:
        base = {
            k: float(v) for k, v in self.regime_allocations.get(regime.value, {}).items()
            if k in self.strategies
        }
        if not base:
            # equal weight fallback across enabled strategies
            n = len(self.strategies)
            return {k: 1.0 / n for k in self.strategies}
        # blend with rolling Sharpe/perf score if provided
        if performance:
            blended: dict[str, float] = {}
            for k, w in base.items():
                score = float(performance.get(k, 0.0))
                mult = 1.0 + max(-0.5, min(0.5, score / 3.0))  # Sharpe-like scaling
                blended[k] = max(0.0, w * mult)
            base = blended
        # clamp and normalize
        clamped = {k: (v if v >= self.min_weight else 0.0) for k, v in base.items()}
        total = sum(clamped.values()) or 1.0
        return {k: v / total for k, v in clamped.items()}

    def generate(self, ctx: StrategyContext, performance: dict[str, float] | None = None) -> list[tuple[Signal, float]]:
        """Return [(signal, weight)] for strategies that fired."""
        weights = self.weights_for_regime(ctx.regime, performance)
        out: list[tuple[Signal, float]] = []
        for name, strat in self.strategies.items():
            w = float(weights.get(name, 0.0))
            if w <= 0:
                continue
            sig = strat.generate_signal(ctx)
            if sig is None:
                continue
            # annotate weight into meta/confidence blend
            sig.meta["router_weight"] = w
            sig.confidence = float(max(0.0, min(1.0, sig.confidence * (0.7 + 0.3 * w * len(self.strategies)))))
            out.append((sig, w))
        # sort strongest first
        out.sort(key=lambda x: (x[1] * x[0].confidence), reverse=True)
        return out
