from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib


@dataclass
class TripleBarrierConfig:
    take_profit_atr: float = 2.0
    stop_loss_atr: float = 1.5
    max_horizon_bars: int = 12


class MetaLabeler:
    """Meta-label model: predicts P(TP before SL) for a candidate signal."""

    def __init__(self, model: Optional[Pipeline] = None) -> None:
        self.model = model or Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=5,
                        min_samples_leaf=20,
                        random_state=42,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.fitted = False

    @staticmethod
    def triple_barrier_labels(df: pd.DataFrame, config: TripleBarrierConfig) -> pd.Series:
        """Return 1 if TP hit before SL within horizon, else 0.

        Uses forward bars t+1..t+horizon. Label at index i describes outcome after i.
        """
        close = df["close"].astype(float).values
        atr = df["atr_14"].astype(float).values
        n = len(df)
        labels = np.full(n, np.nan)
        for i in range(n - 1):
            a = atr[i]
            if not np.isfinite(a) or a <= 0:
                continue
            entry = close[i]  # signal evaluated on close i, execution assumed near this/next open in backtest
            tp = entry + config.take_profit_atr * a
            sl = entry - config.stop_loss_atr * a
            end = min(n, i + 1 + config.max_horizon_bars)
            outcome = 0.0
            for j in range(i + 1, end):
                hi = float(df["high"].iloc[j])
                lo = float(df["low"].iloc[j])
                # Conservative: if both touched same bar, assume SL first
                hit_sl = lo <= sl
                hit_tp = hi >= tp
                if hit_sl and hit_tp:
                    outcome = 0.0
                    break
                if hit_sl:
                    outcome = 0.0
                    break
                if hit_tp:
                    outcome = 1.0
                    break
            labels[i] = outcome
        return pd.Series(labels, index=df.index, name="meta_label")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MetaLabeler":
        mask = y.notna()
        Xf = X.loc[mask].fillna(0.0)
        yf = y.loc[mask].astype(int)
        if len(yf) < 50 or yf.nunique() < 2:
            # Not enough data to fit robustly; keep unfitted and default to neutral prob.
            self.fitted = False
            return self
        self.model.fit(Xf, yf)
        self.fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        if not self.fitted:
            return pd.Series(0.5, index=X.index)
        probs = self.model.predict_proba(X.fillna(0.0))[:, 1]
        return pd.Series(probs, index=X.index)

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "fitted": self.fitted}, path)

    @classmethod
    def load(cls, path: str) -> "MetaLabeler":
        obj = joblib.load(path)
        ml = cls(model=obj["model"])
        ml.fitted = bool(obj.get("fitted", True))
        return ml
