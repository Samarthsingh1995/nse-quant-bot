from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from .feature_pipeline import FeaturePipeline
from .meta_labeler import MetaLabeler, TripleBarrierConfig


@dataclass
class WalkForwardResult:
    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    auc_like: float
    positives: int
    samples: int


class PurgedWalkForward:
    """Time-series walk-forward split with embargo.

    Embargo removes `embargo_bars` after the end of the training set from test start
    to avoid leakage from overlapping label horizons.
    """

    def __init__(self, n_splits: int = 5, embargo_bars: int = 10, min_train: int = 200) -> None:
        self.n_splits = n_splits
        self.embargo_bars = embargo_bars
        self.min_train = min_train

    def split(self, n: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if n < self.min_train + 50:
            # single split fallback
            cut = int(n * 0.7)
            yield np.arange(0, cut), np.arange(min(n, cut + self.embargo_bars), n)
            return
        test_size = max(50, (n - self.min_train - self.embargo_bars) // self.n_splits)
        for k in range(self.n_splits):
            train_end = self.min_train + k * test_size
            test_start = train_end + self.embargo_bars
            test_end = min(n, test_start + test_size)
            if test_start >= n or test_end - test_start < 20:
                break
            yield np.arange(0, train_end), np.arange(test_start, test_end)

    def train(self, df: pd.DataFrame, label_config: TripleBarrierConfig | None = None) -> tuple[MetaLabeler, list[WalkForwardResult]]:
        fp = FeaturePipeline()
        feat = fp.build(df)
        labels = MetaLabeler.triple_barrier_labels(feat, label_config or TripleBarrierConfig())
        X = feat[fp.feature_columns].copy()
        y = labels

        results: list[WalkForwardResult] = []
        chosen = MetaLabeler()
        # evaluate fold models; final model trained on all but last embargo window
        for fold, (tr, te) in enumerate(self.split(len(feat)), start=1):
            model = MetaLabeler()
            model.fit(X.iloc[tr], y.iloc[tr])
            prob = model.predict_proba(X.iloc[te])
            y_test = y.iloc[te]
            mask = y_test.notna()
            # simple AUC-like ranking score (Mann-Whitney U normalized)
            score = _auc_like(y_test[mask], prob[mask]) if mask.sum() > 10 else 0.5
            results.append(
                WalkForwardResult(
                    fold=fold,
                    train_start=int(tr[0]),
                    train_end=int(tr[-1]),
                    test_start=int(te[0]),
                    test_end=int(te[-1]),
                    auc_like=float(score),
                    positives=int(y_test.fillna(0).sum()),
                    samples=int(mask.sum()),
                )
            )
            chosen = model

        # Final fit on full available history except last horizon bars (labels may be NaN there)
        chosen = MetaLabeler()
        chosen.fit(X, y)
        return chosen, results


def _auc_like(y_true: pd.Series, scores: pd.Series) -> float:
    y = y_true.astype(int).values
    s = scores.astype(float).values
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Probability score(pos) > score(neg)
    wins = 0.0
    for p in pos:
        wins += (p > neg).sum() + 0.5 * (p == neg).sum()
    return wins / (len(pos) * len(neg))
