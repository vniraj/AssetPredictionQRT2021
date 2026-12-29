"""Baseline: least squares on the illiquid assets most correlated with each target."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


class TopCorrelates:
    """Linear regression on the ``n`` most correlated illiquid assets per target."""

    def __init__(self, n: int = 14):
        self.n = n

    def fit(self, F: pd.DataFrame, R: pd.DataFrame) -> TopCorrelates:
        self._models = {}
        for target in R.columns:
            top = F.corrwith(R[target]).abs().nlargest(self.n).index
            self._models[target] = (top, LinearRegression().fit(F[top], R[target]))
        return self

    def predict(self, F: pd.DataFrame) -> pd.DataFrame:
        pred = {t: model.predict(F[top]) for t, (top, model) in self._models.items()}
        return pd.DataFrame(pred, index=F.index).rename_axis(columns="ID_TARGET")


def cross_val_predict_baseline(
    F: pd.DataFrame, R: pd.DataFrame, fold: np.ndarray, n: int = 14
) -> pd.DataFrame:
    """Out-of-sample baseline predictions, given each day's fold number."""
    parts = [
        TopCorrelates(n).fit(F[fold != k], R[fold != k]).predict(F[fold == k])
        for k in np.unique(fold)
    ]
    return pd.concat(parts).loc[R.index]
