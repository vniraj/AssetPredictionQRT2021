"""Cross-validation split by day, so that no day is on both sides of a split."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
import pandas as pd

from .data import Dataset
from .metrics import weighted_accuracy
from .model import ModelConfig, PeriodAwareElasticNet


def assign_folds(n_days: int, n_folds: int = 5, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n_days) % n_folds


def cross_val_predict(
    data: Dataset,
    S_train: np.ndarray,
    config: ModelConfig = ModelConfig(),
    n_folds: int = 5,
    seed: int = 1,
) -> pd.DataFrame:
    """Out-of-sample predictions for every training day."""
    fold = assign_folds(len(data.F_train), n_folds, seed)
    parts = []
    for k in range(n_folds):
        new, fit = fold == k, fold != k
        model = PeriodAwareElasticNet(data.group_weights, config)
        model.fit(data.F_train[fit], data.R_train[fit])
        parts.append(model.predict(data.F_train[new], S_train[np.ix_(new, fit)]))
    return pd.concat(parts).loc[data.R_train.index]


def select_alpha(
    data: Dataset,
    S_train: np.ndarray,
    alphas: Iterable[float] = (0.05, 0.08, 0.12),
    config: ModelConfig = ModelConfig(),
    n_folds: int = 5,
    seed: int = 1,
) -> tuple[float, pd.Series]:
    """Best penalty strength, shared by all targets, and the score of each one."""
    scores = pd.Series(
        {
            alpha: weighted_accuracy(
                data.R_train,
                cross_val_predict(data, S_train, replace(config, alpha=alpha), n_folds, seed),
            )
            for alpha in alphas
        },
        name="cv_score",
    ).rename_axis("alpha")
    return float(scores.idxmax()), scores
