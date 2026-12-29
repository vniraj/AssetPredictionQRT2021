"""The main model: an elastic net corrected for similar days and linked targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet


@dataclass(frozen=True)
class ModelConfig:
    alpha: float = 0.12  # elastic net penalty strength
    l1_ratio: float = 0.3  # 1 = lasso, 0 = ridge
    clip: float = 4.0  # cap scaled returns at this many standard deviations
    nearest: float = 0.03  # share of fitting days that count most as similar
    local_penalty: float = 5.0  # larger = smaller similar-days correction
    n_shared: int = 20  # common movements of the liquid assets to keep
    shared_weight: float = 0.5  # 0 = predict each target separately


def round_significant(S: np.ndarray, digits: int = 7) -> np.ndarray:
    """Round positive numbers to a number of significant digits."""
    scale = 10.0 ** (digits - 1 - np.floor(np.log10(S)))
    return np.round(S * scale) / scale


def similar_day_weights(S: np.ndarray, nearest: float) -> np.ndarray:
    """Weights that fall off with similarity rank. Each row sums to 1.

    Many days are equally similar, but floating-point noise separates them in an
    order that changes between runs. Rounding first makes them share a rank.
    """
    rank = pd.DataFrame(-round_significant(S)).rank(axis=1).to_numpy() / S.shape[1]  # ties share a rank
    weights = np.exp(-rank / nearest)
    return weights / weights.sum(axis=1, keepdims=True)


class PeriodAwareElasticNet:
    """One elastic net per liquid asset, plus two corrections.

    1. Returns are scaled by asset, then by the typical size of the day's
       illiquid returns, so volatile days do not dominate the fit.
    2. An elastic net predicts each target from the illiquid returns and their
       sector averages.
    3. For each new day, a strongly penalised ridge regression on the elastic
       net's errors, weighted towards similar days, corrects the prediction.
    4. Predictions are pulled towards the main common movements of the targets.

    All scalings are estimated on the fitting days only. Predictions are in
    scaled units: only their sign and relative size are meaningful.
    """

    def __init__(self, group_weights: np.ndarray, config: ModelConfig = ModelConfig()):
        self.group_weights = group_weights
        self.config = config

    def _scale_by_day(self, F: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Z = (F / self._asset_std).to_numpy()
        day_size = np.sqrt((Z.clip(-6, 6) ** 2).mean(axis=1, keepdims=True))
        return self._clip(Z / day_size), day_size

    def _clip(self, Z: np.ndarray) -> np.ndarray:
        return Z.clip(-self.config.clip, self.config.clip)

    def _with_groups(self, Z: np.ndarray) -> np.ndarray:
        return np.hstack([Z, Z @ self.group_weights.T / self._group_std])

    def fit(self, F: pd.DataFrame, R: pd.DataFrame) -> PeriodAwareElasticNet:
        """Fit on illiquid returns ``F`` and liquid returns ``R`` (days x assets)."""
        if not F.index.equals(R.index):
            raise ValueError("F and R must have the same days in the same order")
        cfg = self.config
        self._asset_std = F.std()
        Z, day_size = self._scale_by_day(F)
        self._z_std = Z.std(axis=0)
        self._Z = self._clip(Z / self._z_std)
        self._group_std = (self._Z @ self.group_weights.T).std(axis=0)

        T = R.to_numpy() / day_size
        T = self._clip(T / T.std(axis=0))

        inputs = self._with_groups(self._Z)
        self._net = ElasticNet(
            alpha=cfg.alpha, l1_ratio=cfg.l1_ratio, precompute=True, max_iter=5000
        ).fit(inputs, T)
        self._errors = T - self._net.predict(inputs)

        # eigh sorts from smallest to largest: the last columns are the main movements
        self._shared = np.linalg.eigh(T.T @ T)[1][:, -cfg.n_shared :]
        self._targets = R.columns
        return self

    def predict(self, F: pd.DataFrame, S: np.ndarray) -> pd.DataFrame:
        """Predict new days, given their similarity ``S`` to the fitting days.

        ``S`` has one row per day of ``F`` and one column per fitting day.
        """
        cfg = self.config
        if S.shape != (len(F), len(self._Z)):
            raise ValueError(f"S has shape {S.shape}, expected {(len(F), len(self._Z))}")
        Z, _ = self._scale_by_day(F)
        Z = self._clip(Z / self._z_std)
        pred = self._net.predict(self._with_groups(Z))

        penalty = cfg.local_penalty * np.eye(Z.shape[1])
        for i, w in enumerate(similar_day_weights(S, cfg.nearest)):
            ZW = self._Z.T * w
            pred[i] += Z[i] @ np.linalg.solve(ZW @ self._Z + penalty, ZW @ self._errors)

        projected = pred @ self._shared @ self._shared.T
        pred = (1 - cfg.shared_weight) * pred + cfg.shared_weight * projected
        return pd.DataFrame(pred, index=F.index, columns=self._targets)
