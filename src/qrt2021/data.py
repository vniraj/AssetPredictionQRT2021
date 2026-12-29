"""Load the challenge files and reshape them to one row per day.

The raw files have one row per (day, target asset) pair, so every day's illiquid
returns are repeated about 100 times. All modelling works on days x assets
tables instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DAY, TARGET, RETURN = "ID_DAY", "ID_TARGET", "RET_TARGET"
PREFIX = "RET_"


def illiquid_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c.startswith(PREFIX)]


def daily_returns(X: pd.DataFrame) -> pd.DataFrame:
    """Illiquid returns, one row per day, with missing values kept."""
    return X.drop_duplicates(DAY).set_index(DAY)[illiquid_columns(X)].sort_index()


def fill_with_day_mean(F: pd.DataFrame) -> pd.DataFrame:
    """Replace each missing return by that day's average illiquid return."""
    day_mean = F.mean(axis=1)
    return F.apply(lambda col: col.fillna(day_mean))


def daily_targets(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Liquid returns, one row per day.

    A missing target return becomes 0, which gives it no weight in the metric.
    """
    table = X.assign(**{RETURN: y}).pivot(index=DAY, columns=TARGET, values=RETURN)
    return table.sort_index().fillna(0)


def missing_pattern(X: pd.DataFrame, targets: pd.Index) -> pd.DataFrame:
    """1 where an illiquid return or a target asset is missing that day, else 0."""
    missing = daily_returns(X).isna()
    present = pd.crosstab(X[DAY], X[TARGET]).reindex(
        index=missing.index, columns=targets, fill_value=0
    )
    values = np.hstack([missing, present == 0]).astype(float)
    return pd.DataFrame(values, index=missing.index)


def sector_group_weights(sectors: pd.DataFrame, illiquid: list[str]) -> np.ndarray:
    """Averaging weights, one row per group of illiquid assets.

    Groups are the whole market plus every class, at any level, that holds at
    least two illiquid assets. Groups with identical members are kept once.
    """
    sectors = sectors.loc[[int(c.removeprefix(PREFIX)) for c in illiquid]]
    members = [np.ones(len(illiquid))]
    for level in sectors.columns:
        for group in sectors[level].unique():
            in_group = (sectors[level] == group).to_numpy(dtype=float)
            if in_group.sum() >= 2:
                members.append(in_group)
    unique = np.unique(members, axis=0)
    return unique / unique.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Dataset:
    """Challenge data as days x assets tables."""

    F_train: pd.DataFrame  # illiquid returns, missing values filled
    R_train: pd.DataFrame  # liquid returns, missing values set to 0
    F_test: pd.DataFrame
    pattern_train: pd.DataFrame  # which assets are missing on each day
    pattern_test: pd.DataFrame
    group_weights: np.ndarray  # groups x illiquid assets
    test_rows: pd.DataFrame  # day and target of each row to submit

    @classmethod
    def from_raw(
        cls,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        sectors: pd.DataFrame,
    ) -> Dataset:
        illiquid = illiquid_columns(X_train)
        if illiquid_columns(X_test) != illiquid:
            raise ValueError("training and test files have different illiquid columns")
        R_train = daily_targets(X_train, y_train)
        return cls(
            F_train=fill_with_day_mean(daily_returns(X_train)),
            R_train=R_train,
            F_test=fill_with_day_mean(daily_returns(X_test)),
            pattern_train=missing_pattern(X_train, R_train.columns),
            pattern_test=missing_pattern(X_test, R_train.columns),
            group_weights=sector_group_weights(sectors, illiquid),
            test_rows=X_test[[DAY, TARGET]],
        )

    def submission(self, pred: pd.DataFrame) -> pd.Series:
        """Signs of ``pred`` (days x targets) in the challenge's row format."""
        row = pred.index.get_indexer(self.test_rows[DAY])
        col = pred.columns.get_indexer(self.test_rows[TARGET])
        if (row < 0).any() or (col < 0).any():
            raise ValueError("predictions do not cover every test row")
        signs = np.where(pred.to_numpy()[row, col] >= 0, 1, -1)
        return pd.Series(signs, index=self.test_rows.index, name=RETURN)


def find_sector_file(data_dir: Path) -> Path:
    name = "supplementary_data*.csv"
    found = sorted(data_dir.glob(name)) + sorted(data_dir.glob(f"supplementary_data*/{name}"))
    if not found:
        raise FileNotFoundError(f"no {name} in {data_dir} or its supplementary folder")
    return found[0]


def load_dataset(data_dir: str | Path = "data") -> Dataset:
    """Read the challenge files from ``data_dir`` (layout in data/README.md)."""
    data_dir = Path(data_dir)
    return Dataset.from_raw(
        X_train=pd.read_csv(data_dir / "X_train.csv", index_col=0),
        y_train=pd.read_csv(data_dir / "Y_train.csv", index_col=0)[RETURN],
        X_test=pd.read_csv(data_dir / "X_test.csv", index_col=0),
        sectors=pd.read_csv(find_sector_file(data_dir), index_col="ID_asset"),
    )
