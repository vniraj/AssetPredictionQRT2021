import numpy as np
import pandas as pd
import pytest

from qrt2021 import Dataset

N_TRAIN, N_TEST, N_ILLIQUID, N_LIQUID = 120, 40, 12, 6


@pytest.fixture(scope="session")
def raw():
    """Small synthetic files in the challenge's format, with a real signal."""
    rng = np.random.default_rng(0)
    n = N_TRAIN + N_TEST
    F = rng.normal(size=(n, N_ILLIQUID)) + rng.normal(size=(n, 1))
    R = F @ rng.normal(size=(N_ILLIQUID, N_LIQUID)) + rng.normal(size=(n, N_LIQUID))
    for j in range(0, N_ILLIQUID, 2):  # assets go missing in blocks of days
        F[j * 10 : j * 10 + 25, j] = np.nan

    days = rng.permutation(n).astype("int64")  # as read from CSV, also on Windows
    X = pd.DataFrame(np.repeat(F, N_LIQUID, axis=0), columns=[f"RET_{i}" for i in range(N_ILLIQUID)])
    X.insert(0, "ID_DAY", np.repeat(days, N_LIQUID))
    X["ID_TARGET"] = np.tile(np.arange(100, 100 + N_LIQUID), n).astype("int64")
    X.index.name = "ID"
    y = pd.Series(R.ravel(), index=X.index, name="RET_TARGET")

    # Drop one target row, as in the real files
    X, y = X.drop(index=3), y.drop(index=3)
    train = X.index < N_TRAIN * N_LIQUID
    sectors = pd.DataFrame(
        {"CLASS_LEVEL_1": np.arange(N_ILLIQUID) % 3, "CLASS_LEVEL_2": np.arange(N_ILLIQUID)},
        index=pd.Index(range(N_ILLIQUID), name="ID_asset"),
    )
    return X[train], y[train], X[~train], sectors


@pytest.fixture(scope="session")
def data(raw):
    return Dataset.from_raw(*raw)
