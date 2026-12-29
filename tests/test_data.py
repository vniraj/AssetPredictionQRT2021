import numpy as np
import pandas as pd
import pytest

from qrt2021 import load_dataset
from qrt2021.data import fill_with_day_mean


def test_tables_are_days_by_assets(data):
    assert data.F_train.shape == (120, 12)
    assert data.R_train.shape == (120, 6)
    assert data.pattern_train.shape == (120, 18)
    assert data.F_train.index.equals(data.R_train.index)
    assert not data.F_train.isna().any().any()


def test_fill_uses_the_mean_of_the_same_day():
    F = pd.DataFrame({"RET_0": [1.0, np.nan], "RET_1": [3.0, 4.0], "RET_2": [np.nan, 6.0]})
    filled = fill_with_day_mean(F)
    assert filled.loc[0, "RET_2"] == 2.0
    assert filled.loc[1, "RET_0"] == 5.0


def test_missing_target_is_zero_and_flagged(raw, data):
    day = raw[0]["ID_DAY"].iloc[0]  # ID 3, target 103, was dropped from this day
    assert data.R_train.loc[day, 103] == 0
    assert data.pattern_train.loc[day].iloc[12 + 3] == 1


def test_group_weights(data):
    # the market and three level-1 groups; single-asset groups are left out
    assert data.group_weights.shape == (4, 12)
    np.testing.assert_allclose(data.group_weights.sum(axis=1), 1)


def test_submission_follows_the_test_rows(raw, data):
    X_test = raw[2]
    pred = pd.DataFrame(-1.0, index=data.F_test.index, columns=data.R_train.columns)
    day, target = X_test["ID_DAY"].iloc[7], X_test["ID_TARGET"].iloc[7]
    pred.loc[day, target] = 1.0
    sub = data.submission(pred)
    assert sub.index.equals(X_test.index)
    assert (sub == 1).sum() == 1 and sub.iloc[7] == 1


def test_submission_rejects_missing_days(data):
    pred = pd.DataFrame(1.0, index=data.F_test.index[1:], columns=data.R_train.columns)
    with pytest.raises(ValueError):
        data.submission(pred)


def test_load_dataset_round_trip(raw, data, tmp_path):
    X_train, y_train, X_test, sectors = raw
    X_train.to_csv(tmp_path / "X_train.csv")
    y_train.to_csv(tmp_path / "Y_train.csv")
    X_test.to_csv(tmp_path / "X_test.csv")
    (tmp_path / "supplementary_data_x").mkdir()
    sectors.to_csv(tmp_path / "supplementary_data_x" / "supplementary_data_y.csv")
    loaded = load_dataset(tmp_path)
    pd.testing.assert_frame_equal(loaded.F_train, data.F_train)
    pd.testing.assert_frame_equal(loaded.R_train, data.R_train)
