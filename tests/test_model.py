import numpy as np
import pandas as pd
import pytest

from qrt2021 import (
    ModelConfig,
    PeriodAwareElasticNet,
    SimilarityConfig,
    chain_similarity,
    cross_val_predict,
    select_alpha,
    weighted_accuracy,
)
from qrt2021.baseline import cross_val_predict_baseline
from qrt2021.model import similar_day_weights
from qrt2021.similarity import dataset_similarity
from qrt2021.validation import assign_folds

LINKS = SimilarityConfig(n_links=10)
CONFIG = ModelConfig(alpha=0.05, n_shared=3)


@pytest.fixture(scope="module")
def similarity(data):
    return dataset_similarity(data, LINKS)


def test_weighted_accuracy():
    assert weighted_accuracy([3.0, -1.0, 0.0], [1.0, 1.0, 1.0]) == 0.75


def test_chains_link_days_without_a_shared_gap():
    # Gaps: days 0-4 miss asset 0, days 5-9 miss both 0 and 1, days 10-14 miss 1,
    # days 15-19 miss only asset 2. Days 0 and 10 share nothing directly.
    P = np.zeros((20, 3))
    P[0:10, 0] = 1
    P[5:15, 1] = 1
    P[15:20, 2] = 1
    S = chain_similarity(P, SimilarityConfig(n_links=8))
    assert S[0, 10] > 100 * S[0, 15]


def test_similarity_shapes(data, similarity):
    S_train, S_test = similarity
    assert S_train.shape == (120, 120)
    assert S_test.shape == (40, 120)


def test_similar_day_weights():
    w = similar_day_weights(np.array([[0.1, 0.9, 0.5]]), nearest=0.5)
    assert w.sum() == pytest.approx(1)
    assert w[0, 1] > w[0, 2] > w[0, 0]


def test_rounding_noise_does_not_break_ties():
    S = np.array([[0.3, 0.3 * (1 + 1e-12), 2e-10, 2e-10 * (1 - 1e-12)]])
    w = similar_day_weights(S, nearest=0.5)
    assert w[0, 0] == w[0, 1] > w[0, 2] == w[0, 3]


def test_cross_validation_finds_the_signal(data, similarity):
    pred = cross_val_predict(data, similarity[0], CONFIG)
    assert pred.index.equals(data.R_train.index)
    assert weighted_accuracy(data.R_train, pred) > 0.8


def test_day_scale_does_not_change_signs(data, similarity):
    model = PeriodAwareElasticNet(data.group_weights, CONFIG).fit(data.F_train, data.R_train)
    # Small factor keeps values inside the +-6 cap used to measure a day's size
    a = model.predict(data.F_test, similarity[1])
    b = model.predict(data.F_test * 0.5, similarity[1])
    small = (data.F_test / data.F_train.std()).abs().max(axis=1) < 6
    pd.testing.assert_frame_equal(a[small], b[small])


def test_predict_checks_similarity_shape(data, similarity):
    model = PeriodAwareElasticNet(data.group_weights, CONFIG).fit(data.F_train, data.R_train)
    with pytest.raises(ValueError):
        model.predict(data.F_test, similarity[0])


def test_select_alpha_returns_the_best(data, similarity):
    alpha, scores = select_alpha(data, similarity[0], [0.05, 5.0], CONFIG)
    assert alpha == 0.05
    assert scores[0.05] > scores[5.0]


def test_baseline(data):
    fold = assign_folds(len(data.F_train))
    pred = cross_val_predict_baseline(data.F_train, data.R_train, fold, n=8)
    assert list(pred.columns) == list(data.R_train.columns)
    assert weighted_accuracy(data.R_train, pred) > 0.7
