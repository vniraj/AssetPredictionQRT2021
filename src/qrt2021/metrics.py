"""The challenge metric."""

import numpy as np


def weighted_accuracy(returns, pred) -> float:
    """Share of correct signs, weighted by the size of the true return."""
    returns, pred = np.asarray(returns), np.asarray(pred)
    weight = np.abs(returns)
    hit = np.sign(returns) == np.sign(pred)
    return float((weight * hit).sum() / weight.sum())
