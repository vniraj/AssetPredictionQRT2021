"""Estimate which days come from the same period.

Days are shuffled and undated, but assets go missing in temporary blocks, so days
that share missing assets tend to be close in time. The blocks overlap, so two
days with no missing asset in common can still be linked through the days in
between. No returns are used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Dataset


@dataclass(frozen=True)
class SimilarityConfig:
    n_links: int = 30  # links from each day to its best matching days
    chain: float = 0.8  # 0 = direct links only, close to 1 = long chains


def chain_similarity(
    pattern: np.ndarray, config: SimilarityConfig = SimilarityConfig()
) -> np.ndarray:
    """Days x days similarity from a days x assets table of missing values.

    1. Compare days by the missing assets they share, rare ones counting more.
    2. Link each day to its best matches.
    3. Follow the links with a random walk that stops with probability
       ``1 - chain`` at each step. Days it reaches often count as similar.

    ``result[i, j]`` is how similar day ``j`` is to day ``i``.
    """
    pattern = np.asarray(pattern, dtype=float)
    n_days = len(pattern)
    if n_days < config.n_links:
        raise ValueError(f"need at least {config.n_links} days, got {n_days}")

    rarity = np.sqrt(np.log(1 / pattern.mean(axis=0).clip(1e-4)))
    # Days with nothing missing match each other through this extra column.
    nothing_missing = (pattern.sum(axis=1, keepdims=True) == 0).astype(float)
    Q = np.hstack([pattern * rarity, nothing_missing])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    links = (Q @ Q.T).clip(0) ** 4
    np.fill_diagonal(links, 0)
    weakest_kept = np.sort(links, axis=1)[:, [-config.n_links]]
    links = np.where(links >= weakest_kept, links, 0)
    links = np.maximum(links, links.T) + 1e-9

    degree = links.sum(axis=1)
    walk = np.linalg.inv(np.eye(n_days) - config.chain * links / degree[:, None])
    return walk / degree  # do not favour days that simply have many links


def dataset_similarity(
    data: Dataset, config: SimilarityConfig = SimilarityConfig()
) -> tuple[np.ndarray, np.ndarray]:
    """Similarity of the training and of the test days to each training day.

    The test days' missing patterns serve as extra links between training days.
    """
    S = chain_similarity(pd.concat([data.pattern_train, data.pattern_test]), config)
    n = len(data.pattern_train)
    return S[:n, :n], S[n:, :n]
