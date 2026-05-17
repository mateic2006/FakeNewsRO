"""Stratified K-Fold Cross-Validation helper.

Wraps `sklearn.model_selection.StratifiedKFold` to fix the random_state
based on a deterministic seed and yield (train_idx, val_idx) numpy arrays.
"""
from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold


def stratified_kfold_indices(
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) for `n_splits` stratified folds.

    Parameters
    ----------
    y : np.ndarray, shape [N]
        Integer class labels — used for stratification.
    n_splits : int
        Number of folds (5 per spec).
    seed : int
        Random state for shuffle. Same seed → same splits.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    # X is unused by StratifiedKFold; pass a dummy index array.
    X = np.arange(len(y))
    for train_idx, val_idx in skf.split(X, y):
        yield train_idx, val_idx
