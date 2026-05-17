"""Tests for rodbn_transformer/cv.py."""
import numpy as np

from rodbn_transformer.cv import stratified_kfold_indices


def test_yields_5_folds_by_default():
    y = np.array([0, 1] * 50)
    folds = list(stratified_kfold_indices(y, n_splits=5, seed=42))
    assert len(folds) == 5


def test_each_index_is_in_exactly_one_val_fold():
    y = np.array([0, 1] * 50)
    folds = list(stratified_kfold_indices(y, n_splits=5, seed=42))
    val_indices = np.concatenate([val for _, val in folds])
    val_indices.sort()
    assert val_indices.tolist() == list(range(100))


def test_train_and_val_indices_are_disjoint():
    y = np.array([0, 1] * 50)
    for train_idx, val_idx in stratified_kfold_indices(y, n_splits=5, seed=42):
        assert set(train_idx.tolist()).isdisjoint(set(val_idx.tolist()))


def test_split_is_deterministic_at_same_seed():
    y = np.array([0, 1, 2, 3, 4] * 20)
    a = list(stratified_kfold_indices(y, n_splits=5, seed=42))
    b = list(stratified_kfold_indices(y, n_splits=5, seed=42))
    for (ta, va), (tb, vb) in zip(a, b):
        assert np.array_equal(ta, tb)
        assert np.array_equal(va, vb)


def test_split_changes_with_different_seed():
    y = np.array([0, 1, 2, 3, 4] * 20)
    a = list(stratified_kfold_indices(y, n_splits=5, seed=42))
    b = list(stratified_kfold_indices(y, n_splits=5, seed=7))
    # At least one fold's val indices must differ.
    differs = any(not np.array_equal(va, vb) for (_, va), (_, vb) in zip(a, b))
    assert differs


def test_stratification_preserves_class_balance():
    # 80% class 0, 20% class 1
    y = np.array([0] * 80 + [1] * 20)
    for train_idx, val_idx in stratified_kfold_indices(y, n_splits=5, seed=42):
        train_pos_rate = (y[train_idx] == 1).mean()
        val_pos_rate = (y[val_idx] == 1).mean()
        # Within ±5 percentage points of the global 20%.
        assert abs(train_pos_rate - 0.20) < 0.05
        assert abs(val_pos_rate - 0.20) < 0.05
