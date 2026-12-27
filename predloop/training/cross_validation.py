"""Seeded group folds, inner validation and subsampling."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold


def shuffled_group_splits(X, y, groups, n_splits, seed):
    """GroupKFold with a seed-dependent group order, with compatibility fallback."""
    try:
        return list(GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y, groups))
    except TypeError:
        unique = np.unique(groups)
        np.random.RandomState(seed).shuffle(unique)
        fold_for = {g: i % n_splits for i, g in enumerate(unique)}
        return [
            (
                np.where(np.array([fold_for[g] != k for g in groups]))[0],
                np.where(np.array([fold_for[g] == k for g in groups]))[0],
            )
            for k in range(n_splits)
        ]


def inner_validation_split(train_idx, groups, y, seed, n_inner):
    """Hold whole chromosome groups out of an outer training fold for early stopping."""
    local_groups = groups[train_idx]
    unique = np.unique(local_groups)
    if len(unique) < 2:
        return train_idx, None
    n_val = max(1, len(unique) // max(2, int(n_inner)))
    rng = np.random.RandomState(seed)
    for _ in range(20):
        order = rng.permutation(unique)
        mask = np.isin(local_groups, order[:n_val])
        inner_val, inner_train = train_idx[mask], train_idx[~mask]
        if (
            len(inner_val)
            and len(inner_train)
            and len(np.unique(y[inner_val])) == 2
            and len(np.unique(y[inner_train])) == 2
        ):
            return inner_train, inner_val
    return train_idx, None


def stratified_subsample(indices, y, fraction, rng):
    """Fraction of an index array that always keeps both classes present."""
    classes = np.unique(y[indices])
    if len(classes) < 2:
        raise ValueError("cannot subsample a single-class training fold")
    parts = []
    for cls in classes:
        pool = indices[y[indices] == cls]
        take = min(len(pool), max(1, int(round(len(pool) * fraction))))
        parts.append(rng.choice(pool, take, replace=False))
    return np.sort(np.concatenate(parts))
