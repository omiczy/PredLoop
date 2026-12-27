"""Species weights for each fit and cross-validation fold."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

TRAINING_WEIGHTS = ("none", "equal_species")


def species_labels(frame, required=False):
    if "species" not in frame:
        if required:
            raise ValueError("equal_species requires the Step5 species column")
        return np.repeat("all", len(frame))
    values = frame["species"].astype("string").str.strip()
    if values.isna().any() or values.eq("").any():
        raise ValueError("Step5 species labels must be non-empty")
    return values.to_numpy(dtype=str)


def equal_species_weights(species):
    """Normalize to mean one, with the same total weight for each species present."""
    if len(species) == 0:
        raise ValueError("Cannot compute species weights for an empty training fold")
    _, inverse, counts = np.unique(species, return_inverse=True, return_counts=True)
    return len(species) / (len(counts) * counts[inverse])


def fit_tree(estimator, X, y, species=None):
    if species is None:
        return estimator.fit(X, y)
    return estimator.fit(X, y, sample_weight=equal_species_weights(species))


class FoldWeightedClassifier(ClassifierMixin, BaseEstimator):
    """Receive the species sliced by sklearn for the current fit."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, species):
        self.model_ = fit_tree(clone(self.estimator), X, y, species)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def weighted_search_inputs(estimator, space, species):
    if species is None:
        return estimator, space, {}
    return (
        FoldWeightedClassifier(estimator),
        {f"estimator__{key}": value for key, value in space.items()},
        {"species": species},
    )


def native_search_result(search):
    estimator = search.best_estimator_
    if isinstance(estimator, FoldWeightedClassifier):
        return estimator.model_, {
            key.removeprefix("estimator__"): value for key, value in search.best_params_.items()
        }
    return estimator, dict(search.best_params_)


def species_weight_rows(species, weighting, **identity):
    names, counts = np.unique(species, return_counts=True)
    total = len(species)
    rows = []
    for name, count in zip(names, counts):
        weight = total / (len(names) * count) if weighting == "equal_species" else 1.0
        rows.append(
            {
                **identity,
                "species": name,
                "rows": int(count),
                "weight_per_row": weight,
                "total_weight": float(count * weight),
            }
        )
    return rows
