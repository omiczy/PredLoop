"""Classifier metadata for scikit-learn search and scoring."""

from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class TaggedCatBoostClassifier(CatBoostClassifier, ClassifierMixin, BaseEstimator):
    """Keep native CatBoost fitting, prediction and parameters, and supply sklearn tags."""


Estimator = (
    CatBoostClassifier if hasattr(CatBoostClassifier, "__sklearn_tags__") else TaggedCatBoostClassifier
)
