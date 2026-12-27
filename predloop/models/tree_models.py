"""Tree estimators and their parameter distributions."""

from __future__ import annotations

from scipy.stats import loguniform, uniform


def load_tree(path, name):
    """Load a fitted tree, including tagged CatBoost objects saved under an unqualified module name."""
    import joblib

    try:
        return joblib.load(path)
    except ModuleNotFoundError as exc:
        if name != "catboost" or exc.name not in {"models", "models.catboost_model"}:
            raise

    # Bind only missing module names for the duration of deserialization.
    import sys

    from predloop import models
    from predloop.models import catboost_model

    aliases = {"models": models, "models.catboost_model": catboost_model}
    added = {key: value for key, value in aliases.items() if key not in sys.modules}
    try:
        sys.modules.update(added)
        return joblib.load(path)
    finally:
        for key, value in added.items():
            if sys.modules.get(key) is value:
                del sys.modules[key]


def sklearn_space(spec):
    result = {}
    for name, rule in spec.items():
        kind = rule.get("type", "choice")
        if kind == "choice":
            result[name] = rule["values"]
        elif kind == "int_range":
            result[name] = list(range(int(rule["low"]), int(rule["high"]) + 1, int(rule.get("step", 1))))
        elif kind == "uniform":
            result[name] = uniform(float(rule["low"]), float(rule["high"]) - float(rule["low"]))
        elif kind == "loguniform":
            result[name] = loguniform(float(rule["low"]), float(rule["high"]))
        else:
            raise ValueError("Unknown YAML distribution: " + str(kind))
    return result


def tree_spec(name, cpus, seed, cfg):
    space = sklearn_space(cfg["models"][name]["search_space"])
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=cpus,
            random_state=seed,
        ), space
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        # Canonical sklearn parameter names only; subsample_freq=1 makes subsample active.
        return LGBMClassifier(
            objective="binary", n_jobs=cpus, random_state=seed, verbosity=-1, subsample_freq=1
        ), space
    if name == "catboost":
        from predloop.models.catboost_model import Estimator

        return Estimator(
            loss_function="Logloss",
            verbose=False,
            thread_count=cpus,
            random_seed=seed,
            allow_writing_files=False,
        ), space
    if name == "randomforest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_jobs=cpus, random_state=seed), space
    raise ValueError(name)
