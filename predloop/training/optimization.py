"""Hyperparameter specifications and tree or neural search."""

from __future__ import annotations

import json
import random
import time
from typing import List

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import RandomizedSearchCV

from predloop.models.tree_models import tree_spec
from predloop.training.cross_validation import inner_validation_split
from predloop.training.evaluation import safe_auc
from predloop.training.trainer import fit_torch, predict_torch
from predloop.training.weighting import native_search_result, weighted_search_inputs
from predloop.utils.context import settings
from predloop.utils.logger import format_duration, format_params, log, progress_bar


def load_hyperparams(path):
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or "models" not in cfg:
        raise ValueError("YAML requires a models mapping")
    if "randomforest_by_task" in cfg and (settings.multi or (settings.matched and not settings.gatc)):
        cfg["models"]["randomforest"] = cfg["randomforest_by_task"]["extended"]
    return cfg


def sample_space(spec, rng):
    result = {}
    for name, rule in spec.items():
        kind = rule.get("type", "choice")
        if kind == "choice":
            result[name] = rng.choice(rule["values"])
        elif kind == "int_range":
            low, high, step = int(rule["low"]), int(rule["high"]), int(rule.get("step", 1))
            result[name] = rng.choice(list(range(low, high + 1, step)))
        elif kind == "uniform":
            result[name] = rng.uniform(float(rule["low"]), float(rule["high"]))
        elif kind == "loguniform":
            result[name] = float(
                np.exp(rng.uniform(np.log(float(rule["low"])), np.log(float(rule["high"]))))
            )
        else:
            raise ValueError("Unknown YAML distribution: " + str(kind))
    return result


def tune_tree(
    name, X, y, Xt, splits, n_iter, seed, cfg, cpus, out_dir, model_dir, verbose=3, *, species=None
):
    estimator, space = tree_spec(name, cpus, seed, cfg)
    estimator, space, fit_inputs = weighted_search_inputs(estimator, space, species)
    log(
        "   Random search | candidates=%d | folds=%d | fits=%d | chromosome-grouped cross-validation"
        % (n_iter, len(splits), n_iter * len(splits))
    )
    search = RandomizedSearchCV(
        estimator,
        space,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=splits,
        random_state=seed,
        refit=True,
        n_jobs=1,
        return_train_score=True,
        verbose=verbose,
    )
    started = time.perf_counter()
    search.fit(X, y, **fit_inputs)
    fitted, params = native_search_result(search)
    folds = [search.cv_results_["split%d_test_score" % i][search.best_index_] for i in range(len(splits))]
    log(
        "   Random search complete | elapsed %s | best candidate #%d | CV AUC %.4f"
        % (format_duration(time.perf_counter() - started), search.best_index_ + 1, search.best_score_)
    )
    log("   Best hyperparameters: %s" % format_params(params))
    log(
        "   Per-fold AUC for the best candidate: %s"
        % ", ".join("fold %d/%d=%.4f" % (i + 1, len(folds), v) for i, v in enumerate(folds))
    )
    pd.DataFrame(search.cv_results_).to_csv(
        out_dir / ("%s_seed%d_random_search.csv" % (name, seed)), index=False
    )
    joblib.dump(fitted, model_dir / ("step6_%s_seed%d.pkl" % (name, seed)))
    return {
        "pred": fitted.predict_proba(Xt)[:, 1],
        "folds": folds,
        "params": params,
        "model": fitted,
        "param_count": np.nan,
        "epochs": None,
        "device": None,
    }


def tune_torch(
    name,
    X,
    y,
    Xt,
    seq_train,
    seq_test,
    groups,
    splits,
    trials,
    seed,
    cfg,
    args,
    feature_groups,
    out_dir,
    model_dir,
    *,
    species=None,
):
    rng = random.Random(seed)
    spec = cfg["models"][name]["search_space"]
    candidates: List[dict] = []
    guard = 0
    while len(candidates) < trials and guard < max(200, trials * 200):
        guard += 1
        params = sample_space(spec, rng)
        if name != "mlp" and int(params["d_model"]) % int(params["nhead"]):
            continue
        if params not in candidates:
            candidates.append(params)
    if not candidates:
        raise RuntimeError("The %s search space produced no valid candidate" % name)
    total_fits = len(candidates) * len(splits)
    log(
        "   Random search | candidates=%d | folds=%d | fits=%d | outer folds for scoring, inner validation for early stopping"
        % (len(candidates), len(splits), total_fits)
    )
    trial_rows = []
    search_started = time.perf_counter()
    done_fits = 0
    for trial, params in enumerate(candidates):
        log("   [trial %d/%d] %s" % (trial + 1, len(candidates), format_params(params)))
        fold_auc, fold_epochs = [], []
        for fold, (outer_train, outer_val) in enumerate(splits):
            fold_started = time.perf_counter()
            inner_train, inner_val = inner_validation_split(outer_train, groups, y, seed, args.inner_cv)
            model, best_epoch, inner_auc, _, device = fit_torch(
                name,
                X,
                y,
                seq_train,
                inner_train,
                inner_val,
                params,
                feature_groups,
                seed,
                args.patience,
                args.predict_batch,
                args.epoch_log_every,
                "        [trial %d/%d fold %d/%d] " % (trial + 1, len(candidates), fold + 1, len(splits)),
                species=species,
            )
            scores = predict_torch(model, name, X, seq_train, outer_val, device, args.predict_batch)
            outer_auc = safe_auc(y[outer_val], scores)
            fold_auc.append(outer_auc)
            fold_epochs.append(best_epoch)
            done_fits += 1
            log(
                "      Fold %d/%d | training %d / inner validation %d / outer validation %d rows | best epoch %s | inner AUC %.4f | "
                "outer AUC %.4f | %.1fs | %s"
                % (
                    fold + 1,
                    len(splits),
                    len(inner_train),
                    0 if inner_val is None else len(inner_val),
                    len(outer_val),
                    best_epoch,
                    inner_auc if np.isfinite(inner_auc) else float("nan"),
                    outer_auc if np.isfinite(outer_auc) else float("nan"),
                    time.perf_counter() - fold_started,
                    progress_bar(done_fits, total_fits),
                )
            )
        mean_auc = float(np.nanmean(fold_auc))
        std_auc = float(np.nanstd(fold_auc, ddof=1)) if len(fold_auc) > 1 else np.nan
        log(
            "      -> trial %d/%d CV AUC = %.4f +/- %.4f | best epoch per fold %s"
            % (trial + 1, len(candidates), mean_auc, std_auc, fold_epochs)
        )
        trial_rows.append(
            {
                "trial": trial,
                "cv_auc_mean": mean_auc,
                "cv_auc_std": std_auc,
                "fold_auc": fold_auc,
                "inner_best_epochs": fold_epochs,
                "best_epoch_median": float(np.nanmedian(fold_epochs)),
                "params": json.dumps(params),
            }
        )
    pd.DataFrame(trial_rows).to_csv(out_dir / ("%s_seed%d_random_search.csv" % (name, seed)), index=False)
    best = max(
        trial_rows, key=lambda row: row["cv_auc_mean"] if np.isfinite(row["cv_auc_mean"]) else -np.inf
    )
    params = json.loads(best["params"])
    median_epoch = best["best_epoch_median"]
    params["epochs"] = (
        max(1, int(round(median_epoch))) if np.isfinite(median_epoch) else int(params["epochs"])
    )
    log(
        "   Random search complete | elapsed %s | best trial #%d | CV AUC %.4f +/- %.4f"
        % (
            format_duration(time.perf_counter() - search_started),
            best["trial"] + 1,
            best["cv_auc_mean"],
            best["cv_auc_std"],
        )
    )
    log("   Best hyperparameters: %s" % format_params(params))
    log(
        "   Refitting on all train_dev rows for %d epochs (median of the best epochs across folds)"
        % params["epochs"]
    )
    final_started = time.perf_counter()
    model, epochs, _, history, device = fit_torch(
        name,
        X,
        y,
        seq_train,
        np.arange(len(y)),
        None,
        params,
        feature_groups,
        seed,
        args.patience,
        args.predict_batch,
        args.epoch_log_every,
        "        [final] ",
        species=species,
    )
    log(
        "   Final model training complete | elapsed %s | device %s"
        % (format_duration(time.perf_counter() - final_started), device)
    )
    pred = predict_torch(model, name, Xt, seq_test, np.arange(len(Xt)), device, args.predict_batch)
    import torch

    torch.save(model.state_dict(), model_dir / ("step6_%s_seed%d.pth" % (name, seed)))
    return {
        "pred": pred,
        "folds": best["fold_auc"],
        "params": params,
        "model": model,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "epochs": epochs,
        "device": device,
        "history": history,
    }
