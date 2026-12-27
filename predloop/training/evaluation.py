"""Metrics, bootstrap estimates and class balance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def safe_ap(y, p):
    return average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan


def bootstrap_ci(y, pred, n, seed):
    rng = np.random.RandomState(seed)
    aucs, aps = [], []
    for _ in range(n):
        idx = rng.randint(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], pred[idx]))
            aps.append(average_precision_score(y[idx], pred[idx]))
    if not aucs:
        return {
            "AUC_mean": np.nan,
            "AUC_low": np.nan,
            "AUC_high": np.nan,
            "AP_mean": np.nan,
            "AP_low": np.nan,
            "AP_high": np.nan,
            "valid_resamples": 0,
        }
    return {
        "AUC_mean": np.mean(aucs),
        "AUC_low": np.percentile(aucs, 2.5),
        "AUC_high": np.percentile(aucs, 97.5),
        "AP_mean": np.mean(aps),
        "AP_low": np.percentile(aps, 2.5),
        "AP_high": np.percentile(aps, 97.5),
        "valid_resamples": len(aucs),
    }


def class_balance(dataset_id, train, test, ident=None):
    ident = ident or {"dataset": dataset_id, "tier": dataset_id, "samples": ""}
    rows = []
    for split, frame in (("train_dev", train), ("independent_test", test)):
        pos = int((frame.label == 1).sum())
        neg = int((frame.label == 0).sum())
        rows.append(
            {
                **ident,
                "split": split,
                "sample": "all",
                "n": len(frame),
                "positive": pos,
                "negative": neg,
                "positive_fraction": pos / max(1, len(frame)),
                "imbalance_ratio": neg / max(1, pos),
            }
        )
        if "sample" in frame.columns:
            for sample, group in frame.groupby(frame["sample"].astype(str)):
                p = int((group.label == 1).sum())
                n = int((group.label == 0).sum())
                rows.append(
                    {
                        **ident,
                        "split": split,
                        "sample": str(sample),
                        "n": len(group),
                        "positive": p,
                        "negative": n,
                        "positive_fraction": p / max(1, len(group)),
                        "imbalance_ratio": n / max(1, p),
                    }
                )
    return pd.DataFrame(rows)
