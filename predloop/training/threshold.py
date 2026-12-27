"""Out-of-fold threshold selection and independent operating points."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from predloop.models.registry import TREE_MODELS
from predloop.models.tree_models import tree_spec
from predloop.training.trainer import fit_torch, predict_torch
from predloop.training.weighting import fit_tree

THRESHOLDS = np.arange(101) / 100


def curve(frame, thresholds):
    labels = frame["label"].to_numpy()
    scores = frame["prob"].to_numpy(dtype=float)
    if (
        not len(labels)
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError("Invalid test labels or predicted probabilities")
    order = np.argsort(scores)
    split = np.searchsorted(scores[order], thresholds, side="left")
    cumulative = np.r_[0, np.cumsum(labels[order], dtype=int)]
    tp = cumulative[-1] - cumulative[split]
    fn = cumulative[split]
    tn = split - fn
    fp = len(labels) - split - tp
    precision = np.divide(tp, tp + fp, out=np.zeros(len(tp), dtype=float), where=tp + fp != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(len(tp), dtype=float), where=tp + fn != 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros(len(tp), dtype=float), where=tn + fp != 0)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(tp), dtype=float), where=denom != 0)
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "n": len(labels),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "accuracy": (tp + tn) / len(labels),
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2,
            "f1": f1,
        }
    )


def select_oof_threshold(oof, model, directory):
    """Select a cutoff using only chromosome-grouped training OOF scores."""
    frames = []
    for species, group in oof.groupby("species", sort=True):
        if group["label"].nunique() != 2:
            raise ValueError(f"Threshold selection requires both training OOF classes for {species}")
        scores = curve(group, THRESHOLDS)
        scores.insert(0, "species", species)
        scores.insert(0, "scope", "species")
        frames.append(scores)
    by_species = pd.concat(frames, ignore_index=True)
    macro = by_species.groupby("threshold", sort=True)["balanced_accuracy"].mean().reset_index()
    values = macro["balanced_accuracy"].to_numpy()
    tied = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))
    best = min(tied, key=lambda idx: (abs(idx - 50), -idx))
    selected = float(macro.iloc[best]["threshold"])
    macro.insert(0, "species", "")
    macro.insert(0, "scope", "macro")
    table = pd.concat([macro, by_species], ignore_index=True)
    table.insert(0, "model", model)
    table["selected"] = table["threshold"].eq(selected)
    table.to_csv(directory / f"Table_Training_OOF_Threshold_{model}.csv", index=False)
    oof.to_csv(directory / f"training_oof_{model}.csv", index=False)
    return selected, float(values[best])


def test_groups(frame):
    groups = [("all", "", frame)]
    if "species" in frame:
        groups.extend(("species", name, group) for name, group in frame.groupby("species"))
    return groups


def write_test_operating_points(frame, model, selected, directory):
    reports = []
    for scope, species, group in test_groups(frame):
        report = curve(group, np.asarray([selected, 0.5]))
        report.insert(0, "threshold_source", ["training_oof", "fixed_0.50"])
        report.insert(0, "species", species)
        report.insert(0, "scope", scope)
        report.insert(0, "model", model)
        reports.append(report)
    pd.concat(reports, ignore_index=True).to_csv(
        directory / f"Table_Test_Operating_Points_{model}.csv", index=False
    )


def write_threshold_reports(directory: Path, draw=True):
    import matplotlib.pyplot as plt

    for path in sorted(directory.glob("independent_test_*_primary.csv")):
        model = path.name.removeprefix("independent_test_").removesuffix("_primary.csv")
        frame = pd.read_csv(path, float_precision="round_trip")
        groups = test_groups(frame)
        reports = []
        for scope, species, group in groups:
            report = curve(group, THRESHOLDS)
            report.insert(0, "species", species)
            report.insert(0, "scope", scope)
            report.insert(0, "model", model)
            reports.append(report)
        report = pd.concat(reports, ignore_index=True)
        counts = ["model", "scope", "species", "threshold", "n", "tp", "fp", "tn", "fn"]
        report[counts + ["accuracy"]].to_csv(
            directory / f"Table_Accuracy_vs_Threshold_{model}.csv", index=False
        )
        report[counts + ["precision", "recall", "f1"]].to_csv(
            directory / f"Table_F1_{model}.csv", index=False
        )

        if not draw:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.3))
        try:
            plotted = report
            if len(groups) == 2:
                # For one held-out species the aggregate and species curve coincide.
                plotted = report[report["scope"].eq("species")]
            for (scope, species), group in plotted.groupby(["scope", "species"], sort=False):
                ax.plot(
                    group["threshold"],
                    group["accuracy"],
                    label="All test rows" if scope == "all" else species,
                    linewidth=2.2 if scope == "all" or len(groups) == 2 else 1.2,
                )
            if "decision_threshold" in frame:
                threshold = float(frame["decision_threshold"].iloc[0])
                ax.axvline(
                    threshold,
                    color="#485260",
                    linestyle="--",
                    linewidth=1.0,
                    label=f"Training OOF threshold ({threshold:.2f})",
                )
            ax.set(xlabel="Classification threshold", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1))
            ax.grid(axis="y", alpha=0.25)
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(directory / f"Plot_Accuracy_vs_Threshold_{model}.pdf")
        finally:
            plt.close(fig)


def threshold_oof(
    name, raw_X, y, seq_train, groups, species, splits, best, args, cfg, feature_groups, *, use_scaler
):
    """Refit the selected settings on each training fold, with no test inputs."""
    probabilities = np.full(len(y), np.nan)
    fold_ids = np.full(len(y), -1, dtype=int)
    weighted_species = species if args.training_weight == "equal_species" else None
    for fold, (fit_idx, val_idx) in enumerate(splits):
        if np.intersect1d(groups[fit_idx], groups[val_idx]).size or (fold_ids[val_idx] != -1).any():
            raise ValueError("Threshold OOF splits overlap")
        X = StandardScaler().fit(raw_X[fit_idx]).transform(raw_X) if use_scaler else raw_X
        if name in TREE_MODELS:
            model, _ = tree_spec(name, args.num_cpus, best["seed"], cfg)
            model.set_params(**best["params"])
            fit_tree(
                model,
                X[fit_idx],
                y[fit_idx],
                None if weighted_species is None else weighted_species[fit_idx],
            )
            probabilities[val_idx] = model.predict_proba(X[val_idx])[:, 1]
        else:
            model, _, _, _, device = fit_torch(
                name,
                X,
                y,
                seq_train,
                fit_idx,
                None,
                best["params"],
                feature_groups,
                best["seed"],
                args.patience,
                args.predict_batch,
                species=weighted_species,
            )
            probabilities[val_idx] = predict_torch(
                model, name, X, seq_train, val_idx, device, args.predict_batch
            )
        fold_ids[val_idx] = fold
    if (fold_ids == -1).any() or not np.isfinite(probabilities).all():
        raise ValueError("Threshold OOF predictions do not cover train_dev exactly once")
    return pd.DataFrame(
        {
            "train_row": np.arange(len(y)),
            "species": species,
            "cv_group": groups,
            "fold": fold_ids,
            "label": y,
            "prob": probabilities,
        }
    )
