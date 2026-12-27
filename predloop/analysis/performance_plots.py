"""Learning curves, chromosome and independent evaluation plots."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from predloop.analysis.plotting import plots_enabled
from predloop.training.evaluation import safe_ap


def plot_learning_curve(frame: pd.DataFrame, out_dir: Path) -> None:
    if not plots_enabled():
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        summary = (
            frame.groupby(["model", "fraction"])
            .agg(train_auc=("train_auc", "mean"), validation_auc=("validation_auc", "mean"))
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(9, 6))
        for name, g in summary.groupby("model"):
            ax.plot(g.fraction, g.validation_auc, marker="o", label=name + " validation")
            ax.plot(g.fraction, g.train_auc, linestyle="--", alpha=0.6, label=name + " train")
        ax.set_xlabel("Fraction of train_dev")
        ax.set_ylabel("AUC")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "Plot_Learning_Curve.pdf")
        plt.close(fig)
    except Exception as exc:
        print("Learning curve plot unavailable:", repr(exc))


_TIER_BAR_COLORS = ["#e3716e", "#7ac7e2", "#54beaa", "#eca680", "#f7df87", "#f3deb7"]


def _mean_sd_limits(means, sds) -> Tuple[float, float]:
    """Axis window around this figure's mean\u00b1SD, wherever that cluster sits."""
    lo = float(np.min(means - sds))
    hi = float(np.max(means + sds))
    span = max(hi - lo, 1e-6)
    pad = max(0.008, span * 0.15)
    left = lo - pad
    right = hi + pad
    min_window = 0.04
    if right - left < min_window:
        extra = min_window - (right - left)
        left -= extra / 2.0
        right += extra / 2.0
    left = max(0.0, float(np.floor(left * 100) / 100.0))
    right = min(1.0, float(np.ceil(right * 100) / 100.0))
    if right - left < min_window and right >= 1.0 - 1e-9:
        left = max(0.0, float(np.floor((1.0 - min_window) * 100) / 100.0))
    elif right - left < min_window and left <= 1e-9:
        right = min(1.0, float(np.ceil(min_window * 100) / 100.0))
    return left, right


def plot_all_datasets_test_auc(summary: pd.DataFrame, out_root: Path) -> None:
    """One color per tier. Each tier's model bars sit together, with a gap between tiers."""
    if not plots_enabled():
        return
    if summary is None or summary.empty:
        return
    if "model" not in summary.columns or "Test_AUC_mean" not in summary.columns:
        return
    if "dataset" not in summary.columns and "tier" not in summary.columns:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_df = summary.dropna(subset=["Test_AUC_mean"]).copy()
        if plot_df.empty:
            return
        if "Test_AUC_sd" not in plot_df.columns:
            plot_df["Test_AUC_sd"] = np.nan
        plot_df["model"] = plot_df["model"].astype(str)
        if "tier" in plot_df.columns:
            plot_df["group"] = plot_df["tier"].map(lambda value: "" if pd.isna(value) else str(value))
            if "dataset" in plot_df.columns:
                missing = plot_df["group"].isin(["", "nan", "None"])
                plot_df.loc[missing, "group"] = plot_df.loc[missing, "dataset"].astype(str)
        else:
            plot_df["group"] = plot_df["dataset"].astype(str)
        plot_df["Test_AUC_mean"] = pd.to_numeric(plot_df["Test_AUC_mean"], errors="coerce")
        plot_df["Test_AUC_sd"] = pd.to_numeric(plot_df["Test_AUC_sd"], errors="coerce").fillna(0.0)
        plot_df = plot_df.dropna(subset=["Test_AUC_mean"])
        plot_df = plot_df.drop_duplicates(["group", "model"], keep="first")
        if plot_df.empty:
            return
        tiers = sorted(plot_df["group"].unique(), key=_chromosome_sort_key)
        models = _ordered_models(plot_df["model"])
        lookup = {
            (row.group, row.model): (float(row.Test_AUC_mean), float(row.Test_AUC_sd))
            for row in plot_df.itertuples(index=False)
        }
        n_tiers = len(tiers)
        n_models = len(models)
        bar_width = 0.36
        pitch = bar_width + 0.07
        group_gap = 0.95
        means_all, sds_all = [], []
        tick_pos, tick_labels = [], []
        fig, ax = plt.subplots(figsize=(max(8.6, 0.62 * n_tiers * n_models), 5.2))
        for index, tier in enumerate(tiers):
            means, sds = [], []
            for model in models:
                mean, sd = lookup.get((tier, model), (np.nan, 0.0))
                means.append(mean)
                sds.append(sd)
            means = np.asarray(means, dtype=float)
            sds = np.asarray(sds, dtype=float)
            means_all.append(means)
            sds_all.append(sds)
            xs = index * (n_models * pitch + group_gap) + np.arange(n_models) * pitch
            color = _TIER_BAR_COLORS[index % len(_TIER_BAR_COLORS)]
            ax.bar(
                xs,
                means,
                width=bar_width,
                color=color,
                edgecolor="#5c5346",
                linewidth=0.45,
                label=tier,
                zorder=2,
            )
            ax.errorbar(
                xs,
                means,
                yerr=np.where(np.isfinite(means), sds, np.nan),
                fmt="none",
                ecolor="#4a4540",
                elinewidth=0.8,
                capsize=1.6,
                capthick=0.8,
                zorder=3,
            )
            tick_pos.extend(xs.tolist())
            tick_labels.extend(models)
        stacked_means = np.concatenate(means_all)
        stacked_sds = np.concatenate(sds_all)
        finite = np.isfinite(stacked_means)
        if not finite.any():
            plt.close(fig)
            return
        left, right = _mean_sd_limits(stacked_means[finite], stacked_sds[finite])
        span = right - left
        step = 0.02 if span <= 0.12 else 0.05 if span <= 0.25 else 0.1
        start = float(np.ceil(left / step) * step)
        yticks = []
        value = start
        while value <= right + 1e-9:
            yticks.append(round(value, 2))
            value += step
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, rotation=40, ha="right")
        ax.set_xlim(tick_pos[0] - 0.35, tick_pos[-1] + 0.35)
        ax.set_ylim(left, right)
        ax.set_yticks(yticks)
        ax.set_ylabel("Independent-test AUC (mean \u00b1 SD over seeds)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=min(4, n_tiers), fontsize=8, frameon=False
        )
        fig.tight_layout()
        fig.savefig(out_root / "Figure_All_Datasets_Test_AUC.pdf")
        plt.close(fig)
    except Exception as exc:
        print("Cross-dataset plot unavailable:", repr(exc))


_CHROM_MODEL_COLORS = {
    "hybrid_cnn": "#e3716e",
    "lightgbm": "#eca680",
    "mlp": "#7ac7e2",
    "randomforest": "#f7df87",
    "transformer": "#54beaa",
    "xgboost": "#f3deb7",
}
_CHROM_EXTRA_COLORS = ["#8d99ae", "#6d6875", "#b5838d"]


def _chromosome_sort_key(name: str):
    text = str(name)
    digits = []
    current = ""
    for char in text:
        if char.isdigit():
            current += char
        elif current:
            digits.append(int(current))
            current = ""
    if current:
        digits.append(int(current))
    if digits:
        return (0, digits, text)
    return (1, [], text)


def _auc_axis_start(min_auc: float) -> float:
    """Previous one-decimal tick strictly below the minimum. 0.652 -> 0.6."""
    start = float(np.floor(min_auc * 10.0) / 10.0)
    if start >= min_auc - 1e-12:
        start -= 0.1
    return round(start, 1)


def plot_per_chromosome_bars(chromosome_rows, out_dir: Path) -> None:
    """Grouped horizontal bars: one test chromosome per row, one color per model."""
    if not chromosome_rows or not plots_enabled():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ch = pd.DataFrame(chromosome_rows)
    if "AUC" not in ch.columns or "model" not in ch.columns or "chromosome" not in ch.columns:
        return
    if "sample" in ch.columns:
        ch = ch[ch["sample"].astype(str) == "all"]
    ch = ch.copy()
    ch["AUC"] = pd.to_numeric(ch["AUC"], errors="coerce")
    ch = ch.dropna(subset=["AUC"])
    if ch.empty:
        return
    ch["chromosome"] = ch["chromosome"].astype(str)
    ch["model"] = ch["model"].astype(str)
    ch = ch.drop_duplicates(["chromosome", "model"], keep="first")
    models = sorted(ch["model"].unique())
    chromosomes = sorted(ch["chromosome"].unique(), key=_chromosome_sort_key)
    extra = 0
    colors = {}
    for model in models:
        if model in _CHROM_MODEL_COLORS:
            colors[model] = _CHROM_MODEL_COLORS[model]
        else:
            colors[model] = _CHROM_EXTRA_COLORS[extra % len(_CHROM_EXTRA_COLORS)]
            extra += 1
    n_models = len(models)
    n_chroms = len(chromosomes)
    bar_height = 0.8 / n_models
    y_base = list(range(n_chroms))
    lookup = {(row.chromosome, row.model): float(row.AUC) for row in ch.itertuples(index=False)}
    fig_height = max(4.2, 0.55 * n_chroms * max(1, n_models / 3) + 1.4)
    fig, ax = plt.subplots(figsize=(8.6, fig_height))
    for index, model in enumerate(models):
        offset = (index - (n_models - 1) / 2.0) * bar_height
        values = [lookup.get((chrom, model), float("nan")) for chrom in chromosomes]
        ax.barh(
            [y + offset for y in y_base], values, height=bar_height * 0.92, color=colors[model], label=model
        )
    ax.set_yticks(y_base)
    ax.set_yticklabels(chromosomes)
    ax.invert_yaxis()
    start = _auc_axis_start(float(ch["AUC"].min()))
    n_steps = int(round((1.0 - start) / 0.1))
    ax.set_xlim(start, 1.0)
    ax.set_xticks([round(start + 0.1 * step, 1) for step in range(n_steps + 1)])
    ax.set_xlabel("Independent-test chromosome AUC")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "Figure_PerChromosome_AUC_Forest.pdf")
    plt.close(fig)


_BOX_EDGE = "#5c5346"
_BOX_MEDIAN = "#2c2c2c"
_BOOT_AUC_COLOR = "#e3716e"
_BOOT_AP_COLOR = "#7ac7e2"


def _ordered_models(names) -> List[str]:
    present = {str(name) for name in names}
    known = sorted(name for name in present if name in _CHROM_MODEL_COLORS)
    extra = sorted(name for name in present if name not in _CHROM_MODEL_COLORS)
    return known + extra


def _model_bar_color(model: str, extra_index: int):
    if model in _CHROM_MODEL_COLORS:
        return _CHROM_MODEL_COLORS[model], extra_index
    return _CHROM_EXTRA_COLORS[extra_index % len(_CHROM_EXTRA_COLORS)], extra_index + 1


def _whisker_span(values) -> Tuple[float, float]:
    """Ends of a 1.5-IQR box, ignoring points that would be drawn as fliers."""
    samples = np.sort(np.asarray(values, dtype=float))
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0:
        return 0.0, 1.0
    q1, q3 = np.percentile(samples, [25, 75])
    iqr = q3 - q1
    inside = samples[(samples >= q1 - 1.5 * iqr) & (samples <= q3 + 1.5 * iqr)]
    if len(inside) == 0:
        return float(samples[0]), float(samples[-1])
    return float(inside[0]), float(inside[-1])


def _tight_score_limits(groups) -> Tuple[float, float]:
    spans = [_whisker_span(values) for values in groups if len(np.asarray(values)) > 0]
    if not spans:
        return 0.0, 1.0
    lo = min(item[0] for item in spans)
    hi = max(item[1] for item in spans)
    pad = max(0.012, max(hi - lo, 0.04) * 0.12)
    left = max(0.0, float(np.floor((lo - pad) * 100) / 100))
    right = min(1.0, float(np.ceil((hi + pad) * 100) / 100))
    if right - left < 0.06:
        right = min(1.0, left + 0.06)
    return left, right


def _score_ticks(left: float, right: float) -> List[float]:
    span = right - left
    step = 0.02 if span <= 0.12 else 0.05 if span <= 0.25 else 0.1
    start = float(np.ceil(left / step) * step)
    ticks = []
    value = start
    while value <= right + 1e-9:
        ticks.append(round(value, 2))
        value += step
    return ticks


def _apply_score_axis(ax, groups, label: str, vertical: bool) -> None:
    left, right = _tight_score_limits(groups)
    ticks = _score_ticks(left, right)
    if vertical:
        ax.set_ylim(left, right)
        ax.set_yticks(ticks)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.set_xlim(left, right)
        ax.set_xticks(ticks)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)


def _draw_score_boxes(ax, series, positions, colors, width, vert=False) -> None:
    drawn = ax.boxplot(
        series,
        vert=vert,
        positions=positions,
        widths=width,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": _BOX_MEDIAN, "linewidth": 1.3},
        whiskerprops={"color": _BOX_EDGE, "linewidth": 1.0},
        capprops={"color": _BOX_EDGE, "linewidth": 1.0},
        boxprops={"linewidth": 0.8, "edgecolor": _BOX_EDGE},
    )
    for patch, color in zip(drawn["boxes"], colors):
        patch.set_facecolor(color)


def _bootstrap_score_lists(labels, probs, n_resamples: int, seed: int):
    """Same resample loop as ``bootstrap_ci``, kept here so the box can use every draw."""
    rng = np.random.RandomState(int(seed))
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    aucs, aps = [], []
    for _ in range(int(n_resamples)):
        idx = rng.randint(0, len(labels), len(labels))
        y = labels[idx]
        if len(np.unique(y)) < 2:
            continue
        aucs.append(roc_auc_score(y, probs[idx]))
        aps.append(average_precision_score(y, probs[idx]))
    return np.asarray(aucs, dtype=float), np.asarray(aps, dtype=float)


def plot_multiseed_cv_bars(seed_frame: pd.DataFrame, out_dir: Path) -> None:
    """Mean CV AUC as a bar, seed SD as a plain whisker."""
    if (
        not plots_enabled()
        or seed_frame is None
        or seed_frame.empty
        or "cv_auc_mean" not in seed_frame.columns
    ):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = seed_frame.dropna(subset=["cv_auc_mean"]).copy()
    if usable.empty or "model" not in usable.columns:
        return
    usable["model"] = usable["model"].astype(str)
    models = _ordered_models(usable["model"])
    series = [usable.loc[usable["model"] == model, "cv_auc_mean"].to_numpy(dtype=float) for model in models]
    series = [values[np.isfinite(values)] for values in series]
    models = [model for model, values in zip(models, series) if len(values)]
    series = [values for values in series if len(values)]
    if not models:
        return
    means = np.array([float(np.mean(values)) for values in series])
    sds = np.array([float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 for values in series])
    extra = 0
    colors = []
    for model in models:
        color, extra = _model_bar_color(model, extra)
        colors.append(color)
    positions = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(max(8.0, 1.15 * len(models)), 5.2))
    ax.bar(positions, means, width=0.62, color=colors, edgecolor=_BOX_EDGE, linewidth=0.6, zorder=2)
    ax.errorbar(
        positions,
        means,
        yerr=sds,
        fmt="none",
        ecolor="#4a4540",
        elinewidth=1.05,
        capsize=3.5,
        capthick=1.05,
        zorder=3,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(models, rotation=35, ha="right")
    ax.set_xlim(-0.55, len(models) - 0.45)
    _apply_score_axis(ax, series, "Multi-seed CV AUC (mean \u00b1 SD)", vertical=True)
    fig.tight_layout()
    fig.savefig(out_dir / "Figure_MultiSeed_CV_Mean_SD.pdf")
    plt.close(fig)


def plot_bootstrap_boxes(ci_rows, prediction_rows, out_dir: Path) -> None:
    """Horizontal AUC/AP boxes from the same primary-model bootstrap used for the CI table."""
    if not plots_enabled() or not ci_rows or not prediction_rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = pd.DataFrame(ci_rows)
    predictions = pd.DataFrame(prediction_rows)
    if summary.empty or predictions.empty or "model" not in summary.columns:
        return
    if (
        "label" not in predictions.columns
        or "prob" not in predictions.columns
        or "model" not in predictions.columns
    ):
        return
    summary["model"] = summary["model"].astype(str)
    predictions["model"] = predictions["model"].astype(str)
    auc_series, ap_series, models = [], [], []
    for model, rows in summary.groupby("model", sort=False):
        pred = predictions[predictions["model"] == model]
        if pred.empty:
            continue
        row = rows.iloc[0]
        n_resamples = (
            int(row["valid_resamples"])
            if "valid_resamples" in rows.columns and pd.notna(row["valid_resamples"])
            else 1000
        )
        seed = (
            int(row["primary_seed"])
            if "primary_seed" in rows.columns and pd.notna(row["primary_seed"])
            else 42
        )
        if n_resamples < 1:
            continue
        aucs, aps = _bootstrap_score_lists(pred["label"], pred["prob"], n_resamples, seed)
        if len(aucs) == 0 or len(aps) == 0:
            continue
        models.append(str(model))
        auc_series.append(aucs)
        ap_series.append(aps)
    if not models:
        return
    order = _ordered_models(models)
    rank = {name: index for index, name in enumerate(order)}
    paired = sorted(zip(models, auc_series, ap_series), key=lambda item: rank[item[0]])
    models = [item[0] for item in paired]
    auc_series = [item[1] for item in paired]
    ap_series = [item[2] for item in paired]
    y_base = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8.6, max(4.4, 0.72 * len(models) + 1.3)))
    _draw_score_boxes(ax, auc_series, list(y_base - 0.18), [_BOOT_AUC_COLOR] * len(models), 0.32)
    _draw_score_boxes(ax, ap_series, list(y_base + 0.18), [_BOOT_AP_COLOR] * len(models), 0.32)
    ax.set_yticks(y_base)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    _apply_score_axis(ax, auc_series + ap_series, "Independent-test score", vertical=False)
    ax.legend(
        [
            plt.Rectangle((0, 0), 1, 1, facecolor=_BOOT_AUC_COLOR, edgecolor=_BOX_EDGE),
            plt.Rectangle((0, 0), 1, 1, facecolor=_BOOT_AP_COLOR, edgecolor=_BOX_EDGE),
        ],
        ["AUC", "AP"],
        loc="lower right",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "Figure_Bootstrap_95CI_Errorbars.pdf")
    plt.close(fig)


def reviewer_plots(out_dir: Path, ci_rows, seed_frame, chromosome_rows, prediction_rows):
    if not plots_enabled():
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import auc as auc_of
        from sklearn.metrics import precision_recall_curve, roc_curve
    except Exception as exc:
        print("Reviewer plots unavailable:", repr(exc))
        return
    try:
        if ci_rows and prediction_rows:
            plot_bootstrap_boxes(ci_rows, prediction_rows, out_dir)
        if isinstance(seed_frame, pd.DataFrame) and not seed_frame.empty:
            plot_multiseed_cv_bars(seed_frame, out_dir)
        if chromosome_rows:
            plot_per_chromosome_bars(chromosome_rows, out_dir)
        if prediction_rows:
            pr = pd.DataFrame(prediction_rows)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            for model_name, g in pr.groupby("model"):
                fpr, tpr, _ = roc_curve(g.label, g.prob)
                ax1.plot(fpr, tpr, label="%s (AUC=%.3f)" % (model_name, auc_of(fpr, tpr)))
                precision, recall, _ = precision_recall_curve(g.label, g.prob)
                ax2.plot(
                    recall,
                    precision,
                    label="%s (AP=%.3f)" % (model_name, safe_ap(g.label.values, g.prob.values)),
                )
            ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
            ax1.set_xlabel("False-positive rate")
            ax1.set_ylabel("True-positive rate")
            ax2.set_xlabel("Recall")
            ax2.set_ylabel("Precision")
            ax1.legend(fontsize=8)
            ax2.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / "Figure_ROC_PR_Summary.pdf")
            plt.close(fig)
    except Exception as exc:
        print("Reviewer plots unavailable:", repr(exc))
