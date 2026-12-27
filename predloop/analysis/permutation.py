"""Grouped attributions and paired permutation tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from predloop.analysis.plotting import plots_enabled
from predloop.utils.table_io import _atomic_csv

REPEATS = 10


POLICY = (
    "For each grouping, sum = sum_j mean_i abs(phi_ij); mean = sum / number of features. "
    "Net = mean_i abs(sum_j phi_ij); net_share_pct = 100 * net / sum of group nets "
    "within that grouping. All-zero net mass has no defined shares. "
    "Anchor and pooled groups are computed separately from row-wise SHAP values. "
    "Grouped permutation uses paired whole-block row shuffles within available sample/chrom1 "
    "strata, with other inputs fixed. Mean AUC drop and SD over 10 repeats are not percentages."
)


def pooled_groups(groups):
    """Merge both anchors before summing signed SHAP or drawing joint permutations."""
    pooled = {}
    for key, idx in groups.items():
        label = key.split("_", 1)[1] if key.startswith(("anchor1_", "anchor2_")) else key
        pooled.setdefault(label, []).extend(idx)
    return pooled


def attribution_table(matrix, groups):
    """One disjoint partition. Keep summary columns in their native units."""
    phi = np.asarray(matrix, dtype=np.float64)
    if phi.ndim != 2 or not phi.size or not np.isfinite(phi).all():
        raise ValueError("Expected a non-empty finite rows-by-features SHAP matrix")
    if sorted(i for ix in groups.values() for i in ix) != list(range(phi.shape[1])) or any(
        len(ix) == 0 for ix in groups.values()
    ):
        raise ValueError("Feature groups must be non-empty and partition all columns exactly once")
    importance = np.mean(np.abs(phi), axis=0)
    records = []
    for key, indices in groups.items():
        idx = list(indices)
        net = np.mean(np.abs(phi[:, idx].sum(axis=1)))
        records.append(
            dict(
                group=key,
                mean_abs_shap=importance[idx].sum(),
                mean_abs_shap_per_feature=importance[idx].mean(),
                n_features=len(idx),
                net_abs_shap=net,
                n_rows=len(phi),
            )
        )
    frame = pd.DataFrame(records)
    for col, pct in (("mean_abs_shap", "sum_share_pct"), ("net_abs_shap", "net_share_pct")):
        mass = frame[col].sum()
        frame[pct] = (100.0 * frame[col] / mass) if mass > 0 else np.nan
    return frame.sort_values("net_abs_shap", ascending=False, kind="stable").reset_index(drop=True)


def write_attributions(matrix, groups, tag, name, out_dir, anchor=None):
    if anchor is None:
        anchor = attribution_table(matrix, groups)
    pooled = attribution_table(matrix, pooled_groups(groups))
    for suffix, frame in [("grouped_shap", anchor), ("grouped_shap_by_type", pooled)]:
        _atomic_csv(out_dir / f"{tag}_{name}_{suffix}.csv", frame)
    return anchor


def paired_permutations(test, seed, repeats=REPEATS):
    keys = [c for c in ("sample", "chrom1") if c in test.columns]
    strata = (
        list(test.groupby(keys, sort=True, observed=True, dropna=False).indices.values())
        if keys
        else [np.arange(len(test))]
    )
    rng = np.random.RandomState(seed)
    draws = []
    for _ in range(repeats):
        order = np.arange(len(test))
        for idx in strata:
            order[idx] = rng.permutation(idx)
        draws.append(order)
    return draws, "+".join(keys) or "all_rows", len(strata)


def score_blocks(predict, matrix, y, pred, test, groups, seed, repeats=REPEATS):
    """Use the same row mappings for every feature type, anchor and frozen model."""
    x = np.asarray(matrix)
    if not (len(x) == len(y) == len(pred) == len(test)):
        raise ValueError("Input rows, labels, predictions and strata must align")
    draws, strata, n_strata = paired_permutations(test, seed, repeats)
    valid = len(np.unique(y)) == 2 and n_strata < len(test)
    base = roc_auc_score(y, pred) if len(np.unique(y)) == 2 else np.nan
    cache, frames, detail = {}, {}, []
    for view, partition in (("by_type", pooled_groups(groups)), ("by_anchor", groups)):
        records = []
        for label, idx in partition.items():
            key = tuple(idx)
            if key not in cache:
                drops = []
                permuted = x.copy()
                for order in draws:
                    # One source row for the entire block, including both anchors when pooled.
                    permuted[:, idx] = x[order[:, None], idx]
                    auc = roc_auc_score(y, predict(permuted)) if valid else np.nan
                    drops.append(base - auc)
                cache[key] = np.asarray(drops, dtype=float)
            values = cache[key]
            common = dict(
                group=label,
                n_features=len(idx),
                baseline_auc=base,
                n_rows=len(x),
                seed=seed,
                strata=strata,
                n_strata=n_strata,
                n_repeats=repeats,
            )
            records.append(
                dict(
                    **common,
                    permutation_auc_drop=values.mean(),
                    permutation_auc_drop_sd=values.std(ddof=1) if repeats > 1 else np.nan,
                )
            )
            for number, drop in enumerate(values, 1):
                detail.append(
                    dict(
                        view=view,
                        **common,
                        repeat=number,
                        permuted_auc=base - drop,
                        permutation_auc_drop=drop,
                    )
                )
        frames[view] = pd.DataFrame(records).sort_values("permutation_auc_drop", ascending=False)
    return frames["by_anchor"], frames["by_type"], pd.DataFrame(detail)


def write_permutations(predict, X, y, pred, test, groups, seed, tag, name, out_dir):
    anchor, pooled, detail = score_blocks(predict, X, y, pred, test, groups, seed)
    for suffix, frame in (
        ("grouped_permutation", anchor),
        ("grouped_permutation_by_type", pooled),
        ("grouped_permutation_repeats", detail),
    ):
        _atomic_csv(out_dir / f"{tag}_{name}_{suffix}.csv", frame)
    return anchor


_LABELS = {
    "omics": "Omics",
    "kmer": "k-mer",
    "pair_geometry": "Geometry",
    "anchor1_omics": "A1  /  Omics",
    "anchor2_omics": "A2  /  Omics",
    "anchor1_kmer": "A1  /  k-mer",
    "anchor2_kmer": "A2  /  k-mer",
    "other_numeric": "Other numeric",
}


_MODELS = {
    "randomforest": "Random Forest",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "transformer": "Transformer",
    "hybrid_cnn": "Hybrid CNN",
    "mlp": "MLP",
    "catboost": "CatBoost",
}


_CHARTS = (
    (
        "Grouped_SHAP_Sum.pdf",
        "mean_abs_shap",
        "Cumulative absolute SHAP",
        "Sum of feature-wise mean absolute SHAP values",
        "Total magnitude depends on the number of features in a group.",
    ),
    (
        "Grouped_SHAP_Mean.pdf",
        "mean_abs_shap_per_feature",
        "Mean absolute SHAP per feature",
        "Mean absolute SHAP per feature",
        "The feature-wise total is divided by the number of columns in each group.",
    ),
    (
        "Grouped_SHAP_Net.pdf",
        "net_share_pct",
        "Net SHAP contribution share",
        "Share of total net magnitude (%)",
        "Signed values are summed per row within each group before averaging their absolute magnitudes.",
    ),
    (
        "Grouped_Permutation_Importance.pdf",
        "permutation_auc_drop",
        "Grouped permutation importance",
        "Decrease in ROC AUC",
        "Each block is shuffled jointly. Whiskers show one standard deviation across paired permutations.",
    ),
)


def _draw_chart(path, tag, name, tables, spec):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    _, col, title, xlabel, note = spec
    pct = col == "net_share_pct"
    perm = col == "permutation_auc_drop"
    ink, muted = "#173247", "#486275"
    scale = "Raw margin" if name in ("xgboost", "lightgbm") else "Probability"
    sample = tables[0].iloc[0]
    context = f"{int(sample.n_rows):,} rows" if "n_rows" in sample else ""
    if perm:
        context += f"   /   {int(sample.n_repeats)} repeats   /   {sample.strata}"
    else:
        context += "   /   " + scale
    if name == "hybrid_cnn":
        context += "   /   sequence fixed"
    fig = plt.figure(figsize=(9.6, 6.75), facecolor="white")
    try:
        fig.text(0.056, 0.929, title, size=19, color=ink, weight="bold")
        fig.text(
            0.057, 0.882, f"{_MODELS.get(name, name)}   /   {tag}   /   {context}", size=10.5, color=muted
        )
        bounds = [(0.57, 0.21, 0.805), (0.205, 0.279, 0.512)]
        xlo, xhi = 0.0, 0.0
        for table in tables:
            vals = table[col].to_numpy(float)
            err = table.permutation_auc_drop_sd.to_numpy(float) if perm else np.zeros(len(table))
            if np.isfinite(vals).all():
                xlo = min(xlo, float(np.min(vals - err)))
                xhi = max(xhi, float(np.max(vals + err)))
        if pct:
            xlo, xhi = 0.0, 100.0
        elif xlo == xhi:
            xhi = 1.0
        for (table, heading), (bottom, height, y_title) in zip(
            zip(tables, ("A    Both anchors combined", "B    Anchors shown separately")), bounds
        ):
            fig.text(0.057, y_title, heading, color=ink, size=12, weight="bold")
            ax = fig.add_axes([0.285, bottom, 0.533, height])
            data = table.sort_values(col, ascending=True, kind="stable")
            x = data[col].to_numpy(float)
            if not np.isfinite(x).all():
                ax.set_axis_off()
                reason = (
                    "No net magnitude to normalize" if pct else "AUC or within-stratum shuffle unavailable"
                )
                ax.text(0.5, 0.5, reason, transform=ax.transAxes, ha="center", color=muted)
                continue
            ix = np.arange(len(data))
            colors = [
                "#087674" if k.endswith("omics") else "#B85319" if k.endswith("kmer") else "#738C9E"
                for k in data.group
            ]
            sd = data.permutation_auc_drop_sd.to_numpy(float) if perm else None
            ax.barh(
                ix,
                x,
                color=colors,
                height=0.58,
                xerr=sd,
                error_kw={"ecolor": ink, "capsize": 3, "elinewidth": 1.2},
            )
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(-0.55, len(ix) - 0.45)
            ax.set_yticks(ix)
            ax.set_yticklabels(
                [f"{_LABELS.get(g, g)}  ({int(n):,})" for g, n in zip(data.group, data.n_features)]
            )
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#DFE7EB", linewidth=0.7)
            ax.axvline(0, color="#99AFBA", lw=0.85)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(axis="both", length=0, colors=muted, labelsize=10, pad=7)
            if pct:
                ax.set_xticks([0, 25, 50, 75, 100])
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            if bottom > 0.5:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(xlabel, fontsize=10.5, color=ink, labelpad=9)
            for i, v in enumerate(x):
                text = f"{v:.2f}%" if pct else f"{v:.4f} +/- {sd[i]:.4f}" if perm else f"{v:.5g}"
                ax.text(
                    1.035,
                    i,
                    text,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=ink,
                    size=9.5 if perm else 11,
                    weight="bold" if not perm else "normal",
                )
        fig.text(0.057, 0.066, note, fontsize=9, color=muted)
        hint = "Each panel is normalized separately to 100% before rounding. " if pct else ""
        fig.text(0.057, 0.036, hint + "Numbers in parentheses are feature counts.", size=9, color=muted)
        fig.savefig(path, format="pdf", metadata={"Title": f"{name} | {tag} | {title}"})
    finally:
        plt.close(fig)


def plot_grouped_shap(grouped, tag, name, out_dir):
    """Use only saved summaries for plotting. Never fabricate group net or joint AUC from totals."""
    if not plots_enabled():
        return
    import matplotlib

    matplotlib.use("Agg")
    out_dir = Path(out_dir)
    target = out_dir / name.upper()
    target.mkdir(exist_ok=True, parents=True)
    prefix = f"{tag}_{name}_"
    type_path = out_dir / (prefix + "grouped_shap_by_type.csv")
    types = pd.read_csv(type_path) if type_path.exists() else None
    perm_paths = [
        out_dir / (prefix + s + ".csv") for s in ("grouped_permutation_by_type", "grouped_permutation")
    ]
    perm = [pd.read_csv(p) for p in perm_paths] if all(p.exists() for p in perm_paths) else None
    with matplotlib.rc_context(
        {
            "pdf.use14corefonts": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    ):
        for spec in _CHARTS:
            filename, column = spec[:2]
            frames = perm if column == "permutation_auc_drop" else [types, grouped]
            if (
                frames is None
                or any(f is None or column not in f for f in frames)
                or (frames is perm and any("permutation_auc_drop_sd" not in f for f in frames))
            ):
                print(
                    f"Skipped {name}/{filename}: missing grouped data. SHAP needs the NPZ; "
                    "permutation needs joint scores from Step7.",
                    flush=True,
                )
                continue
            _draw_chart(target / filename, tag, name, frames, spec)
            if column == "net_share_pct":
                shutil.copyfile(target / filename, out_dir / (prefix + "grouped_shap.pdf"))
