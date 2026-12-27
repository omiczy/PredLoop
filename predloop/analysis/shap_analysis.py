"""Frozen predictions, SHAP matrices and task-specific attribution."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from predloop.analysis.permutation import (
    attribution_table,
    plot_grouped_shap,
    write_attributions,
    write_permutations,
)
from predloop.analysis.plotting import plots_enabled
from predloop.features.sequence import (
    codes_to_onehot,
    encode_sequences,
    require_sequence_policy,
)
from predloop.models.registry import (
    ARCH_KEYS,
    SEQUENCE_MODELS,
    TREE_MODELS,
    build_torch_classes,
)
from predloop.models.tree_models import load_tree
from predloop.utils.common import biological_groups, is_forbidden_feature
from predloop.utils.context import settings
from predloop.utils.logger import log, progress_bar

BEESWARM_SAMPLES = 200


def auc_or_nan(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def grouped_shap(values, cols, groups):
    if hasattr(values, "values"):
        values = values.values
    if np.ndim(values) == 3:
        values = values[:, :, -1]
    importance = np.abs(values).mean(axis=0)
    table = pd.DataFrame({"feature": cols, "mean_abs_shap": importance}).sort_values(
        "mean_abs_shap", ascending=False
    )
    grouped = attribution_table(values, groups)
    return table, grouped, values


def _shap_bar_table(table: pd.DataFrame) -> pd.DataFrame:
    """Single-feature mean(|SHAP|) table; metadata columns are never plotted."""
    if (
        table is None
        or table.empty
        or "feature" not in table.columns
        or "mean_abs_shap" not in table.columns
    ):
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    ranked = table[["feature", "mean_abs_shap"]].copy()
    ranked["feature"] = ranked["feature"].astype(str)
    ranked = ranked[~ranked["feature"].map(is_forbidden_feature)]
    ranked["mean_abs_shap"] = pd.to_numeric(ranked["mean_abs_shap"], errors="coerce").fillna(0.0)
    return ranked.sort_values("mean_abs_shap", ascending=False)


def write_shap_importance_bar(
    table: pd.DataFrame, tag: str, name: str, out_dir: Path, write_generic_alias: bool = False
) -> None:
    """Plot single-feature SHAP bars from individual attributions."""
    if not plots_enabled():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranked = _shap_bar_table(table)
    if ranked.empty:
        return
    model_key = str(name).strip().upper()
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = "sans-serif"
    display = ranked.sort_values("mean_abs_shap", ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.barh(display["feature"], display["mean_abs_shap"], color="#FF0051")
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_title("%s | %s | Feature Importance" % (tag, model_key), fontweight="bold")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(model_dir / "SHAP_Importance_Bar.pdf")
    fig.savefig(out_dir / ("SHAP_Importance_Bar_%s.pdf" % model_key))
    if write_generic_alias:
        fig.savefig(out_dir / "SHAP_Importance_Bar.pdf")
    plt.close(fig)


def write_cross_tier_mechanism_shift(
    records: List[tuple], dataset_order: List[str], out_root: Path
) -> None:
    """Plot the 15 most variable features after normalizing and averaging within each tier."""
    if not records or not plots_enabled():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    per_tier = {}
    for dataset_id, _name, table in records:
        ranked = _shap_bar_table(table)
        if ranked.empty:
            continue
        series = ranked.drop_duplicates("feature").set_index("feature")["mean_abs_shap"]
        per_tier.setdefault(dataset_id, []).append(series)
    if not per_tier:
        return
    common = None
    for series_list in per_tier.values():
        features = set(series_list[0].index)
        for series in series_list[1:]:
            features &= set(series.index)
        common = features if common is None else (common & features)
    if not common:
        return
    common_features = [
        feature for feature in records[0][2]["feature"].astype(str).tolist() if feature in common
    ]
    if not common_features:
        common_features = sorted(common)
    tier_summary = {}
    for dataset_id, series_list in per_tier.items():
        norms = []
        for series in series_list:
            values = series.reindex(common_features).fillna(0.0).to_numpy(dtype=float)
            peak = float(np.nanmax(values)) if len(values) else 0.0
            norms.append(values / peak if peak > 0 else values)
        tier_summary[dataset_id] = np.mean(np.vstack(norms), axis=0)
    columns = [name for name in dataset_order if name in tier_summary] or list(tier_summary)
    df_trend = pd.DataFrame(tier_summary, index=common_features)[columns]
    n_show = min(15, len(df_trend))
    if n_show < 1:
        return
    vars_idx = df_trend.var(axis=1).nlargest(n_show).index
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = "sans-serif"
    plt.figure(figsize=(10, max(6.2, 0.42 * n_show + 1.6)))
    sns.heatmap(df_trend.loc[vars_idx], annot=True, fmt=".2f", cmap="YlGnBu")
    plt.title(
        "Mechanism Shift: Across Data Subsets (Top %d Variable Features)" % n_show,
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_root / "Cross_Tier_Mechanism_Shift.pdf")
    plt.close()
    log("   Cross-tier mechanism heatmap -> %s" % (out_root / "Cross_Tier_Mechanism_Shift.pdf"))


def plot_top3_dependence(dependence: pd.DataFrame, tag: str, name: str, out_dir: Path) -> None:
    if not plots_enabled():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = (
        list(dict.fromkeys(dependence["feature"].astype(str).tolist()))
        if dependence is not None and not dependence.empty
        else []
    )
    fig, axes = plt.subplots(1, max(1, len(top)), figsize=(4.4 * max(1, len(top)), 3.8), squeeze=False)
    for ax, feature in zip(axes[0], top):
        part = dependence[dependence["feature"].astype(str) == str(feature)]
        ax.scatter(part["value"], part["shap_value"], s=8, alpha=0.35)
        ax.set_xlabel(feature)
        ax.set_ylabel("SHAP value")
    fig.tight_layout()
    fig.savefig(out_dir / ("%s_%s_top3_dependence.pdf" % (tag, name)))
    plt.close(fig)


def shap_matrix_path(out_dir: Path, tag: str, name: str) -> Path:
    return out_dir / ("%s_%s_shap_matrix.npz" % (tag, name))


def save_shap_matrix(matrix, feature_values, cols, tag: str, name: str, out_dir: Path) -> Path:
    """Write per-sample SHAP values and the feature values used to color a beeswarm."""
    shap = np.asarray(matrix, dtype=np.float32)
    values = np.asarray(feature_values, dtype=np.float32)
    features = np.asarray([str(column) for column in cols])
    if shap.ndim != 2 or values.shape != shap.shape or features.shape != (shap.shape[1],):
        raise ValueError(
            "SHAP matrix %s does not match values %s and %d features"
            % (getattr(shap, "shape", None), getattr(values, "shape", None), len(features))
        )
    if shap.shape[0] == 0 or shap.shape[1] == 0:
        raise ValueError("SHAP matrix is empty: %s" % (shap.shape,))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = shap_matrix_path(out_dir, tag, name)
    np.savez_compressed(os.fspath(path), shap=shap, values=values, features=features)
    return path


def load_shap_matrix(path: Path):
    with np.load(os.fspath(path), allow_pickle=False) as stored:
        shap = np.asarray(stored["shap"], dtype=float)
        values = np.asarray(stored["values"], dtype=float)
        features = [str(feature) for feature in stored["features"].tolist()]
    return shap, values, features


def _beeswarm_frame(matrix, feature_values, cols, max_display: int = 20):
    """Bottom-to-top rows for a beeswarm. Percentages use every feature, not only the rows drawn."""
    shap = np.asarray(matrix, dtype=float)
    values = np.asarray(feature_values, dtype=float)
    names = [str(column) for column in cols]
    if (
        shap.ndim != 2
        or values.shape != shap.shape
        or len(names) != shap.shape[1]
        or shap.shape[0] < 1
        or shap.shape[1] < 1
    ):
        return None
    keep = [index for index, feature in enumerate(names) if not is_forbidden_feature(feature)]
    if not keep:
        return None
    shap = shap[:, keep]
    values = values[:, keep]
    names = [names[index] for index in keep]
    finite = np.isfinite(shap)
    counts = finite.sum(axis=0)
    sums = np.abs(np.where(finite, shap, 0.0)).sum(axis=0)
    importance = np.divide(sums, counts, out=np.zeros(shap.shape[1], dtype=float), where=counts > 0)
    total = float(importance.sum())
    order = np.argsort(importance, kind="mergesort")
    if len(order) > max_display:
        order = order[-max_display:]
    selected = importance[order]
    shares = 100.0 * selected / total if total > 0 else np.zeros(len(order), dtype=float)
    labels = ["%s(%.1f%%)" % (names[int(index)], float(share)) for index, share in zip(order, shares)]
    return shap[:, order], values[:, order], labels


def _beeswarm_offsets(x: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    n = len(x)
    if n <= 1:
        return np.zeros(n, dtype=float)
    lo = float(np.min(x))
    hi = float(np.max(x))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros(n, dtype=float)
    quant = np.round(100.0 * (x - lo) / (hi - lo)).astype(int)
    inds = np.argsort(quant + rng.randn(n) * 1e-6, kind="mergesort")
    ys = np.zeros(n, dtype=float)
    layer = 0
    last_bin = -1
    for ind in inds:
        if quant[ind] != last_bin:
            layer = 0
        ys[ind] = np.ceil(layer / 2.0) * ((layer % 2) * 2 - 1)
        layer += 1
        last_bin = int(quant[ind])
    peak = float(np.max(np.abs(ys)))
    if peak > 0:
        ys *= 0.38 / peak
    return ys


BEESWARM_SAMPLES = 200


def plot_shap_beeswarm(
    matrix, feature_values, cols, tag: str, name: str, out_dir: Path, seed: int = 99
) -> None:
    """Beeswarm of per-sample SHAP, colored by feature value. Same top-20 cutoff as the bar."""
    if not plots_enabled():
        return
    matrix = np.asarray(matrix)
    feature_values = np.asarray(feature_values)
    n_rows = matrix.shape[0] if getattr(matrix, "ndim", 0) == 2 else 0
    if not settings.multi and n_rows > BEESWARM_SAMPLES:
        chosen = np.random.RandomState(seed).choice(n_rows, BEESWARM_SAMPLES, replace=False)
        chosen.sort()
        matrix = matrix[chosen]
        feature_values = feature_values[chosen]
        log(
            "     SHAP beeswarm | sampling %d source rows down to %d rows with seed %d"
            % (n_rows, BEESWARM_SAMPLES, seed)
        )
    framed = _beeswarm_frame(matrix, feature_values, cols)
    if framed is None:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    shap, values, labels = framed
    n_feat = shap.shape[1]
    cmap = LinearSegmentedColormap.from_list("shap_feature", ["#1E88E5", "#FF0D57"])
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.family"] = "sans-serif"
    fig, ax = plt.subplots(figsize=(8.2, max(4.8, 0.42 * n_feat + 1.8)))
    ax.axvline(0, color="#4a4540", linewidth=0.9, zorder=0)
    rng = np.random.RandomState(0)
    for row in range(n_feat):
        x = shap[:, row]
        color_value = values[:, row]
        finite = np.isfinite(x) & np.isfinite(color_value)
        x = x[finite]
        color_value = color_value[finite]
        if len(x) == 0:
            continue
        lo, hi = np.nanpercentile(color_value, [5, 95])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            colors = np.full(len(x), 0.5)
        else:
            colors = np.clip((color_value - lo) / (hi - lo), 0.0, 1.0)
        ax.scatter(
            x,
            row + _beeswarm_offsets(x, rng),
            c=colors,
            cmap=cmap,
            vmin=0,
            vmax=1,
            s=12,
            alpha=0.85,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, n_feat - 0.4)
    ax.set_xlabel("SHAP value")
    ax.set_title("%s|%s" % (tag, str(name).strip().upper()), fontweight="bold")
    sm = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    sm.set_array(np.array([]))
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.046, pad=0.18)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low", "Feature value", "High"])
    cbar.ax.tick_params(length=0)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_key = str(name).strip().upper()
    model_dir = out_dir / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(model_dir / "SHAP_Beeswarm.pdf")
    fig.savefig(out_dir / ("SHAP_Beeswarm_%s.pdf" % model_key))
    plt.close(fig)


def plot_saved_shap_beeswarm(path: Path, tag: str, name: str, out_dir: Path, seed: int = 99) -> None:
    shap, values, features = load_shap_matrix(path)
    plot_shap_beeswarm(shap, values, features, tag, name, out_dir, seed=seed)


def label_correlation(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Cheap prescreen used only to order features inside a group."""
    values = X.to_numpy(dtype=float)
    centered = values - values.mean(axis=0)
    spread = centered.std(axis=0)
    target = y - y.mean()
    denom = spread * target.std() * len(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(
            denom > 0, (centered * target[:, None]).sum(axis=0) / np.where(denom > 0, denom, 1), 0.0
        )
    return np.abs(np.nan_to_num(corr))


class FrozenPredictor:
    """Cache the two frozen sequence embeddings, never the changing table tokens.

    The hybrid is head([encoder(x), seq(a1), seq(a2)]). A masked SHAP batch
    contains many variants of ONE row, unlike ordinary scoring or permutation
    importance. Each of those variants must use the same pair of embeddings.
    """

    def __init__(self, name, spec, weights_path, cols, test, batch):
        import torch

        if list(spec.get("numeric_cols", cols)) != list(cols):
            raise ValueError("Step6 and Step5 feature names/order differ")
        groups = {k: [int(i) for i in v] for k, v in spec["groups"].items()}
        Transformer, MLP, Hybrid = build_torch_classes(groups, len(cols))
        cls = {"transformer": Transformer, "mlp": MLP, "hybrid_cnn": Hybrid}[name]
        net = cls(**{k: v for k, v in spec["params"].items() if k in ARCH_KEYS})
        net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.net = net.eval()
        self.batch = batch
        self.embeddings = None
        if name in SEQUENCE_MODELS:
            length = int(spec["sequence_length"])
            parts = []
            with torch.inference_mode():
                for start in range(0, len(test), batch):
                    chunk = test.iloc[start : start + batch]
                    vectors = []
                    for col in ("A1_seq", "A2_seq"):
                        codes = encode_sequences(chunk[col].tolist(), length)
                        vectors.append(net.seq(codes_to_onehot(torch.from_numpy(codes), "cpu")))
                    parts.append(torch.cat(vectors, dim=1))
                self.embeddings = torch.cat(parts, dim=0)

    def __call__(self, matrix, row=None):
        import torch

        embeds = self.embeddings
        if embeds is not None and row is None and len(matrix) != len(embeds):
            raise ValueError("Masked hybrid inputs need the original test row index")
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(matrix), self.batch):
                stop = start + self.batch
                x = torch.as_tensor(matrix[start:stop], dtype=torch.float32)
                if embeds is None:
                    logits = self.net(x)
                else:
                    seq = embeds[start:stop] if row is None else embeds[row].expand(len(x), -1)
                    logits = self.net.head(torch.cat([self.net.encoder(x), seq], dim=1)).squeeze(1)
                outputs.append(torch.sigmoid(logits).numpy())
        return np.concatenate(outputs)


def _rf_worker_count(model, n_estimators: int) -> int:
    """Use the thread count stored on the fitted forest. Negative means all cores."""
    n_jobs = getattr(model, "n_jobs", 1)
    if n_jobs is None:
        return 1
    n_jobs = int(n_jobs)
    if n_jobs < 0:
        n_jobs = os.cpu_count() or 1
    if n_estimators < 2:
        return 1
    return max(1, min(n_jobs, n_estimators))


def _scale_shap(values, weight: float):
    if isinstance(values, list):
        return [weight * np.asarray(part) for part in values]
    return weight * np.asarray(values)


def _add_shap(parts):
    first = parts[0]
    if isinstance(first, list):
        total = [np.array(part, dtype=float, copy=True) for part in first]
        for extra in parts[1:]:
            for index in range(len(total)):
                total[index] += extra[index]
        return total
    total = np.array(first, dtype=float, copy=True)
    for extra in parts[1:]:
        total += extra
    return total


def _rf_subset_shap(sub_model, rows, weight: float):
    import shap

    values = shap.TreeExplainer(sub_model).shap_values(rows, check_additivity=False)
    return _scale_shap(values, weight)


def tree_shap_values(model, X, name: str):
    """TreeSHAP. Random-forest work is split across processes.

    shap's sklearn path runs one C call that holds the GIL, so threads do not
    speed it up. Sub-forests are averaged with their tree counts, which is the
    same weighted mean shap uses for the whole forest.
    """
    # Native predictors avoid parsing XGBoost 3.1's vector-valued base_score
    # in older SHAP versions. Last column is the bias, not an input feature.
    if not settings.multi and name == "xgboost":
        from xgboost import DMatrix

        booster = model.get_booster()
        data = DMatrix(X.to_numpy(), feature_names=booster.feature_names, nthread=model.n_jobs)
        contrib = booster.predict(data, pred_contribs=True, approx_contribs=False)
        if contrib.shape != (len(X), X.shape[1] + 1):
            raise ValueError("Expected binary XGBoost contributions with one bias column")
        return contrib[:, :-1]
    if not settings.multi and name == "lightgbm":
        return model.booster_.predict(X, pred_contrib=True, num_threads=model.n_jobs)[:, :-1]
    import shap

    if name != "randomforest":
        return shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    estimators = list(getattr(model, "estimators_", []) or [])
    n_jobs = _rf_worker_count(model, len(estimators))
    if n_jobs <= 1:
        return shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    import copy

    edges = np.linspace(0, len(estimators), n_jobs + 1, dtype=int)
    tasks = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop <= start:
            continue
        sub = copy.copy(model)
        sub.estimators_ = estimators[int(start) : int(stop)]
        tasks.append((sub, len(sub.estimators_) / len(estimators)))
    if len(tasks) <= 1:
        return shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    log(
        "     Random forest TreeSHAP | distributing %d trees across %d parallel workers"
        % (len(estimators), len(tasks))
    )
    parts = joblib.Parallel(n_jobs=len(tasks), backend="loky")(
        joblib.delayed(_rf_subset_shap)(sub, X, weight) for sub, weight in tasks
    )
    return _add_shap(parts)


def write_shap_tables(matrix, features, cols, tag, name, out_dir, *, missing_only=False):
    """One definition of all three CSVs for trees, neural nets and saved NPZs."""
    if (
        np.ndim(matrix) != 2
        or matrix.shape != features.shape
        or matrix.shape[1] != len(cols)
        or not len(matrix)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Invalid SHAP matrix for %s/%s" % (tag, name))
    table, grouped, _ = grouped_shap(matrix, cols, biological_groups(cols))
    dependence = pd.concat(
        [
            pd.DataFrame(
                {
                    "feature": feature,
                    "value": features[:, cols.index(feature)],
                    "shap_value": matrix[:, cols.index(feature)],
                }
            )
            for feature in table.head(3)["feature"]
        ],
        ignore_index=True,
    )
    write_attributions(matrix, biological_groups(cols), tag, name, out_dir, anchor=grouped)
    for suffix, frame in (("shap", table), ("top3_dependence", dependence)):
        path = out_dir / ("%s_%s_%s.csv" % (tag, name, suffix))
        if not missing_only or not path.is_file():
            frame.to_csv(path, index=False)
    return table, grouped, dependence


def restore_shap_tables(path, tag, name, out_dir):
    # An older grouped CSV holds unsigned sums only. Restore signed net from the saved NPZ.
    names = ("shap", "grouped_shap", "grouped_shap_by_type", "top3_dependence")
    files = [out_dir / f"{tag}_{name}_{s}.csv" for s in names]
    if any(not f.is_file() for f in files) or any(
        "net_share_pct" not in pd.read_csv(f, nrows=0).columns for f in files[1:3]
    ):
        write_shap_tables(*load_shap_matrix(path), tag, name, out_dir, missing_only=True)
        log("     Restored SHAP summaries from %s" % path.name)


def neural_shap(predict, train, X, name, args, pred):
    """Permutation SHAP of P(y=1), on identical test/background draws across nets."""
    import shap

    background = train.sample(n=min(args.shap_background, len(train)), random_state=args.seed).to_numpy(
        dtype=float
    )
    n_take = min(args.shap_samples, len(X))
    if n_take >= len(X):
        indices = np.arange(len(X))
    else:
        indices = np.random.RandomState(args.seed).choice(len(X), n_take, replace=False)
    rows = X.iloc[indices].to_numpy(dtype=float)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    budget = args.shap_rounds * (2 * X.shape[1] + 1)
    log(
        "     %s Permutation SHAP | train-dev background %d | test %d | max_evals %d"
        % (name, len(background), len(rows), budget)
    )

    def explain(fn, data, seed, expected):
        engine = shap.PermutationExplainer(fn, masker, seed=seed)
        result = engine(data, max_evals=budget, silent=True)
        values = np.asarray(result.values, dtype=float).reshape(data.shape)
        reconstructed = np.asarray(result.base_values).reshape(-1) + values.sum(axis=1)
        if not np.allclose(reconstructed, expected, rtol=1e-4, atol=2e-5):
            raise ValueError("%s SHAP failed the probability additivity check" % name)
        return values

    if name in SEQUENCE_MODELS:
        values = np.empty_like(rows)
        for i, row in enumerate(indices):

            def masked(batch, fixed=int(row)):
                return predict(batch, row=fixed)

            values[i] = explain(masked, rows[i : i + 1], args.seed + i, pred[row])[0]
            if (i + 1) % 50 == 0:
                log("     Hybrid SHAP %d/%d" % (i + 1, len(rows)))
    else:
        values = explain(predict, rows, args.seed, pred[indices])
    return values, rows, indices


def export_shap(matrix, features, cols, tag, name, out_dir, single, seed):
    table, grouped, dependence = write_shap_tables(matrix, features, cols, tag, name, out_dir)
    save_shap_matrix(matrix, features, cols, tag, name, out_dir)
    write_shap_importance_bar(table, tag, name, out_dir, write_generic_alias=single)
    plot_grouped_shap(grouped, tag, name, out_dir)
    plot_top3_dependence(dependence, tag, name, out_dir)
    plot_shap_beeswarm(matrix, features, cols, tag, name, out_dir, seed=seed)
    return table


def interpret_torch(predict, X, y, pred, grouped, cols, groups, tag, name, out_dir, seed, top_features):
    matrix = X.to_numpy(dtype=float)
    baseline = auc_or_nan(y, pred)
    rng = np.random.RandomState(seed)
    # Only the most promising features get an individual permutation; ordering
    # inside a group uses a label-correlation prescreen, never the test metric.
    prescreen = label_correlation(X, np.asarray(y, dtype=float))
    selected: List[int] = []
    for group in grouped["group"]:
        for column in sorted(groups[group], key=lambda c: -prescreen[c]):
            if len(selected) >= max(1, top_features):
                break
            selected.append(column)
        if len(selected) >= max(1, top_features):
            break
    single_rows = []
    for rank, column in enumerate(selected, start=1):
        permuted = matrix.copy()
        permuted[:, column] = permuted[rng.permutation(len(permuted)), column]
        drop = baseline - auc_or_nan(y, predict(permuted))
        if rank % 5 == 0 or rank == len(selected):
            log("     Single-feature permutation %s" % progress_bar(rank, len(selected)))
        single_rows.append(
            {
                "feature": cols[column],
                "group": next(g for g, idx in groups.items() if column in idx),
                "permutation_auc_drop": drop,
            }
        )
    pd.DataFrame(single_rows).sort_values("permutation_auc_drop", ascending=False).to_csv(
        out_dir / ("%s_%s_permutation.csv" % (tag, name)), index=False
    )


def load_frozen_predictor(name, model_dir, cols, test, args):
    """Same predictor for baseline and all permutations; no model fitting."""
    extension = "pkl" if name in TREE_MODELS else "pth"
    path = model_dir / f"step6_{name}.{extension}"
    meta_path = Path(str(path) + ".json")
    if settings.gatc and not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} missing. Re-run Step6 with GATC masking.")
    spec = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if settings.gatc or name not in TREE_MODELS
        else {}
    )
    require_sequence_policy(spec, meta_path, "Step6 on the masked Step5 dataset")
    if settings.gatc and spec.get("numeric_cols") != list(cols):
        raise ValueError(f"{path}: Step6 and Step5 feature names/order differ. Re-run Step6.")
    if name in TREE_MODELS:
        model = load_tree(path, name)
        if name != "catboost":
            model.set_params(n_jobs=args.num_cpus)

        def predict(matrix):
            data = pd.DataFrame(matrix, columns=cols) if hasattr(model, "feature_names_in_") else matrix
            return model.predict_proba(data)[:, 1]

        return predict, model

    import torch

    torch.set_num_threads(args.num_cpus)
    return FrozenPredictor(name, spec, path, cols, test, args.predict_batch), None


def explain_model(name, model_dir, tag, out_dir, train, test, X, y, cols, groups, args, single):
    """Keep large model and per-row matrices scoped to one model at a time."""
    predict, model = load_frozen_predictor(name, model_dir, cols, test, args)
    features = X.to_numpy(dtype=float)
    pred = predict(features)
    log("     Joint permutation within sample/chromosome strata (10 paired repeats)")
    anchor_scores = write_permutations(
        predict, features, y, pred, test, groups, args.seed, tag, name, out_dir
    )
    if name in TREE_MODELS:
        matrix = tree_shap_values(model, X, name)
        if isinstance(matrix, list):
            matrix = matrix[-1]
        matrix = np.asarray(matrix)
        if matrix.ndim == 3:
            matrix = matrix[:, :, -1]
        method = "native_tree_shap" if name in {"xgboost", "lightgbm"} else "tree_shap"
        scale = "probability" if name == "randomforest" else "raw_margin"
        background_n = 0
    else:
        interpret_torch(
            predict,
            X,
            y,
            pred,
            anchor_scores,
            cols,
            groups,
            tag,
            name,
            out_dir,
            args.seed,
            args.top_features,
        )
        matrix, features, indices = neural_shap(predict, train[cols], X, name, args, pred)
        method, scale = "permutation_shap", "probability"
        background_n = min(len(train), args.shap_background)
        if len(indices) < len(X):
            np.savetxt(
                out_dir / ("%s_%s_shap_test_rows.csv" % (tag, name)),
                indices,
                fmt="%d",
                header="test_row_zero_based",
                comments="",
            )
    table = export_shap(matrix, features, cols, tag, name, out_dir, single, args.seed)
    return table, {
        "model": name,
        "independent_test_auc": auc_or_nan(y, pred),
        **settings.metadata(),
        "shap_method": method,
        "shap_output": scale,
        "shap_rows": len(matrix),
        "background_rows": background_n,
        "shap_seed": args.seed,
        "fixed_sequence_pair": name in SEQUENCE_MODELS,
    }


def torch_predictor(name, spec, weights_path, cols, sequence_codes, batch):
    import torch

    groups = {k: [int(i) for i in v] for k, v in spec["groups"].items()}
    Transformer, MLP, Hybrid = build_torch_classes(groups, len(cols))
    cls = Hybrid if name == "hybrid_cnn" else MLP if name == "mlp" else Transformer
    net = cls(**{k: v for k, v in spec["params"].items() if k in ARCH_KEYS})
    net.load_state_dict(torch.load(weights_path, map_location="cpu"))
    net.eval()
    device = torch.device("cpu")

    def predict(matrix: np.ndarray) -> np.ndarray:
        outputs = []
        with torch.no_grad():
            for start in range(0, len(matrix), max(1, batch)):
                stop = start + max(1, batch)
                features = torch.tensor(matrix[start:stop], dtype=torch.float32)
                if name in SEQUENCE_MODELS:
                    first = codes_to_onehot(torch.from_numpy(sequence_codes[0][start:stop]), device)
                    second = codes_to_onehot(torch.from_numpy(sequence_codes[1][start:stop]), device)
                    logits = net(features, first, second)
                else:
                    logits = net(features)
                outputs.append(torch.sigmoid(logits).numpy())
        return np.concatenate(outputs) if outputs else np.zeros(0)

    return predict


def interpret_tree(model, X, y, cols, groups, tag, name, out_dir, seed):
    pred = model.predict_proba(X)[:, 1]
    log(
        "     TreeSHAP | %d rows x %d columns, followed by aggregation into %d biological groups"
        % (len(X), len(cols), len(groups))
    )
    try:
        values = tree_shap_values(model, X, name)
        if isinstance(values, list):
            values = values[-1]
        table, grouped, matrix = species_grouped_shap(values, cols, groups)
        table.to_csv(out_dir / ("%s_%s_shap.csv" % (tag, name)), index=False)
        grouped.to_csv(out_dir / ("%s_%s_grouped_shap.csv" % (tag, name)), index=False)
        dependence = []
        top = list(table.head(3)["feature"])
        for feature in top:
            column = cols.index(feature)
            dependence.extend(
                {"feature": feature, "value": float(v), "shap_value": float(s)}
                for v, s in zip(X[feature].values, matrix[:, column])
            )
        pd.DataFrame(dependence).to_csv(out_dir / ("%s_%s_top3_dependence.csv" % (tag, name)), index=False)
        feature_values = np.asarray(X.loc[:, list(cols)], dtype=np.float64)
        matrix_path = save_shap_matrix(matrix, feature_values, cols, tag, name, out_dir)
        log("     Full SHAP matrix -> %s" % matrix_path)
        try:
            plot_species_grouped_shap(grouped, tag, name, out_dir)
            plot_top3_dependence(pd.DataFrame(dependence), tag, name, out_dir)
            plot_shap_beeswarm(matrix, feature_values, cols, tag, name, out_dir)
        except Exception as exc:
            print("SHAP plots unavailable:", repr(exc))
    except Exception as exc:
        print("SHAP unavailable for", name, repr(exc))
        importance = permutation_importance(
            model, X, y, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1
        ).importances_mean
        pd.DataFrame({"feature": cols, "permutation_auc_drop": importance}).sort_values(
            "permutation_auc_drop", ascending=False
        ).to_csv(out_dir / ("%s_%s_permutation.csv" % (tag, name)), index=False)
    return pred


def interpret_species_network(
    predict, X: pd.DataFrame, y, cols, groups, tag, name, out_dir, seed, top_features
):
    matrix = X.to_numpy(dtype=float)
    pred = predict(matrix)
    baseline = auc_or_nan(y, pred)
    rng = np.random.RandomState(seed)
    group_rows = []
    log(
        "     Baseline independent test AUC %.4f | permuting %d groups, then the top %d individual features"
        % (baseline, len(groups), max(1, top_features))
    )
    for group_index, (group, indices) in enumerate(groups.items(), start=1):
        started = time.perf_counter()
        permuted = matrix.copy()
        for column in indices:
            permuted[:, column] = permuted[rng.permutation(len(permuted)), column]
        drop = baseline - auc_or_nan(y, predict(permuted))
        log(
            "     Group permutation %d/%d %s | %d columns | AUC drop %.4f | %.1fs | %s"
            % (
                group_index,
                len(groups),
                group,
                len(indices),
                drop,
                time.perf_counter() - started,
                progress_bar(group_index, len(groups)),
            )
        )
        group_rows.append({"group": group, "n_features": len(indices), "permutation_auc_drop": drop})
    grouped = pd.DataFrame(group_rows).sort_values("permutation_auc_drop", ascending=False)
    grouped.insert(0, "baseline_auc", baseline)
    grouped.to_csv(out_dir / ("%s_%s_grouped_permutation.csv" % (tag, name)), index=False)
    # Only the most promising features get an individual permutation; ordering
    # inside a group uses a label-correlation prescreen, never the test metric.
    prescreen = label_correlation(X, np.asarray(y, dtype=float))
    selected: List[int] = []
    for group in grouped["group"]:
        for column in sorted(groups[group], key=lambda c: -prescreen[c]):
            if len(selected) >= max(1, top_features):
                break
            selected.append(column)
        if len(selected) >= max(1, top_features):
            break
    single_rows = []
    for rank, column in enumerate(selected, start=1):
        permuted = matrix.copy()
        permuted[:, column] = permuted[rng.permutation(len(permuted)), column]
        drop = baseline - auc_or_nan(y, predict(permuted))
        if rank % 5 == 0 or rank == len(selected):
            log("     Single-feature permutation %s" % progress_bar(rank, len(selected)))
        single_rows.append(
            {
                "feature": cols[column],
                "group": next(g for g, idx in groups.items() if column in idx),
                "permutation_auc_drop": drop,
            }
        )
    pd.DataFrame(single_rows).sort_values("permutation_auc_drop", ascending=False).to_csv(
        out_dir / ("%s_%s_permutation.csv" % (tag, name)), index=False
    )
    return pred


def species_grouped_shap(values, cols, groups):
    if hasattr(values, "values"):
        values = values.values
    if np.ndim(values) == 3:
        values = values[:, :, -1]
    importance = np.abs(values).mean(axis=0)
    table = pd.DataFrame({"feature": cols, "mean_abs_shap": importance}).sort_values(
        "mean_abs_shap", ascending=False
    )
    grouped = pd.DataFrame(
        [
            {
                "group": name,
                "mean_abs_shap": float(importance[idx].sum()),
                "mean_abs_shap_per_feature": float(importance[idx].mean()),
                "n_features": len(idx),
            }
            for name, idx in groups.items()
        ]
    ).sort_values("mean_abs_shap", ascending=False)
    return table, grouped, values


def plot_species_grouped_shap(grouped: pd.DataFrame, tag: str, name: str, out_dir: Path) -> None:
    if not plots_enabled():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot = grouped.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(plot["group"], plot["mean_abs_shap"], color="#4472C4")
    ax.set_xlabel("Sum mean |SHAP|")
    ax.set_title("%s: grouped SHAP (%s)" % (name, tag))
    fig.tight_layout()
    fig.savefig(out_dir / ("%s_%s_grouped_shap.pdf" % (tag, name)))
    plt.close(fig)
