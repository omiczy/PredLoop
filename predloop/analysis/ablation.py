"""Recipe expansion, tabular and batched species layer matrices, refits and reports."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV

from predloop.analysis.plotting import plots_enabled
from predloop.features.kmer import kmer_frequencies, kmer_layout
from predloop.features.sequence import encode_bases
from predloop.models.registry import SEQUENCE_MODELS, TREE_MODELS
from predloop.models.tree_models import tree_spec
from predloop.training.evaluation import safe_auc
from predloop.training.optimization import load_hyperparams, tune_torch
from predloop.training.weighting import native_search_result, weighted_search_inputs
from predloop.utils.common import (
    GEOMETRY_COLUMNS,
    KMER_PREFIX,
    OMICS_PREFIX,
    SEQUENCE_COLUMNS,
    anchor_feature,
    biological_groups,
)
from predloop.utils.context import settings
from predloop.utils.logger import format_duration, log, progress_bar
from predloop.utils.table_io import _atomic_csv, table_lock, upsert_json_maps

DEFAULT_MODELS = "xgboost,lightgbm,randomforest,mlp,transformer,hybrid_cnn"
_KMER_TOKEN = re.compile(r"^(\d+)-?(?:k)?mer$")
_MAX_KMER = 6


def _token_list(value, label: str) -> List[str]:
    if isinstance(value, str):
        tokens = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, list):
        tokens = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError("%s must be a list or a comma-separated string" % label)
    if not tokens:
        raise ValueError("%s is empty" % label)
    return tokens


def load_ablation_yaml(path: str) -> dict:
    """Read layer order, display names, aliases and the geometry column list."""
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError("Ablation YAML not found: %s" % yaml_path)
    with open(yaml_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("layers"), list) or not cfg["layers"]:
        raise ValueError("%s needs a non-empty layers list" % yaml_path)
    geometry = _token_list(cfg.get("geometry", list(GEOMETRY_COLUMNS)), "geometry")
    unknown = [column for column in geometry if column not in GEOMETRY_COLUMNS]
    if unknown:
        raise ValueError(
            "geometry lists columns outside %s: %s" % (", ".join(GEOMETRY_COLUMNS), ", ".join(unknown))
        )
    raw_aliases = cfg.get("aliases") or {}
    if not isinstance(raw_aliases, dict):
        raise ValueError("aliases must be a mapping of name to feature tokens")
    aliases: Dict[str, List[str]] = {}
    for key, value in raw_aliases.items():
        name = str(key).strip()
        targets = _token_list(value, "alias %s" % name)
        if any(token in raw_aliases or token == name for token in targets):
            raise ValueError("alias %s must expand to feature tokens, not other aliases" % name)
        aliases[name] = targets
    seen = set()
    layers = []
    for index, item in enumerate(cfg["layers"], start=1):
        if not isinstance(item, dict):
            raise ValueError("Layer %d must be a mapping with name and features" % index)
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError("Layer %d has an empty name" % index)
        if name in seen:
            raise ValueError("Duplicated ablation layer name: %s" % name)
        features = _token_list(item.get("features"), "Layer %s features" % (name or index))
        seen.add(name)
        layers.append({"name": name, "features": features, "order": index})
    return {
        "path": str(yaml_path),
        "geometry": geometry,
        "layers": layers,
        "aliases": aliases,
        "species": str(cfg.get("species", "") or ""),
    }


def expand_tokens(tokens: List[str], aliases: Dict[str, List[str]]) -> List[str]:
    expanded: List[str] = []
    for token in tokens:
        if token in aliases:
            expanded.extend(aliases[token])
        else:
            expanded.append(token)
    return expanded


def classify_token(token: str) -> Tuple[str, object]:
    compact = re.sub(r"\s+", "", token).lower()
    match = _KMER_TOKEN.fullmatch(compact)
    if match:
        k = int(match.group(1))
        if not 1 <= k <= _MAX_KMER:
            raise ValueError("k-mer token %r is outside 1-%d" % (token, _MAX_KMER))
        return "kmer", k
    if compact == "geometry":
        return "geometry", None
    if token in GEOMETRY_COLUMNS:
        return "column", token
    return "omics", token


def _require_columns(frame: pd.DataFrame, columns: List[str], token: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError("Feature token %r needs missing columns: %s" % (token, ", ".join(missing)))


def layer_columns(tokens, geometry):
    """Expand in matrix order. K-mer counts use A,C,G,T lexicographic order."""
    cols = []
    for token in tokens:
        kind, value = classify_token(token)
        if kind == "geometry":
            cols.extend(geometry)
        elif kind == "column":
            cols.append(value)
        elif kind == "omics":
            cols.extend(anchor_feature(a, OMICS_PREFIX, value) for a in (1, 2))
        else:
            for a in (1, 2):
                cols.extend(anchor_feature(a, KMER_PREFIX, word) for word in kmer_layout(int(value))[0])
    if len(cols) != len(set(cols)):
        raise ValueError("Duplicated columns in layer: %s" % tokens)
    return cols


def layer_matrix(frame, tokens, geometry, cols):
    """One float32 destination per split. Never retain all k=2..6 matrices."""
    matrix = np.empty((len(frame), len(cols)), dtype=np.float32)
    pos = 0
    for token in tokens:
        kind, value = classify_token(token)
        if kind == "kmer":
            _require_columns(frame, SEQUENCE_COLUMNS, token)
            k = int(value)
            width = len(kmer_layout(k)[0])
            for seq in SEQUENCE_COLUMNS:
                block = matrix[:, pos : pos + width]
                for i, sequence in enumerate(frame[seq]):
                    block[i] = kmer_frequencies(encode_bases(sequence), k)
                pos += width
        else:
            width = len(geometry) if kind == "geometry" else 2 if kind == "omics" else 1
            columns = cols[pos : pos + width]
            _require_columns(frame, columns, token)
            matrix[:, pos : pos + width] = frame[columns].to_numpy(dtype=np.float32)
            pos += width
    if pos != len(cols):
        raise ValueError("Ablation matrix does not match its feature groups")
    return matrix


def evaluate(name, X, y, Xt, yt, seq_train, seq_test, groups, splits, cols, args, cfg, search_dir):
    """All candidates see the same precomputed outer folds, never test labels."""
    search_dir.mkdir(exist_ok=True, parents=True)
    if name in TREE_MODELS:
        estimator, space = tree_spec(name, args.num_cpus, args.seed, cfg)
        if name == "catboost":
            estimator.set_params(allow_writing_files=False)
        search = RandomizedSearchCV(
            estimator,
            space,
            n_iter=args.n_iter,
            scoring="roc_auc",
            cv=splits,
            random_state=args.seed,
            n_jobs=1,
            refit=True,
            verbose=args.search_verbose,
            error_score="raise",
        )
        search.fit(X, y)
        pd.DataFrame(search.cv_results_).to_csv(
            search_dir / ("%s_seed%d_random_search.csv" % (name, args.seed)), index=False
        )
        folds = [
            search.cv_results_["split%d_test_score" % i][search.best_index_] for i in range(len(splits))
        ]
        params = search.best_params_
        pred = search.predict_proba(Xt)[:, 1]
    else:
        # Reuse Step6's nested chromosome validation and median-epoch refit.
        # Its temporary checkpoint is isolated from the Step6 primary models.
        with TemporaryDirectory(prefix=".fit_", dir=search_dir) as scratch:
            outcome = tune_torch(
                name,
                X,
                y,
                Xt,
                seq_train,
                seq_test,
                groups,
                splits,
                args.torch_trials,
                args.seed,
                cfg,
                args,
                biological_groups(cols),
                search_dir,
                Path(scratch),
            )
            folds, params, pred = outcome["folds"], outcome["params"], outcome["pred"]
    if not np.isfinite(folds).all() or not np.isfinite(pred).all():
        raise ValueError("Non-finite CV score or independent prediction")
    return {
        "model": name,
        "n_features": len(cols),
        "uses_raw_sequence": name in SEQUENCE_MODELS,
        **settings.metadata(),
        "seed": args.seed,
        "cv_auc": float(np.mean(folds)),
        "independent_test_auc": safe_auc(yt, pred),
        "best_params": json.dumps(params, default=str),
        "fold_auc": json.dumps(list(map(float, folds))),
    }


KEYS = ["dataset", "model", "feature_subset"]


def with_model(frame):
    """Rows produced by the single-estimator version always mean XGBoost."""
    frame = frame.copy()
    if "model" not in frame:
        frame["model"] = "xgboost"
    else:
        frame["model"] = frame["model"].fillna("xgboost")
    return frame


def merge_metrics(path, incoming):
    # Normalize table keys under the output lock before deduplication.
    frames = [pd.read_csv(path), incoming] if path.is_file() and path.stat().st_size else [incoming]
    combined = with_model(pd.concat(frames, ignore_index=True, sort=False))
    combined = combined.drop_duplicates(KEYS, keep="last")
    order = [k for k in ("dataset", "layer_order", "model") if k in combined]
    combined = combined.sort_values(order, kind="stable").reset_index(drop=True)
    _atomic_csv(path, combined)
    return combined


def save_layer(out_dir, row, manifest):
    # Serialise updates across per-model jobs. Save each successful fit now;
    # a later failed model or a wall-clock timeout must not lose completed fits.
    name = row["model"]
    with table_lock(out_dir.parent):
        frame = merge_metrics(out_dir / "ablation_metrics.csv", pd.DataFrame([row]))
        _atomic_csv(out_dir / ("ablation_metrics_%s.csv" % name), frame[frame.model == name])
        merge_metrics(out_dir.parent / "Table_All_Datasets_Ablation.csv", frame)
        upsert_json_maps(
            out_dir / "ablation_manifest.json",
            manifest,
            map_fields=("subsets", "models"),
            already_locked=True,
        )
    return frame


def ablation_plots(result: pd.DataFrame, out_dir: Path) -> None:
    """Render each model without collapsing rows."""
    if not plots_enabled() or result is None or result.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import textwrap

    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    frame = with_model(result)
    frame["independent_test_auc"] = pd.to_numeric(frame.independent_test_auc, errors="coerce")
    frame = frame.dropna(subset=["independent_test_auc"])
    if "layer_order" in frame:
        frame = frame.sort_values("layer_order", kind="stable")
    frame = frame.drop_duplicates(["model", "feature_subset"], keep="last")
    if frame.empty:
        return
    names = list(dict.fromkeys(frame.feature_subset))
    labels = [textwrap.fill(n.replace("+", " + "), width=48) for n in names]
    height = max(4.8, 1.6 + sum(0.40 + 0.18 * n.count("\n") for n in labels))
    models = list(dict.fromkeys(frame.model))
    matrix = frame.pivot(index="feature_subset", columns="model", values="independent_test_auc")
    matrix = matrix.reindex(index=names, columns=models)
    with PdfPages(out_dir / "Figure_Ablation_AUC.pdf") as pdf:
        if len(models) > 1:
            fig, ax = plt.subplots(figsize=(max(12, len(models) * 1.45 + 5.5), height))
            values = matrix.to_numpy(dtype=float)
            img = ax.imshow(values, aspect="auto", cmap="Blues", vmin=min(0.5, np.nanmin(values)), vmax=1)
            for (r, c), value in np.ndenumerate(values):
                ax.text(
                    c,
                    r,
                    "%.4f" % value if np.isfinite(value) else "-",
                    ha="center",
                    va="center",
                    color="white" if img.norm(value) > 0.62 else "#223550",
                )
            ax.set_yticks(np.arange(len(names)), labels, fontsize=9)
            ax.set_xticks(np.arange(len(models)), models, fontsize=9)
            ax.set_title("%s | Independent test ROC AUC" % out_dir.name, pad=16)
            fig.colorbar(img, ax=ax, fraction=0.025, pad=0.03)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
        left = min(0.5, max(0.0, np.floor(matrix.min().min() * 10) / 10 - 0.05))
        for model in models:
            series = matrix[model].dropna()
            fig, ax = plt.subplots(figsize=(12.6, height))
            y = np.arange(len(series))
            ax.barh(y, series.values - left, left=left, height=0.63, color="#329788")
            for row, value in enumerate(series.values):
                ax.text(value + 0.008, row, "%.4f" % value, va="center", fontsize=9)
            ax.set_yticks(y, [labels[names.index(n)] for n in series.index], fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(left, 1.08)
            ax.set_xticks(np.arange(np.ceil(left * 10), 11) / 10)
            ax.set_xlabel("Independent test ROC AUC")
            ax.set_title(
                "%s | %s%s"
                % (
                    out_dir.name,
                    model,
                    (
                        " (GATC-masked sequences in every layer)"
                        if settings.gatc
                        else " (sequences in every layer)"
                    )
                    if model == "hybrid_cnn"
                    else "",
                )
            )
            ax.grid(axis="x", alpha=0.25)
            ax.set_axisbelow(True)
            fig.tight_layout()
            fig.savefig(out_dir / ("Figure_Ablation_AUC_%s.pdf" % model), bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


SEARCH_SPACE = {
    "n_estimators": [200, 400, 800],
    "max_depth": [3, 5, 7, 10],
    "learning_rate": loguniform(0.01, 0.2),
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}
_LAYER_BATCH_ROWS = 8192


def kmer_matrix(sequences, k: int) -> np.ndarray:
    """Per-anchor k-mer frequency matrix, normalized over the windows without N."""
    out = np.zeros((len(sequences), 4**k), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        out[row] = kmer_frequencies(encode_bases(sequence), k, full_layout=True)
    return out


def _kmer_block(
    frame: pd.DataFrame, k: int, cache: Dict[Tuple[str, int], np.ndarray], split: str
) -> np.ndarray:
    key = (split, k)
    if key not in cache:
        _require_columns(frame, list(SEQUENCE_COLUMNS), "%dmer" % k)
        cache[key] = np.hstack(
            [
                kmer_matrix(frame["A1_seq"].astype(str).tolist(), k),
                kmer_matrix(frame["A2_seq"].astype(str).tolist(), k),
            ]
        )
    return cache[key]


def _layer_matrix(frame, tokens, geometry, cache, split, dtype):
    parts: List[np.ndarray] = []
    for token in tokens:
        kind, value = classify_token(token)
        if kind == "geometry":
            columns = geometry
        elif kind == "column":
            columns = [value]
        elif kind == "omics":
            columns = [anchor_feature(anchor, OMICS_PREFIX, value) for anchor in (1, 2)]
        else:
            parts.append(_kmer_block(frame, int(value), cache, split))
            continue
        _require_columns(frame, columns, token)
        parts.append(frame[columns].to_numpy(dtype=dtype))
    return np.hstack(parts)


def species_matrix(
    train: pd.DataFrame,
    test: pd.DataFrame,
    tokens: List[str],
    geometry: List[str],
    cache: Dict[Tuple[str, int], np.ndarray],
    *,
    dtype=np.float64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stack one layer's blocks. Omics and geometry come from the Step5 table."""
    return (
        _layer_matrix(train, tokens, geometry, cache, "train", dtype),
        _layer_matrix(test, tokens, geometry, cache, "test", dtype),
    )


def _float32_layer_batches(frame, tokens, geometry):
    for start in range(0, len(frame), _LAYER_BATCH_ROWS):
        batch = frame.iloc[start : start + _LAYER_BATCH_ROWS]
        yield _layer_matrix(batch, tokens, geometry, {}, "", np.float32)


def _float32_training_matrix(frame, tokens, geometry):
    batches = _float32_layer_batches(frame, tokens, geometry)
    first = next(batches)
    matrix = np.empty((len(frame), first.shape[1]), dtype=np.float32)
    matrix[: len(first)] = first
    start = len(first)
    for batch in batches:
        stop = start + len(batch)
        matrix[start:stop] = batch
        start = stop
    return matrix


def evaluate_species(
    matrix,
    labels,
    test_batches,
    test_labels,
    splits,
    args,
    subset_name,
    n_features,
    index=1,
    total=1,
    *,
    species=None,
):
    log(
        "\n  >> Layer %d/%d %s | features=%d | random search candidates=%d | folds=%d | fits=%d | %s"
        % (
            index,
            total,
            subset_name,
            n_features,
            args.n_iter,
            len(splits),
            args.n_iter * len(splits),
            progress_bar(index - 1, total),
        )
    )
    if args.estimator == "lightgbm":
        model, space = tree_spec("lightgbm", args.num_cpus, args.seed, load_hyperparams(args.hyperparams))
    else:
        from xgboost import XGBClassifier

        model = XGBClassifier(
            eval_metric="logloss", tree_method="hist", n_jobs=args.num_cpus, random_state=args.seed
        )
        space = SEARCH_SPACE
    model, space, fit_inputs = weighted_search_inputs(model, space, species)
    search = RandomizedSearchCV(
        model,
        space,
        n_iter=args.n_iter,
        scoring="roc_auc",
        cv=splits,
        random_state=args.seed,
        n_jobs=1,
        refit=True,
        verbose=args.search_verbose,
    )
    started = time.perf_counter()
    search.fit(matrix, labels, **fit_inputs)
    fitted, params = native_search_result(search)
    pred = np.concatenate([fitted.predict_proba(batch)[:, 1] for batch in test_batches])
    test_auc = safe_auc(test_labels, pred)
    log(
        "   [Done] %s | CV AUC %.4f | independent test AUC %.4f | elapsed %s | best hyperparameters %s"
        % (
            subset_name,
            float(search.best_score_),
            test_auc,
            format_duration(time.perf_counter() - started),
            params,
        )
    )
    return {
        "feature_subset": subset_name,
        "n_features": int(n_features),
        "cv_auc": float(search.best_score_),
        "independent_test_auc": test_auc,
        "best_params": str(params),
        "estimator": args.estimator,
        "training_weight": args.training_weight,
    }


def species_ablation_plots(result: pd.DataFrame, out_dir: Path) -> None:
    """Horizontal bars of independent-test AUC. The axis starts at 0.5."""
    if not plots_enabled() or result is None or result.empty:
        return
    if "feature_subset" not in result.columns or "independent_test_auc" not in result.columns:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("Ablation plots unavailable:", repr(exc))
        return
    try:
        frame = result.copy()
        frame["independent_test_auc"] = pd.to_numeric(frame["independent_test_auc"], errors="coerce")
        frame = frame.dropna(subset=["independent_test_auc"])
        if "layer_order" in frame.columns:
            frame["layer_order"] = pd.to_numeric(frame["layer_order"], errors="coerce")
            ordered = frame[frame["layer_order"].notna()]
            if not ordered.empty:
                frame = ordered.sort_values("layer_order")
        frame = frame.drop_duplicates("feature_subset", keep="last")
        if "layer_order" in frame.columns and frame["layer_order"].notna().any():
            frame = frame.sort_values("layer_order")
        if frame.empty:
            return
        names = frame["feature_subset"].astype(str).tolist()
        aucs = frame["independent_test_auc"].to_numpy(dtype=float)
        y_pos = np.arange(len(names))
        hi = float(np.nanmax(aucs))
        right = max(1.0, hi) + 0.06
        fig, ax = plt.subplots(figsize=(12.6, max(4.8, 0.48 * len(names) + 1.3)))
        ax.barh(
            y_pos,
            np.maximum(aucs - 0.5, 0.0),
            left=0.5,
            height=0.62,
            color="#54beaa",
            edgecolor="#5c5346",
            linewidth=0.6,
        )
        for y, auc in zip(y_pos, aucs):
            ax.text(
                max(float(auc), 0.5) + 0.008, y, "%.3f" % float(auc), va="center", ha="left", fontsize=8
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlim(0.5, right)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("AUC")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(out_dir / "Figure_Ablation_AUC.pdf")
        plt.close(fig)
    except Exception as exc:
        print("Ablation plots unavailable:", repr(exc))
