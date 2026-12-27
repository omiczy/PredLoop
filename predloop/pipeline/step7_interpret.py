"""Explain each frozen model, using the selected analysis unit."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(7))

import json
import os
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from predloop.analysis.permutation import POLICY
from predloop.analysis.shap_analysis import (
    auc_or_nan,
    explain_model,
    interpret_species_network,
    interpret_tree,
    torch_predictor,
    write_cross_tier_mechanism_shift,
    write_shap_importance_bar,
)
from predloop.features.sequence import SEQUENCE_POLICY, encode_sequences
from predloop.models.registry import SEQUENCE_MODELS, TORCH_MODELS, TREE_MODELS
from predloop.models.tree_models import load_tree
from predloop.utils.common import biological_groups
from predloop.utils.context import settings
from predloop.utils.datasets import discover_datasets, identity_fields, load_dataset
from predloop.utils.logger import format_duration, log, progress_bar
from predloop.utils.table_io import upsert_csv, upsert_failures


def explain_groups(args):
    requested = [x.strip().lower() for x in args.models.split(",") if x.strip()]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    # ``requested`` holds the MODELS; the dataset filter needs its own name.  Re-using it
    # replaced the model list by the tier names, so no frozen model was ever interpreted.
    selected = [item.strip() for item in args.datasets.split(",") if item.strip()]
    datasets = discover_datasets(args.data_dir, selected)
    summary = []
    shap_importance_tables: List[tuple] = []
    requested = list(dict.fromkeys(requested))
    if not requested or set(requested) - TREE_MODELS - TORCH_MODELS:
        raise ValueError("Invalid model list: %s" % args.models)
    failures = []
    total_datasets = len(datasets)
    step_started = time.perf_counter()
    log(
        "Step 7 | datasets=%d | models=%d | %s"
        % (total_datasets, len(requested), ", ".join(name for name, _ in datasets))
    )
    for dataset_index, (dataset_id, path) in enumerate(datasets, start=1):
        out_dir = out_root / dataset_id
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset_started = time.perf_counter()
        log("\n" + "=" * 84)
        log(
            "=== Dataset %d/%d | %s   %s ==="
            % (dataset_index, total_datasets, dataset_id, progress_bar(dataset_index - 1, total_datasets))
        )
        log("=" * 84)
        train, test, cols, meta = load_dataset(path)
        ident = identity_fields(meta, dataset_id)
        groups = biological_groups(cols)
        train[cols].astype(float).corr().to_csv(out_dir / "Feature_Correlation_Matrix_train_dev.csv")
        X = test[cols].astype(float)
        y = test.label.astype(int).to_numpy()
        n_test = len(test)
        log(
            "  Independent test %d rows | %d feature columns | %d feature groups | tier %s | samples %s"
            % (n_test, len(cols), len(groups), ident["tier"], ident["samples"] or "NA")
        )
        n_take = min(args.shap_samples, n_test)
        if n_take < n_test:
            chosen = np.sort(np.random.RandomState(args.seed).choice(n_test, n_take, replace=False))
            X = X.iloc[chosen]
            y = y[chosen]
            test = test.iloc[chosen]
        else:
            chosen = np.arange(n_test)
        log("  Step 7 | Using the same %d rows for all models with seed %d" % (len(X), args.seed))
        np.savetxt(
            out_dir / "shap_test_rows.csv", chosen, fmt="%d", header="test_row_zero_based", comments=""
        )
        model_dir = Path(args.model_dir) / dataset_id
        for model_index, name in enumerate(requested, start=1):
            model_started = time.perf_counter()
            log(
                "\n  >> Model %d/%d %s | explaining the frozen primary model from Step 6"
                % (model_index, len(requested), name)
            )
            try:
                table, metrics = explain_model(
                    name,
                    model_dir,
                    dataset_id,
                    out_dir,
                    train,
                    test,
                    X,
                    y,
                    cols,
                    groups,
                    args,
                    len(requested) == 1,
                )
                summary.append({**ident, **metrics})
                shap_importance_tables.append((dataset_id, name, table))
                log(
                    "   [Done] %s | AUC on %d explained rows %.4f | elapsed %s"
                    % (
                        name,
                        metrics["shap_rows"],
                        metrics["independent_test_auc"],
                        format_duration(time.perf_counter() - model_started),
                    )
                )
            except Exception as exc:
                failures.append({"dataset": dataset_id, "model": name, "error": repr(exc)})
                log("   [Failed] %s / %s: %r" % (dataset_id, name, exc))
        log(
            "  Dataset %d/%d %s complete | elapsed %s | %s"
            % (
                dataset_index,
                total_datasets,
                dataset_id,
                format_duration(time.perf_counter() - dataset_started),
                progress_bar(dataset_index, total_datasets),
            )
        )
    if summary:
        upsert_csv(out_root / "interpretation_summary.csv", pd.DataFrame(summary), ["dataset", "model"])
    upsert_failures(
        out_root / "interpretation_failures.csv",
        failures,
        [(r["dataset"], r["model"]) for r in summary],
        keys=("dataset", "model"),
    )
    write_cross_tier_mechanism_shift(shap_importance_tables, [name for name, _ in datasets], out_root)
    (out_root / "policy.txt").write_text(
        "Frozen Step6 models. Every model explains the same --shap_samples rows drawn with --seed. "
        "Tree SHAP uses raw margins except RF (positive-class probability). "
        "Neural Permutation SHAP uses positive-class probability with train-dev backgrounds. "
        "Beeswarm plots draw 200 rows from that sample with the same seed. "
        "Hybrid attribution varies tabular inputs only, holding the test pair fixed. "
        + (f"Sequence policy: {SEQUENCE_POLICY}. " if settings.gatc else "")
        + POLICY
        + "\n",
        encoding="utf-8",
    )
    if failures:
        raise RuntimeError(
            "Incomplete Step7 outputs: "
            + "; ".join("%s/%s: %s" % (r["dataset"], r["model"], r["error"]) for r in failures)
        )
    log("\nStep 7 complete | elapsed %s" % format_duration(time.perf_counter() - step_started))


def explain_species(args):
    requested = [x.strip().lower() for x in args.models.split(",") if x.strip()]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    # ``requested`` holds the MODELS; the dataset filter needs its own name.  Re-using it
    # replaced the model list by the tier names, so no frozen model was ever interpreted.
    selected = [item.strip() for item in args.datasets.split(",") if item.strip()]
    datasets = discover_datasets(args.data_dir, selected)
    summary = []
    shap_importance_tables: List[tuple] = []
    total_datasets = len(datasets)
    step_started = time.perf_counter()
    log(
        "Step 7 | datasets=%d | models=%d | %s"
        % (total_datasets, len(requested), ", ".join(name for name, _ in datasets))
    )
    for dataset_index, (dataset_id, path) in enumerate(datasets, start=1):
        out_dir = out_root / dataset_id
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset_started = time.perf_counter()
        log("\n" + "=" * 84)
        log(
            "=== Dataset %d/%d | %s   %s ==="
            % (dataset_index, total_datasets, dataset_id, progress_bar(dataset_index - 1, total_datasets))
        )
        log("=" * 84)
        train, test, cols, meta = load_dataset(path)
        ident = identity_fields(meta, dataset_id)
        groups = biological_groups(cols)
        train[cols].astype(float).corr().to_csv(out_dir / "Feature_Correlation_Matrix_train_dev.csv")
        X = test[cols].astype(float)
        y = test.label.astype(int).to_numpy()
        log(
            "  Independent test %d rows | %d feature columns | %d feature groups | tier %s | samples %s"
            % (len(test), len(cols), len(groups), ident["tier"], ident["samples"] or "NA")
        )
        model_dir = Path(args.model_dir) / dataset_id
        sequence_codes = None
        for model_index, name in enumerate(requested, start=1):
            tree_path = model_dir / ("step6_%s.pkl" % name)
            torch_path = model_dir / ("step6_%s.pth" % name)
            spec_path = Path(str(torch_path) + ".json")
            model_started = time.perf_counter()
            log(
                "\n  >> Model %d/%d %s | explaining the frozen primary model from Step 6"
                % (model_index, len(requested), name)
            )
            try:
                if name in TREE_MODELS and tree_path.exists():
                    pred = interpret_tree(
                        load_tree(tree_path, name), X, y, cols, groups, dataset_id, name, out_dir, args.seed
                    )
                elif torch_path.exists() and spec_path.exists():
                    spec = json.loads(spec_path.read_text(encoding="utf-8"))
                    if name in SEQUENCE_MODELS and sequence_codes is None:
                        length = int(spec.get("sequence_length") or meta["sequence_length"])
                        sequence_codes = (
                            encode_sequences(test.A1_seq.tolist(), length),
                            encode_sequences(test.A2_seq.tolist(), length),
                        )
                    predict = torch_predictor(
                        name, spec, torch_path, cols, sequence_codes, args.predict_batch
                    )
                    pred = interpret_species_network(
                        predict, X, y, cols, groups, dataset_id, name, out_dir, args.seed, args.top_features
                    )
                else:
                    print("No frozen Step6 model for %s / %s" % (dataset_id, name))
                    continue
                test_auc = auc_or_nan(y, pred)
                summary.append({**ident, "model": name, "independent_test_auc": test_auc})
                shap_csv = out_dir / ("%s_%s_shap.csv" % (dataset_id, name))
                if shap_csv.is_file():
                    shap_table = pd.read_csv(shap_csv)
                    try:
                        write_shap_importance_bar(
                            shap_table, dataset_id, name, out_dir, write_generic_alias=len(requested) == 1
                        )
                        shap_importance_tables.append((dataset_id, name, shap_table))
                        log(
                            "     Single-feature SHAP bar plot -> %s"
                            % (out_dir / ("SHAP_Importance_Bar_%s.pdf" % str(name).strip().upper()))
                        )
                    except Exception as exc:
                        print("SHAP importance bar unavailable:", repr(exc))
                log(
                    "   [Done] %s | independent test AUC %.4f | elapsed %s"
                    % (name, test_auc, format_duration(time.perf_counter() - model_started))
                )
            except Exception as exc:
                print("Interpretation unavailable for %s / %s: %r" % (dataset_id, name, exc))
        log(
            "  Dataset %d/%d %s complete | elapsed %s | %s"
            % (
                dataset_index,
                total_datasets,
                dataset_id,
                format_duration(time.perf_counter() - dataset_started),
                progress_bar(dataset_index, total_datasets),
            )
        )
    if summary:
        upsert_csv(out_root / "interpretation_summary.csv", pd.DataFrame(summary), ["dataset", "model"])
    try:
        write_cross_tier_mechanism_shift(shap_importance_tables, [name for name, _ in datasets], out_root)
    except Exception as exc:
        print("Cross-tier mechanism shift plot unavailable:", repr(exc))
    log("\nStep 7 complete | elapsed %s" % format_duration(time.perf_counter() - step_started))
    (out_root / "policy.txt").write_text(
        "Interpretation uses frozen Step 6 primary models; no fitting or tuning is performed. "
        "Correlations are computed from train-dev only. Neural-network importance is grouped first and "
        "single-feature permutation is limited to the highest-ranked features for compute reasons.\n",
        encoding="utf-8",
    )


def run(args):
    os.environ["PREDLOOP_NO_PLOT"] = "1" if args.no_plot else "0"
    if settings.multi:
        return explain_species(args)
    return explain_groups(args)
