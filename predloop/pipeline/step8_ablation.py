"""Refit each layer on the same Step5 data without reading primary weights."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(8))

import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from predloop.analysis.ablation import (
    KEYS,
    _float32_layer_batches,
    _float32_training_matrix,
    ablation_plots,
    evaluate,
    evaluate_species,
    expand_tokens,
    layer_columns,
    layer_matrix,
    load_ablation_yaml,
    save_layer,
    species_ablation_plots,
    species_matrix,
)
from predloop.features.sequence import encode_sequences
from predloop.models.registry import SEQUENCE_MODELS, TORCH_MODELS, TREE_MODELS
from predloop.training.optimization import load_hyperparams
from predloop.training.weighting import species_labels
from predloop.utils.common import SEQUENCE_COLUMNS
from predloop.utils.context import settings
from predloop.utils.datasets import discover_datasets, identity_fields, load_dataset
from predloop.utils.logger import format_duration, log, progress_bar
from predloop.utils.table_io import (
    concat_existing,
    table_lock,
    upsert_csv,
    upsert_failures,
    upsert_json_maps,
)


def refit_layers(args):
    spec = load_ablation_yaml(args.ablation_yaml)
    cfg = load_hyperparams(args.hyperparams)
    models = list(dict.fromkeys(m.strip().lower() for m in args.models.split(",") if m.strip()))
    missing = [m for m in models if m not in TREE_MODELS | TORCH_MODELS or m not in cfg["models"]]
    if not models or missing:
        raise ValueError("Unsupported model or missing search space: %s" % (missing or args.models))
    if set(models) & TORCH_MODELS:
        import torch

        torch.set_num_threads(args.num_cpus)
    out_root = Path(args.out_dir)
    requested = [item.strip() for item in args.datasets.split(",") if item.strip()]
    datasets = discover_datasets(args.input_dir, requested)
    layers = spec["layers"]
    total = len(models) * len(layers)
    failures, resolved = [], []
    log(
        "Step 8 | %s | datasets=%d | layers=%d | models=%d | evaluations per dataset=%d"
        % (spec["path"], len(datasets), len(layers), len(models), total)
    )
    for dataset_id, path in datasets:
        out_dir = out_root / dataset_id
        out_dir.mkdir(parents=True, exist_ok=True)
        train, test, numeric, meta = load_dataset(path)
        ident = identity_fields(meta, dataset_id)
        groups = (
            (train["cv_group"] if "cv_group" in train.columns else train["chrom1"]).astype(str).to_numpy()
        )
        y, yt = train.label.to_numpy(dtype=int), test.label.to_numpy(dtype=int)
        splits = list(GroupKFold(args.cv).split(train, y, groups))
        for i, (tr, va) in enumerate(splits, start=1):
            if min(len(np.unique(y[tr])), len(np.unique(y[va]))) < 2:
                raise ValueError("%s fold %d requires both classes for ROC AUC" % (dataset_id, i))
        seq_train = seq_test = None
        if set(models) & SEQUENCE_MODELS:
            length = int(meta["sequence_length"])
            seq_train = tuple(encode_sequences(train[c], length) for c in SEQUENCE_COLUMNS)
            seq_test = tuple(encode_sequences(test[c], length) for c in SEQUENCE_COLUMNS)
        base = {
            "dataset": dataset_id,
            "tier": ident["tier"],
            **settings.metadata(),
            "samples": ident["samples"].split(",") if ident["samples"] else [],
            "features_spec": args.features,
            "ablation_yaml": spec["path"],
            "species": spec["species"],
            "aliases": spec["aliases"],
            "geometry": spec["geometry"],
            "primary_feature_columns": len(numeric),
            "cv_folds": args.cv,
            "sequence_length": meta.get("sequence_length"),
        }
        done = 0
        for layer in layers:
            expanded = expand_tokens(layer["features"], spec["aliases"])
            cols = layer_columns(expanded, spec["geometry"])
            X = layer_matrix(train, expanded, spec["geometry"], cols)
            Xt = layer_matrix(test, expanded, spec["geometry"], cols)
            subset = {
                "n_features": len(cols),
                "features": layer["features"],
                "expanded": expanded,
                "layer_order": layer["order"],
            }
            for name in models:
                start = time.perf_counter()
                done += 1
                log(
                    "\n%s %s %s | %d tabular features | %s"
                    % (dataset_id, name, layer["name"], len(cols), progress_bar(done, total))
                )
                key = (dataset_id, name, layer["name"])
                search_dir = out_dir / "search" / name / ("layer_%02d" % layer["order"])
                try:
                    scores = evaluate(
                        name, X, y, Xt, yt, seq_train, seq_test, groups, splits, cols, args, cfg, search_dir
                    )
                except Exception as exc:
                    failures.append({**dict(zip(KEYS, key)), "error": repr(exc)})
                    log("   [FAILED] %s: %r" % (key, exc))
                    upsert_failures(out_root / "ablation_failures.csv", [failures[-1]], [], keys=KEYS)
                    continue
                row = {
                    **ident,
                    "feature_subset": layer["name"],
                    **scores,
                    "layer_order": layer["order"],
                    "features": ",".join(layer["features"]),
                }
                info = {
                    "uses_raw_sequence": name in SEQUENCE_MODELS,
                    "seed": args.seed,
                    "trials": args.n_iter if name in TREE_MODELS else args.torch_trials,
                    "hyperparams": str(Path(args.hyperparams).resolve()),
                }
                save_layer(
                    out_dir, row, {**base, "subsets": {layer["name"]: subset}, "models": {name: info}}
                )
                resolved.append(key)
                log(
                    "   CV AUC %.4f | independent test AUC %.4f | %s"
                    % (
                        scores["cv_auc"],
                        scores["independent_test_auc"],
                        format_duration(time.perf_counter() - start),
                    )
                )
            del X, Xt
        with table_lock(out_root):
            if (out_dir / "ablation_metrics.csv").is_file():
                ablation_plots(pd.read_csv(out_dir / "ablation_metrics.csv"), out_dir)
        del train, test, seq_train, seq_test
    upsert_failures(out_root / "ablation_failures.csv", [], resolved, keys=KEYS)
    if failures:
        raise RuntimeError(
            "Step8: %d failed model/layer pairs. See %s"
            % (len(failures), out_root / "ablation_failures.csv")
        )
    log("Step8 complete: %d independent evaluations" % len(resolved))


def refit_species_layers(args):
    spec = load_ablation_yaml(args.ablation_yaml)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    requested = [item.strip() for item in args.datasets.split(",") if item.strip()]
    datasets = discover_datasets(args.input_dir, requested)
    combined = []
    total_datasets = len(datasets)
    step_started = time.perf_counter()
    log("Step 8 | Ablation configuration: %s" % spec["path"])
    log(
        "Step 8 | ablation layers=%d | %s"
        % (len(spec["layers"]), " | ".join(layer["name"] for layer in spec["layers"]))
    )
    log("Step 8 | datasets=%d | %s" % (total_datasets, ", ".join(name for name, _ in datasets)))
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
        train, test, numeric, meta = load_dataset(path)
        ident = identity_fields(meta, dataset_id)
        weighted_species = (
            species_labels(train, required=True) if args.training_weight == "equal_species" else None
        )
        groups = (
            (train["cv_group"] if "cv_group" in train.columns else train["chrom1"]).astype(str).to_numpy()
        )
        if len(np.unique(groups)) < args.cv:
            raise ValueError(
                "%s needs at least %d train-dev chromosome groups, found %d"
                % (dataset_id, args.cv, len(np.unique(groups)))
            )
        splits = list(GroupKFold(args.cv).split(train, train.label, groups))
        total_jobs = len(spec["layers"])
        log(
            "  train_dev %d rows / independent test %d rows | %d Step 5 feature columns | %d chromosome groups | %d CV folds | samples %s"
            % (
                len(train),
                len(test),
                len(numeric),
                len(np.unique(groups)),
                args.cv,
                ident["samples"] or "NA",
            )
        )
        log("  Layers to evaluate=%d" % total_jobs)
        rows = []
        subset_manifest = {}
        cache: Dict[Tuple[str, int], np.ndarray] = {}
        dtype = np.dtype(args.matrix_dtype)
        for layer in spec["layers"]:
            expanded = expand_tokens(layer["features"], spec["aliases"])
            if dtype == np.float32:
                train_matrix = _float32_training_matrix(train, expanded, spec["geometry"])
                # Build holdout features after the search, one prediction batch at a time.
                test_batches = _float32_layer_batches(test, expanded, spec["geometry"])
            else:
                train_matrix, test_matrix = species_matrix(train, test, expanded, spec["geometry"], cache)
                test_batches = (test_matrix,)
                del test_matrix
            n_features = int(train_matrix.shape[1])
            subset_manifest[layer["name"]] = {
                "n_features": n_features,
                "features": layer["features"],
                "expanded": expanded,
            }
            row = evaluate_species(
                train_matrix,
                train.label,
                test_batches,
                test.label,
                splits,
                args,
                layer["name"],
                n_features,
                layer["order"],
                total_jobs,
                species=weighted_species,
            )
            row["layer_order"] = layer["order"]
            row["features"] = ",".join(layer["features"])
            rows.append(row)
            del train_matrix, test_batches
        result = pd.DataFrame(rows)
        for key, value in ident.items():
            result.insert(0 if key == "dataset" else 1 if key == "tier" else 2, key, value)
        merged = upsert_csv(out_dir / "ablation_metrics.csv", result, ["dataset", "feature_subset"])
        upsert_json_maps(
            out_dir / "ablation_manifest.json",
            {
                "dataset": dataset_id,
                "tier": ident["tier"],
                "samples": ident["samples"].split(",") if ident["samples"] else [],
                "features_spec": args.features,
                "ablation_yaml": spec["path"],
                "species": spec["species"],
                "aliases": spec["aliases"],
                "geometry": spec["geometry"],
                "training_weight": args.training_weight,
                "matrix_dtype": args.matrix_dtype,
                "primary_feature_columns": len(numeric),
                "cv_folds": args.cv,
                "subsets": subset_manifest,
                "sequence_length": meta.get("sequence_length"),
            },
            map_fields=("subsets",),
        )
        species_ablation_plots(result, out_dir)
        combined.append(merged if not merged.empty else result)
        print("%s: %d ablation rows" % (dataset_id, len(result)))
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
    if combined:
        with table_lock(out_root):
            incoming = pd.concat(combined, ignore_index=True, sort=False)
            incoming = pd.concat(
                [concat_existing([out_root / "Table_All_Datasets_Ablation.csv"]), incoming],
                ignore_index=True,
                sort=False,
            )
            if not incoming.empty:
                upsert_csv(
                    out_root / "Table_All_Datasets_Ablation.csv",
                    incoming,
                    ["dataset", "feature_subset"],
                    already_locked=True,
                )
    log("\nStep 8 complete | elapsed %s" % format_duration(time.perf_counter() - step_started))


def run(args):
    os.environ["PREDLOOP_NO_PLOT"] = "1" if args.no_plot else "0"
    if settings.multi:
        return refit_species_layers(args)
    return refit_layers(args)
