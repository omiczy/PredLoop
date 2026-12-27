"""Grouped model selection, primary fitting and independent evaluation."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(6))

import json
import os
import time
from functools import partial
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from predloop.analysis.performance_plots import (
    plot_all_datasets_test_auc,
    plot_learning_curve,
    reviewer_plots,
)
from predloop.features.sequence import SEQUENCE_POLICY, encode_sequences
from predloop.models.registry import SEQUENCE_MODELS, TORCH_MODELS, TREE_MODELS
from predloop.training.cross_validation import shuffled_group_splits
from predloop.training.evaluation import bootstrap_ci, class_balance, safe_ap, safe_auc
from predloop.training.optimization import load_hyperparams, tune_torch, tune_tree
from predloop.training.threshold import (
    select_oof_threshold,
    threshold_oof,
    write_test_operating_points,
)
from predloop.training.trainer import learning_curve, predict_torch
from predloop.training.weighting import species_labels, species_weight_rows
from predloop.utils.common import biological_groups, save_json, seed_everything
from predloop.utils.context import settings
from predloop.utils.datasets import (
    discover_datasets,
    identity_fields,
    load_dataset,
    validate_shared_feature_layout,
)
from predloop.utils.logger import format_duration, log, progress_bar
from predloop.utils.table_io import (
    concat_existing,
    table_lock,
    upsert_csv,
    upsert_failures,
    upsert_json_list,
    upsert_model_reproducibility,
)


def predict_matched_frame(frame, model_name, primary, cols, sequence_length, batch):
    X = frame[cols].to_numpy(dtype=float)
    if model_name in TREE_MODELS:
        return primary["model"].predict_proba(X)[:, 1]
    sequences = None
    if model_name in SEQUENCE_MODELS:
        sequences = (
            encode_sequences(frame.A1_seq.tolist(), sequence_length),
            encode_sequences(frame.A2_seq.tolist(), sequence_length),
        )
    return predict_torch(
        primary["model"], model_name, X, sequences, np.arange(len(X)), primary["device"], batch
    )


def run_dataset(dataset_id, path, args, cfg, seeds, cv, n_iter, torch_trials, requested, index=1, total=1):
    out_dir = Path(args.out_dir) / dataset_id
    model_dir = Path(args.model_dir) / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    train, test, cols, meta = load_dataset(path)
    ident = identity_fields(meta, dataset_id)
    evaluator = getattr(args, "matched_evaluator", None)
    prepared = evaluator.prepare(test) if evaluator is not None else None
    X = train[cols].astype(float).to_numpy()
    y = train.label.astype(int).to_numpy()
    Xt = test[cols].astype(float).to_numpy()
    yt = test.label.astype(int).to_numpy()
    groups = (train["cv_group"] if "cv_group" in train.columns else train["chrom1"]).astype(str).to_numpy()
    species = None
    weighted_species = None
    if settings.multi:
        species = species_labels(train, required=args.training_weight == "equal_species")
        weighted_species = species if args.training_weight == "equal_species" else None
    if len(np.unique(groups)) < cv:
        raise ValueError(
            "%s has %d chromosome groups but %d CV folds were requested"
            % (dataset_id, len(np.unique(groups)), cv)
        )
    feature_groups = biological_groups(cols)
    seq_train = seq_test = None
    if any(name in SEQUENCE_MODELS for name in requested):
        length = int(meta["sequence_length"])
        seq_train = (
            encode_sequences(train.A1_seq.tolist(), length),
            encode_sequences(train.A2_seq.tolist(), length),
        )
        seq_test = (
            encode_sequences(test.A1_seq.tolist(), length),
            encode_sequences(test.A2_seq.tolist(), length),
        )
    class_balance(dataset_id, train, test, ident).to_csv(out_dir / "Table_Class_Balance.csv", index=False)
    if settings.multi:
        splits_by_seed = {seed: shuffled_group_splits(X, y, groups, cv, seed) for seed in seeds}
        weight_rows = species_weight_rows(species, args.training_weight, scope="full_train")
        for seed, splits in splits_by_seed.items():
            for fold, (fit_idx, _) in enumerate(splits):
                weight_rows.extend(
                    species_weight_rows(
                        species[fit_idx], args.training_weight, scope="cv_train", seed=seed, fold=fold
                    )
                )
        weight_table = pd.DataFrame(weight_rows)
        weight_table.insert(0, "training_weight", args.training_weight)
        weight_table.to_csv(out_dir / "Table_Training_Species_Weights.csv", index=False)
        source_scaler = meta.get("scaler")
        raw_X = source_scaler.inverse_transform(X) if source_scaler is not None else X
        log("  Training weights: %s" % args.training_weight)
    log(
        "  train_dev %d rows (%d positive / %d negative) | independent test %d rows (%d positive / %d negative) | samples %s"
        % (
            len(train),
            int((train.label == 1).sum()),
            int((train.label == 0).sum()),
            len(test),
            int((test.label == 1).sum()),
            int((test.label == 0).sum()),
            ident["samples"] or "NA",
        )
    )
    log(
        "  %d feature columns | %d feature groups | %d chromosome groups | %d CV folds | %d inner folds | seeds %s"
        % (
            len(cols),
            len(feature_groups),
            len(np.unique(groups)),
            cv,
            args.inner_cv,
            ",".join(str(s) for s in seeds),
        )
    )
    log(
        "  Models %s | tree search candidates=%d | PyTorch search trials=%d"
        % (",".join(requested), n_iter, torch_trials)
    )

    seed_rows, ci_rows, chromosome_rows, prediction_rows, histories, failures = [], [], [], [], [], []
    primary: Dict[str, dict] = {}
    combos_total = len(requested) * len(seeds)
    combos_done = 0
    dataset_started = time.perf_counter()
    for model_index, name in enumerate(requested, start=1):
        results = []
        for seed_index, seed in enumerate(seeds, start=1):
            seed_everything(seed)
            if settings.multi:
                splits = splits_by_seed[seed]
            else:
                splits = shuffled_group_splits(X, y, groups, cv, seed)
            combo_started = time.perf_counter()
            log(
                "\n  >> Dataset %d/%d %s | model %d/%d %s | seed %d/%d = %d | dataset progress %s"
                % (
                    index,
                    total,
                    dataset_id,
                    model_index,
                    len(requested),
                    name,
                    seed_index,
                    len(seeds),
                    seed,
                    progress_bar(combos_done, combos_total),
                )
            )
            try:
                if name in TREE_MODELS:
                    outcome = tune_tree(
                        name,
                        X,
                        y,
                        Xt,
                        splits,
                        n_iter,
                        seed,
                        cfg,
                        args.num_cpus,
                        out_dir,
                        model_dir,
                        args.search_verbose,
                        species=weighted_species,
                    )
                elif name in TORCH_MODELS:
                    outcome = tune_torch(
                        name,
                        X,
                        y,
                        Xt,
                        seq_train,
                        seq_test,
                        groups,
                        splits,
                        torch_trials,
                        seed,
                        cfg,
                        args,
                        feature_groups,
                        out_dir,
                        model_dir,
                        species=weighted_species,
                    )
                    histories.append(
                        {
                            "model": name,
                            "seed": seed,
                            "best_epoch": outcome["epochs"],
                            "history": outcome.get("history"),
                        }
                    )
                else:
                    raise ValueError("Unsupported model %r" % name)
                folds = outcome["folds"]
                cv_mean = float(np.nanmean(folds))
                cv_std = float(np.nanstd(folds, ddof=1)) if len(folds) > 1 else np.nan
                test_auc, test_ap = safe_auc(yt, outcome["pred"]), safe_ap(yt, outcome["pred"])
                seed_rows.append(
                    {
                        **ident,
                        "model": name,
                        "seed": seed,
                        "cv_auc_mean": cv_mean,
                        "cv_auc_std": cv_std,
                        "test_auc": test_auc,
                        "test_ap": test_ap,
                        "parameter_count": outcome["param_count"],
                        "best_params": json.dumps(outcome["params"], default=str),
                        "error": "",
                    }
                )
                results.append({"cv_auc": cv_mean, "seed": seed, **outcome})
                combos_done += 1
                log(
                    "   [Done] %s seed=%d | CV AUC %.4f +/- %.4f | independent test AUC %.4f / AP %.4f | elapsed %s | %s"
                    % (
                        name,
                        seed,
                        cv_mean,
                        cv_std,
                        test_auc,
                        test_ap,
                        format_duration(time.perf_counter() - combo_started),
                        progress_bar(combos_done, combos_total),
                    )
                )
            except Exception as exc:
                seed_rows.append(
                    {
                        **ident,
                        "model": name,
                        "seed": seed,
                        "cv_auc_mean": np.nan,
                        "cv_auc_std": np.nan,
                        "test_auc": np.nan,
                        "test_ap": np.nan,
                        "parameter_count": np.nan,
                        "best_params": "",
                        "error": repr(exc),
                    }
                )
                failures.append({**ident, "model": name, "seed": seed, "error": repr(exc)})
                combos_done += 1
                print("ERROR", dataset_id, name, seed, repr(exc))
                log(
                    "   [Failed] %s seed=%d | elapsed %s | %s"
                    % (
                        name,
                        seed,
                        format_duration(time.perf_counter() - combo_started),
                        progress_bar(combos_done, combos_total),
                    )
                )
        if not results:
            continue
        best = max(results, key=lambda item: item["cv_auc"] if np.isfinite(item["cv_auc"]) else -np.inf)
        primary[name] = best
        if settings.multi:
            pred, seed = np.asarray(best["pred"], dtype=float), best["seed"]
        else:
            pred, seed = best["pred"], best["seed"]
        log(
            "   Primary model %s | selected seed=%d with the highest CV AUC (%.4f) | starting bootstrap, permutation and per-chromosome evaluation"
            % (name, seed, best["cv_auc"])
        )
        if settings.multi:
            oof = threshold_oof(
                name,
                raw_X,
                y,
                seq_train,
                groups,
                species,
                splits_by_seed[seed],
                best,
                args,
                cfg,
                feature_groups,
                use_scaler=source_scaler is not None,
            )
            threshold, oof_bacc = select_oof_threshold(oof, name, out_dir)
            decision = {
                "threshold": threshold,
                "source": "train_dev_chromosome_oof",
                "metric": "macro_species_balanced_accuracy",
                "oof_score": oof_bacc,
                "tie_break": "nearest_0.50_then_higher",
                "primary_seed": int(seed),
                "training_weight": args.training_weight,
            }
            best["decision_threshold"] = threshold
            save_json(decision, str(model_dir / ("step6_%s_decision.json" % name)))
            log(
                "   Training OOF threshold: %.2f | species-macro balanced accuracy %.4f"
                % (threshold, oof_bacc)
            )
            pred_table = {
                "label": yt,
                "prob": pred,
                "decision_threshold": threshold,
                "predicted_label": (pred >= threshold).astype(int),
            }
            for column in (
                "sample",
                "species",
                "assembly_id",
                "chrom1",
                "mid1",
                "chrom2",
                "mid2",
                "s1",
                "e1",
                "s2",
                "e2",
            ):
                if column in test.columns:
                    pred_table[column] = test[column].to_numpy()
            prediction_frame = pd.DataFrame(pred_table)
            prediction_frame.to_csv(out_dir / ("independent_test_%s_primary.csv" % name), index=False)
            write_test_operating_points(prediction_frame, name, threshold, out_dir)
        else:
            pred_table = {"label": yt, "prob": pred}
            if "sample" in test.columns:
                pred_table["sample"] = test["sample"].astype(str).to_numpy()
            if "chrom1" in test.columns:
                pred_table["chrom1"] = test["chrom1"].astype(str).to_numpy()
            pd.DataFrame(pred_table).to_csv(
                out_dir / ("independent_test_%s_primary.csv" % name), index=False
            )
        # Stable primary artifact names consumed by Step 7; the seed-specific
        # files above remain available for reproducibility auditing.
        if name in TREE_MODELS:
            joblib.dump(best["model"], model_dir / ("step6_%s.pkl" % name))
            if settings.gatc:
                save_json(
                    {"sequence_policy": SEQUENCE_POLICY, "numeric_cols": cols},
                    str(model_dir / ("step6_%s.pkl.json" % name)),
                )
        else:
            import torch

            torch.save(best["model"].state_dict(), model_dir / ("step6_%s.pth" % name))
            save_json(
                {
                    "params": best["params"],
                    "groups": feature_groups,
                    "input_dim": int(X.shape[1]),
                    **settings.metadata(),
                    "seed": int(seed),
                    "best_epoch": best["epochs"],
                    "sequence_length": int(meta["sequence_length"]),
                    "numeric_cols": cols,
                },
                str(model_dir / ("step6_%s.pth.json" % name)),
            )
        ci = bootstrap_ci(yt, pred, args.bootstrap, seed)
        ci.update({**ident, "model": name, "primary_seed": seed})
        ci_rows.append(ci)
        pd.DataFrame([ci]).to_csv(out_dir / ("Table_Bootstrap_95CI_%s.csv" % name), index=False)
        prediction_rows.extend({"model": name, "label": int(a), "prob": float(b)} for a, b in zip(yt, pred))
        rng = np.random.RandomState(seed)
        observed = safe_auc(yt, pred)
        permuted = [safe_auc(rng.permutation(yt), pred) for _ in range(args.permutations)]
        pd.DataFrame(
            [
                {
                    **ident,
                    "model": name,
                    "observed_auc": observed,
                    "permuted_auc_mean": np.nanmean(permuted),
                    "permuted_auc_std": np.nanstd(permuted, ddof=1) if len(permuted) > 1 else np.nan,
                    "permuted_ge_observed": int(np.sum(np.array(permuted) >= observed)),
                    "n_permutations": args.permutations,
                }
            ]
        ).to_csv(out_dir / ("Table_Permutation_Negative_Control_%s.csv" % name), index=False)
        if settings.multi:
            chromosome = test["chrom1"].astype(str)
            if "assembly_id" in test:
                chromosome = test["assembly_id"].astype(str) + ":" + chromosome
            if "species" in test:
                chromosome = test["species"].astype(str) + ":" + chromosome
            scored = test.assign(_pred=pred, _chromosome=chromosome)
        else:
            scored = test.assign(_pred=pred)
        chrom_rows = [
            {
                **ident,
                "model": name,
                "sample": "all",
                "chromosome": chrom,
                "n": len(g),
                "positive": int((g.label == 1).sum()),
                "negative": int((g.label == 0).sum()),
                "AUC": safe_auc(g.label.values, g._pred.values),
                "AP": safe_ap(g.label.values, g._pred.values),
            }
            for chrom, g in scored.groupby("_chromosome" if settings.multi else "chrom1")
        ]
        all_chrom_rows = list(chrom_rows)
        if "sample" in scored.columns:
            all_chrom_rows.extend(
                {
                    **ident,
                    "model": name,
                    "sample": str(sample),
                    "chromosome": chrom,
                    "n": len(g),
                    "positive": int((g.label == 1).sum()),
                    "negative": int((g.label == 0).sum()),
                    "AUC": safe_auc(g.label.values, g._pred.values),
                    "AP": safe_ap(g.label.values, g._pred.values),
                }
                for (sample, chrom), g in scored.groupby(
                    ["sample", "_chromosome" if settings.multi else "chrom1"]
                )
            )
            sample_rows = [
                {
                    **ident,
                    "model": name,
                    "sample": str(sample),
                    "n": len(g),
                    "positive": int((g.label == 1).sum()),
                    "negative": int((g.label == 0).sum()),
                    "AUC": safe_auc(g.label.values, g._pred.values),
                    "AP": safe_ap(g.label.values, g._pred.values),
                }
                for sample, g in scored.groupby(scored["sample"].astype(str))
            ]
            pd.DataFrame(sample_rows).to_csv(
                out_dir / ("Table_PerSample_Metrics_%s.csv" % name), index=False
            )
        chromosome_rows.extend(chrom_rows)
        pd.DataFrame(all_chrom_rows).to_csv(
            out_dir / ("Table_PerChromosome_Metrics_%s.csv" % name), index=False
        )

    seed_frame = pd.DataFrame(seed_rows)
    if not seed_frame.empty:
        for model_name, group in seed_frame.groupby("model"):
            group.to_csv(out_dir / ("Table_Seed_CV_Details_%s.csv" % model_name), index=False)
    with table_lock(out_dir):
        merged_seeds = upsert_csv(
            out_dir / "Table_Seed_CV_Details.csv",
            seed_frame,
            ["dataset", "model", "seed"],
            already_locked=True,
        )
        upsert_json_list(
            out_dir / "Training_History.json", histories, ["model", "seed"], already_locked=True
        )
        usable = (
            merged_seeds[merged_seeds.cv_auc_mean.notna()]
            if not merged_seeds.empty and "cv_auc_mean" in merged_seeds.columns
            else pd.DataFrame()
        )
        robustness = pd.DataFrame()
        if not usable.empty:
            robustness = (
                usable.groupby("model")
                .agg(
                    n_seeds=("seed", "count"),
                    CV_AUC_mean=("cv_auc_mean", "mean"),
                    CV_AUC_sd=("cv_auc_mean", "std"),
                    CV_fold_sd_mean=("cv_auc_std", "mean"),
                    Test_AUC_mean=("test_auc", "mean"),
                    Test_AUC_sd=("test_auc", "std"),
                    Test_AP_mean=("test_ap", "mean"),
                    Test_AP_sd=("test_ap", "std"),
                )
                .reset_index()
            )
            robustness.insert(0, "tier", ident["tier"])
            robustness.insert(0, "dataset", dataset_id)
            robustness.insert(2, "samples", ident["samples"])
            robustness.to_csv(out_dir / "Table_Seed_Robustness.csv", index=False)
        upsert_model_reproducibility(
            out_dir / "Model_Reproducibility.json",
            {
                "dataset": dataset_id,
                "tier": ident["tier"],
                "samples": ident["samples"].split(",") if ident["samples"] else [],
                "seeds": seeds,
                "cv_folds": cv,
                "inner_cv": args.inner_cv,
                "bootstrap": args.bootstrap,
                "early_stopping_patience": args.patience,
                **({"training_weight": args.training_weight} if settings.multi else {}),
                "features_spec": meta.get("features_spec"),
                "sequence_length": meta.get("sequence_length"),
                **settings.metadata(),
                "models": [
                    {
                        "model": name,
                        "primary_seed": best["seed"],
                        "best_params": best["params"],
                        "parameter_count": None if name in TREE_MODELS else best["param_count"],
                        "final_epochs": best["epochs"],
                        **({"decision_threshold": best["decision_threshold"]} if settings.multi else {}),
                    }
                    for name, best in primary.items()
                ],
            },
            already_locked=True,
        )
    reviewer_plots(out_dir, ci_rows, usable, chromosome_rows, prediction_rows)

    # Learning curves use train_dev only and freeze the CV-selected parameters.
    fractions = [float(x) for x in args.learning_curve_fractions.split(",") if str(x).strip()]
    curve_models = [
        x.strip() for x in (args.learning_curve_models or ",".join(requested)).split(",") if x.strip()
    ]
    if evaluator is not None:
        predictors = {
            name: partial(
                predict_matched_frame,
                model_name=name,
                primary=entry,
                cols=cols,
                sequence_length=int(meta["sequence_length"]),
                batch=args.predict_batch,
            )
            for name, entry in primary.items()
        }
        evaluator.evaluate(
            ident,
            out_dir,
            train,
            prepared,
            cols,
            meta,
            predictors,
            any(name in SEQUENCE_MODELS for name in primary),
        )
    curve = []
    active_curve_models = [name for name in curve_models if name in primary]
    if active_curve_models:
        log(
            "\n  Learning curves | models %s | training fractions %s"
            % (",".join(active_curve_models), ",".join("%.2f" % f for f in fractions))
        )
    for name in active_curve_models:
        curve.extend(
            learning_curve(
                name,
                X,
                y,
                groups,
                seq_train,
                primary[name]["params"],
                fractions,
                cv,
                args,
                cfg,
                feature_groups,
                species=weighted_species,
            )
        )
    if curve:
        frame = pd.DataFrame(curve)
        frame.insert(0, "samples", ident["samples"])
        frame.insert(0, "tier", ident["tier"])
        frame.insert(0, "dataset", dataset_id)
        for model_name, group in frame.groupby("model"):
            group.to_csv(out_dir / ("Table_Learning_Curve_%s.csv" % model_name), index=False)
        merged_curve = upsert_csv(
            out_dir / "Table_Learning_Curve.csv", frame, ["dataset", "model", "fraction", "fold"]
        )
        plot_learning_curve(merged_curve, out_dir)
    log(
        "  Dataset %d/%d %s complete | elapsed %s | results in %s"
        % (index, total, dataset_id, format_duration(time.perf_counter() - dataset_started), out_dir)
    )
    return seed_rows, ci_rows, robustness, failures


def run(args):
    os.environ["PREDLOOP_NO_PLOT"] = "1" if args.no_plot else "0"
    args.matched_evaluator = None
    if args.annotation_yaml:
        from predloop.analysis.matched_evaluation import MatchedEvaluation

        args.matched_evaluator = MatchedEvaluation(args)
    cfg = load_hyperparams(args.hyperparams)
    defaults = cfg.get("search", {})
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    cv = int(args.cv or defaults.get("cv_folds", 5))
    n_iter = int(args.n_iter or defaults.get("n_iter_tree", 20))
    torch_trials = int(args.torch_trials or defaults.get("trials_torch", 12))
    if not seeds:
        raise SystemExit("--seeds must list at least one seed")
    requested = [x.strip().lower() for x in args.models.split(",") if x.strip()]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    failures = [
        {"dataset": "*", "model": name, "seed": "*", "error": "model is absent from %s" % args.hyperparams}
        for name in requested
        if name not in cfg["models"]
    ]
    active = [name for name in requested if name in cfg["models"]]
    if not active:
        raise SystemExit("None of the requested models exist in %s" % args.hyperparams)
    requested = [item.strip() for item in args.datasets.split(",") if item.strip()]
    datasets = discover_datasets(args.input_dir, requested)
    print("Found %d Step5 dataset(s): %s" % (len(datasets), ", ".join(name for name, _ in datasets)))
    validate_shared_feature_layout(datasets)
    all_seeds, all_ci, all_robustness = [], [], []
    total_datasets = len(datasets)
    step_started = time.perf_counter()
    for dataset_index, (dataset_id, path) in enumerate(datasets, start=1):
        log("\n" + "=" * 84)
        log(
            "=== Dataset %d/%d | %s   %s ==="
            % (dataset_index, total_datasets, dataset_id, progress_bar(dataset_index - 1, total_datasets))
        )
        log("=" * 84)
        try:
            seed_rows, ci_rows, robustness, dataset_failures = run_dataset(
                dataset_id,
                path,
                args,
                cfg,
                seeds,
                cv,
                n_iter,
                torch_trials,
                active,
                dataset_index,
                total_datasets,
            )
        except Exception as exc:
            failures.append(
                {**identity_fields({}, dataset_id), "model": "*", "seed": "*", "error": repr(exc)}
            )
            print("ERROR dataset", dataset_id, repr(exc))
            continue
        all_seeds.extend(seed_rows)
        all_ci.extend(ci_rows)
        failures.extend(dataset_failures)
        if not robustness.empty:
            all_robustness.append(robustness)
    with table_lock(out_root):
        seed_paths = [out_root / "Table_All_Datasets_Seed_Details.csv"]
        for dataset_id, _ in datasets:
            seed_paths.append(out_root / dataset_id / "Table_Seed_CV_Details.csv")
            seed_paths.extend(sorted((out_root / dataset_id).glob("Table_Seed_CV_Details_*.csv")))
        seed_incoming = concat_existing(seed_paths)
        if all_seeds:
            seed_incoming = pd.concat(
                [seed_incoming, pd.DataFrame(all_seeds)], ignore_index=True, sort=False
            )
        if not seed_incoming.empty:
            upsert_csv(
                out_root / "Table_All_Datasets_Seed_Details.csv",
                seed_incoming,
                ["dataset", "model", "seed"],
                already_locked=True,
            )
        ci_incoming = concat_existing(sorted(out_root.glob("*/Table_Bootstrap_95CI_*.csv")))
        if all_ci:
            ci_incoming = pd.concat([ci_incoming, pd.DataFrame(all_ci)], ignore_index=True, sort=False)
        if not ci_incoming.empty:
            upsert_csv(
                out_root / "Table_All_Datasets_Bootstrap_95CI.csv",
                ci_incoming,
                ["dataset", "model"],
                already_locked=True,
            )
        summary = concat_existing(
            [out_root / dataset_id / "Table_Seed_Robustness.csv" for dataset_id, _ in datasets]
            + [out_root / "Table_All_Datasets_Summary.csv"]
        )
        if all_robustness:
            summary = pd.concat([summary] + all_robustness, ignore_index=True, sort=False)
        if not summary.empty:
            summary["expected_seeds"] = len(seeds)
            summary = upsert_csv(
                out_root / "Table_All_Datasets_Summary.csv",
                summary,
                ["dataset", "model"],
                already_locked=True,
            )
        resolved = [
            (row.get("dataset", ""), row.get("model", ""), row.get("seed", ""))
            for row in all_seeds
            if not row.get("error")
        ]
        upsert_failures(out_root / "Table_Failures.csv", failures, resolved, already_locked=True)
    if not summary.empty:
        plot_all_datasets_test_auc(summary, out_root)
    expected = len(datasets) * len(active) * len(seeds)
    completed = int(pd.DataFrame(all_seeds).error.eq("").sum()) if all_seeds else 0
    log("\nStep 6 elapsed time %s" % format_duration(time.perf_counter() - step_started))
    print(
        "Completed %d/%d dataset x model x seed runs %s"
        % (completed, expected, progress_bar(completed, expected))
    )
    if failures:
        print("%d run(s) failed; see %s" % (len(failures), out_root / "Table_Failures.csv"))
        for row in failures[:10]:
            print("  %s / %s / %s: %s" % (row["dataset"], row["model"], row["seed"], row["error"]))
        if not args.allow_partial_seeds:
            raise SystemExit(1)
    elif completed != expected:
        print("WARNING: %d of %d runs produced no metrics" % (expected - completed, expected))
        if not args.allow_partial_seeds:
            raise SystemExit(1)
