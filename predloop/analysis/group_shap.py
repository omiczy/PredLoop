"""Four-group interventional Shapley analysis for the 14-feature cotton models.

Run with python -m predloop.analysis.group_shap from the PredLoop root.
This optional analysis reads frozen models. It never sums single-feature SHAP
values, refits models or changes the files produced by the pipeline.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score


GROUPS = {
    "Active chromatin": ("A1_omics_ATAC", "A2_omics_ATAC", "A1_omics_H3K4me3", "A2_omics_H3K4me3"),
    "DNA methylation": ("A1_omics_CG", "A2_omics_CG", "A1_omics_CHG", "A2_omics_CHG",
                         "A1_omics_CHH", "A2_omics_CHH"),
    "Polycomb repressive": ("A1_omics_H3K27me3", "A2_omics_H3K27me3"),
    "Pair geometry": ("gc", "log_dist"),
}
DATASETS = {"tier_1_Common_Core": "Common Core", "tier_2_Conserved_High": "Conserved High"}
MODELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "randomforest": "Random Forest",
          "transformer": "Transformer", "mlp": "MLP"}
K = len(GROUPS)
FULL = (1 << K) - 1
SIZES = (8, 64, 128)
BG = max(SIZES)


def shapley(values):
    """Enumerate all group coalitions and check against all 24 group orders."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != FULL + 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected one finite value per row for each of the 16 coalitions")
    phi = np.zeros((len(v), K))
    for j in range(K):
        bit = 1 << j
        for s in range(FULL):
            if not s & bit:
                weight = 1 / (K * math.comb(K - 1, s.bit_count()))
                phi[:, j] += weight * (v[:, s | bit] - v[:, s])
    check = np.zeros_like(phi)
    for order in itertools.permutations(range(K)):
        s = 0
        for j in order:
            nxt = s | (1 << j)
            check[:, j] += v[:, nxt] - v[:, s]
            s = nxt
    np.testing.assert_allclose(check / math.factorial(K), phi, rtol=0, atol=1e-10)
    np.testing.assert_allclose(v[:, 0] + phi.sum(axis=1), v[:, FULL], rtol=0, atol=1e-10)
    return phi


def group_bits(cols):
    ownership = {c: 1 << j for j, fields in enumerate(GROUPS.values()) for c in fields}
    if sorted(cols) != sorted(ownership):
        raise ValueError("Expected the 14 cotton features. Check both anchors, gc and log_dist.")
    return np.array([ownership[c] for c in cols])


def evaluate(score, x, background, owner, margin):
    """Fill every missing group from the same donor, keeping background rows paired."""
    if len(background) != BG:
        raise ValueError(f"Expected {BG} background rows")
    f, base = score(x), score(background)
    games = {size: np.empty((len(x), FULL + 1)) for size in SIZES}
    for size, v in games.items():
        v[:, 0], v[:, FULL] = base[:size].mean(), f
    probability = np.empty_like(games[BG]) if margin else games[BG]
    if margin:
        probability[:, 0], probability[:, FULL] = expit(base).mean(), expit(f)
    for s in range(1, FULL):
        keep = (s & owner) != 0
        # Bound working memory for large test sets.
        for start in range(0, len(x), 512):
            part = slice(start, start + 512)
            mixed = np.where(keep, x[None, part, :], background[:, None, :])
            pred = score(mixed.reshape(-1, len(owner))).reshape(BG, -1)
            for size, v in games.items():
                v[part, s] = pred[:size].mean(axis=0)
            if margin:
                probability[part, s] = expit(pred).mean(axis=0)
    phi = shapley(games[BG])
    return dict(coalition_values=games[BG], prediction=f, background_output=base, shap=phi,
                probability=probability[:, FULL], shap_bg8=shapley(games[8]),
                shap_bg64=shapley(games[64]), shap_probability=shapley(probability) if margin else phi)


def read_inputs(folder, args):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    cols = meta["numeric_cols"]
    group_bits(cols)
    if meta.get("sequence_policy") or meta.get("sequence_cols"):
        raise ValueError("This analysis requires the numerical cotton run without sequence inputs or GATC masking")
    train = pd.read_csv(folder / "train_dev.csv", usecols=cols)[cols]
    test = pd.read_csv(folder / "test.csv", usecols=cols + ["label"])
    if len(train) < BG or len(test) < args.test_rows:
        raise ValueError(f"Need at least {BG} train-dev and {args.test_rows} test rows in {folder}")
    rows = np.sort(np.random.RandomState(args.seed).choice(len(test), args.test_rows, replace=False))
    bg = train.sample(n=BG, replace=False, random_state=args.seed)
    chosen = test.iloc[rows]
    x = np.ascontiguousarray(chosen[cols], dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(bg.to_numpy()).all()):
        raise ValueError("Non-finite test or background features")
    if not chosen.label.isin([0, 1]).all():
        raise ValueError("Expected binary test labels")
    return cols, rows, x, bg, chosen.label.to_numpy(dtype=int)


def verify_step7(layout, dataset, name, rows, cols, x, auc, scale, seed):
    """Optionally verify the exact Step 7 inputs. No attribution is read."""
    folder = layout.stage(7) / dataset
    saved = pd.read_csv(folder / "shap_test_rows.csv").test_row_zero_based.to_numpy()
    if not np.array_equal(rows, saved):
        raise ValueError(f"{dataset}: Step 7 needs --shap_samples {len(rows)} --interpret_seed {seed} "
                         "for this check. Omit --check-step7 to work from Steps 5 and 6 alone.")
    with np.load(folder / f"{dataset}_{name}_shap_matrix.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(old["features"], cols)
        np.testing.assert_array_equal(old["values"], x.astype(np.float32))
    summary = pd.read_csv(layout.stage(7) / "interpretation_summary.csv")
    record = summary[(summary.dataset == dataset) & (summary.model == name)]
    if len(record) != 1 or record.iloc[0].shap_output != scale:
        raise ValueError(f"{dataset}/{name}: missing or inconsistent Step 7 metadata")
    previous = float(record.iloc[0].independent_test_auc)
    np.testing.assert_allclose(auc, previous, atol=1e-5, rtol=0)
    return previous


def run_model(layout, dataset, name, inputs, dest, args):
    from predloop.analysis.shap_analysis import load_frozen_predictor

    cols, rows, x, bg, y = inputs
    model_dir = layout.models / dataset
    if not model_dir.is_dir():
        model_dir = layout.root / "step6_assets" / dataset
    options = SimpleNamespace(num_cpus=args.cpus, predict_batch=2048)
    proba, model = load_frozen_predictor(name, model_dir, cols, None, options)
    margin = name in ("xgboost", "lightgbm")
    scale = "raw_margin" if margin else "probability"

    def score(a):
        if name == "xgboost":
            result = model.get_booster().inplace_predict(a, predict_type="margin", validate_features=False)
        elif name == "lightgbm":
            result = model.booster_.predict(a, raw_score=True, num_threads=args.cpus)
        else:
            result = proba(a)
        return np.asarray(result, dtype=np.float64).reshape(len(a))

    ref_path = layout.stage(6) / dataset / f"independent_test_{name}_primary.csv"
    ref = pd.read_csv(ref_path, usecols=["prob", "label"]).iloc[rows]
    np.testing.assert_array_equal(y, ref.label.to_numpy())
    p = expit(score(x)) if margin else score(x)
    if margin:
        np.testing.assert_allclose(p, proba(x), rtol=1e-5, atol=2e-6)
    np.testing.assert_allclose(p, ref.prob.to_numpy(), atol=5e-5, rtol=0)
    error = float(np.max(np.abs(p - ref.prob.to_numpy())))
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    step7_auc = None
    if args.check_step7:
        if auc is None:
            raise ValueError("Step 7 AUC verification needs both labels in the selected rows")
        step7_auc = verify_step7(layout, dataset, name, rows, cols, x, auc, scale, args.seed)
    arrays = evaluate(score, x, np.ascontiguousarray(bg, dtype=float), group_bits(cols), margin)
    v = arrays["coalition_values"]
    residual = float(np.max(np.abs(v[:, 0] + arrays["shap"].sum(axis=1) - v[:, FULL])))
    info = dict(tier=dataset, model=name, output=scale, n_test=len(x), n_background=BG,
                seed=args.seed, n_coalitions=FULL + 1, test_auc=auc, step7_auc=step7_auc,
                max_step6_prob_diff=error, max_additivity_error=residual, baseline=float(v[0, 0]))
    temp = dest / f".{name}.npz"
    np.savez_compressed(temp, **arrays, test_row_zero_based=rows, label=y, groups=np.array(list(GROUPS)),
                        output_scale=np.array(scale), metadata=json.dumps(info))
    temp.replace(dest / f"{name}_group_shap.npz")


def shares(phi):
    importance = np.abs(phi).mean(axis=0)
    if not np.isfinite(importance).all() or importance.sum() <= 0:
        raise ValueError("Undefined shares for zero or non-finite total importance")
    return importance, 100 * importance / importance.sum()


def summarize(source, datasets, models, out):
    """Recalculate group values from saved games, normalize per model and average shares."""
    records, diagnostics, sensitivity = [], [], []
    for dataset in datasets:
        folder = source / dataset
        rows = pd.read_csv(folder / "test_rows.csv")
        for name in models:
            with np.load(folder / f"{name}_group_shap.npz", allow_pickle=False) as z:
                info = json.loads(z["metadata"].item())
                if (info["tier"], info["model"], info["n_background"]) != (dataset, name, BG):
                    raise ValueError(f"Inconsistent archive for {dataset}/{name}")
                np.testing.assert_array_equal(z["groups"], list(GROUPS))
                np.testing.assert_array_equal(z["test_row_zero_based"], rows.test_row_zero_based)
                np.testing.assert_array_equal(z["label"], rows.label)
                v = z["coalition_values"]
                np.testing.assert_allclose(v[:, 0], z["background_output"].mean(), rtol=0, atol=1e-12)
                np.testing.assert_allclose(v[:, FULL], z["prediction"], rtol=0, atol=1e-12)
                phi = shapley(v)
                np.testing.assert_allclose(phi, z["shap"], rtol=0, atol=1e-12)
                imp, pct = shares(phi)
                p8, p64, pp = (shares(z[k])[1] for k in ("shap_bg8", "shap_bg64", "shap_probability"))
            diagnostics.append(info)
            for j, (g, fields) in enumerate(GROUPS.items()):
                meta = dict(tier=dataset, tier_label=DATASETS.get(dataset, dataset), model=name,
                            model_label=MODELS[name], group=g, n_features=len(fields), output=info["output"])
                records.append(dict(**meta, n_rows=len(phi), n_background=BG,
                                    mean_abs_group_shap=imp[j], group_share_pct=pct[j]))
                sensitivity.append(dict(**meta, bg8_pct=p8[j], bg64_pct=p64[j], bg128_pct=pct[j],
                                        bg128_minus_bg64_pp=pct[j] - p64[j], probability_bg128_pct=pp[j]))
    detail = pd.DataFrame(records)
    summary = (detail.groupby(["tier", "tier_label", "group", "n_features"], sort=False, as_index=False)
               .agg(n_models=("model", "size"), group_share_mean_pct=("group_share_pct", "mean"),
                    group_share_sd_pp=("group_share_pct", "std"), group_share_min_pct=("group_share_pct", "min"),
                    group_share_max_pct=("group_share_pct", "max")))
    np.testing.assert_allclose(summary.groupby("tier").group_share_mean_pct.sum(), 100, rtol=0, atol=1e-10)
    detail.to_csv(out / "Group_SHAP_Detail.csv", index=False)
    summary.to_csv(out / "Group_SHAP_Summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "Group_SHAP_QC.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "Group_SHAP_Sensitivity.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-dir", type=Path, help="PredLoop run with Step 5 data and Step 6 models/reports")
    src.add_argument("--from-saved", type=Path, help="Recalculate summaries from existing group SHAP archives")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this analysis")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), help="Dataset IDs from Step 6")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--test-rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--check-step7", action="store_true", help="Require matching Step 7 rows and outputs")
    args = parser.parse_args(argv)
    if args.cpus < 1 or args.test_rows < 1 or not 0 <= args.seed < 2 ** 32:
        parser.error("Use positive CPU and row counts and a valid 32-bit random seed")
    if args.from_saved and args.check_step7:
        parser.error("--check-step7 requires --input-dir")
    if len(set(args.models)) != len(args.models) or len(set(args.datasets)) != len(args.datasets):
        parser.error("Duplicate models or datasets")
    if any(not d or d in (".", "..") or Path(d).name != d for d in args.datasets):
        parser.error("Use dataset names, not paths")
    out = args.output_dir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Use a fresh output directory to avoid mixing runs")
    if args.from_saved:
        out.mkdir(parents=True, exist_ok=True)
        summarize(args.from_saved, args.datasets, args.models, out)
        return

    from predloop.utils.datasets import discover_datasets
    from predloop.utils.layout import Layout

    layout = Layout(args.input_dir)
    folders = discover_datasets(layout.stage(5) / "hierarchical", args.datasets)
    if len(folders) != len(args.datasets):
        parser.error("Expected one Step 5 folder per requested dataset")
    out.mkdir(parents=True, exist_ok=True)
    for dataset, folder in folders:
        if Path(dataset).name != dataset or dataset in ("", ".", ".."):
            raise ValueError(f"Invalid dataset name: {dataset}")
        inputs = read_inputs(folder, args)
        _, rows, _, bg, labels = inputs
        dest = out / dataset
        dest.mkdir()
        bg.to_csv(dest / "background_train_dev.csv", index_label="train_dev_row_zero_based")
        pd.DataFrame(dict(test_row_zero_based=rows, label=labels)).to_csv(dest / "test_rows.csv", index=False)
        for name in args.models:
            print(f"{dataset}/{name}: evaluating 16 group coalitions", flush=True)
            run_model(layout, dataset, name, inputs, dest, args)
    summarize(out, [dataset for dataset, _ in folders], args.models, out)


if __name__ == "__main__":
    main()
