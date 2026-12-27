"""Rebuild figures and threshold tables from saved results only."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from predloop.utils.context import settings
from predloop.utils.logger import log

_SKIP_VALUES = frozenset({"1", "true", "yes", "y"})


_PRED_RE = re.compile(r"^independent_test_(.+)_primary\.csv$")


_CI_RE = re.compile(r"^Table_Bootstrap_95CI_(.+)\.csv$")


_NUMERIC_KEYS = frozenset({"seed", "fold", "fraction"})


def _use_editable_pdf_text() -> None:
    """Emit each label as one PDF text string.

    Type 3 and TrueType exports position glyphs separately, so Illustrator
    opens them as individual characters. The 14 core PDF fonts are written
    with a single show operator, which keeps a label in one text frame.
    """
    import matplotlib

    matplotlib.rcParams["pdf.use14corefonts"] = True
    # Use a PDF core font even when the cluster has set a custom font list.
    family = matplotlib.rcParams["font.sans-serif"]
    if "Helvetica" not in family:
        matplotlib.rcParams["font.sans-serif"] = ["Helvetica", *family]
    # Core PDF fonts cannot encode the Unicode minus (it renders as a question mark).
    matplotlib.rcParams["axes.unicode_minus"] = False


def plots_enabled() -> bool:
    """PDF generation is skipped when PREDLOOP_NO_PLOT is set by --plt NO."""
    enabled = os.environ.get("PREDLOOP_NO_PLOT", "").strip().lower() not in _SKIP_VALUES
    if enabled:
        _use_editable_pdf_text()
    return enabled


def rebuild_all_plots(output_root: Path) -> int:
    """Redraw Step 6 through Step 8 PDFs from existing CSV artifacts. Does not train or score."""
    from predloop.analysis.ablation import ablation_plots
    from predloop.analysis.performance_plots import (
        plot_all_datasets_test_auc,
        plot_learning_curve,
        reviewer_plots,
    )
    from predloop.analysis.permutation import plot_grouped_shap
    from predloop.analysis.shap_analysis import (
        plot_saved_shap_beeswarm,
        plot_top3_dependence,
        write_cross_tier_mechanism_shift,
        write_shap_importance_bar,
    )

    if settings.multi:
        from predloop.analysis.ablation import species_ablation_plots as ablation_plots
        from predloop.analysis.shap_analysis import (
            plot_species_grouped_shap as plot_grouped_shap,
        )

    os.environ.pop("PREDLOOP_NO_PLOT", None)
    root = Path(output_root).expanduser().resolve()
    if not root.exists():
        raise SystemExit("Cannot rebuild plots. Directory does not exist: %s" % root)

    log("=" * 84)
    log("  Rebuilding plots from saved results")
    log("  Results directory: %s" % root)
    log("=" * 84)

    step6_dirs = find_step6_dataset_dirs(root)
    step7_roots = find_step7_roots(root)
    step8_dirs = find_step8_dataset_dirs(root)
    log(
        "  Directories found | Step 6 datasets=%d | Step 7 interpretation roots=%d | Step 8 ablations=%d"
        % (len(step6_dirs), len(step7_roots), len(step8_dirs))
    )
    if not step6_dirs and not step7_roots and not step8_dirs:
        raise SystemExit("Cannot rebuild plots. No Step 6, 7 or 8 results found in %s" % root)

    by_parent: Dict[Path, List[Path]] = defaultdict(list)
    for dataset_dir in step6_dirs:
        log("\n  Step 6 | Rebuilding plots in %s" % dataset_dir)
        if settings.multi:
            from predloop.training.threshold import write_threshold_reports

            write_threshold_reports(dataset_dir)
        seed_frame = load_seed_frame(dataset_dir)
        usable = _usable_seeds(seed_frame)
        reviewer_plots(
            dataset_dir,
            load_ci_rows(dataset_dir),
            usable,
            load_chromosome_rows(dataset_dir),
            load_prediction_rows(dataset_dir),
        )
        curve = load_learning_curve(dataset_dir)
        if curve.empty:
            log("     Skipping Plot_Learning_Curve.pdf because the learning curve table is missing")
        else:
            plot_learning_curve(curve, dataset_dir)
        robustness = robustness_from_dataset(dataset_dir, seed_frame)
        if not robustness.empty:
            by_parent[dataset_dir.parent].append(robustness)

    for parent, frames in by_parent.items():
        # Recomputed from each dataset's seed table, in directory order. The
        # parent summary CSV is not merged in: a stale row must not move a point.
        summary = pd.concat(
            [frame for frame in frames if frame is not None and not frame.empty],
            ignore_index=True,
            sort=False,
        )
        if summary.empty or "Test_AUC_mean" not in summary.columns or "dataset" not in summary.columns:
            log(
                "  Skipping %s/Figure_All_Datasets_Test_AUC.pdf because no test AUC values are available"
                % parent
            )
            continue
        if "model" in summary.columns:
            summary = summary.drop_duplicates(["dataset", "model"], keep="first")
        usable_summary = summary.dropna(subset=["Test_AUC_mean"])
        if usable_summary.empty:
            log(
                "  Skipping %s/Figure_All_Datasets_Test_AUC.pdf because no test AUC values are available"
                % parent
            )
            continue
        log("  Step 6 | Test AUC across datasets -> %s" % (parent / "Figure_All_Datasets_Test_AUC.pdf"))
        plot_all_datasets_test_auc(usable_summary, parent)

    for root7 in step7_roots:
        rebuild_step7_root(
            root7,
            write_shap_importance_bar,
            plot_grouped_shap,
            plot_top3_dependence,
            write_cross_tier_mechanism_shift,
            plot_saved_shap_beeswarm,
        )

    for dataset_dir in step8_dirs:
        metrics = dataset_dir / "ablation_metrics.csv"
        log("\n  Step 8 | Rebuilding plots in %s" % dataset_dir)
        ablation_plots(pd.read_csv(metrics), dataset_dir)

    log("\nFinished rebuilding plots")
    return 0


def find_step6_dataset_dirs(output_root: Path) -> List[Path]:
    reports = output_root / "step6_reports"
    bases = [reports] if reports.is_dir() else [output_root]
    found: List[Path] = []
    for base in bases:
        found.extend(_collect_dataset_dirs(base, is_step6_dataset_dir))
    return _unique_dirs(found)


def find_step7_roots(output_root: Path) -> List[Path]:
    base = output_root / "step7_interpretation"
    search = base if base.is_dir() else output_root
    datasets = _collect_dataset_dirs(search, is_step7_dataset_dir)
    return _unique_dirs([p.parent if p != search else p for p in datasets])


def find_step8_dataset_dirs(output_root: Path) -> List[Path]:
    ablation = output_root / "step8_ablation"
    bases = [ablation] if ablation.is_dir() else [output_root]
    found: List[Path] = []
    for base in bases:
        found.extend(_collect_dataset_dirs(base, is_step8_dataset_dir))
    return _unique_dirs(found)


def is_step6_dataset_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return bool(
        list(path.glob("Table_Bootstrap_95CI_*.csv"))
        or list(path.glob("independent_test_*_primary.csv"))
        or (path / "Table_Seed_CV_Details.csv").exists()
        or list(path.glob("Table_Seed_CV_Details_*.csv"))
        or (path / "Table_Learning_Curve.csv").exists()
        or list(path.glob("Table_Learning_Curve_*.csv"))
        or list(path.glob("*_seed*_random_search.csv"))
    )


def is_step7_dataset_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return bool(
        list(path.glob("*_shap.csv"))
        or list(path.glob("*_grouped_shap.csv"))
        or list(path.glob("*_top3_dependence.csv"))
        or list(path.glob("*_shap_matrix.npz"))
        or list(path.glob("SHAP_Importance_Bar_*.pdf"))
    )


def is_step8_dataset_dir(path: Path) -> bool:
    return path.is_dir() and (path / "ablation_metrics.csv").exists()


def load_ci_rows(out_dir: Path) -> List[dict]:
    frames = []
    for path in sorted(out_dir.glob("Table_Bootstrap_95CI_*.csv")):
        if path.name.startswith("Table_All_Datasets"):
            continue
        if not _CI_RE.match(path.name):
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return []
    return pd.concat(frames, ignore_index=True).to_dict("records")


def load_chromosome_rows(out_dir: Path) -> List[dict]:
    frames = []
    for path in sorted(out_dir.glob("Table_PerChromosome_Metrics_*.csv")):
        frame = pd.read_csv(path)
        if "sample" in frame.columns:
            frame = frame[frame["sample"].astype(str) == "all"]
        frames.append(frame)
    if not frames:
        return []
    return pd.concat(frames, ignore_index=True).to_dict("records")


def load_prediction_rows(out_dir: Path) -> List[dict]:
    rows: List[dict] = []
    for path in sorted(out_dir.glob("independent_test_*_primary.csv")):
        match = _PRED_RE.match(path.name)
        if not match:
            continue
        frame = pd.read_csv(path)
        if "label" not in frame.columns or "prob" not in frame.columns:
            continue
        model = match.group(1)
        rows.extend(
            {"model": model, "label": int(a), "prob": float(b)}
            for a, b in zip(frame["label"].tolist(), frame["prob"].tolist())
        )
    return rows


def load_seed_frame(out_dir: Path) -> pd.DataFrame:
    """Use the merged seed table. Sidecars only add model/seed pairs it does not contain.

    Random-search logs are not seed results: a finished run already wrote
    ``Table_Seed_CV_Details.csv``, and an unfinished search has no test AUC.
    """
    frames = _read_tables(
        out_dir / "Table_Seed_CV_Details.csv", out_dir.glob("Table_Seed_CV_Details_*.csv")
    )
    if not frames:
        return pd.DataFrame()
    return _stamp_identity(_prefer_earlier(frames, ["model", "seed"]), dataset_identity(out_dir))


def load_learning_curve(out_dir: Path) -> pd.DataFrame:
    """Merged learning-curve rows win. Per-model files only fill missing folds."""
    frames = _read_tables(out_dir / "Table_Learning_Curve.csv", out_dir.glob("Table_Learning_Curve_*.csv"))
    if not frames:
        return pd.DataFrame()
    ident = dataset_identity(out_dir)
    stamped = [_stamp_identity(frame, ident) for frame in frames]
    keys = [
        key
        for key in ("dataset", "model", "fraction", "fold")
        if all(key in frame.columns for frame in stamped)
    ]
    return _prefer_earlier(stamped, keys) if keys else pd.concat(stamped, ignore_index=True, sort=False)


def dataset_identity(out_dir: Path) -> dict:
    ident = {"dataset": out_dir.name, "tier": out_dir.name, "samples": ""}
    for name in ("Table_Class_Balance.csv", "Table_Seed_CV_Details.csv", "Table_Seed_Robustness.csv"):
        path = out_dir / name
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        for key in ("dataset", "tier", "samples"):
            if key in frame.columns and len(frame):
                value = frame[key].iloc[0]
                if pd.notna(value) and str(value).strip():
                    ident[key] = str(value)
        break
    return ident


def robustness_from_dataset(out_dir: Path, seed_frame: pd.DataFrame) -> pd.DataFrame:
    """Same aggregate the training run plots from memory: mean/SD over finished seeds.

    Bootstrap CI is a different statistic and is never copied into Test_AUC_*.
    The stored robustness file is used only when no seed table can be read.
    """
    ident = dataset_identity(out_dir)
    usable = _usable_seeds(seed_frame)
    if usable.empty:
        stored = out_dir / "Table_Seed_Robustness.csv"
        if not stored.exists():
            return pd.DataFrame()
        return _stamp_identity(pd.read_csv(stored), ident)
    spec = {"n_seeds": ("seed", "count")}
    if "cv_auc_mean" in usable.columns:
        spec["CV_AUC_mean"] = ("cv_auc_mean", "mean")
        spec["CV_AUC_sd"] = ("cv_auc_mean", "std")
    if "cv_auc_std" in usable.columns:
        spec["CV_fold_sd_mean"] = ("cv_auc_std", "mean")
    if "test_auc" in usable.columns:
        spec["Test_AUC_mean"] = ("test_auc", "mean")
        spec["Test_AUC_sd"] = ("test_auc", "std")
    if "test_ap" in usable.columns:
        spec["Test_AP_mean"] = ("test_ap", "mean")
        spec["Test_AP_sd"] = ("test_ap", "std")
    computed = usable.groupby("model", as_index=False).agg(**spec)
    computed.insert(0, "dataset", ident["dataset"])
    if "tier" not in computed.columns:
        computed.insert(1, "tier", ident["tier"])
    if "samples" not in computed.columns:
        computed.insert(2, "samples", ident["samples"])
    if "Test_AUC_mean" in computed.columns:
        missing = computed.loc[computed["Test_AUC_mean"].isna(), "model"].astype(str)
        if len(missing):
            log(
                "     Skipping cross-dataset test AUC for %s because the seed table lacks test_auc"
                % ", ".join(missing.tolist())
            )
    return computed


def rebuild_step7_root(
    root: Path,
    write_shap_importance_bar,
    plot_grouped_shap,
    plot_top3_dependence,
    write_cross_tier_mechanism_shift,
    plot_saved_shap_beeswarm=None,
) -> None:
    from predloop.analysis.shap_analysis import restore_shap_tables

    log("\n  Step 7 | Rebuilding plots under %s" % root)
    records = []
    dataset_dirs = [p for p in sorted(root.iterdir()) if is_step7_dataset_dir(p)]
    if is_step7_dataset_dir(root) and root not in dataset_dirs:
        dataset_dirs.insert(0, root)
    dataset_order = [p.name for p in dataset_dirs]
    for dataset_dir in dataset_dirs:
        dataset_id = dataset_dir.name
        for name, matrix_path in _step7_matrix_files(dataset_dir, dataset_id):
            if not settings.multi:
                restore_shap_tables(matrix_path, dataset_id, name, dataset_dir)
        shap_tables = _step7_tables(dataset_dir, dataset_id, "_shap.csv")
        n_models = max(len(shap_tables), len(_step7_tables(dataset_dir, dataset_id, "_grouped_shap.csv")))
        for name, table in shap_tables:
            try:
                write_shap_importance_bar(
                    table, dataset_id, name, dataset_dir, write_generic_alias=n_models == 1
                )
                if "feature" in table.columns and "mean_abs_shap" in table.columns:
                    records.append((dataset_id, name, table))
                    log("     SHAP bar %s / %s" % (dataset_id, name))
            except Exception as exc:
                raise RuntimeError(f"SHAP plot failed for {dataset_id}/{name}") from exc
        for name, grouped in _step7_tables(dataset_dir, dataset_id, "_grouped_shap.csv"):
            try:
                plot_grouped_shap(grouped, dataset_id, name, dataset_dir)
            except Exception as exc:
                raise RuntimeError(f"SHAP plot failed for {dataset_id}/{name}") from exc
        for name, dependence in _step7_tables(dataset_dir, dataset_id, "_top3_dependence.csv"):
            try:
                plot_top3_dependence(dependence, dataset_id, name, dataset_dir)
            except Exception as exc:
                raise RuntimeError(f"SHAP plot failed for {dataset_id}/{name}") from exc
        if plot_saved_shap_beeswarm is not None:
            for name, matrix_path in _step7_matrix_files(dataset_dir, dataset_id):
                try:
                    plot_saved_shap_beeswarm(matrix_path, dataset_id, name, dataset_dir)
                    log("     SHAP beeswarm %s / %s" % (dataset_id, name))
                except Exception as exc:
                    raise RuntimeError(f"SHAP plot failed for {dataset_id}/{name}") from exc
    try:
        write_cross_tier_mechanism_shift(records, dataset_order, root)
    except Exception as exc:
        raise RuntimeError(f"Cross-tier plot failed for {root}") from exc


def _step7_tables(dataset_dir: Path, dataset_id: str, suffix: str) -> List[tuple]:
    prefix = dataset_id + "_"
    rows = []
    for path in sorted(dataset_dir.glob("*%s" % suffix)):
        if not path.name.startswith(prefix) or not path.name.endswith(suffix):
            continue
        # ``*_grouped_shap.csv`` also ends with ``_shap.csv``.
        if suffix == "_shap.csv" and path.name.endswith("_grouped_shap.csv"):
            continue
        name = path.name[len(prefix) : -len(suffix)]
        if not name:
            continue
        rows.append((name, pd.read_csv(path)))
    return rows


def _step7_matrix_files(dataset_dir: Path, dataset_id: str) -> List[tuple]:
    prefix = dataset_id + "_"
    suffix = "_shap_matrix.npz"
    rows = []
    for path in sorted(dataset_dir.glob("*%s" % suffix)):
        if not path.name.startswith(prefix) or not path.name.endswith(suffix):
            continue
        name = path.name[len(prefix) : -len(suffix)]
        if not name:
            continue
        rows.append((name, path))
    return rows


def _usable_seeds(seed_frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    if seed_frame is None or seed_frame.empty or "cv_auc_mean" not in seed_frame.columns:
        return pd.DataFrame()
    return seed_frame[seed_frame.cv_auc_mean.notna()]


def _read_tables(primary: Path, extras) -> List[pd.DataFrame]:
    frames = []
    if primary.is_file():
        frames.append(pd.read_csv(primary))
    for path in sorted(Path(p) for p in extras):
        if path.is_file() and path.resolve() != primary.resolve():
            frames.append(pd.read_csv(path))
    return frames


def _stamp_identity(frame: pd.DataFrame, ident: dict) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame() if frame is None else frame
    out = frame.copy()
    for key, value in ident.items():
        if key not in out.columns:
            out[key] = value
        else:
            out[key] = out[key].fillna(value)
    return out


def _prefer_earlier(frames: Sequence[pd.DataFrame], keys: Sequence[str]) -> pd.DataFrame:
    """Earlier tables win key conflicts. Later tables only add keys that are absent.

    A row with fewer filled cells still wins when it comes from the merged table.
    Ties inside one file keep the later row.
    """
    present = [frame for frame in frames if frame is not None and not frame.empty]
    if not present:
        return pd.DataFrame()
    pieces = []
    for rank, frame in enumerate(present):
        piece = frame.copy()
        piece["_src"] = rank
        piece["_row"] = np.arange(len(piece))
        pieces.append(piece)
    out = pd.concat(pieces, ignore_index=True, sort=False)
    if any(key not in out.columns for key in keys):
        return pd.concat(present, ignore_index=True, sort=False)
    for key in keys:
        if key in _NUMERIC_KEYS:
            out[key] = pd.to_numeric(out[key], errors="coerce")
        else:
            out[key] = out[key].map(lambda value: value if pd.isna(value) else str(value))
    out = out.sort_values(["_src", "_row"], ascending=[True, False], kind="mergesort")
    out = out.drop_duplicates(list(keys), keep="first").drop(columns=["_src", "_row"])
    return out.reset_index(drop=True)


def _collect_dataset_dirs(base: Path, predicate) -> List[Path]:
    if not base.is_dir():
        return []
    found: List[Path] = []
    if predicate(base):
        found.append(base)
        return found
    for child in sorted(p for p in base.iterdir() if p.is_dir() and not p.is_symlink()):
        found.extend(_collect_dataset_dirs(child, predicate))
    return found


def _unique_dirs(paths: Sequence[Path]) -> List[Path]:
    seen = set()
    ordered = []
    for path in paths:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(path)
    return ordered
