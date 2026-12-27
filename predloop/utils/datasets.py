"""Resolve dataset identifiers and check ordered model features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Tuple

import joblib
import pandas as pd

from predloop.features.sequence import require_sequence_policy
from predloop.utils.common import is_forbidden_feature


def identity_fields(meta, dataset_id) -> dict:
    """Stable dataset/tier/sample labels for result tables."""
    tier = str(meta.get("tier_tag") or dataset_id)
    raw = meta.get("samples", meta.get("sample", []))
    if isinstance(raw, str):
        samples = [raw] if raw else []
    else:
        samples = [str(x) for x in list(raw or [])]
    return {"dataset": dataset_id, "tier": tier, "samples": ",".join(samples)}


def dataset_aliases(name: str) -> set:
    """Match a Step5 tier name to its report identifier."""
    bare = name[len("tier_") :] if name.startswith("tier_") else name
    return {name, bare, "tier_" + bare}


def select_datasets(found: Sequence[Tuple[str, Path]], requested: Sequence[str]) -> List[Tuple[str, Path]]:
    """Keep requested tiers and fail if any requested name is absent."""
    alias_of = {name: dataset_aliases(name) for name in requested}
    present = {dataset_id for dataset_id, _ in found}
    missing = [name for name, aliases in alias_of.items() if present.isdisjoint(aliases)]
    if missing:
        available = ", ".join(dataset_id for dataset_id, _ in found) or "(none)"
        raise FileNotFoundError(
            "Requested dataset(s) not found: %s. Available: %s" % (", ".join(missing), available)
        )
    allowed = set().union(*alias_of.values())
    return [(dataset_id, path) for dataset_id, path in found if dataset_id in allowed]


def discover_datasets(root: str, selected: Sequence[str] | None = None) -> List[Tuple[str, Path]]:
    base = Path(root)
    index = base / "datasets.json"
    found: List[Tuple[str, Path]] = []
    if index.exists():
        listed = json.loads(index.read_text(encoding="utf-8")).get("datasets", [])
        for name in listed:
            folder = base / name
            if not (folder / "train_dev.csv").is_file():
                folder = base / name.removeprefix("tier_")
            if (folder / "train_dev.csv").is_file():
                found.append((name, folder))
    if not found and base.is_dir():
        found = [
            (p.name, p) for p in sorted(base.iterdir()) if p.is_dir() and (p / "train_dev.csv").exists()
        ]
    if not found and (base / "train_dev.csv").exists():
        found = [(base.name, base)]
    if not found:
        raise FileNotFoundError("No Step5 dataset directory with train_dev.csv under %s" % root)
    requested = [item.strip() for item in (selected or []) if str(item).strip()]
    if requested:
        found = select_datasets(found, requested)
    return found


def load_dataset(path: Path):
    """Load one dataset and verify its feature columns against its own metadata.

    Feature matrices are always built as ``frame[cols]`` using the column list
    from this dataset's ``scaler_meta.pkl``, so the physical CSV column order is
    irrelevant; what must hold is that every declared feature exists in both
    splits and that the two splits agree on the feature set.
    """
    meta = joblib.load(path / "scaler_meta.pkl")
    require_sequence_policy(meta, path, "Steps 4 and 5")
    train = pd.read_csv(path / "train_dev.csv")
    test = pd.read_csv(path / "test.csv")
    cols = list(meta["numeric_cols"])
    if not cols:
        raise ValueError("%s has no numeric feature columns" % path)
    if len(set(cols)) != len(cols):
        raise ValueError("%s declares duplicated feature columns" % path.name)
    for label, frame in (("train_dev", train), ("test", test)):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError("%s/%s is missing feature columns: %s" % (path.name, label, missing[:5]))
    only_train = set(train.columns) - set(test.columns)
    only_test = set(test.columns) - set(train.columns)
    if only_train or only_test:
        raise ValueError(
            "%s: train_dev and test disagree on columns (%s / %s)"
            % (path.name, sorted(only_train)[:5], sorted(only_test)[:5])
        )
    leaked = [c for c in cols if is_forbidden_feature(c)]
    if leaked:
        raise ValueError("%s feature matrix contains metadata columns: %s" % (path.name, leaked[:5]))
    return train, test, cols, meta


def validate_shared_feature_layout(datasets: Sequence[Tuple[str, Path]]) -> List[str]:
    """Read every dataset's metadata; all of them must declare the same features.

    Reading all of them instead of picking an arbitrary one catches directories
    that accidentally mix the products of two different Step5 runs.
    """
    reference_id, reference_cols = None, []
    for dataset_id, path in datasets:
        metadata = joblib.load(path / "scaler_meta.pkl")
        require_sequence_policy(metadata, path, "Steps 4 and 5")
        cols = list(metadata["numeric_cols"])
        if reference_id is None:
            reference_id, reference_cols = dataset_id, cols
        elif cols != reference_cols:
            extra = sorted(set(cols) ^ set(reference_cols))[:5]
            raise SystemExit(
                "%s declares a different feature layout than %s (e.g. %s); "
                "re-run Step5 for all datasets together"
                % (dataset_id, reference_id, extra or "different ordering")
            )
    return reference_cols
