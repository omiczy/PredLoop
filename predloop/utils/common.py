"""Reference metadata, feature naming and deterministic seeds."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

OMICS_PREFIX = "omics"


KMER_PREFIX = "kmer"


SEQUENCE_COLUMNS: Tuple[str, ...] = ("A1_seq", "A2_seq")


GEOMETRY_COLUMNS: Tuple[str, ...] = ("gc1", "gc2", "gc", "log_dist", "cis")


FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {
        "label",
        "sample",
        "tier",
        "dataset",
        "cv_group",
        "fold",
        "chrom1",
        "chrom2",
        "mid1",
        "mid2",
        "start1",
        "end1",
        "start2",
        "end2",
        "s1",
        "e1",
        "s2",
        "e2",
        "dist",
        "mean_pet",
        "A1_seq",
        "A2_seq",
        "gatc1",
        "gatc2",
        "species",
        "assembly_id",
    }
)


_FORBIDDEN_PREFIXES = ("start", "end", "mid")


_FORBIDDEN_SUFFIXES = ("_PET", "_state")


_ANCHOR_PATTERN = re.compile(r"^A([12])_(%s|%s)_(.+)$" % (OMICS_PREFIX, KMER_PREFIX))


_KMER_TOKEN = re.compile(r"^([0-9]+)mer$")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def anchor_feature(anchor: int, kind: str, name: str) -> str:
    return "A%d_%s_%s" % (anchor, kind, name)


def omics_columns(omic: str) -> List[str]:
    return [anchor_feature(a, OMICS_PREFIX, omic) for a in (1, 2)]


def kmer_columns(word: str) -> List[str]:
    return [anchor_feature(a, KMER_PREFIX, word) for a in (1, 2)]


def parse_anchor_feature(column: str) -> Tuple[int, str, str] | None:
    """Return ``(anchor, kind, name)`` for a namespaced anchor feature."""
    match = _ANCHOR_PATTERN.match(str(column))
    if not match:
        return None
    return int(match.group(1)), match.group(2), match.group(3)


def is_forbidden_feature(column: str) -> bool:
    name = str(column)
    return (
        name in FORBIDDEN_FEATURE_COLUMNS
        or name.startswith(_FORBIDDEN_PREFIXES)
        or name.endswith(_FORBIDDEN_SUFFIXES)
    )


def assert_unique_columns(columns: Sequence[str], context: str) -> None:
    """Fail loudly on duplicated column names instead of silently shadowing."""
    seen, duplicates = set(), []
    for column in columns:
        if column in seen and column not in duplicates:
            duplicates.append(column)
        seen.add(column)
    if duplicates:
        raise ValueError(
            "%s produced duplicated column names: %s" % (context, ", ".join(map(str, duplicates)))
        )


def expand_feature_spec(
    df: pd.DataFrame, spec: str, omics_types: Sequence[str] = ()
) -> Tuple[List[str], List[str]]:
    """Resolve an explicit feature whitelist into (numeric columns, sequence columns).

    Nothing is inferred from dtypes: every token must name a feature family that
    exists in ``df``, and any token that resolves to no column, to a metadata
    column or to a non-numeric column raises instead of being skipped.
    """
    tokens = [token.strip() for token in str(spec).split(",") if token.strip()]
    if not tokens:
        raise ValueError("The feature specification must list at least one token")
    omics = [str(name).strip() for name in omics_types if str(name).strip()]
    present = set(df.columns)
    kmer_words: Dict[int, set] = {}
    for column in df.columns:
        parsed = parse_anchor_feature(column)
        if parsed and parsed[1] == KMER_PREFIX:
            kmer_words.setdefault(len(parsed[2]), set()).add(parsed[2])
    numeric: List[str] = []
    sequence: List[str] = []
    for token in tokens:
        key = token.lower()
        kmer_match = _KMER_TOKEN.match(key)
        if token in omics:
            resolved, bucket = omics_columns(token), numeric
        elif key == "all_omics":
            if not omics:
                raise ValueError("Feature token 'all_omics' requires a non-empty omics type list")
            # Anchor-major order, matching the physical Step4 column layout.
            resolved = [anchor_feature(a, OMICS_PREFIX, omic) for a in (1, 2) for omic in omics]
            bucket = numeric
        elif key == "all_kmer":
            resolved = [
                anchor_feature(a, KMER_PREFIX, word)
                for a in (1, 2)
                for size in sorted(kmer_words)
                for word in sorted(kmer_words[size])
            ]
            bucket = numeric
        elif kmer_match:
            resolved = [
                anchor_feature(a, KMER_PREFIX, word)
                for a in (1, 2)
                for word in sorted(kmer_words.get(int(kmer_match.group(1)), ()))
            ]
            bucket = numeric
        elif key == "seq":
            resolved, bucket = list(SEQUENCE_COLUMNS), sequence
        elif key in GEOMETRY_COLUMNS:
            resolved, bucket = [key], numeric
        else:
            raise ValueError(
                "Unknown feature token %r. Allowed: all_omics, %s, all_kmer, <k>mer, seq, %s"
                % (token, ", ".join(omics) or "<omics names>", ", ".join(GEOMETRY_COLUMNS))
            )
        if not resolved:
            raise ValueError("Feature token %r resolves to no column; check Step4 output" % token)
        missing = [column for column in resolved if column not in present]
        if missing:
            raise ValueError("Feature token %r needs missing columns: %s" % (token, ", ".join(missing)))
        for column in resolved:
            if bucket is numeric:
                if is_forbidden_feature(column):
                    raise ValueError("Column %r is pipeline metadata and can never be a feature" % column)
                if not pd.api.types.is_numeric_dtype(df[column]):
                    raise ValueError("Column %r is not numeric and cannot be a numeric feature" % column)
            if column not in bucket:
                bucket.append(column)
    if not numeric and not sequence:
        raise ValueError("The feature specification selected no usable column")
    return numeric, sequence


def biological_groups(columns: Sequence[str]) -> Dict[str, List[int]]:
    """Map feature columns onto biological token groups by their namespace."""
    groups: Dict[str, List[int]] = {}
    for index, column in enumerate(columns):
        parsed = parse_anchor_feature(column)
        if parsed:
            name = "anchor%d_%s" % (parsed[0], parsed[1])
        elif column in GEOMETRY_COLUMNS:
            name = "pair_geometry"
        else:
            name = "other_numeric"
        groups.setdefault(name, []).append(index)
    return groups


def read_fai(path: str, min_length: int = 0) -> Dict[str, int]:
    out: Dict[str, int] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2 and int(fields[1]) >= min_length:
                out[fields[0]] = int(fields[1])
    if not out:
        raise ValueError("No chromosomes passed the length filter in %s" % path)
    return out


def save_json(obj: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
