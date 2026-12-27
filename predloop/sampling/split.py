"""Chromosome and reference splits."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def choose_chromosome_split(
    chrom_sizes: Dict[str, int], test_fraction: float = 0.15, seed: int = 42
) -> Tuple[List[str], List[str]]:
    """Choose whole chromosomes; chromosome count is the primary constraint."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    chroms = sorted(chrom_sizes)
    n_test = max(1, int(round(len(chroms) * test_fraction)))
    if len(chroms) > 1:
        n_test = min(n_test, len(chroms) - 1)
    rng = np.random.RandomState(seed)
    # Try many candidates and choose one whose bp fraction is closest to the target,
    # while retaining the requested chromosome-count ratio.
    target_bp = sum(chrom_sizes.values()) * test_fraction
    best = None
    for _ in range(2000):
        candidate = sorted(rng.choice(chroms, n_test, replace=False).tolist())
        bp_error = abs(sum(chrom_sizes[c] for c in candidate) - target_bp)
        if best is None or bp_error < best[0]:
            best = (bp_error, candidate)
    test = best[1] if best else sorted(rng.choice(chroms, n_test, replace=False).tolist())
    train = [c for c in chroms if c not in set(test)]
    return train, test


def chromosome_component_groups(df: pd.DataFrame) -> pd.Series:
    """Make CV groups from connected chromosome components; no chromosome can span folds."""
    parent: Dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in zip(df["chrom1"].astype(str), df["chrom2"].astype(str)):
        union(a, b)
    return pd.Series(["component:" + find(str(a)) for a in df["chrom1"]], index=df.index)


def split_by_manifest(df: pd.DataFrame, manifest: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_chroms = set(manifest["train_chromosomes"])
    test_chroms = set(manifest["test_chromosomes"])
    c1, c2 = df["chrom1"].astype(str), df["chrom2"].astype(str)
    in_train = c1.isin(train_chroms) & c2.isin(train_chroms)
    in_test = c1.isin(test_chroms) & c2.isin(test_chroms)
    return df[in_train].copy(), df[in_test].copy(), df[~(in_train | in_test)].copy()
