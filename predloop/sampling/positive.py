"""Loop coordinates, positive ordering and deduplication."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def add_coords(df: pd.DataFrame) -> pd.DataFrame:
    required = {"chrom1", "start1", "end1", "chrom2", "start2", "end2"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit("Loop file is missing required columns: %s" % ", ".join(sorted(missing)))
    df = df.copy()
    df["chrom1"] = df["chrom1"].astype(str)
    df["chrom2"] = df["chrom2"].astype(str)
    df["mid1"] = ((df["start1"] + df["end1"]) // 2).astype(int)
    df["mid2"] = ((df["start2"] + df["end2"]) // 2).astype(int)
    df["dist"] = np.where(df["chrom1"] == df["chrom2"], (df["mid1"] - df["mid2"]).abs(), -1)
    df["cis"] = (df["chrom1"] == df["chrom2"]).astype(int)
    return df


def deduplicate(df: pd.DataFrame, distance: int) -> pd.DataFrame:
    """Keep the strongest loop (highest mean_pet) per pair-level neighbourhood.

    A per-chromosome KD-tree finds pairs whose two anchors both lie
    within ``distance`` of a stronger pair.
    """
    if df.empty:
        return df.copy()
    work = df.copy()
    work["_a"] = np.minimum(work["mid1"], work["mid2"])
    work["_b"] = np.maximum(work["mid1"], work["mid2"])
    keep: List[int] = []
    for _, group in work.groupby([work["chrom1"], work["chrom2"]], sort=False):
        points = group[["_a", "_b"]].to_numpy(dtype=float)
        strength = group["mean_pet"].astype(float).fillna(0.0).to_numpy()
        neighbours = cKDTree(points).query_ball_point(points, r=max(0, distance), p=np.inf)
        blocked = np.zeros(len(points), dtype=bool)
        for local in np.argsort(-strength, kind="stable"):
            if blocked[local]:
                continue
            keep.append(group.index[local])
            blocked[neighbours[local]] = True
    return df[df.index.isin(set(keep))].copy()
