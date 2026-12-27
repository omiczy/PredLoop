"""Anchor exclusion, pair spacing and joint GC strata."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

MIN_CHROMOSOME_LENGTH = 1_000_000
ANCHOR_MARGIN = 10_000
GC_BINS: Tuple[float, ...] = (0.0, 0.35, 0.40, 0.45, 0.50, 0.55, 1.0)
MIN_CHROM_DISTANCE_POSITIVES = 5


def gc_bins_of(values: Sequence[float]) -> np.ndarray:
    """Assign GC values to GC_BINS with left-closed first bin, right-closed rest."""
    edges = np.asarray(GC_BINS, dtype=float)
    index = np.searchsorted(edges, np.asarray(values, dtype=float), side="left") - 1
    return np.clip(index, 0, len(edges) - 2).astype(int)


def gc_for(fa, chrom: str, mid: int, window: int) -> float:
    try:
        seq = fa.fetch(chrom, max(0, mid - window // 2), mid + window // 2).upper()
        valid = sum(ch in "ACGT" for ch in seq)
        return ((seq.count("G") + seq.count("C")) / valid) if valid else 0.45
    except Exception:
        return 0.45


def build_blacklist(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Every raw input anchor, so no negative anchor can sit on a known anchor."""
    anchors = pd.concat(
        [
            df[["chrom1", "mid1"]].rename(columns={"chrom1": "chrom", "mid1": "mid"}),
            df[["chrom2", "mid2"]].rename(columns={"chrom2": "chrom", "mid2": "mid"}),
        ],
        ignore_index=True,
    )
    return {
        str(chrom): np.sort(group["mid"].astype(int).unique())
        for chrom, group in anchors.groupby("chrom", sort=False)
    }


def is_blacklisted(positions: np.ndarray | None, midpoint: int, radius: int = ANCHOR_MARGIN) -> bool:
    if positions is None or len(positions) == 0:
        return False
    index = int(np.searchsorted(positions, midpoint))
    return (index > 0 and abs(int(positions[index - 1]) - midpoint) < radius) or (
        index < len(positions) and abs(int(positions[index]) - midpoint) < radius
    )


class PairSpacing:
    """Grid index that keeps accepted negative pairs at least ``distance`` apart."""

    def __init__(self, distance: int):
        self.distance = max(1, int(distance))
        self.cells: Dict[Tuple[str, int, int], List[Tuple[int, int]]] = defaultdict(list)

    def conflicts(self, chrom: str, a: int, b: int) -> bool:
        ca, cb = a // self.distance, b // self.distance
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                for pa, pb in self.cells.get((chrom, ca + da, cb + db), ()):
                    if abs(pa - a) <= self.distance and abs(pb - b) <= self.distance:
                        return True
        return False

    def add(self, chrom: str, a: int, b: int) -> None:
        self.cells[(chrom, a // self.distance, b // self.distance)].append((a, b))
