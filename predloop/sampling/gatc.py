"""GATC prefix sums, count bins and positive filtering."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import pysam

GATC_CUTOFFS: Tuple[int, ...] = (2, 5, 10, 15, 20)


class ChromSeqIndex:
    """Constant-time queries for GC and complete GATC counts on each chromosome."""

    def __init__(self, fa_path: str, chrom_sizes: Dict[str, int]):
        self.cum_valid: Dict[str, np.ndarray] = {}
        self.cum_gc: Dict[str, np.ndarray] = {}
        self.cum_gatc: Dict[str, np.ndarray] = {}
        self.lengths: Dict[str, int] = {}

        with pysam.FastaFile(fa_path) as fa:
            for chrom in chrom_sizes:
                seq = fa.fetch(chrom).upper().encode("ascii")
                arr = np.frombuffer(seq, dtype=np.uint8)
                length = len(arr)
                self.lengths[chrom] = length

                # ASCII: A=65, C=67, G=71, T=84
                is_valid = ((arr == 65) | (arr == 67) | (arr == 71) | (arr == 84)).astype(np.int32)
                is_gc = ((arr == 67) | (arr == 71)).astype(np.int32)
                is_gatc = np.zeros(length, dtype=np.int32)
                if length >= 4:
                    is_gatc[:-3] = (
                        (arr[:-3] == 71) & (arr[1:-2] == 65) & (arr[2:-1] == 84) & (arr[3:] == 67)
                    ).astype(np.int32)

                cv = np.empty(length + 1, dtype=np.int32)
                cv[0] = 0
                np.cumsum(is_valid, out=cv[1:])

                cg = np.empty(length + 1, dtype=np.int32)
                cg[0] = 0
                np.cumsum(is_gc, out=cg[1:])

                cd = np.empty(length + 1, dtype=np.int32)
                cd[0] = 0
                np.cumsum(is_gatc, out=cd[1:])

                self.cum_valid[chrom] = cv
                self.cum_gc[chrom] = cg
                self.cum_gatc[chrom] = cd

    def query(self, chrom: str, mid: int, window: int) -> Tuple[float, int]:
        """Return (gc_fraction, gatc_count) identical to fa.fetch(chrom, max(0, mid-w//2), mid+w//2)."""
        length = self.lengths.get(chrom, 0)
        if length == 0:
            return 0.45, 0
        start = max(0, mid - window // 2)
        end = min(length, mid + window // 2)
        if end <= start:
            return 0.45, 0
        valid = int(self.cum_valid[chrom][end] - self.cum_valid[chrom][start])
        gc_val = (int(self.cum_gc[chrom][end] - self.cum_gc[chrom][start]) / valid) if valid else 0.45
        gatc_cnt = int(self.cum_gatc[chrom][max(start, end - 3)] - self.cum_gatc[chrom][start])
        return gc_val, gatc_cnt


def gatc_bins_of(counts: Sequence[int]) -> np.ndarray:
    """Assign integer GATC counts to [<2], [2..4], [5..9], [10..14], [15..19], [20+]."""
    edges = np.asarray(GATC_CUTOFFS, dtype=int)
    return np.searchsorted(edges, np.asarray(counts, dtype=int), side="right").astype(int)


def annotate_and_filter_positives(pos: pd.DataFrame, seq_idx: ChromSeqIndex, cfg) -> pd.DataFrame:
    """Compute GC and GATC counts for positives and remove anchors with GATC < min_gatc."""
    gc1_list, gc2_list, d1_list, d2_list, keep_mask = [], [], [], [], []
    for r in pos.itertuples():
        g1, d1 = seq_idx.query(str(r.chrom1), int(r.mid1), cfg.window_size)
        g2, d2 = seq_idx.query(str(r.chrom2), int(r.mid2), cfg.window_size)
        gc1_list.append(g1)
        gc2_list.append(g2)
        d1_list.append(d1)
        d2_list.append(d2)
        keep_mask.append(d1 >= cfg.min_gatc and d2 >= cfg.min_gatc)
    out = pos.copy()
    out["gc1"] = gc1_list
    out["gc2"] = gc2_list
    out["gatc1"] = d1_list
    out["gatc2"] = d2_list
    dropped = int((~np.asarray(keep_mask)).sum())
    if dropped > 0:
        print(f"  filtered {dropped}/{len(out)} positives with anchor GATC < {cfg.min_gatc}")
    return out[keep_mask].reset_index(drop=True)
