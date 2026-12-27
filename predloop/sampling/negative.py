"""Sample matched negatives using GC or joint GC and site-count strata."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pysam

from predloop.sampling.gatc import GATC_CUTOFFS, ChromSeqIndex, gatc_bins_of
from predloop.sampling.matching import (
    ANCHOR_MARGIN,
    GC_BINS,
    MIN_CHROM_DISTANCE_POSITIVES,
    PairSpacing,
    gc_bins_of,
    gc_for,
    is_blacklisted,
)
from predloop.sampling.structure import accepts
from predloop.utils.context import settings

STALL_ROUND = 500_000
STALL_ROUNDS = 3
STALL_MIN_NEW = 10
NEGATIVE_COLUMNS = ["chrom1", "mid1", "chrom2", "mid2", "dist", "cis", "gc1", "gc2"]
MAX_IDLE_ATTEMPTS = 5_000_000
SITE_COLUMNS = ["chrom1", "mid1", "chrom2", "mid2", "dist", "cis", "gc1", "gc2", "gatc1", "gatc2"]


def generate_negatives(
    pos: pd.DataFrame, chrom_sizes: Dict[str, int], fa_path: str, blacklist: Dict[str, np.ndarray], cfg
) -> pd.DataFrame:
    """Sample cis negatives matched on chromosome, distance and joint GC bin."""
    multiplier, oversample = int(cfg.negative_multiplier), max(1, int(cfg.negative_oversample))
    target = len(pos) * multiplier
    if target <= 0:
        raise RuntimeError("Cannot generate negatives for an empty positive set")
    counts = pos["chrom1"].astype(str).value_counts()
    chroms = [c for c in counts.index if c in chrom_sizes]
    if not chroms:
        raise RuntimeError("No positive chromosome is present in the filtered chromosome table")
    weights = counts[chroms].to_numpy(dtype=float)
    weights = weights / weights.sum()
    distances_by_chrom = {
        c: pos.loc[pos["chrom1"].astype(str) == c, "dist"].astype(int).to_numpy() for c in chroms
    }
    global_distances = pos["dist"].astype(int).to_numpy()
    observed = Counter((int(a), int(b)) for a, b in zip(gc_bins_of(pos["gc1"]), gc_bins_of(pos["gc2"])))
    required = {cell: count * multiplier for cell, count in observed.items()}
    pool: Dict[Tuple[int, int], List[list]] = {cell: [] for cell in required}
    spacing = PairSpacing(cfg.dedup_distance)
    rng = np.random.RandomState(cfg.seed)
    attempts, max_attempts = 0, max(2_000 * target, 200_000)
    prev_filled = 0
    low_gain_rounds = 0
    early_stop = False
    with pysam.FastaFile(fa_path) as fa:
        while attempts < max_attempts and any(len(pool[c]) < required[c] * oversample for c in required):
            attempts += 1
            if attempts % STALL_ROUND == 0 and settings.matched:
                filled = sum(min(len(pool[c]), required[c]) for c in required)
                gained = filled - prev_filled
                print(
                    "  negative sampling: %d attempts, %d/%d matched, +%d this round"
                    % (attempts, filled, target, gained)
                )
                prev_filled = filled
                if gained < STALL_MIN_NEW:
                    low_gain_rounds += 1
                else:
                    low_gain_rounds = 0
                if low_gain_rounds >= STALL_ROUNDS:
                    early_stop = True
                    print(
                        "  negative sampling: stopping early after %d rounds with fewer than %d new negatives (%d/%d)"
                        % (STALL_ROUNDS, STALL_MIN_NEW, filled, target)
                    )
                    break
            chrom = str(rng.choice(chroms, p=weights))
            candidate_distances = distances_by_chrom[chrom]
            if len(candidate_distances) < MIN_CHROM_DISTANCE_POSITIVES:
                candidate_distances = global_distances
            dist = max(1, int(rng.choice(candidate_distances)))
            lower, upper = ANCHOR_MARGIN, chrom_sizes[chrom] - dist - ANCHOR_MARGIN
            if upper <= lower:
                continue
            m1 = int(rng.randint(lower, upper + 1))
            m2 = m1 + dist
            known = blacklist.get(chrom)
            if is_blacklisted(known, m1) or is_blacklisted(known, m2):
                continue
            if spacing.conflicts(chrom, m1, m2) or not accepts(getattr(cfg, "grids", None), chrom, m1, m2):
                continue
            g1 = gc_for(fa, chrom, m1, cfg.window_size)
            g2 = gc_for(fa, chrom, m2, cfg.window_size)
            cell = (int(gc_bins_of([g1])[0]), int(gc_bins_of([g2])[0]))
            if cell not in required or len(pool[cell]) >= required[cell] * oversample:
                continue
            spacing.add(chrom, m1, m2)
            pool[cell].append([chrom, m1, chrom, m2, dist, 1, g1, g2])
    deficient = {
        cell: (len(pool[cell]), required[cell]) for cell in required if len(pool[cell]) < required[cell]
    }
    if not settings.matched:
        if deficient:
            detail = "; ".join(
                "GC bin %s: %d/%d" % (cell, have, need) for cell, (have, need) in sorted(deficient.items())
            )
            raise RuntimeError(
                "Could not generate enough joint-GC matched cis negatives after %d attempts (%s). "
                "Relax the inputs or use a smaller --negative_multiplier." % (attempts, detail)
            )
        selector = np.random.RandomState(cfg.seed + 1)
        rows: List[list] = []
        for cell in sorted(required):
            chosen = selector.choice(len(pool[cell]), size=required[cell], replace=False)
            rows.extend(pool[cell][int(i)] for i in np.sort(chosen))
        negative = pd.DataFrame(rows, columns=NEGATIVE_COLUMNS)
        if len(negative) != target:
            raise RuntimeError("Joint GC matching returned %d/%d negatives" % (len(negative), target))
        return negative
    if deficient:
        detail = "; ".join(
            "GC bin %s: %d/%d" % (cell, have, need) for cell, (have, need) in sorted(deficient.items())
        )
        reason = "early stop" if early_stop else "attempt limit"
        print(
            "  negative sampling: keeping the negatives found so far after %d attempts (%s; %s)"
            % (attempts, reason, detail)
        )
    selector = np.random.RandomState(cfg.seed + 1)
    rows: List[list] = []
    for cell in sorted(required):
        have = len(pool[cell])
        if have <= 0:
            continue
        take = min(have, required[cell])
        if have == take:
            rows.extend(pool[cell])
            continue
        chosen = selector.choice(have, size=take, replace=False)
        rows.extend(pool[cell][int(i)] for i in np.sort(chosen))
    if not rows:
        raise RuntimeError("No negatives were generated after %d attempts" % attempts)
    negative = pd.DataFrame(rows, columns=NEGATIVE_COLUMNS)
    if len(negative) > target:
        raise RuntimeError(
            "Joint GC matching returned %d negatives, above the positive count %d" % (len(negative), target)
        )
    return negative


def site_matched_negatives(
    pos: pd.DataFrame,
    chrom_sizes: Dict[str, int],
    seq_idx: ChromSeqIndex,
    blacklist: Dict[str, np.ndarray],
    cfg,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return matched positives, cis negatives, and positives omitted after a stall."""
    multiplier, oversample = int(cfg.negative_multiplier), max(1, int(cfg.negative_oversample))
    target = len(pos) * multiplier
    if target <= 0:
        raise RuntimeError("Cannot generate negatives for an empty positive set")
    match_gatc = not cfg.no_match_gatc

    counts = pos["chrom1"].astype(str).value_counts()
    chroms = [c for c in counts.index if c in chrom_sizes]
    if not chroms:
        raise RuntimeError("No positive chromosome is present in the filtered chromosome table")
    weights = counts[chroms].to_numpy(dtype=float)
    weights = weights / weights.sum()
    distances_by_chrom = {
        c: pos.loc[pos["chrom1"].astype(str) == c, "dist"].astype(int).to_numpy() for c in chroms
    }
    global_distances = pos["dist"].astype(int).to_numpy()

    pos_gc1_b = gc_bins_of(pos["gc1"])
    pos_gc2_b = gc_bins_of(pos["gc2"])
    pos_d1_b = gatc_bins_of(pos["gatc1"]) if match_gatc else np.zeros(len(pos), dtype=int)
    pos_d2_b = gatc_bins_of(pos["gatc2"]) if match_gatc else np.zeros(len(pos), dtype=int)

    positive_rows = defaultdict(list)
    for i, cell in enumerate(zip(pos_gc1_b, pos_gc2_b, pos_d1_b, pos_d2_b)):
        positive_rows[tuple(map(int, cell))].append(i)
    required = {cell: len(indices) * multiplier for cell, indices in positive_rows.items()}
    pool: Dict[Tuple[int, int, int, int], List[list]] = {cell: [] for cell in required}
    spacing = PairSpacing(cfg.dedup_distance)
    rng = np.random.RandomState(cfg.seed)
    attempts, max_attempts = 0, max(10_000 * target, 1_000_000)
    matched = last_match = 0
    remaining_candidates = target * oversample
    print(
        f"  negative sampling: stop after {MAX_IDLE_ATTEMPTS} attempts without a new required match",
        flush=True,
    )

    gc_edges = np.asarray(GC_BINS, dtype=float)
    gc_max_idx = len(gc_edges) - 2
    gatc_edges = np.asarray(GATC_CUTOFFS, dtype=int)

    # Check completed trials here so that every rejection path counts, including early continues.
    while attempts < max_attempts and remaining_candidates and attempts - last_match < MAX_IDLE_ATTEMPTS:
        if attempts and attempts % 1_000_000 == 0:
            print(
                f"  negative sampling: {attempts} attempts, {matched}/{target} matched, "
                f"{attempts - last_match} attempts since last match",
                flush=True,
            )
        attempts += 1
        chrom = str(rng.choice(chroms, p=weights))
        candidate_distances = distances_by_chrom[chrom]
        if len(candidate_distances) < MIN_CHROM_DISTANCE_POSITIVES:
            candidate_distances = global_distances
        dist = max(1, int(rng.choice(candidate_distances)))
        lower, upper = ANCHOR_MARGIN, chrom_sizes[chrom] - dist - ANCHOR_MARGIN
        if upper <= lower:
            continue
        m1 = int(rng.randint(lower, upper + 1))
        m2 = m1 + dist
        known = blacklist.get(chrom)
        if is_blacklisted(known, m1) or is_blacklisted(known, m2):
            continue
        if spacing.conflicts(chrom, m1, m2) or not accepts(getattr(cfg, "grids", None), chrom, m1, m2):
            continue
        g1, d1 = seq_idx.query(chrom, m1, cfg.window_size)
        if d1 < cfg.min_gatc:
            continue
        g2, d2 = seq_idx.query(chrom, m2, cfg.window_size)
        if d2 < cfg.min_gatc:
            continue
        gc_b1 = int(np.clip(np.searchsorted(gc_edges, g1, side="left") - 1, 0, gc_max_idx))
        gc_b2 = int(np.clip(np.searchsorted(gc_edges, g2, side="left") - 1, 0, gc_max_idx))
        d_b1 = int(np.searchsorted(gatc_edges, d1, side="right")) if match_gatc else 0
        d_b2 = int(np.searchsorted(gatc_edges, d2, side="right")) if match_gatc else 0
        cell = (gc_b1, gc_b2, d_b1, d_b2)
        if cell not in required or len(pool[cell]) >= required[cell] * oversample:
            continue
        spacing.add(chrom, m1, m2)
        pool[cell].append([chrom, m1, chrom, m2, dist, 1, g1, g2, d1, d2])
        remaining_candidates -= 1
        if len(pool[cell]) <= required[cell]:
            matched += 1
            last_match = attempts

    stalled = attempts - last_match >= MAX_IDLE_ATTEMPTS
    keep = np.ones(len(pos), dtype=bool)
    if stalled:
        print(
            f"  EARLY STOP: {attempts} attempts, {matched}/{target} matched, "
            f"{attempts - last_match} consecutive attempts without a new match",
            flush=True,
        )
        # Stay in the original bins. For ratios above 1:1, keep only complete sets.
        trim_rng = np.random.RandomState(cfg.seed + 2)
        for cell, indices in sorted(positive_rows.items()):
            available = len(pool[cell])
            n_drop = len(indices) - min(len(indices), available // multiplier)
            if n_drop:
                drop = trim_rng.choice(indices, size=n_drop, replace=False)
                keep[drop] = False
                print(
                    f"  stratum {cell}: {available}/{required[cell]} negatives, "
                    f"omitting {n_drop} positives",
                    flush=True,
                )
                required[cell] -= n_drop * multiplier
        target = int(keep.sum()) * multiplier
        if not target:
            raise RuntimeError("No complete matched sets remain after early stopping")
        print(
            f"  matched subset: {keep.sum()}/{len(pos)} positives retained, "
            f"{target} negatives; omitted {len(pos) - keep.sum()} positives",
            flush=True,
        )

    # Allow the adjacent-bin fallback only at the hard attempt cap.
    if match_gatc and not stalled:
        for cell in sorted(required):
            need = required[cell]
            if len(pool[cell]) < need:
                g1_b, g2_b, d1_b, d2_b = cell
                for cand_cell, cand_items in pool.items():
                    if (
                        cand_cell[0] == g1_b
                        and cand_cell[1] == g2_b
                        and abs(cand_cell[2] - d1_b) + abs(cand_cell[3] - d2_b) == 1
                    ):
                        extra = cand_items[required[cand_cell] :]
                        take = min(len(extra), need - len(pool[cell]))
                        if take > 0:
                            pool[cell].extend(extra[:take])
                            del cand_items[required[cand_cell] : required[cand_cell] + take]
                        if len(pool[cell]) >= need:
                            break

    deficient = {
        cell: (len(pool[cell]), required[cell]) for cell in required if len(pool[cell]) < required[cell]
    }
    if deficient:
        detail = "; ".join(
            "stratum %s: %d/%d" % (cell, have, need) for cell, (have, need) in sorted(deficient.items())
        )
        raise RuntimeError(
            "Could not generate enough joint-GC/GATC matched cis negatives after %d attempts (%s). "
            "Relax the inputs or use a smaller --negative_multiplier." % (attempts, detail)
        )

    selector = np.random.RandomState(cfg.seed + 1)
    rows: List[list] = []
    for cell in sorted(required):
        if not required[cell]:
            continue
        chosen = selector.choice(len(pool[cell]), size=required[cell], replace=False)
        rows.extend(pool[cell][int(i)] for i in np.sort(chosen))
    negative = pd.DataFrame(rows, columns=SITE_COLUMNS)
    if len(negative) != target:
        raise RuntimeError("Joint GC/GATC matching returned %d/%d negatives" % (len(negative), target))
    return pos.iloc[keep].copy(), negative, pos.iloc[~keep].copy()
