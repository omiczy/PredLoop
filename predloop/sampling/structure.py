"""Compartment and domain grids for per-track matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from predloop.utils.context import settings


def read_grid(path, chrom_sizes, columns):
    frame = pd.read_csv(path, sep="\t", usecols=["chrom", "start", "end", *columns], dtype={"chrom": str})
    if frame.empty:
        raise ValueError(f"{path}: empty annotation table")
    lengths = {}
    grouped = {}
    for chrom, bins in frame.groupby("chrom", sort=False):
        start, end = bins.start.to_numpy(), bins.end.to_numpy()
        if start[0] != 0 or not np.array_equal(start[1:], end[:-1]) or np.any(end <= start):
            raise ValueError(f"{path}: non-contiguous or unsorted bins for {chrom}")
        lengths[chrom] = int(end[-1])
        grouped[chrom] = bins
    conflicting = [(c, n, chrom_sizes.get(c)) for c, n in lengths.items() if chrom_sizes.get(c) != n]
    if conflicting:
        raise ValueError(f"{path}: reference .fai mismatch (chrom, annotation, FASTA): {conflicting[:4]}")
    return grouped, lengths


@dataclass
class Grid:
    ends: np.ndarray
    values: np.ndarray
    boundaries: np.ndarray | None = None

    def lookup(self, mid):
        idx = np.searchsorted(self.ends, mid, side="right")
        clipped = idx.clip(0, len(self.ends) - 1)
        values = np.where((mid >= 0) & (idx < len(self.ends)), self.values[clipped], 0)
        if self.boundaries is not None:
            values = np.where(values, np.searchsorted(self.boundaries, mid, side="right") + 1, 0)
        return values


class Annotations:
    def __init__(self, path, chrom_sizes):
        self.path = Path(path).resolve()
        cfg = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.root = self.path.parent / Path(cfg["annotation_root"]).expanduser()
        self.files, self.samples = cfg["files"], cfg["samples"]
        self.chrom_sizes = chrom_sizes
        self.cache = {}

    def for_sample(self, sample):
        if sample not in self.samples:
            raise ValueError(f"{self.path}: no annotation mapping for sample {sample!r}")
        choices = self.samples[sample]
        choices = [choices] if isinstance(choices, str) else choices
        matches, errors = [], []
        for key in choices:
            if key not in self.cache:
                try:
                    self.cache[key] = self._load(key)
                except (ValueError, OSError) as exc:
                    self.cache[key] = exc
            value = self.cache[key]
            if isinstance(value, Exception):
                errors.append(str(value))
            else:
                matches.append(value)
        if len(matches) != 1:
            raise ValueError(
                f"{sample}: expected one annotation pair for this reference, "
                f"found {len(matches)}; {' | '.join(errors)}"
            )
        return matches[0]

    def _load(self, key):
        paths = self.files[key]
        comp_path = self.root / Path(paths["compartment"]).expanduser()
        tad_path = self.root / Path(paths["tad"]).expanduser()
        score = "log2_insulation_score_100000"
        flag = "is_boundary_100000"
        comp, comp_lengths = read_grid(comp_path, self.chrom_sizes, ["E1"])
        tad, tad_lengths = read_grid(tad_path, self.chrom_sizes, ["is_bad_bin", score, flag])
        if comp_lengths != tad_lengths:
            raise ValueError(f"{key}: compartment and TAD files cover different chromosomes")
        grids = {}
        for chrom, bins in comp.items():
            e1 = bins.E1.to_numpy(dtype=float)
            eig = Grid(bins.end.to_numpy(), np.where(np.isfinite(e1), np.sign(e1), 0))
            domains = tad[chrom]
            for col in ("is_bad_bin", flag):
                if not pd.api.types.is_bool_dtype(domains[col]):
                    raise ValueError(f"{tad_path}: {col} should contain True or False only")
            valid = ~domains.is_bad_bin.to_numpy() & np.isfinite(domains[score].to_numpy())
            centers = ((domains.start + domains.end) // 2).to_numpy()
            boundaries = centers[valid & domains[flag].to_numpy()]
            grid = Grid(domains.end.to_numpy(), valid & bool(len(boundaries)), boundaries)
            grids[chrom] = {"A_A": eig, "B_B": eig, "inTAD": grid, "outTAD": grid}
        return grids


def group_matches(grid, group, left, right):
    a, b = grid.lookup(left), grid.lookup(right)
    if group in ("A_A", "B_B"):
        sign = 1 if group == "A_A" else -1
        return (a == sign) & (b == sign)
    return (a > 0) & (b > 0) & ((a == b) if group == "inTAD" else (a != b))


class GroupAnnotations(Annotations):
    """Validate the bin grid for the selected annotation families."""

    def _load(self, key):
        files = self.files[key]
        if files.get("compartment") and files.get("tad"):
            return super()._load(key)
        group = settings.group
        comp = group in ("A_A", "B_B")
        field = "compartment" if comp else "tad"
        if not files.get(field):
            raise ValueError(f"{key} requires {field}")
        score, flag = "log2_insulation_score_100000", "is_boundary_100000"
        columns = ["E1"] if comp else ["is_bad_bin", score, flag]
        by_chrom, _ = read_grid(self.root / files[field], self.chrom_sizes, columns)
        grids = {}
        for chrom, bins in by_chrom.items():
            if comp:
                e1 = bins.E1.to_numpy(dtype=float)
                grid = Grid(bins.end.to_numpy(), np.where(np.isfinite(e1), np.sign(e1), 0))
            else:
                if any(not pd.api.types.is_bool_dtype(bins[c]) for c in ("is_bad_bin", flag)):
                    raise ValueError(f"{key} requires boolean TAD flags")
                valid = ~bins.is_bad_bin.to_numpy() & np.isfinite(bins[score].to_numpy())
                centers = ((bins.start + bins.end) // 2).to_numpy()
                boundaries = centers[valid & bins[flag].to_numpy()]
                grid = Grid(bins.end.to_numpy(), valid & bool(len(boundaries)), boundaries)
            grids[chrom] = {group: grid}
        return grids


def group_mask(positive, grids, group):
    keep = pd.Series(False, index=positive.index)
    for chrom, rows in positive.groupby("chrom1", sort=False):
        if chrom in grids:
            keep.loc[rows.index] = group_matches(
                grids[chrom][group], group, rows.mid1.to_numpy(), rows.mid2.to_numpy()
            )
    return keep


def accepts(grids, chrom, left, right):
    if not settings.group:
        return True
    if chrom not in grids:
        return False
    key = settings.group
    return bool(group_matches(grids[chrom][key], key, np.int64(left), np.int64(right)))
