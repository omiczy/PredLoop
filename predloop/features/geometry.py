"""GC on unmasked bases, distance and cis status."""

from __future__ import annotations

import numpy as np


def gc_fraction(raw):
    valid = int((raw >= 0).sum())
    gc = float(((raw == 1) | (raw == 2)).sum()) / valid if valid else 0.45
    return gc


def pair_geometry(row, gcs):
    distance = abs(int(row["mid1"]) - int(row["mid2"]))
    return [
        gcs[0],
        gcs[1],
        float(np.mean(gcs)),
        float(np.log10(distance + 1)),
        int(row["chrom1"] == row["chrom2"]),
    ]
