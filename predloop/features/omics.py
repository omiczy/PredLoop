"""Read merged tracks and assemble paired feature vectors."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pyBigWig
import pysam

from predloop.features.geometry import gc_fraction, pair_geometry
from predloop.features.kmer import kmer_frequencies
from predloop.features.sequence import encode_bases, mask_gatc
from predloop.utils.context import settings

_WORKER = {}


def _init_worker(
    fa_path: str, bw_paths: Dict[str, str], radius: int, k_sizes: Sequence[int], masked=False
) -> None:
    settings.gatc = masked
    fa = pysam.FastaFile(fa_path)
    _WORKER.clear()
    _WORKER["fa"] = fa
    _WORKER["lengths"] = dict(zip(fa.references, fa.lengths))
    _WORKER["omics"] = list(bw_paths)
    _WORKER["bw"] = {omic: pyBigWig.open(path) for omic, path in bw_paths.items()}
    _WORKER["radius"] = int(radius)
    _WORKER["k_sizes"] = [int(k) for k in k_sizes]


def read_signals(chrom, low, high, window):
    signal = []
    for omic in _WORKER["omics"]:
        handle = _WORKER["bw"][omic]
        total = 0.0
        if high > low and chrom in handle.chroms():
            stop = min(high, int(handle.chroms(chrom)))
            # pyBigWig's numpy path returns an UNINITIALISED buffer (not NaN) for a window that
            # overlaps no interval, so np.nansum would add whatever the allocator recycled and the
            # feature would differ from run to run.  Step1 never writes zero bins and missing data
            # means zero, so values are only read when intervals() reports some data in the window.
            if stop > low and handle.intervals(chrom, low, stop):
                values = handle.values(chrom, low, stop, numpy=True)
                total = float(np.nansum(values))
        signal.append(total / window)
    return signal


def _anchor_features(chrom: str, mid: int):
    fa = _WORKER["fa"]
    radius = _WORKER["radius"]
    window = 2 * radius
    start, end = mid - radius, mid + radius
    length = _WORKER["lengths"].get(chrom)
    if length is None:
        raise KeyError("Chromosome %r is absent from the FASTA" % chrom)
    low, high = max(0, start), min(end, length)
    signal = read_signals(chrom, low, high, window)
    core = fa.fetch(chrom, low, high).upper() if high > low else ""
    sequence = "N" * (low - start) + core + "N" * (end - high)
    if len(sequence) != window:
        raise RuntimeError(
            "Sequence for %s:%d has length %d, expected %d" % (chrom, mid, len(sequence), window)
        )
    raw = encode_bases(sequence, mask_sites=False)
    gc = gc_fraction(raw)
    if settings.gatc:
        sequence = mask_gatc(sequence)
    codes = encode_bases(sequence)
    kmer_values: List[float] = []
    for k in _WORKER["k_sizes"]:
        kmer_values.extend(kmer_frequencies(codes, k).tolist())
    return signal, kmer_values, gc, sequence


def _extract_batch(rows: List[dict]) -> List[list]:
    out = []
    for row in rows:
        signal, kmer_values, sequences, gcs = [], [], [], []
        for anchor in (1, 2):
            values, words, gc, sequence = _anchor_features(
                str(row["chrom%d" % anchor]), int(row["mid%d" % anchor])
            )
            signal.extend(values)
            kmer_values.extend(words)
            gcs.append(gc)
            sequences.append(sequence)
        out.append(signal + kmer_values + pair_geometry(row, gcs) + sequences)
    return out


def check_bigwig_against_fasta(bw_paths: Dict[str, str], fasta_lengths: Dict[str, int]) -> None:
    for omic, path in bw_paths.items():
        with pyBigWig.open(path) as handle:
            chroms = handle.chroms()
            if not chroms:
                raise RuntimeError("BigWig %s has no chromosomes" % path)
            if int(handle.header().get("nBasesCovered", 0)) <= 0:
                raise RuntimeError(
                    "BigWig %s holds no data (nBasesCovered=0); an interrupted Step1 leaves such "
                    "files behind. Re-run Step1, it rebuilds incomplete files." % path
                )
            conflicting = sorted(
                c for c in set(chroms) & set(fasta_lengths) if int(chroms[c]) != int(fasta_lengths[c])
            )
            if conflicting:
                raise RuntimeError(
                    "BigWig %s disagrees with the FASTA on chromosome lengths: %s" % (path, conflicting[:5])
                )
            if not set(chroms) & set(fasta_lengths):
                raise RuntimeError("BigWig %s shares no chromosome name with the FASTA" % path)
