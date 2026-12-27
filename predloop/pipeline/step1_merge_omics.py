"""Merge raw bigWig replicates into shared tracks."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(1))

import os
import re
from collections import defaultdict
from multiprocessing import Pool
from typing import Dict, List, Tuple

import numpy as np
import pyBigWig

REPLICATE_PATTERN = re.compile(r"(.+)_R(\d+)\.(.+)\.bw$")


MERGED_PATTERN = re.compile(r".*\.\d+bp\.bw$")


def discover_replicates(input_dir: str) -> Dict[str, List[str]]:
    """Group raw replicate files, ignoring merged products of earlier runs."""
    groups: Dict[str, List[str]] = defaultdict(list)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".bw") or MERGED_PATTERN.match(name):
            continue
        match = REPLICATE_PATTERN.fullmatch(name)
        if match:
            groups["%s.%s" % (match.group(1), match.group(3))].append(os.path.join(input_dir, name))
    return {key: sorted(paths) for key, paths in sorted(groups.items())}


def _bin_merge(
    arrays: np.ndarray, bin_size: int, span: int, min_reps: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-bin merged values and the per-bin count of covering replicates."""
    n_reps = arrays.shape[0]
    n_bins = int(np.ceil(span / bin_size))
    pad = n_bins * bin_size - span
    covered_bases = np.isfinite(arrays)
    filled = np.where(covered_bases, arrays, 0.0)
    if pad:
        filled = np.pad(filled, ((0, 0), (0, pad)))
        covered_bases = np.pad(covered_bases, ((0, 0), (0, pad)), constant_values=False)
    sums = filled.reshape(n_reps, n_bins, bin_size).sum(axis=2)
    # A replicate is "valid" for a bin when it covers at least one of its bases.
    valid_reps = covered_bases.reshape(n_reps, n_bins, bin_size).any(axis=2)
    bin_lengths = np.full(n_bins, bin_size, dtype=np.float64)
    bin_lengths[-1] = bin_size - pad
    rep_means = sums / bin_lengths
    n_valid = valid_reps.sum(axis=0)
    totals = np.where(valid_reps, rep_means, 0.0).sum(axis=0)
    values = np.where(n_valid >= min_reps, totals / np.maximum(n_valid, 1), 0.0)
    return values.astype(np.float64), n_valid


def _is_complete_bigwig(path: str) -> bool:
    """A finished bigWig opens and reports covered bases; an interrupted write does not."""
    try:
        with pyBigWig.open(path) as handle:
            return bool(handle.chroms()) and int(handle.header().get("nBasesCovered", 0)) > 0
    except Exception:
        return False


def _merge(task: Tuple[str, List[str], Dict[str, int], dict]):
    target, sources, chrom_sizes, cfg = task
    output = os.path.join(cfg["out_dir"], "%s.%dbp.bw" % (target, cfg["bin_size"]))
    if os.path.exists(output) and os.path.getsize(output) > 1024:
        if _is_complete_bigwig(output):
            return "skip", output
        # A killed run (time limit / out of memory) leaves a file that is large but unfinished;
        # it opens, yet reports no covered bases.  Rebuild it instead of silently reusing it.
        print("REBUILD incomplete bigWig from an interrupted run: %s" % output, flush=True)
        os.remove(output)
    handles = []
    out = None
    bin_size, chunk_size = cfg["bin_size"], cfg["chunk_size"]
    # Keep every bin inside one chunk so chunking cannot shift bin boundaries.
    chunk_span = max(bin_size, (chunk_size // bin_size) * bin_size)
    try:
        handles = [pyBigWig.open(path) for path in sources]
        for path, handle in zip(sources, handles):
            found = handle.chroms()
            if found != chrom_sizes:
                mismatch = sorted(set(found.items()) ^ set(chrom_sizes.items()))[:5]
                raise ValueError(
                    "chromosome names/lengths differ in %s (e.g. %s)" % (os.path.basename(path), mismatch)
                )
        out = pyBigWig.open(output, "w")
        out.addHeader(list(chrom_sizes.items()))
        min_reps = min(cfg["min_valid_reps"], len(handles))
        for chrom, length in chrom_sizes.items():
            for chunk_start in range(0, length, chunk_span):
                chunk_end = min(length, chunk_start + chunk_span)
                span = chunk_end - chunk_start
                arrays = np.vstack([h.values(chrom, chunk_start, chunk_end, numpy=True) for h in handles])
                values, _ = _bin_merge(arrays, bin_size, span, min_reps)
                starts = np.arange(chunk_start, chunk_end, bin_size, dtype=np.int64)
                ends = np.minimum(starts + bin_size, chunk_end)
                # abs() so that negative signal (log ratios, differentials) survives.
                keep = np.isfinite(values) & (np.abs(values) > cfg["sparse_threshold"])
                if keep.any():
                    out.addEntries(
                        [chrom] * int(keep.sum()),
                        starts[keep].tolist(),
                        ends=ends[keep].tolist(),
                        values=values[keep].astype(float).tolist(),
                    )
        out.close()
        out = None
        return "ok", output
    except Exception as exc:
        if out is not None:
            out.close()
        if os.path.exists(output):
            os.remove(output)
        return "error", "%s: %s" % (target, exc)
    finally:
        for handle in handles:
            handle.close()


def run(args):
    if args.bin_size < 1 or args.min_valid_reps < 1:
        raise SystemExit("bin_size and min_valid_reps must be positive")
    if args.chunk_size < args.bin_size:
        raise SystemExit("chunk_size must be at least bin_size")
    if os.path.abspath(args.out_dir) == os.path.abspath(args.input_dir):
        raise SystemExit("--out_dir must differ from --input_dir so merged files never pollute the inputs")
    groups = discover_replicates(args.input_dir)
    if not groups:
        raise SystemExit("No raw replicate files matching SAMPLE_RN.OMICS.bw in %s" % args.input_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    reference_path = groups[sorted(groups)[0]][0]
    with pyBigWig.open(reference_path) as reference:
        chrom_sizes = dict(reference.chroms())
    cfg = {
        "out_dir": args.out_dir,
        "bin_size": args.bin_size,
        "chunk_size": args.chunk_size,
        "min_valid_reps": args.min_valid_reps,
        "sparse_threshold": args.sparse_threshold,
    }
    tasks = [(target, paths, chrom_sizes, cfg) for target, paths in groups.items()]
    print(
        "Reference chromosome table from %s (%d chromosomes)"
        % (os.path.basename(reference_path), len(chrom_sizes))
    )
    for target, paths in groups.items():
        print("  %s <- %s" % (target, ", ".join(os.path.basename(p) for p in paths)))
    if not args.yes:
        answer = (
            input("Merge %d replicate groups into %s? [y/N] " % (len(tasks), args.out_dir)).strip().lower()
        )
        if answer != "y":
            return
    with Pool(max(1, min(args.num_procs, len(tasks)))) as pool:
        results = pool.map(_merge, tasks)
    for status, message in results:
        print(("OK  " if status == "ok" else "SKIP" if status == "skip" else "ERROR"), message)
    if any(status == "error" for status, _ in results):
        raise SystemExit(1)
