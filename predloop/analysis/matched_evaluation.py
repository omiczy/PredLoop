"""Evaluate frozen models on paired reference and structure-matched controls."""

from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from predloop.features.kmer import kmers
from predloop.features.omics import (
    _WORKER,
    _extract_batch,
    _init_worker,
    check_bigwig_against_fasta,
)
from predloop.sampling.gatc import gatc_bins_of
from predloop.sampling.matching import (
    ANCHOR_MARGIN,
    PairSpacing,
    build_blacklist,
    gc_bins_of,
    gc_for,
)
from predloop.sampling.positive import add_coords
from predloop.sampling.structure import Annotations, group_matches
from predloop.utils.common import (
    GEOMETRY_COLUMNS,
    KMER_PREFIX,
    OMICS_PREFIX,
    SEQUENCE_COLUMNS,
    anchor_feature,
    parse_anchor_feature,
    read_fai,
)
from predloop.utils.context import settings
from predloop.utils.table_io import _atomic_csv, concat_existing, table_lock

GROUPS = ("A_A", "B_B", "inTAD", "outTAD")
COORDS = ["chrom1", "mid1", "chrom2", "mid2"]
BASELINE = ["log_dist", "gc1", "gc2"]
SCHEMES = ("reference", "matched")


class CandidatePositions:
    """Uniform integer draws from chromosome positions outside the Step2 blacklist."""

    def __init__(self, length, known):
        starts, ends = [], []
        cursor, end = ANCHOR_MARGIN, length - ANCHOR_MARGIN + 1
        for mid in known:
            low, high = int(mid) - ANCHOR_MARGIN + 1, int(mid) + ANCHOR_MARGIN
            if low >= end:
                break
            if low > cursor:
                starts.append(cursor)
                ends.append(low)
            cursor = max(cursor, high)
        if cursor < end:
            starts.append(cursor)
            ends.append(end)
        self.starts, self.ends = np.asarray(starts, dtype=int), np.asarray(ends, dtype=int)
        self.cumulative = np.cumsum(self.ends - self.starts)

    def pairs(self, rng, distance, attempts):
        if not len(self.cumulative):
            return self.starts, self.starts
        offsets = rng.randint(0, self.cumulative[-1], size=attempts)
        intervals = np.searchsorted(self.cumulative, offsets, side="right")
        left = self.ends[intervals] - self.cumulative[intervals] + offsets
        right = left + distance
        end_idx = np.searchsorted(self.starts, right, side="right") - 1
        good = (end_idx >= 0) & (right < self.ends[end_idx])
        return left[good], right[good]


def draw_controls(fa, chrom, mid1, mid2, group, grid, positions, spacing, args, rng):
    distance = abs(mid2 - mid1)
    if distance == 0:
        return None
    left, right = positions.pairs(rng, distance, args.match_attempts)
    if settings.gatc:

        def sites(mid):
            radius = args.match_window // 2
            return fa.fetch(chrom, max(0, int(mid) - radius), int(mid) + radius).upper().count("GATC")

        target = gatc_bins_of([sites(min(mid1, mid2)), sites(max(mid1, mid2))])
        counts = [(sites(x), sites(y)) for x, y in zip(left, right)]
        keep = np.asarray(
            [
                min(pair) >= settings.min_gatc
                and (not settings.match_sites or np.array_equal(gatc_bins_of(pair), target))
                for pair in counts
            ],
            dtype=bool,
        )
        left, right = left[keep], right[keep]
    if not len(left):
        return None
    first, second = (left, right) if mid1 < mid2 else (right, left)
    eligible = group_matches(grid, group, first, second)
    if not eligible.any():
        return None
    target = gc_bins_of(
        [gc_for(fa, chrom, mid1, args.match_window), gc_for(fa, chrom, mid2, args.match_window)]
    )
    result = {}
    for a, b, is_matched in zip(first.tolist(), second.tolist(), eligible):
        lo, hi = min(a, b), max(a, b)
        available = [
            key
            for key in SCHEMES
            if key not in result
            and (key == "reference" or is_matched)
            and not spacing[key].conflicts(chrom, lo, hi)
        ]
        if not available:
            continue
        gc = gc_bins_of([gc_for(fa, chrom, a, args.match_window), gc_for(fa, chrom, b, args.match_window)])
        if np.array_equal(gc, target):
            result.update(dict.fromkeys(available, (chrom, a, chrom, b)))
        if len(result) == len(SCHEMES):
            for key, (_, x, _, y) in result.items():
                spacing[key].add(chrom, min(x, y), max(x, y))
            return result
    return None


def extract_negatives(rows, sample, args, meta, cols, with_sequence, chrom_sizes):
    omics, sizes = set(), set()
    for col in cols:
        parsed = parse_anchor_feature(col)
        if parsed and parsed[1] == OMICS_PREFIX:
            omics.add(parsed[2])
        if parsed and parsed[1] == KMER_PREFIX:
            sizes.add(len(parsed[2]))
    bw = {
        name: str(Path(args.match_bw_dir) / (sample + "." + name + args.match_bw_suffix))
        for name in sorted(omics)
    }
    missing = [path for path in bw.values() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{sample}: missing merged Step1 BigWigs: {missing}")
    check_bigwig_against_fasta(bw, chrom_sizes)
    names = (
        [anchor_feature(a, OMICS_PREFIX, name) for a in (1, 2) for name in bw]
        + [anchor_feature(a, KMER_PREFIX, word) for a in (1, 2) for k in sorted(sizes) for word in kmers(k)]
        + list(GEOMETRY_COLUMNS)
        + list(SEQUENCE_COLUMNS)
    )
    data = rows[COORDS].to_dict("records")
    batches = [data[i : i + 128] for i in range(0, len(data), 128)]
    workers = min(max(1, args.num_cpus), 32, len(batches))
    initargs = (args.match_fasta, bw, int(meta["sequence_length"]) // 2, sorted(sizes), settings.gatc)
    if workers == 1:
        _init_worker(*initargs)
        try:
            values = [item for batch in batches for item in _extract_batch(batch)]
        finally:
            for handle in _WORKER["bw"].values():
                handle.close()
            _WORKER["fa"].close()
            _WORKER.clear()
    else:
        with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=initargs) as pool:
            values = [item for batch in pool.imap(_extract_batch, batches) for item in batch]
    frame = pd.DataFrame(values, columns=names)
    if meta["scaler"] is not None:
        transformed = meta["scaler"].transform(frame[cols].astype(float))
        frame[cols] = transformed
    fields = list(dict.fromkeys(cols + BASELINE + (list(SEQUENCE_COLUMNS) if with_sequence else [])))
    return pd.concat([rows.reset_index(drop=True), frame[fields]], axis=1)


def score_metrics(predictions):
    keys = ["dataset", "group", "model", "scheme", "sample"]
    result = []
    per_sample = predictions.groupby(keys, sort=False)
    pooled = predictions.groupby(keys[:-1], sort=False)
    for groups in (per_sample, pooled):
        for key, subset in groups:
            labels, score = subset.label.to_numpy(), subset.prob.to_numpy()
            result.append(
                (
                    *key,
                    *(["all"] if len(key) < len(keys) else []),
                    int(labels.sum()),
                    int(len(labels) - labels.sum()),
                    roc_auc_score(labels, score),
                    average_precision_score(labels, score),
                )
            )
    return pd.DataFrame(result, columns=keys + ["n_positive", "n_negative", "ROC_AUC", "AP"])


class MatchedEvaluation:
    def __init__(self, args):
        self.args = args
        self.sizes = read_fai(args.match_fai)
        self.annotations = Annotations(args.annotation_yaml, self.sizes)
        raw = pd.read_csv(
            args.match_loops, sep="\t", usecols=["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
        )
        self.blacklist = build_blacklist(add_coords(raw))
        self.positions = {}

    def prepare(self, test):
        selected = []
        for sample, table in test.groupby("sample", sort=True):
            state = f"{sample}_state"
            if state not in table.columns:
                raise ValueError(f"Step5 is missing {state}; regenerate it from the annotated loop table")
            positive = table.loc[table.label.eq(1) & table[state].eq("YES") & table.chrom1.eq(table.chrom2)]
            positive = positive.astype({"chrom1": str, "chrom2": str}, copy=False)
            selected.append((sample, self.annotations.for_sample(sample), positive))
        return selected

    def evaluate(self, ident, out_dir, train, prepared, cols, meta, predictors, with_sequence):
        args = self.args
        if not predictors:
            return
        baseline = LogisticRegression(max_iter=1000).fit(train[BASELINE], train.label)
        predictors = {
            **predictors,
            "distance_gc_logistic": lambda x: baseline.predict_proba(x[BASELINE])[:, 1],
        }
        dataset = ident["dataset"]
        output_fields = ["sample", "match_id", "label", *COORDS]
        with pysam.FastaFile(args.match_fasta, filepath_index=args.match_fai) as fa:
            for group in GROUPS:
                rng = np.random.RandomState(args.match_seed)
                out = out_dir / group
                out.mkdir(parents=True, exist_ok=True)
                coverage, reports = [], []
                for sample, grids, positive in prepared:
                    eligible = 0
                    indices, controls = [], []
                    spacing = {key: PairSpacing(args.match_dedup) for key in SCHEMES}
                    for chrom, block in positive.groupby("chrom1", sort=True):
                        if chrom not in grids:
                            continue
                        grid = grids[chrom][group]
                        allowed = group_matches(grid, group, block.mid1.to_numpy(), block.mid2.to_numpy())
                        block = block[allowed]
                        eligible += len(block)
                        if chrom not in self.positions:
                            self.positions[chrom] = CandidatePositions(
                                self.sizes[chrom], self.blacklist.get(chrom, ())
                            )
                        for row in block.iloc[rng.permutation(len(block))].itertuples():
                            pairs = draw_controls(
                                fa,
                                chrom,
                                row.mid1,
                                row.mid2,
                                group,
                                grid,
                                self.positions[chrom],
                                spacing,
                                args,
                                rng,
                            )
                            if pairs is None:
                                continue
                            indices.append(row.Index)
                            controls.extend([[*pairs[key], sample, row.Index, 0, key] for key in SCHEMES])
                    coverage.append(
                        {
                            "dataset": dataset,
                            "group": group,
                            "sample": sample,
                            "observed_test_positive": len(positive),
                            "eligible_positive": eligible,
                            "matched_positive": len(indices),
                        }
                    )
                    print(
                        f"  {dataset}/{group}/{sample}: {len(indices)}/{eligible} positives matched",
                        flush=True,
                    )
                    if not indices:
                        continue
                    negatives = extract_negatives(
                        pd.DataFrame(controls, columns=COORDS + ["sample", "match_id", "label", "scheme"]),
                        sample,
                        args,
                        meta,
                        cols,
                        with_sequence,
                        self.sizes,
                    )
                    positives = positive.loc[indices].assign(match_id=indices)
                    for name, predict in predictors.items():
                        positive_probs = predict(positives)
                        negative_probs = predict(negatives)
                        pos_scores = positives[output_fields].assign(prob=positive_probs)
                        neg_scores = negatives[output_fields + ["scheme"]].assign(prob=negative_probs)
                        parts = [pos_scores.assign(scheme=key) for key in SCHEMES]
                        reports.append(
                            pd.concat([*parts, neg_scores], ignore_index=True).assign(
                                model=name, dataset=dataset, group=group
                            )
                        )
                predictions = (
                    pd.concat(reports, ignore_index=True)
                    if reports
                    else pd.DataFrame(
                        columns=output_fields + ["scheme", "prob", "model", "dataset", "group"]
                    )
                )
                with table_lock(out):
                    _atomic_csv(out / "coverage.csv", pd.DataFrame(coverage))
                    for filename, frame in (
                        ("predictions.csv", predictions),
                        ("metrics.csv", score_metrics(predictions)),
                    ):
                        path = out / filename
                        previous = concat_existing([path])
                        if not previous.empty:
                            previous = previous[~previous.model.isin(predictors)]
                            frame = pd.concat([previous, frame], ignore_index=True)
                        _atomic_csv(path, frame)
