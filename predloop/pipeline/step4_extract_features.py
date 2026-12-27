"""Extract track signal, DNA, geometry and k-mer features."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(4))

import os
from argparse import Namespace
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pysam

from predloop.features.kmer import kmers
from predloop.features.omics import (
    _extract_batch,
    _init_worker,
    check_bigwig_against_fasta,
)
from predloop.features.sequence import SEQUENCE_POLICY
from predloop.sampling.species import CHROM_TYPES, TIER, read_entries, references
from predloop.utils.common import (
    GEOMETRY_COLUMNS,
    KMER_PREFIX,
    OMICS_PREFIX,
    SEQUENCE_COLUMNS,
    anchor_feature,
    assert_unique_columns,
    save_json,
)
from predloop.utils.context import settings

MAX_KMER_SIZE = 8


def extract(args, track=None):
    omics = [x.strip() for x in args.omics_types.split(",") if x.strip()]
    samples = [x.strip() for x in args.samples.split(",") if x.strip()]
    k_sizes = [int(x) for x in args.k_sizes.split(",") if str(x).strip()]
    if not omics or not samples or not k_sizes:
        raise SystemExit("--omics_types, --samples and --k_sizes must all be non-empty")
    if len(set(omics)) != len(omics):
        raise SystemExit("--omics_types contains duplicates: %s" % args.omics_types)
    if len(set(k_sizes)) != len(k_sizes):
        raise SystemExit("--k_sizes contains duplicates: %s" % args.k_sizes)
    for k in k_sizes:
        if not 1 <= k <= MAX_KMER_SIZE:
            raise SystemExit("k-mer size %d is outside the supported range 1-%d" % (k, MAX_KMER_SIZE))
        if 2 * args.radius < k:
            raise SystemExit("k-mer size %d exceeds the %dbp window" % (k, 2 * args.radius))
    tiers = [x.split(":", 1)[0].strip() for x in args.tier_configs.split(",") if x.strip()]

    # Deliberately enumerate only Step2's known product files.  Recursive CSV
    # discovery can accidentally ingest outputs from a previous run.
    expected = []
    if args.mode in ("all", "hierarchical"):
        expected.extend(("hierarchical", f"step2_tier_{tier}_balanced.csv") for tier in tiers)
    if args.mode in ("all", "common"):
        expected.append(("common", "common_core_all_samples_balanced.csv"))
    if args.mode in ("all", "specific"):
        expected.extend(("specific", f"{sample}_specific_balanced.csv") for sample in samples)

    if track:
        samples = [track]
    omics_cols = [anchor_feature(a, OMICS_PREFIX, o) for a in (1, 2) for o in omics]
    kmer_cols = [anchor_feature(a, KMER_PREFIX, word) for a in (1, 2) for k in k_sizes for word in kmers(k)]
    geometry_cols = list(GEOMETRY_COLUMNS)
    cols = omics_cols + kmer_cols + geometry_cols + list(SEQUENCE_COLUMNS)
    assert_unique_columns(cols, "Step4 feature layout (omics %s, k-mer sizes %s)" % (omics, k_sizes))

    with pysam.FastaFile(args.fa_file) as fa:
        fasta_lengths = dict(zip(fa.references, fa.lengths))
    sequence_length = 2 * args.radius
    if settings.gatc:
        print(
            f"Step4 sequence policy: {SEQUENCE_POLICY}; {len(kmer_cols)} k-mer columns across both anchors"
        )

    for subdir, fname in expected:
        in_path = os.path.join(args.step2_dir, track or "", subdir, fname)
        if not os.path.isfile(in_path):
            raise FileNotFoundError(f"Expected Step2 dataset not found: {in_path}")
        df = pd.read_csv(in_path, dtype=CHROM_TYPES if args.multi and not settings.gatc else None)
        if df.empty:
            raise RuntimeError(f"Expected Step2 dataset is empty: {in_path}")
        out_root = os.path.join(args.out_dir, subdir)
        os.makedirs(out_root, exist_ok=True)
        tag = os.path.splitext(fname)[0]
        coordinates = df[["chrom1", "mid1", "chrom2", "mid2"]].to_dict("records")
        batch_rows = max(1, int(args.batch_rows))
        batches = [coordinates[i : i + batch_rows] for i in range(0, len(coordinates), batch_rows)]
        for sample in samples:
            bw_paths = {
                omic: os.path.join(args.bw_dir, sample + "." + omic + args.bw_suffix) for omic in omics
            }
            missing = [path for path in bw_paths.values() if not os.path.isfile(path)]
            if missing:
                raise FileNotFoundError("Missing merged bigWig files: %s" % ", ".join(missing))
            check_bigwig_against_fasta(bw_paths, fasta_lengths)
            processes = max(1, min(args.num_cpus, 32, len(batches)))
            with Pool(
                processes,
                initializer=_init_worker,
                initargs=(args.fa_file, bw_paths, args.radius, k_sizes, settings.gatc),
            ) as pool:
                values = [row for chunk in pool.imap(_extract_batch, batches) for row in chunk]
            feat = pd.DataFrame(values, columns=cols)
            # gc1/gc2/cis were Step2 matching metadata.  Step4 recomputes the
            # definitive model-ready values, so the stale copies are dropped.
            replaced = [c for c in cols if c in df.columns]
            base = df.drop(columns=replaced, errors="ignore").reset_index(drop=True)
            base["sample"] = sample
            assert_unique_columns(list(base.columns) + cols, "Step4 output table for %s/%s" % (tag, sample))
            out = pd.concat([base, feat], axis=1)
            stem = f"step4_master_{tag}_{sample}"
            out.to_csv(os.path.join(out_root, stem + ".csv"), index=False)
            save_json(
                {
                    "sample": sample,
                    "tier_tag": tag,
                    "mode": subdir,
                    "source": in_path,
                    **settings.metadata(),
                    "radius": int(args.radius),
                    "sequence_length": int(sequence_length),
                    "omics": omics,
                    "k_sizes": k_sizes,
                    "rows": int(len(out)),
                    "omics_columns": omics_cols,
                    "kmer_columns": kmer_cols,
                    "geometry_columns": geometry_cols,
                    "sequence_columns": list(SEQUENCE_COLUMNS),
                    "replaced_step2_columns": replaced,
                },
                os.path.join(out_root, stem + ".meta.json"),
            )
            print(
                "%s/%s: rows=%d, features=%d (+%d sequence) -> %s"
                % (
                    tag,
                    sample,
                    len(out),
                    len(omics_cols) + len(kmer_cols) + len(geometry_cols),
                    len(SEQUENCE_COLUMNS),
                    os.path.join(out_root, stem + ".csv"),
                )
            )


def feature_dir(root, entry):
    return root / "step4_features" / entry["species"] / entry["role"]


def run(args):
    if args.multi:
        species, _, omics = references(args)
        options = args.multi.get("settings", {})
        root = Path(args.output_root)
        for entry in read_entries(args):
            item = species[entry["species"]]
            for name, folder in item.samples.items():
                conf = vars(args).copy()
                conf.update(
                    step2_dir=entry["step2_dir"],
                    out_dir=feature_dir(root, entry),
                    bw_dir=folder,
                    fa_file=str(item.fasta),
                    samples=name,
                    omics_types=",".join(omics),
                    tier_configs=f"{TIER}:1",
                    mode="hierarchical",
                    k_sizes=",".join(map(str, options.get("k_sizes", [3]))),
                    radius=options.get("radius", 1500),
                    batch_rows=options.get("batch_rows", 128),
                )
                extract(Namespace(**conf))
    elif settings.group:
        for track in args.samples.split(","):
            extract(args, track.strip())
    else:
        extract(args)
