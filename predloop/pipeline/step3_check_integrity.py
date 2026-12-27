"""Validate merged tracks, coordinates and sample counts."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(3))

import glob
import os
from pathlib import Path

import pandas as pd
import pyBigWig
import pysam

from predloop.sampling.species import CHROM_TYPES, TIER, read_entries, references
from predloop.utils.common import read_fai


def run(args):
    if args.multi:
        species, _, omics = references(args)
        return check_species(read_entries(args), species, omics, Path(args.out_dir))
    errors = []

    def check(ok, msg):
        print(("OK   " if ok else "FAIL ") + msg)
        if not ok:
            errors.append(msg)

    check(os.path.isfile(args.fa_file), "FASTA exists")
    check(os.path.isfile(args.fai_file), "FASTA index exists")
    fasta_lengths = {}
    if os.path.isfile(args.fa_file):
        try:
            with pysam.FastaFile(args.fa_file) as fa:
                check(len(fa.references) > 0, "FASTA is readable")
                fasta_lengths = dict(zip(fa.references, fa.lengths))
        except Exception as exc:
            check(False, "FASTA cannot be opened: %s" % exc)
    samples = [x.strip() for x in args.samples.split(",") if x.strip()]
    omics = [x.strip() for x in args.omics_types.split(",") if x.strip()]
    for sample in samples:
        for omic in omics:
            path = os.path.join(args.bw_dir, sample + "." + omic + args.bw_suffix)
            try:
                with pyBigWig.open(path) as bw:
                    chroms = bw.chroms()
                    check(bool(chroms), "BigWig readable: " + path)
                    covered = int(bw.header().get("nBasesCovered", 0))
                    check(
                        covered > 0,
                        "BigWig holds data (nBasesCovered=%d; 0 means an interrupted Step1 left an "
                        "empty file, re-run Step1 to rebuild it): %s" % (covered, path),
                    )
                    shared = set(chroms) & set(fasta_lengths)
                    conflicting = sorted(c for c in shared if int(chroms[c]) != int(fasta_lengths[c]))
                    check(
                        not conflicting,
                        "BigWig/FASTA chromosome lengths agree: %s%s"
                        % (path, "" if not conflicting else " (e.g. %s)" % conflicting[:5]),
                    )
                    check(
                        bool(shared) or not fasta_lengths,
                        "BigWig shares chromosome names with the FASTA: " + path,
                    )
            except Exception as exc:
                check(False, "BigWig unavailable: %s (%s)" % (path, exc))
    csvs = sorted(glob.glob(os.path.join(args.step2_dir, "**", "*_balanced.csv"), recursive=True))
    check(bool(csvs), "Step2 produced at least one *_balanced.csv in " + args.step2_dir)
    required = {"chrom1", "mid1", "chrom2", "mid2", "label"}
    for path in csvs:
        try:
            df = pd.read_csv(path)
            check(required.issubset(df.columns), "schema: " + path)
            check(len(df) > 0 and df.label.nunique() == 2, "two classes/non-empty: " + path)
            check(df[["mid1", "mid2"]].notna().all().all(), "finite coordinates: " + path)
        except Exception as exc:
            check(False, "cannot validate %s: %s" % (path, exc))
    report = Path(args.report_file)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("PASS\n" if not errors else "FAIL\n" + "\n".join(errors) + "\n", encoding="utf-8")
    print("Report written to %s" % report)
    if errors:
        raise SystemExit(1)


def check_species(entries, species, omics, root):
    report = []
    for entry in entries:
        item = species[entry["species"]]
        path = Path(entry["step2_dir"]) / "hierarchical" / f"step2_tier_{TIER}_balanced.csv"
        table = pd.read_csv(path, dtype=CHROM_TYPES)
        counts = table["label"].value_counts().to_dict()
        expected = {1: entry["positive_loops"], 0: entry["negative_loops"]}
        if counts != expected:
            raise ValueError(f"{path}: label counts {counts}, expected {expected}")
        chroms = set(entry["chromosomes"])
        if not table["chrom1"].eq(table["chrom2"]).all() or not set(table["chrom1"]) <= chroms:
            raise ValueError(f"{path}: contains trans loops or coordinates outside its chromosome group")
        lengths = read_fai(str(item.fai))
        for anchor in (1, 2):
            midpoint = table[f"mid{anchor}"]
            end = table[f"chrom{anchor}"].map(lengths)
            if not (midpoint.ge(0) & midpoint.lt(end)).all():
                raise ValueError(f"{path}: invalid anchor-{anchor} midpoint")
        for sample in item.samples:
            for omic, track_path in item.tracks(sample, omics).items():
                with pyBigWig.open(track_path) as handle:
                    missing = set(table["chrom1"]) - handle.chroms().keys()
                if missing:
                    raise ValueError(f"{item.name}/{sample}/{omic}: missing chromosomes {sorted(missing)}")
        report.append(f"PASS\t{item.name}\t{entry['role']}\t{len(table)} rows")
    (root / "integrity.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
