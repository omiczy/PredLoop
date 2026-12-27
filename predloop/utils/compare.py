"""Read-only table comparison. Never treat a missing file or column as a match."""

import argparse
import csv
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

FOLDERS = {
    2: "step2_datasets",
    4: "step4_features",
    5: "step5_ready",
    6: "step6_reports",
    7: "step7_interpretation",
    8: "step8_ablation",
}
TIMINGS = {"mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time"}


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assess(before, after, strict=False):
    if not after.is_file():
        return dict(status="missing")
    if digest(before) == digest(after):
        return dict(status="identical")
    if strict:
        return dict(status="different")
    with (
        before.open(encoding="utf-8-sig", newline="") as f,
        after.open(encoding="utf-8-sig", newline="") as g,
    ):
        a, b = csv.reader(f), csv.reader(g)
        left, right = next(a, []), next(b, [])
        missing = sorted(set(left) - set(right))
        if missing or not left or len(set(left)) != len(left) or len(set(right)) != len(right):
            return dict(status="schema_mismatch", removed=missing)
        indices = [(i, right.index(col)) for i, col in enumerate(left)]
        added = [x for x in right if x not in left]
        ignored, changed = set(), set()
        count = 0
        first = None
        for count, (x, y) in enumerate(zip_longest(a, b), 1):
            if x is None or y is None or len(x) != len(left) or len(y) != len(right):
                return dict(status="row_count_or_width_mismatch", row=count)
            for i, j in indices:
                if x[i] == y[j]:
                    continue
                if left[i] in TIMINGS and "random_search" in before.name:
                    ignored.add(left[i])
                else:
                    changed.add(left[i])
                    first = first or count
        return dict(
            status="different" if changed else "same_values",
            rows=count,
            added=added,
            changed=sorted(changed),
            first_difference=first,
            timing_differences=sorted(ignored),
        )


def report(before, after, steps=None, strict=False):
    records = {}
    extra = []
    for n, folder in FOLDERS.items():
        if steps and n not in steps:
            continue
        expect = sorted(f.relative_to(before) for f in (before / folder).rglob("*.csv"))
        found = {f.relative_to(after) for f in (after / folder).rglob("*.csv")}
        if not expect and steps:
            records[folder] = dict(status="no_reference_tables")
        for rel in expect:
            records[str(rel)] = assess(before / rel, after / rel, strict)
        extra.extend(map(str, sorted(found - set(expect))))
    ok = (
        bool(records)
        and (not strict or not extra)
        and all(r["status"] in {"identical", "same_values"} for r in records.values())
    )
    return dict(
        ok=ok,
        checked=len(records),
        identical=sum(r["status"] == "identical" for r in records.values()),
        tables=records,
        additional_tables=extra,
    )


def compare(argv):
    p = argparse.ArgumentParser(
        prog="run_pipeline.py compare",
        description="Compare result CSV rows in order. Additional columns and timings are reported.",
    )
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--steps", help="Comma-separated subset of 2,4,5,6,7,8")
    p.add_argument("--strict", action="store_true", help="Require identical CSV bytes and file sets")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    steps = {int(x) for x in args.steps.split(",")} if args.steps else None
    if steps and steps - set(FOLDERS):
        p.error("Unsupported step")
    for folder in [args.reference, args.candidate]:
        if not folder.is_dir():
            p.error(f"Not a run directory: {folder}")
    result = report(args.reference, args.candidate, steps, args.strict)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for name, row in result["tables"].items():
            if row["status"] != "identical":
                print(name, row)
        for name in result["additional_tables"]:
            print("+", name)
        print(
            "PASS" if result["ok"] else "FAIL",
            result["checked"],
            "reference CSVs,",
            result["identical"],
            "byte-identical",
        )
    return 0 if result["ok"] else 1
