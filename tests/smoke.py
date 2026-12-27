"""Exercise the complete CLI against generated data in a new, disposable directory."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ENTRY = str(ROOT / "run_pipeline.py")


def main():
    with tempfile.TemporaryDirectory(prefix="predloop_") as folder:
        d = Path(folder) / "fixture"
        subprocess.run([PY, str(ROOT / "tests/fixture.py"), str(d)], check=True)

        def run(*opts):
            subprocess.run([PY, ENTRY, *map(str, opts)], check=True, cwd=ROOT)

        def execute(name, experiment, *opts):
            run(
                "run",
                "-c",
                d / "project.yaml",
                "-e",
                experiment,
                "-o",
                d / name,
                "--plt",
                "NO",
                "--CPUS",
                2,
                "--n_iter",
                1,
                "--search_verbose",
                0,
                "--learning_curve_fractions",
                "1.0",
                *opts,
            )

        execute("baseline", "single", "--GATC", "NO", "--stop-step", 5)
        run("resume", d / "baseline")
        execute("gated", "single", "--matched", "--GTAC", "YES")
        execute("paired", "single", "--matched", "--GATC", "NO", "--stop-step", 6)
        execute("spatial", "spatial", "--stop-step", 6)
        execute(
            "groups", "spatial", "--GROUP", "A_A,B_B", "--MODE", "all", "--GATC", "NO", "--stop-step", 5
        )
        execute("holdout", "transfer", "--GATC", "YES")
        execute("joint", "joint", "--GATC", "YES", "--stop-step", 5)
        run(
            "--TASK",
            "standard",
            "--MODE",
            "common",
            "--Sample",
            "S1,S2",
            "--OMICS_TYPES",
            "ATAC",
            "--loop",
            d / "loops.tsv",
            "--Fa",
            d / "genome.fa",
            "--bw_DIR",
            d / "raw",
            "--CPUS",
            2,
            "--GATC",
            "NO",
            "--negative_oversample",
            1,
            "--window_size",
            160,
            "--radius",
            80,
            "--stop-step",
            5,
            "-o",
            d / "merged",
        )
        for task in ["baseline", "gated", "paired", "holdout"]:
            assert (
                len(list((d / task / "step6_reports").rglob("independent_test_lightgbm_primary.csv"))) == 1
            )
        for task in ["gated", "paired"]:
            for group in ["A_A", "B_B", "inTAD", "outTAD"]:
                assert (d / task / "step6_reports/tier_one" / group / "metrics.csv").stat().st_size > 80
        for group in ("A_A", "B_B", "inTAD", "outTAD"):
            output = d / "spatial"
            assert (
                output / "step6_reports" / group / "tier_one/independent_test_lightgbm_primary.csv"
            ).exists()
            files = list((output / "step2_datasets" / group).rglob("*_balanced.csv"))
            assert len(files) == 2
            for table in files:
                with table.open() as f:
                    rows = list(csv.DictReader(f))
                assert {r["label"] for r in rows} == {"0", "1"}
                for r in rows:
                    x, y = int(r["mid1"]), int(r["mid2"])
                    if group == "A_A":
                        assert max(x, y) < 600000
                    if group == "B_B":
                        assert min(x, y) >= 600000

                    def domain(mid):
                        return sum(mid >= b for b in range(150000, 1200000, 200000))

                    if group in ("inTAD", "outTAD"):
                        assert (domain(x) == domain(y)) == (group == "inTAD")
        for task in ("joint", "holdout", "baseline", "gated"):
            for table in (d / task / "step5_ready").rglob("test.csv"):
                with table.open() as f:
                    for r in csv.DictReader(f):
                        assert ("GATC" in r["A1_seq"]) == (task == "baseline")
        print("PASS: eight small end-to-end and partial runs")


if __name__ == "__main__":
    main()
