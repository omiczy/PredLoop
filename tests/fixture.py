"""Tiny regular synthetic tracks and annotation bins for orchestration tests only."""

import sys
from pathlib import Path

import pyBigWig
import pysam
import yaml

root = Path(sys.argv[1]).resolve()
root.mkdir(exist_ok=False, parents=True)
chroms = [(f"chr{i}", 1_200_000) for i in range(1, 8)]
with (
    (root / "genome.fa").open("w") as fa,
    (root / "comp.tsv").open("w") as comp,
    (root / "tad.tsv").open("w") as tad,
    (root / "loops.tsv").open("w") as loops,
):
    comp.write("chrom\tstart\tend\tE1\n")
    tad.write("chrom\tstart\tend\tis_bad_bin\tlog2_insulation_score_100000\tis_boundary_100000\n")
    loops.write("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tS1_state\tS2_state\tS1_PET\tS2_PET\n")
    for chrom, length in chroms:
        fa.write(f">{chrom}\n" + ("ATGCGATC" * 10 + "\n") * (length // 80))
        comp.write(f"{chrom}\t0\t600000\t1\n{chrom}\t600000\t1200000\t-1\n")
        for i in range(12):
            tad.write(f"{chrom}\t{i * 100000}\t{(i + 1) * 100000}\tFalse\t1.0\t{bool(i % 2)}\n")
            a = i * 100000 + 28000
            b = a + 46000
            loops.write(f"{chrom}\t{a - 100}\t{a + 100}\t{chrom}\t{b - 100}\t{b + 100}\tYES\tYES\t5\t4\n")
pysam.faidx(str(root / "genome.fa"))
(root / "raw").mkdir()
for name in ("S1", "S2"):
    with pyBigWig.open(str(root / f"{name}.ATAC.10bp.bw"), "w") as bw:
        bw.addHeader(chroms)
        for chrom, length in chroms:
            bw.addEntries(
                chrom,
                0,
                values=[float((i % 10) + 1) for i in range(length // 1000)],
                span=1000,
                step=1000,
            )
    (root / "raw" / f"{name}_R1.ATAC.bw").symlink_to(root / f"{name}.ATAC.10bp.bw")
mapping = dict(
    annotation_root=".",
    samples={"S1": "pair", "S2": "pair"},
    files=dict(pair=dict(compartment="comp.tsv", tad="tad.tsv")),
)
(root / "annotations.yaml").write_text(yaml.safe_dump(mapping))
(root / "ablation.yaml").write_text(
    yaml.safe_dump(
        dict(
            geometry=["gc1", "gc2", "gc", "log_dist", "cis"],
            layers=[
                dict(name="tracks", features=["ATAC", "geometry"]),
                dict(name="kmer", features=["ATAC", "3mer", "geometry"]),
            ],
        )
    )
)
hp = dict(
    n_estimators=10,
    num_leaves=5,
    learning_rate=0.08,
    max_depth=3,
    min_child_samples=2,
    colsample_bytree=0.8,
    subsample=0.9,
)
space = {k: {"type": "choice", "values": [v]} for k, v in hp.items()}
(root / "params.yaml").write_text(yaml.safe_dump({"models": {"lightgbm": {"search_space": space}}}))
doc = yaml.safe_load((Path(__file__).resolve().parents[1] / "examples/project.yaml").read_text())
doc["omics"] = ["ATAC"]
doc["features"]["window_bp"] = 160
doc["sampling"]["oversample"] = 1
doc["training"].update(
    seeds=[42], cv=2, inner_cv=2, bootstrap=10, permutations=5, hyperparameters="params.yaml"
)
doc["analysis"]["ablate"]["file"] = "ablation.yaml"
doc["analysis"]["explain"].update(test_rows=10, background_rows=4)
with (root / "samples.tsv").open("w") as sheet:
    sheet.write(
        "reference_id\ttrack_sample\tmerged_bw_dir\traw_bw_dir\tobserved_loop_sample\tcompartment_tsv\ttad_tsv\n"
    )
    for key, ref in doc["references"].items():
        ref.update(fasta="genome.fa", loops="loops.tsv", loop_samples=["S1", "S2"])
        for s in ref["loop_samples"]:
            sheet.write(f"{key}\t{s}\t.\t-\t{s}\tcomp.tsv\ttad.tsv\n")
for name, exp in doc["experiments"].items():
    exp["models"] = ["lightgbm"]
    if "labels" in exp:
        exp["labels"]["tiers"] = {"one": 1}
    for limits in exp.get("per_reference", {}).values():
        limits["min_support"] = 1
(root / "project.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
