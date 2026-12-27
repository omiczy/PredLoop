"""Species input mapping, role validation and positive selection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pysam

from predloop.features.omics import check_bigwig_against_fasta
from predloop.sampling.matching import MIN_CHROMOSOME_LENGTH
from predloop.sampling.positive import add_coords
from predloop.utils.common import load_json, read_fai

DATASET = "tier_multi_species"
TIER = "multi_species"
COORDS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
CHROM_TYPES = {"chrom1": str, "chrom2": str}
BW_SUFFIX = ".10bp.bw"


@dataclass
class Species:
    name: str
    assembly: str
    fasta: Path
    fai: Path
    loop: Path
    samples: dict[str, Path]
    loop_samples: list[str]
    min_support: int
    train_loops: int | None
    test_loops: int | None

    def tracks(self, sample, omics):
        return {feature: str(self.samples[sample] / f"{sample}.{feature}{BW_SUFFIX}") for feature in omics}


def config_path(value, base):
    return (base / Path(value).expanduser()).resolve()


def names(value, context):
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{context} must be a non-empty list of unique names")
    return value


def positive_int(value, context):
    if type(value) is not int or value < 1:
        raise ValueError(f"{context} must be a positive integer")
    return value


def identifier(value, context):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{context} must contain only letters, digits, dots, underscores or hyphens")
    return value


def select_species(config, mode):
    configured = config["species"]
    if not isinstance(configured, dict) or not configured:
        raise ValueError("species must map at least one name to its inputs")
    if mode == "chromosome":
        return {name: ("train", "test") for name in configured}
    split = config["split"]["holdout_species"]
    train = names(split["train"], "split.holdout_species.train")
    test = names(split["test"], "split.holdout_species.test")
    if set(train) & set(test):
        raise ValueError("The train and test species lists overlap")
    unknown = (set(train) | set(test)) - configured.keys()
    if unknown:
        raise ValueError(f"Unconfigured species in split: {', '.join(sorted(unknown))}")
    return {**{name: ("train",) for name in train}, **{name: ("test",) for name in test}}


def load_species(config, selected, base):
    result = {}
    for name in selected:
        identifier(name, "Species name")
        raw = config["species"][name]
        samples = {
            identifier(sample, f"{name} sample"): config_path(directory, base)
            for sample, directory in raw["samples"].items()
        }
        if not samples:
            raise ValueError(f"{name}: configure at least one bigWig sample")
        loop_samples = names(raw.get("loop_samples", list(samples)), f"{name}.loop_samples")
        support = positive_int(raw.get("min_support", 1), f"{name}.min_support")
        if support > len(loop_samples):
            raise ValueError(f"{name}: min_support exceeds the number of loop_samples")
        for role in ("train", "test"):
            key = f"{role}_loops"
            if raw.get(key) is not None:
                positive_int(raw[key], f"{name}.{key}")
        result[name] = Species(
            name,
            identifier(raw["assembly_id"], f"{name}.assembly_id"),
            config_path(raw["fasta"], base),
            config_path(raw["fai"], base),
            config_path(raw["loop_file"], base),
            samples,
            loop_samples,
            support,
            raw.get("train_loops"),
            raw.get("test_loops"),
        )
    return result


def validate_inputs(species, omics):
    for item in species.values():
        for path in (item.fasta, item.fai, item.loop):
            if not path.is_file():
                raise FileNotFoundError(f"{item.name}: {path}")
        with pysam.FastaFile(str(item.fasta), filepath_index=str(item.fai)) as handle:
            lengths = dict(zip(handle.references, handle.lengths))
        with pysam.FastaFile(str(item.fasta)) as handle:
            if dict(zip(handle.references, handle.lengths)) != lengths:
                raise ValueError(f"{item.name}: configured FAI differs from the index used by Step4")
        for sample in item.samples:
            check_bigwig_against_fasta(item.tracks(sample, omics), lengths)
        header = set(pd.read_csv(item.loop, sep="\t", nrows=0).columns)
        required = set(COORDS) | {f"{sample}_state" for sample in item.loop_samples}
        if required - header:
            raise ValueError(f"{item.name}: missing columns in {item.loop}: {sorted(required - header)}")
        print(
            f"[inputs] {item.name} ({item.assembly}): {len(item.samples)} bigWig sample(s), "
            f"{len(item.loop_samples)} loop sample(s)",
            flush=True,
        )


def read_loops(item):
    suffixes = {f"{sample}_{field}" for sample in item.loop_samples for field in ("state", "PET")}
    columns = set(COORDS) | suffixes
    raw = pd.read_csv(item.loop, sep="\t", usecols=lambda name: name in columns, dtype=CHROM_TYPES)
    raw = add_coords(raw)
    states = [f"{sample}_state" for sample in item.loop_samples]
    pets = [f"{sample}_PET" for sample in item.loop_samples]
    for state in states:
        raw[state] = raw[state].str.upper()
    for pet in pets:
        raw[pet] = pd.to_numeric(raw[pet], errors="coerce").fillna(0.0) if pet in raw else 0.0
    raw["mean_pet"] = raw[pets].mean(axis=1)
    lengths = read_fai(str(item.fai))
    for anchor in (1, 2):
        limit = raw[f"chrom{anchor}"].map(lengths)
        good = (
            limit.notna()
            & raw[f"start{anchor}"].ge(0)
            & raw[f"start{anchor}"].lt(raw[f"end{anchor}"])
            & raw[f"mid{anchor}"].lt(limit)
        )
        if not good.all():
            first = raw.loc[~good, COORDS].iloc[0].tolist()
            raise ValueError(
                f"{item.name}: {int((~good).sum())} invalid anchor-{anchor} coordinates; first {first}"
            )
        padded = int(raw[f"end{anchor}"].gt(limit).sum())
        if padded:
            print(
                f"[inputs] {item.name}: {padded} terminal anchor-{anchor} bin(s) extend past the "
                "reference; retaining their in-bounds midpoints",
                flush=True,
            )
    sizes = {chrom: length for chrom, length in lengths.items() if length >= MIN_CHROMOSOME_LENGTH}
    positives = raw.loc[
        raw["cis"].eq(1)
        & raw["chrom1"].isin(sizes)
        & raw[states].eq("YES").sum(axis=1).ge(item.min_support)
    ]
    return raw, positives, sizes


def references(a, check_inputs=False):
    config = a.multi
    omics = names(config["omics"], "omics")
    selected = select_species(config, a.split)
    species = load_species(config, selected, Path(a.config_base))
    if check_inputs:
        validate_inputs(species, omics)
    return species, selected, omics


def manifest(a):
    return {"mode": a.split, "model": a.models, "config": a.multi, "config_base": a.config_base}


def read_entries(a):
    obj = load_json(str(Path(a.output_root) / "step2_datasets" / "split_manifest.json"))
    if any(obj.get(k) != v for k, v in manifest(a).items()):
        raise ValueError("Output contains a different species run, split or model")
    return obj["entries"]
