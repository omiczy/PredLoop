"""Prepare development and test matrices, transformations and dataset indices."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(5))

import glob
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from predloop.features.sequence import SEQUENCE_POLICY, require_sequence_policy
from predloop.pipeline.step4_extract_features import feature_dir
from predloop.sampling.matching import MIN_CHROMOSOME_LENGTH
from predloop.sampling.species import (
    CHROM_TYPES,
    DATASET,
    TIER,
    read_entries,
    references,
)
from predloop.sampling.split import (
    choose_chromosome_split,
    chromosome_component_groups,
    split_by_manifest,
)
from predloop.utils.common import (
    SEQUENCE_COLUMNS,
    expand_feature_spec,
    is_forbidden_feature,
    load_json,
    read_fai,
    save_json,
)
from predloop.utils.context import settings


def clean_tag(tag: str) -> str:
    if tag.startswith("step2_"):
        tag = tag[len("step2_") :]
    if tag.endswith("_balanced"):
        tag = tag[: -len("_balanced")]
    return tag


def discover_step4_tables(in_dir: str, samples: List[str]) -> List[tuple]:
    """Return (tag, sample, csv_path) for every Step4 master table."""
    found = []
    for path in sorted(glob.glob(os.path.join(in_dir, "step4_master_*.csv"))):
        stem = os.path.basename(path)[len("step4_master_") : -len(".csv")]
        sample = next((s for s in sorted(samples, key=len, reverse=True) if stem.endswith("_" + s)), None)
        if sample is None:
            print("Skipping %s: no known sample suffix" % path)
            continue
        found.append((clean_tag(stem[: -(len(sample) + 1)]), sample, path))
    return found


def group_tables(tables: List[tuple], sample_order: List[str]) -> Dict[str, List[Tuple[str, str]]]:
    """Group Step4 tables by tier/tag; preserve --samples order inside each group."""
    grouped: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for tag, sample, path in tables:
        grouped[tag].append((sample, path))
    rank = {name: index for index, name in enumerate(sample_order)}
    ordered = {}
    for tag in grouped:
        ordered[tag] = sorted(
            grouped[tag], key=lambda item: (rank.get(item[0], len(rank)), item[0], item[1])
        )
    return ordered


def load_step4_table(path: str, sample: str) -> Tuple[pd.DataFrame, int]:
    meta_path = path[: -len(".csv")] + ".meta.json"
    if not os.path.isfile(meta_path):
        raise FileNotFoundError("Missing Step4 metadata %s; re-run Step4" % meta_path)
    source_meta = load_json(meta_path)
    require_sequence_policy(source_meta, meta_path, "Step4 before Step5")
    full = pd.read_csv(path)
    if "sample" not in full.columns:
        raise RuntimeError("%s has no sample column; re-run Step4" % path)
    labelled = set(full["sample"].astype(str).unique())
    if labelled != {sample}:
        raise RuntimeError("%s mixes samples %s but is named for %s" % (path, sorted(labelled), sample))
    sequence_length = int(source_meta["sequence_length"])
    observed = {
        len(str(v)) for column in SEQUENCE_COLUMNS if column in full.columns for v in full[column].head(50)
    }
    if observed and observed != {sequence_length}:
        raise RuntimeError(
            "%s: Step4 metadata says sequence_length=%d but the table holds %s"
            % (path, sequence_length, sorted(observed))
        )
    return full, sequence_length


def counts_by_sample(frame: pd.DataFrame) -> Dict[str, int]:
    if "sample" not in frame.columns or frame.empty:
        return {}
    return {str(k): int(v) for k, v in frame["sample"].astype(str).value_counts().sort_index().items()}


def write_dataset(
    mode: str,
    dataset_id: str,
    tag: str,
    samples_in: List[str],
    source_tables: List[str],
    full: pd.DataFrame,
    sequence_length: int,
    manifest: dict,
    args,
    omics_types: List[str],
    mode_dir: str,
    reference_numeric: List[str] | None,
) -> List[str]:
    """Split, scale and write one concatenated (or single-sample) dataset."""
    if "sample" not in full.columns:
        raise RuntimeError("%s/%s lost the sample column during concatenation" % (mode, dataset_id))
    if full["sample"].isna().any():
        raise RuntimeError("%s/%s has missing sample labels after concatenation" % (mode, dataset_id))
    # Same loop in several samples is kept as separate rows; do not drop or relabel.
    dev, test, boundary = split_by_manifest(full, manifest)
    if dev.empty or test.empty:
        raise RuntimeError(f"{mode}/{dataset_id}: empty development or test set after chromosome split")
    dev = dev.copy()
    test = test.copy()
    dev["cv_group"] = chromosome_component_groups(dev)
    test["cv_group"] = chromosome_component_groups(test)
    numeric, seq_cols = expand_feature_spec(dev, args.features, omics_types)
    leaked = [c for c in numeric if is_forbidden_feature(c) or c == "sample"]
    if leaked:
        raise RuntimeError("%s/%s selected metadata as features: %s" % (mode, dataset_id, leaked[:5]))
    if reference_numeric is not None and numeric != reference_numeric:
        raise RuntimeError(
            "%s/%s resolved a different feature layout than the first dataset" % (mode, dataset_id)
        )
    scaler = StandardScaler().fit(dev[numeric]) if numeric else None
    if scaler is not None:
        # Cast before assignment so integer-derived geometry columns can
        # safely receive standardized floating-point values (pandas 2.x).
        dev.loc[:, numeric] = scaler.transform(dev[numeric].astype(float))
        test.loc[:, numeric] = scaler.transform(test[numeric].astype(float))
    dataset_dir = os.path.join(
        mode_dir, dataset_id.removeprefix("tier_") if mode == "hierarchical" else dataset_id
    )
    os.makedirs(dataset_dir, exist_ok=True)
    dev.to_csv(os.path.join(dataset_dir, "train_dev.csv"), index=False)
    test.to_csv(os.path.join(dataset_dir, "test.csv"), index=False)
    if args.write_train_alias:
        dev.to_csv(os.path.join(dataset_dir, "train.csv"), index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "numeric_cols": numeric,
            "sequence_cols": seq_cols,
            **settings.metadata(),
            "features_spec": args.features,
            "has_seq": bool(seq_cols),
            "sequence_length": sequence_length,
            "tier_tag": tag,
            "samples": samples_in,
            "dataset_id": dataset_id,
            "mode": mode,
        },
        os.path.join(dataset_dir, "scaler_meta.pkl"),
    )
    save_json(
        {
            "dataset_id": dataset_id,
            "mode": mode,
            "tier_tag": tag,
            "samples": samples_in,
            **settings.metadata(),
            "numeric_cols": numeric,
            "sequence_cols": seq_cols,
            "features_spec": args.features,
            "sequence_length": sequence_length,
            "dropped_cross_boundary": len(boundary),
            "train_rows": len(dev),
            "test_rows": len(test),
            "train_rows_by_sample": counts_by_sample(dev),
            "test_rows_by_sample": counts_by_sample(test),
            "train_positive": int((dev.label == 1).sum()),
            "test_positive": int((test.label == 1).sum()),
            "cv_groups_train": int(dev["cv_group"].nunique()),
            "source_tables": source_tables,
        },
        os.path.join(dataset_dir, "meta.json"),
    )
    print(
        "%s/%s: samples=%s, train_dev=%d, test=%d, features=%d+%d sequence, dropped_boundary=%d"
        % (
            mode,
            dataset_id,
            ",".join(samples_in),
            len(dev),
            len(test),
            len(numeric),
            len(seq_cols),
            len(boundary),
        )
    )
    return numeric


def prepare_single(args):
    samples = [x.strip() for x in args.samples.split(",") if x.strip()]
    omics_types = [x.strip() for x in args.omics_types.split(",") if x.strip()]
    sizes = read_fai(args.fai_file, min_length=MIN_CHROMOSOME_LENGTH)
    train_chroms, test_chroms = choose_chromosome_split(sizes, args.test_fraction, args.seed)
    manifest = {
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "train_chromosomes": train_chroms,
        "test_chromosomes": test_chroms,
        "chromosome_sizes": sizes,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    save_json(manifest, os.path.join(args.out_dir, "split_manifest.json"))
    print(f"Development chromosomes ({len(train_chroms)}): {','.join(train_chroms)}")
    print(f"Independent test chromosomes ({len(test_chroms)}): {','.join(test_chroms)}")
    print(
        "Chromosome-count split: %.1f%% / %.1f%%"
        % (100 * len(train_chroms) / len(sizes), 100 * len(test_chroms) / len(sizes))
    )

    modes = ["hierarchical", "common", "specific"] if args.mode == "all" else [args.mode]
    for mode in modes:
        in_dir = os.path.join(args.step4_dir, mode)
        tables = discover_step4_tables(in_dir, samples)
        if not tables:
            raise FileNotFoundError("No Step4 master tables in %s" % in_dir)
        grouped = group_tables(tables, samples)
        mode_dir = os.path.join(args.out_dir, mode)
        os.makedirs(mode_dir, exist_ok=True)
        dataset_ids: List[str] = []
        reference_numeric: List[str] | None = None
        for tag, items in grouped.items():
            frames: List[pd.DataFrame] = []
            source_tables: List[str] = []
            samples_in: List[str] = []
            sequence_length = None
            for sample, path in items:
                frame, length = load_step4_table(path, sample)
                if sequence_length is None:
                    sequence_length = length
                elif length != sequence_length:
                    raise RuntimeError(
                        "%s/%s: sample %s has sequence_length=%d, expected %d"
                        % (mode, tag, sample, length, sequence_length)
                    )
                if frames and list(frame.columns) != list(frames[0].columns):
                    raise RuntimeError(
                        "%s/%s: %s has a different column layout than the first sample" % (mode, tag, path)
                    )
                frames.append(frame)
                source_tables.append(path)
                samples_in.append(sample)
            # Hierarchical/common: all samples of one tier. Specific: one tag, never
            # mixed with a different sample-specific tag.
            full = pd.concat(frames, ignore_index=True)
            print(
                "%s/%s: concatenated %d sample table(s) -> %d rows (%s)"
                % (mode, tag, len(frames), len(full), ",".join(samples_in))
            )
            numeric = write_dataset(
                mode,
                tag,
                tag,
                samples_in,
                source_tables,
                full,
                int(sequence_length),
                manifest,
                args,
                omics_types,
                mode_dir,
                reference_numeric,
            )
            if reference_numeric is None:
                reference_numeric = numeric
            dataset_ids.append(tag)
        save_json(
            {
                "mode": mode,
                "datasets": dataset_ids,
                "features_spec": args.features,
                **settings.metadata(),
                "numeric_cols": reference_numeric or [],
            },
            os.path.join(mode_dir, "datasets.json"),
        )


def prepare_species(entries, species, omics, root, settings, mode):
    frames = {"train": [], "test": []}
    feature_columns = None
    sequence_length = None
    for entry in entries:
        item = species[entry["species"]]
        for sample in item.samples:
            name = f"step4_master_step2_tier_{TIER}_balanced_{sample}"
            base = feature_dir(root, entry) / "hierarchical"
            source = base / f"{name}.csv"
            info = load_json(str(base / f"{name}.meta.json"))
            require_sequence_policy(info, source, "Step4")
            columns = sum(
                (
                    info[key]
                    for key in ("omics_columns", "kmer_columns", "geometry_columns", "sequence_columns")
                ),
                [],
            )
            if feature_columns is not None and (
                columns != feature_columns or info["sequence_length"] != sequence_length
            ):
                raise ValueError(f"Incompatible feature layout: {source}")
            feature_columns, sequence_length = columns, info["sequence_length"]
            metadata = ["label", "sample", "chrom1", "mid1", "chrom2", "mid2", "s1", "e1", "s2", "e2"]
            frame = pd.read_csv(source, usecols=metadata + columns, dtype=CHROM_TYPES)
            if len(frame) != entry["positive_loops"] + entry["negative_loops"]:
                raise ValueError(f"Unexpected number of feature rows: {source}")
            frame["sample"] = f"{item.name}:{sample}"
            frame["species"] = item.name
            frame["assembly_id"] = item.assembly
            frame["cv_group"] = f"{item.name}:{item.assembly}:" + frame["chrom1"]
            frames[entry["role"]].append(frame)
    train, test = (pd.concat(frames[role], ignore_index=True) for role in ("train", "test"))
    if mode == "chromosome" and set(train["cv_group"]) & set(test["cv_group"]):
        raise ValueError("A reference chromosome appears in both chromosome-mode splits")
    if mode == "holdout_species" and set(train["species"]) & set(test["species"]):
        raise ValueError("A species appears in both species-mode splits")
    spec = settings.get("features", "all_omics,all_kmer,gc,log_dist")
    numeric, seq = expand_feature_spec(train, spec, omics)
    if not numeric:
        raise ValueError("The existing Step6 models require numeric features")
    scaler = StandardScaler().fit(train[numeric])
    for table in (train, test):
        table[numeric] = scaler.transform(table[numeric])
    data_dir = root / "step5_ready"
    target = data_dir / "multi_species"
    target.mkdir(parents=True, exist_ok=True)
    train.to_csv(target / "train_dev.csv", index=False)
    test.to_csv(target / "test.csv", index=False)
    sample_counts = {}
    for role, table in (("train", train), ("test", test)):
        sample_counts[role] = table["species"].value_counts().to_dict()
    meta = {
        "dataset_id": DATASET,
        "tier_tag": TIER,
        "mode": "hierarchical",
        "split_mode": mode,
        "samples": sorted(set(train["sample"]) | set(test["sample"])),
        "train_species": sorted(train["species"].unique()),
        "test_species": sorted(test["species"].unique()),
        "numeric_cols": numeric,
        "sequence_cols": seq,
        "sequence_length": sequence_length,
        "features_spec": spec,
        "has_seq": bool(seq),
        "rows_by_species": sample_counts,
    }
    if settings.get("site_control"):
        meta["sequence_policy"] = SEQUENCE_POLICY
    joblib.dump({**meta, "scaler": scaler}, target / "scaler_meta.pkl")
    save_json(meta, str(target / "meta.json"))
    save_json({"datasets": [DATASET]}, str(data_dir / "datasets.json"))
    print(
        f"[Step5] {len(train)} training rows and {len(test)} test rows; {len(numeric)} numeric features",
        flush=True,
    )


def run(args):
    if args.multi:
        species, _, omics = references(args)
        return prepare_species(
            read_entries(args),
            species,
            omics,
            Path(args.output_root),
            args.multi.get("settings", {}),
            args.split,
        )
    return prepare_single(args)
