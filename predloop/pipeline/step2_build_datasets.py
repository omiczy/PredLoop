"""Construct reference-native positives, controls and balanced tables."""

from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from predloop.pipeline.cli import run_one

    raise SystemExit(run_one(2))

import os
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pysam

from predloop.sampling.gatc import ChromSeqIndex, annotate_and_filter_positives
from predloop.sampling.matching import MIN_CHROMOSOME_LENGTH, build_blacklist, gc_for
from predloop.sampling.negative import generate_negatives, site_matched_negatives
from predloop.sampling.positive import add_coords, deduplicate
from predloop.sampling.species import TIER, manifest, read_loops, references
from predloop.sampling.split import choose_chromosome_split
from predloop.sampling.structure import GroupAnnotations, group_mask
from predloop.utils.common import read_fai, save_json, seed_everything
from predloop.utils.context import settings


def write_pairs(pos, name, cfg, subdir):
    if pos.empty:
        raise RuntimeError("%s: no positive loops remain for this tier" % name)
    if settings.gatc:
        seq_idx = cfg.sequence_index
        pos = annotate_and_filter_positives(pos, seq_idx, cfg)
        if pos.empty:
            raise RuntimeError(
                "%s: no positive loops remain after min_gatc=%d filtering" % (name, cfg.min_gatc)
            )
        pos, neg, omitted = site_matched_negatives(pos, cfg.chrom_sizes, seq_idx, cfg.blacklist, cfg)
    else:
        pos = pos.copy()
        with pysam.FastaFile(cfg.fa_file) as fa:
            pos["gc1"] = [gc_for(fa, r.chrom1, int(r.mid1), cfg.window_size) for r in pos.itertuples()]
            pos["gc2"] = [gc_for(fa, r.chrom2, int(r.mid2), cfg.window_size) for r in pos.itertuples()]
        neg = generate_negatives(pos, cfg.chrom_sizes, cfg.fa_file, cfg.blacklist, cfg)
    pos["label"], neg["label"] = 1, 0
    # mean_pet stays undefined (NaN) for negatives on purpose: it is metadata that
    # defines the positives and must never reach a feature matrix.
    all_df = pd.concat([pos, neg], ignore_index=True, sort=False)
    all_df["s1"] = all_df["mid1"] - cfg.window_size // 2
    all_df["e1"] = all_df["mid1"] + cfg.window_size // 2
    all_df["s2"] = all_df["mid2"] - cfg.window_size // 2
    all_df["e2"] = all_df["mid2"] + cfg.window_size // 2
    out = os.path.join(cfg.out_dir, subdir, name + "_balanced.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if settings.gatc:
        audit = os.path.join(cfg.out_dir, subdir, name + "_unmatched_positives.csv")
        omitted.to_csv(audit, index=False)
        print(f"{name}: {len(omitted)} unmatched positives -> {audit}")
    all_df.to_csv(out, index=False)
    print(f"{name}: positives={len(pos)}, negatives={len(neg)} -> {out}", flush=True)
    return len(pos), len(neg)


def save_dataset(pos, name, cfg, subdir):
    if not settings.group:
        return write_pairs(pos, name, cfg, subdir)
    for sample in (x.strip() for x in cfg.samples.split(",")):
        options = Namespace(**vars(cfg))
        options.grids = cfg.annotations.for_sample(sample)
        options.out_dir = str(Path(cfg.out_dir) / sample)
        keep = group_mask(pos, options.grids, settings.group)
        try:
            write_pairs(pos.loc[keep].copy(), name, options, subdir)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"{settings.group}/{sample}/{name}: {exc}") from exc


def build_single(cfg):
    seed_everything(cfg.seed)
    if cfg.negative_multiplier < 1:
        raise SystemExit("--negative_multiplier must be at least 1")
    cfg.chrom_sizes = read_fai(cfg.fai_file, min_length=MIN_CHROMOSOME_LENGTH)
    if settings.gatc:
        cfg.sequence_index = ChromSeqIndex(cfg.fa_file, cfg.chrom_sizes)
    if settings.group:
        cfg.annotations = GroupAnnotations(cfg.annotation_yaml, read_fai(cfg.fai_file))
    samples = [x.strip() for x in cfg.samples.split(",") if x.strip()]
    tiers = {
        x.split(":")[0].strip(): int(x.split(":")[1]) for x in cfg.tier_configs.split(",") if x.strip()
    }
    raw = add_coords(pd.read_csv(cfg.loop_file, sep="\t"))
    for sample in samples:
        if f"{sample}_state" not in raw:
            raise SystemExit("Loop file has no %s_state column" % sample)
        raw[f"{sample}_state"] = raw[f"{sample}_state"].astype(str).str.upper()
        if f"{sample}_PET" in raw.columns:
            raw[f"{sample}_PET"] = pd.to_numeric(raw[f"{sample}_PET"], errors="coerce").fillna(0.0)
        else:
            raw[f"{sample}_PET"] = 0.0
    raw["mean_pet"] = raw[[f"{sample}_PET" for sample in samples]].mean(axis=1)
    # The blacklist uses every raw anchor, including trans loops dropped below.
    cfg.blacklist = build_blacklist(raw)

    usable = raw["cis"].eq(1)
    available = raw["chrom1"].isin(cfg.chrom_sizes) & raw["chrom2"].isin(cfg.chrom_sizes)
    if int((~usable).sum()):
        print("Excluding %d trans loops for the cis-only negative-control design" % int((~usable).sum()))
    if int((usable & ~available).sum()):
        print(
            "Excluding %d cis loops on chromosomes shorter than %d bp (Step5 would drop them anyway)"
            % (int((usable & ~available).sum()), MIN_CHROMOSOME_LENGTH)
        )
    df = raw[usable & available].copy()
    if df.empty:
        raise SystemExit("No cis loops remain on the retained chromosomes")

    state_columns = [f"{sample}_state" for sample in samples]
    if cfg.mode in ("all", "hierarchical"):
        for tier, support in tiers.items():
            pos = df[df[state_columns].eq("YES").sum(axis=1) >= support].copy()
            save_dataset(deduplicate(pos, cfg.dedup_distance), "step2_tier_" + tier, cfg, "hierarchical")
    if cfg.mode in ("all", "common"):
        pos = df[df[state_columns].eq("YES").all(axis=1)].copy()
        save_dataset(deduplicate(pos, cfg.dedup_distance), "common_core_all_samples", cfg, "common")
    if cfg.mode in ("all", "specific"):
        for sample in samples:
            pos = df[df[f"{sample}_state"].eq("YES")].copy()
            save_dataset(deduplicate(pos, cfg.dedup_distance), sample + "_specific", cfg, "specific")


def build_species(config, species, selected, root, mode):
    settings = config.get("settings", {})
    fraction = config["split"].get("test_fraction", 0.15)
    split_seed = config["split"].get("seed", 42)
    loop_seed = settings.get("loop_sample_seed", 42)
    dedup_distance = settings.get("dedup_distance", 1500)
    entries = []
    for name, roles in selected.items():
        item = species[name]
        raw, positives, sizes = read_loops(item)
        positive = deduplicate(positives, dedup_distance)
        if positive.empty:
            raise ValueError(
                f"{name}: no eligible cis positives after applying min_support={item.min_support}"
            )
        observed_sizes = {chrom: sizes[chrom] for chrom in positive["chrom1"].unique()}
        if mode == "chromosome":
            if len(observed_sizes) < 2:
                raise ValueError(
                    f"{name}: chromosome mode requires eligible loops on at least two chromosomes"
                )
            train, test = choose_chromosome_split(observed_sizes, fraction, split_seed)
            chroms_by_role = {"train": train, "test": test}
        else:
            chroms_by_role = {roles[0]: sorted(observed_sizes)}
        blacklist = build_blacklist(raw)
        for role in roles:
            chroms = chroms_by_role[role]
            eligible = positive.loc[positive["chrom1"].isin(chroms)]
            cap = item.train_loops if role == "train" else item.test_loops
            selected_pos = eligible
            if cap is not None and len(eligible) > cap:
                selected_pos = eligible.sample(n=cap, random_state=loop_seed).sort_index()
            print(
                f"[Step2] {name}/{role}: selected {len(selected_pos)}/{len(eligible)} positive "
                f"loop(s), configured cap={cap}",
                flush=True,
            )
            out = root / "step2_datasets" / name / role
            options = SimpleNamespace(
                out_dir=str(out),
                fa_file=str(item.fasta),
                window_size=settings.get("window_size", 3000),
                dedup_distance=dedup_distance,
                chrom_sizes={chrom: sizes[chrom] for chrom in chroms},
                blacklist=blacklist,
                negative_multiplier=settings.get("negative_multiplier", 1),
                negative_oversample=settings.get("negative_oversample", 4),
                seed=settings.get("negative_seed", 42),
            )
            try:
                if settings.get("site_control"):
                    options.min_gatc = settings["site_control"]["min_gatc"]
                    options.no_match_gatc = settings["site_control"]["no_match_gatc"]
                    options.sequence_index = ChromSeqIndex(options.fa_file, options.chrom_sizes)
                n_pos, n_neg = save_dataset(selected_pos, f"step2_tier_{TIER}", options, "hierarchical")
            except RuntimeError as exc:
                raise RuntimeError(f"{name}/{role}: {exc}") from exc
            entries.append(
                {
                    "species": name,
                    "assembly_id": item.assembly,
                    "role": role,
                    "chromosomes": chroms,
                    "eligible_positive_loops": len(eligible),
                    "positive_loops": n_pos,
                    "negative_loops": n_neg,
                    "loop_cap": cap,
                    "step2_dir": str(out),
                }
            )
    return entries


def run(args):
    if not args.multi:
        return build_single(args)
    species, selected, _ = references(args, check_inputs=True)
    entries = build_species(args.multi, species, selected, Path(args.output_root), args.split)
    save_json(dict(manifest(args), entries=entries), str(Path(args.out_dir) / "split_manifest.json"))
