"""Resolve a named experiment or CLI inputs into a single task plan."""

import argparse
import csv
import re
from pathlib import Path

import yaml

from predloop.utils.validation import check, valid_ids, validate_keys

DEFAULT_OMICS = "ATAC,CG,CHG,CHH,H3K4me3,H3K27me3"
DEFAULT_TIERS = "1_Common_Core:4,2_Conserved_High:3,3_Responsive_Mid:2,4_Individual_All:1"
DEFAULT_MODELS = "xgboost,lightgbm,randomforest,mlp,transformer,hybrid_cnn"
DEFAULT_FEATURES = "all_omics,all_kmer,gc,log_dist"


GROUPS = ("A_A", "B_B", "inTAD", "outTAD")
TASKS = ("standard", "structure", "multi_species")
SPLITS = ("chromosome", "holdout_species")
MODELS = {"xgboost", "lightgbm", "randomforest", "catboost", "mlp", "transformer", "hybrid_cnn"}


def path(value, base=Path.cwd()):
    return str((base / Path(value).expanduser()).resolve())


def read_yaml(filename):
    try:
        doc = yaml.safe_load(Path(filename).read_text(encoding="utf8"))
    except yaml.YAMLError as e:
        raise ValueError(f"{filename}: {e}") from e
    if not isinstance(doc, dict):
        raise ValueError(f"Expected YAML mapping in {filename}")
    return doc


def csv_list(values):
    return ",".join(map(str, values)) if isinstance(values, (tuple, list)) else str(values)


def tokens(value):
    return [x.strip() for x in csv_list(value).split(",") if x.strip()]


def parser():
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="PredLoop  |  run, check, plan, resume, analyze, plot, compare",
        epilog="Example: python run_pipeline.py plan -c examples/project.yaml --TASK structure --GROUP A_A,B_B",
    )
    g = p.add_argument_group("PredLoop")
    g.add_argument("--TASK", "--task", choices=TASKS, dest="task")
    g.add_argument("--GROUP", "--group", dest="group", help="all or A_A,B_B,inTAD,outTAD")
    g.add_argument("--SPLIT", "--split", choices=SPLITS, dest="split")
    g.add_argument(
        "--GATC",
        "--gatc",
        choices=["YES", "NO"],
        dest="sites",
        type=str.upper,
        help="Default YES when the project uses k-mers",
    )
    g.add_argument(
        "--GTAC",
        choices=["YES", "NO"],
        dest="alias",
        type=str.upper,
        help="Alias for --GATC",
    )
    g.add_argument("--config", "-c", help="Project YAML")
    g.add_argument("--experiment", "-e")
    g.add_argument("--matched", action="store_true", help="Evaluate paired controls at Step6")
    g.add_argument("--annotation_yaml")
    g.add_argument("--match_attempts", type=int, default=512)
    g.add_argument("--files", "--check-inputs", action="store_true")
    g.add_argument("--plot-as-you-go", action="store_true")
    p.add_argument(
        "--bw_DIR",
        dest="bw_dir",
        required=False,
        metavar="DIR",
        help="Directory of raw bigWig replicates named SAMPLE_R1.OMICS.bw, SAMPLE_R2.OMICS.bw, etc. Optional for plot-only runs.",
    )
    p.add_argument(
        "--merged_bw_dir",
        default=None,
        metavar="DIR",
        help="Directory for merged tracks written by Step 1 and read by Steps 3 and 4 (default --output_root/step1_merged).",
    )
    p.add_argument(
        "--loop",
        required=False,
        metavar="FILE",
        help="Tab-delimited loop file with coordinates for both anchors and per-sample state and PET columns.",
    )
    p.add_argument(
        "--Fa",
        dest="fa",
        required=False,
        metavar="FILE",
        help="Reference FASTA file. Optional for plot-only runs.",
    )
    p.add_argument(
        "--Fai",
        dest="fai",
        required=False,
        metavar="FILE",
        help="FASTA index (default <FASTA>.fai). Optional for plot-only runs.",
    )
    p.add_argument(
        "--Sample",
        dest="samples",
        required=False,
        metavar="LIST",
        help="Comma-separated sample names matching the bigWig prefixes, e.g. S1,S2. Optional for plot-only runs.",
    )
    p.add_argument(
        "--OMICS_TYPES",
        dest="omics_types",
        default=DEFAULT_OMICS,
        metavar="LIST",
        help=f"Comma-separated omics types (default {DEFAULT_OMICS}).",
    )
    p.add_argument(
        "--bw_suffix",
        default=".10bp.bw",
        help="Suffix of the bigWig files used by Steps 3 and 4 (default .10bp.bw).",
    )
    p.add_argument(
        "--yaml",
        dest="yaml_path",
        default=None,
        metavar="FILE",
        help="Hyperparameter YAML file (default predloop/config/hyperparameters.yaml).",
    )
    p.add_argument(
        "--TIER_CONFIGS",
        dest="tier_configs",
        default=DEFAULT_TIERS,
        metavar="LIST",
        help=f"Comma-separated tier:min_support pairs (default {DEFAULT_TIERS}). In hierarchical mode, Steps 6 through 8 process only the listed tiers.",
    )
    p.add_argument(
        "--MODE",
        dest="mode",
        default="hierarchical",
        choices=["all", "hierarchical", "common", "specific"],
        help="Positive-label mode for single-reference tasks (default hierarchical).",
    )
    p.add_argument("--CPUS", dest="cpus", type=int, default=4, help="Number of CPU threads (default 4).")
    p.add_argument(
        "--MODELS",
        dest="models",
        default=DEFAULT_MODELS,
        metavar="LIST",
        help=f"Comma-separated model names (default {DEFAULT_MODELS}).",
    )
    p.add_argument(
        "--features",
        default=DEFAULT_FEATURES,
        metavar="LIST",
        help=(
            "Features to include (default %(default)s). Options include all_omics, individual omics types, all_kmer, 2mer through 6mer, seq, "
            "gc, gc1, gc2, log_dist and cis. The model excludes PET, mean_pet, coordinates and raw dist."
        ),
    )
    p.add_argument(
        "--ablation_yaml",
        default=None,
        metavar="FILE",
        help="YAML file defining the ablation layers. Required for Step 8.",
    )

    p.add_argument(
        "-o",
        "--out",
        "--output_root",
        "--output_dir",
        dest="output_root",
        default="pipeline_output",
        metavar="DIR",
        help="Root directory for intermediate files and reports (default pipeline_output).",
    )
    p.add_argument(
        "--bin_size",
        type=int,
        default=10,
        help="Step 1 bin width in base pairs for merging tracks (default 10).",
    )
    p.add_argument(
        "--min_valid_reps",
        type=int,
        default=1,
        help="Minimum number of replicates covering each bin in Step 1 (default 1).",
    )
    p.add_argument(
        "--sparse_threshold",
        type=float,
        default=1e-6,
        help="Step 1 threshold for the absolute signal value (default 1e-6).",
    )
    p.add_argument(
        "--chunk_size",
        type=int,
        default=1_000_000,
        help="Number of rows to read per chunk in Step 1 (default 1000000).",
    )
    p.add_argument(
        "--window_size",
        type=int,
        default=3000,
        help="Step 2 sequence window size per anchor in base pairs (default 3000).",
    )
    p.add_argument(
        "--dedup_distance",
        type=int,
        default=1500,
        help="Step 2 distance in base pairs for deduplicating loops and negative pairs (default 1500).",
    )
    p.add_argument(
        "--negative_multiplier",
        type=int,
        default=1,
        help="Target number of negative pairs per positive pair in Step 2 (default 1).",
    )
    p.add_argument(
        "--negative_oversample",
        type=int,
        default=4,
        help="Candidate oversampling factor per joint bin in Step 2 (default 4).",
    )
    p.add_argument(
        "--min_gatc",
        type=int,
        default=2,
        help="Minimum number of complete GATC sites per anchor for positive and negative pairs in Step 2 (default 2). Set to 0 to disable the count filter.",
    )
    p.add_argument(
        "--no_match_gatc",
        action="store_true",
        help="Skip joint GATC bin matching in Step 2 while retaining the --min_gatc filter.",
    )
    p.add_argument(
        "--step2_seed",
        type=int,
        default=42,
        help="Random seed for negative sampling in Step 2 (default 42).",
    )
    p.add_argument(
        "--test_fraction",
        type=float,
        default=0.15,
        help="Fraction of chromosomes to hold out for independent testing (default 0.15).",
    )
    p.add_argument(
        "--split_seed", type=int, default=42, help="Random seed for chromosome splitting (default 42)."
    )
    p.add_argument(
        "--write_train_alias",
        action="store_true",
        help="Also write train.csv in Step 5 (disabled by default).",
    )
    p.add_argument(
        "--k_sizes",
        default="3",
        help="Comma-separated k-mer lengths in Step 4 (default 3). With GATC control, Steps 4 and 8 skip overlapping k-mer windows and compute GC from the original sequence.",
    )
    p.add_argument(
        "--radius",
        type=int,
        default=1500,
        help="Step 4 signal extraction radius in base pairs (default 1500). The sequence length is twice the radius.",
    )
    p.add_argument(
        "--batch_rows", type=int, default=128, help="Rows per parallel batch in Step 4 (default 128)."
    )

    p.add_argument(
        "--seeds",
        default="42,1024,2023,8888,2024",
        help="Comma-separated training seeds for Step 6 (default 42,1024,2023,8888,2024).",
    )
    p.add_argument("--cv", type=int, default=5, help="Number of GroupKFold splits in Step 6 (default 5).")
    p.add_argument(
        "--inner_cv",
        type=int,
        default=5,
        help="Number of inner folds for neural network early stopping in Step 6 (default 5).",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Epochs without improvement before early stopping in Step 6 (default 5).",
    )
    p.add_argument(
        "--n_iter",
        type=int,
        default=None,
        help="Random search iterations for tree models (defaults to 20 in Step 6 and 12 in Step 8).",
    )
    p.add_argument(
        "--torch_trials",
        type=int,
        default=12,
        help="Random search trials for MLP, Transformer and Hybrid CNN models (default 12).",
    )
    p.add_argument(
        "--bootstrap", type=int, default=1000, help="Number of bootstrap resamples (default 1000)."
    )
    p.add_argument(
        "--permutations",
        type=int,
        default=100,
        help="Number of negative-control permutations (default 100).",
    )
    p.add_argument(
        "--predict_batch",
        type=int,
        default=512,
        help="Neural network inference batch size in Steps 6 and 7 (default 512).",
    )
    p.add_argument(
        "--allow_partial_seeds",
        action="store_true",
        help="Allow Step 6 to succeed when some seeds fail. By default, any seed failure returns a nonzero status.",
    )
    p.add_argument(
        "--learning_curve_fractions",
        default="0.2,0.4,0.6,0.8,1.0",
        help="Fractions of train_dev used for learning curves (default 0.2,0.4,0.6,0.8,1.0).",
    )
    p.add_argument(
        "--learning_curve_models",
        default="",
        help="Comma-separated models for learning curves (defaults to --MODELS).",
    )
    p.add_argument(
        "--interpret_seed",
        type=int,
        default=42,
        help="Random seed for permutation importance in Step 7 (default 42).",
    )
    p.add_argument(
        "--top_features",
        type=int,
        default=30,
        help="Maximum number of individual features to permute for each neural network in Step 7 (default 30).",
    )
    p.add_argument(
        "--shap_samples",
        type=int,
        default=640,
        help="Maximum number of independent test rows to explain per model in Step 7.",
    )
    p.add_argument(
        "--shap_background",
        type=int,
        default=8,
        help="Maximum number of training rows for the SHAP background in Step 7.",
    )
    p.add_argument(
        "--shap_rounds",
        type=int,
        default=3,
        help="Forward and reverse permutation rounds for neural network SHAP in Step 7.",
    )
    p.add_argument(
        "--step8_seed", type=int, default=42, help="Random seed for ablation in Step 8 (default 42)."
    )

    p.add_argument(
        "--search_verbose",
        type=int,
        default=3,
        help="Random search verbosity in Steps 6 and 8. Values of 3 or higher print parameters and scores for each fold (default 3).",
    )
    p.add_argument(
        "--epoch_log_every",
        type=int,
        default=0,
        help="Log neural network training every N epochs in Step 6. The default of 0 prints only fold summaries.",
    )

    p.add_argument(
        "--start-step",
        type=int,
        choices=range(1, 9),
        default=1,
        help="First step to run, inclusive (default 1).",
    )
    p.add_argument(
        "--stop-step",
        type=int,
        choices=range(1, 9),
        default=8,
        help="Last step to run, inclusive (default 8 when all analyses are enabled).",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print the execution plan without running any steps."
    )
    p.add_argument(
        "--plt",
        default="BOTH",
        metavar="BOTH|YES|NO",
        help="BOTH runs the analysis and generates plots (default). NO runs the analysis only. YES rebuilds plots from saved CSV and NPZ files.",
    )
    return p


def options(argv):
    aliases = {
        "--out": "--output_root",
        "-o": "--output_root",
        "--output-root": "--output_root",
        "--cpus": "--CPUS",
        "--model": "--MODELS",
        "--plot-only": "--plt=YES",
    }
    args = []
    for i, v in enumerate(argv):
        flag, eq, value = v.partition("=")
        if flag == "--mode":
            following = value if eq else (argv[i + 1] if i + 1 < len(argv) else "")
            flag = "--SPLIT" if following in SPLITS else "--MODE"
        args.append(aliases.get(flag, flag) + eq + value)
    p = parser()
    a = p.parse_args(args)
    explicit = {act.dest for act in p._actions for x in args if x.split("=")[0] in act.option_strings}
    check(not (a.alias and a.sites and a.alias != a.sites), "--GTAC and --GATC disagree")
    if a.alias:
        explicit.add("sites")
        a.sites = a.alias
    return a, explicit


def load_sheet(project, base):
    with Path(path(project["samples"], base)).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    seen = set()
    for r in rows:
        ident = r["reference_id"], r["track_sample"]
        check(
            ident not in seen and ident[0] in project["references"],
            f"Duplicate or unknown track {ident}",
        )
        seen.add(ident)
        valid_ids([ident[1]], "track_sample")
        for field in ("merged_bw_dir", "raw_bw_dir", "compartment_tsv", "tad_tsv"):
            r[field] = path(r[field], base) if r.get(field) not in ("-", None, "") else None
        check(bool(r["merged_bw_dir"]) != bool(r["raw_bw_dir"]), f"{ident} needs one bigWig source")
    return rows


def select(a, project):
    exps = project["experiments"]
    if not a.experiment:
        task = a.task or "standard"
        names = [
            n
            for n, x in exps.items()
            if x["task"] == task
            and (
                task != "multi_species"
                or x.get("split", {}).get("method", "chromosome") == (a.split or "chromosome")
            )
        ]
        check(len(names) == 1, f"Use -e to select an experiment. Candidates: {names}")
        a.experiment = names[0]
    e = exps[a.experiment]
    split = e.get("split", {}).get("method", "chromosome")
    check(
        a.task in (None, e["task"]) and a.split in (None, split),
        "Experiment conflicts with --TASK or --SPLIT",
    )
    a.task, a.split = e["task"], split
    return e


def resolve(a, explicit):
    base = Path.cwd()
    doc = {}
    a.annotations = None
    a.multi = None
    a.raw_dirs = {}
    a.track_dirs = {}
    a.ablation_models = None
    a.analyses = []
    a.plt = a.plt.upper()
    a.output_root = path(a.output_root)
    if a.config:
        a.config = path(a.config)
        base = Path(a.config).parent
        doc = read_yaml(a.config)
        check(bool(doc), "Empty project")

    def set_default(field, value):
        if field not in explicit and value is not None:
            setattr(a, field, value)

    if doc and "schema_version" in doc:
        check(doc["schema_version"] == 2, "Expected schema_version: 2")
        validate_keys(doc)
        e = select(a, doc)
        refs = e["references"]
        valid_ids(refs, "references")
        multi = a.task == "multi_species"
        check((len(refs) >= 2 if multi else len(refs) == 1), "Wrong reference count for this task")
        rows = load_sheet(doc, base)
        feature, samp, train = doc["features"], doc["sampling"], doc["training"]
        split = e.get("split", {})
        check(samp.get("blacklist_bp", 10000) == 10000, "blacklist radius is 10000 bp")
        sampling_order = "by_split" if multi else "pooled_then_split"
        check(
            e.get("sampling_order", sampling_order) == sampling_order,
            f"{a.task} preserves sampling_order: {sampling_order}",
        )
        check(multi or e.get("weighting", "none") == "none", "Only multi_species supports equal_species")
        threshold = "oof_species_macro" if multi else "fixed_0.5"
        check(e.get("threshold", threshold) == threshold, f"threshold must be {threshold}")
        check(type(feature["window_bp"]) is int and feature["window_bp"] % 2 == 0, "window_bp must be even")
        for field, value in dict(
            omics_types=csv_list(doc["omics"]),
            features=csv_list(feature["include"]),
            k_sizes=csv_list(feature.get("k_sizes", [3])),
            window_size=feature["window_bp"],
            radius=feature["window_bp"] // 2,
            dedup_distance=samp["dedup_bp"],
            negative_multiplier=samp["negative_multiplier"],
            negative_oversample=samp["oversample"],
            step2_seed=samp["seed"],
            test_fraction=split.get("test_fraction"),
            split_seed=split.get("seed"),
            seeds=csv_list(train["seeds"]),
            cv=train["cv"],
            inner_cv=train["inner_cv"],
            bootstrap=train["bootstrap"],
            permutations=train["permutations"],
            models=csv_list(e["models"]),
            sites=e.get("gatc"),
            min_gatc=e.get("min_gatc"),
        ).items():
            set_default(field, value)
        if train.get("hyperparameters"):
            set_default("yaml_path", path(train["hyperparameters"], base))
        a.analyses = list(e["analyses"])
        check(set(a.analyses) <= {"matched", "explain", "ablate"}, "Unknown analysis")
        analysis = doc.get("analysis", {})
        if "ablate" in a.analyses:
            recipe = analysis["ablate"]
            set_default("ablation_yaml", path(recipe["file"], base))
            a.ablation_models = csv_list(recipe["models"])
        if "explain" in a.analyses:
            explain = analysis.get("explain", {})
            if not multi:
                set_default("shap_samples", explain.get("test_rows"))
                set_default("shap_background", explain.get("background_rows"))
            check(explain.get("repeats", 10) == 10, "The permutation worker uses 10 repeats")
        if "matched" in a.analyses or a.matched:
            a.matched = True
            matched = analysis.get("matched", {})
            check(
                tuple(matched.get("groups", GROUPS)) == GROUPS,
                "matched requires the four groups",
            )
            set_default("match_attempts", matched.get("attempts_per_pair"))
        a.shortfall = e.get("shortfall")
        if multi:
            check(not {"labels", "groups"} & e.keys(), "Multi-species uses per_reference only")
            check(set(e["per_reference"]) == set(refs), "per_reference keys must equal selected references")
            sp = {}
            for key in refs:
                ref = doc["references"][key]
                name = ref["species_id"]
                check(name not in sp, "multi-species method requires one assembly per species")
                data = [r for r in rows if r["reference_id"] == key]
                check(data and all(r["merged_bw_dir"] for r in data), f"{key} requires merged bigWigs")
                sp[name] = dict(
                    assembly_id=ref["assembly_id"],
                    fasta=path(ref["fasta"], base),
                    fai=path(ref.get("fai", ref["fasta"] + ".fai"), base),
                    loop_file=path(ref["loops"], base),
                    samples={r["track_sample"]: r["merged_bw_dir"] for r in data},
                    loop_samples=ref["loop_samples"],
                    **e["per_reference"][key],
                )
            split_cfg = dict(test_fraction=a.test_fraction, seed=a.split_seed)
            if a.split == "holdout_species":
                split_cfg["holdout_species"] = dict(
                    train=split["train_species"], test=split["test_species"]
                )
                check(
                    set(split["train_species"] + split["test_species"]) == set(sp),
                    "Species split is incomplete",
                )
            a.multi = dict(
                species=sp, split=split_cfg, settings=dict(training_weight=e.get("weighting", "none"))
            )
        else:
            check("per_reference" not in e, "per_reference is only for multi_species")
            check("groups" not in e or a.task == "structure", "groups requires structure")
            check(a.split == "chromosome", "Single-reference tasks always split by chromosome")
            labels = e.get("labels", {})
            check(
                not (labels.get("mode") in ("common", "specific") and "tiers" in labels),
                "Remove labels.tiers for common or specific in project YAML",
            )
            set_default("mode", labels.get("mode"))
            if labels.get("tiers") and a.mode in ("hierarchical", "all"):
                set_default("tier_configs", csv_list([f"{k}:{v}" for k, v in labels["tiers"].items()]))
            if a.task == "structure":
                set_default("group", csv_list(e.get("groups", "all")))
            ref = doc["references"][refs[0]]
            data = {r["track_sample"]: r for r in rows if r["reference_id"] == refs[0]}
            check(
                set(data) == set(ref["loop_samples"]),
                "single-reference methods require matching track/state prefixes",
            )
            set_default("samples", csv_list(ref["loop_samples"]))
            set_default("loop", path(ref["loops"], base))
            set_default("fa", path(ref["fasta"], base))
            set_default("fai", path(ref.get("fai", ref["fasta"] + ".fai"), base))
            chosen = tokens(a.samples)
            check(set(chosen) <= set(data), "--Sample has undefined track prefixes")
            a.track_dirs = {s: data[s]["merged_bw_dir"] for s in chosen if data[s]["merged_bw_dir"]}
            a.raw_dirs = {s: data[s]["raw_bw_dir"] for s in chosen if data[s]["raw_bw_dir"]}
            if a.raw_dirs:
                check(
                    len(set(a.raw_dirs.values())) == 1 and not a.track_dirs,
                    "Step1 requires one shared raw directory",
                )
                set_default("bw_dir", next(iter(a.raw_dirs.values())))
            if a.matched or a.task == "structure":
                files = {}
                for s in chosen:
                    if a.matched:
                        check(
                            data[s].get("observed_loop_sample") == s,
                            f"{s}: matched requires the state mapping",
                        )
                    files[s] = dict(compartment=data[s]["compartment_tsv"], tad=data[s]["tad_tsv"])
                if not a.annotation_yaml:
                    a.annotations = dict(annotation_root=".", files=files, samples={s: s for s in chosen})
                    a.annotation_yaml = str(Path(a.output_root) / "config/annotations.yaml")
    elif doc:
        check("species" in doc and not a.experiment, "Expected project v2 or multi-species YAML")
        check(a.task in (None, "multi_species"), "species YAML requires --TASK multi_species")
        a.task = "multi_species"
        a.multi = doc
        settings = doc.get("settings", {})
        set_default("omics_types", csv_list(doc["omics"]))
        set_default("models", settings.get("model", "lightgbm"))
        set_default("features", settings.get("features"))
        set_default("k_sizes", csv_list(settings.get("k_sizes", [3])))
        if doc.get("ablation_yaml"):
            set_default("ablation_yaml", path(doc["ablation_yaml"], base))
        a.analyses = ["explain"] + (["ablate"] if a.ablation_yaml else [])
        a.ablation_models = settings.get("ablation_estimator", "xgboost")
    else:
        check(not a.experiment, "-e requires a project")
        a.task = a.task or "standard"
        a.analyses = ["explain"] + (["ablate"] if a.ablation_yaml else [])
    a.config_base = str(base)
    a.split = a.split or "chromosome"
    a.ablation_models = a.ablation_models or a.models
    for field in (
        "loop",
        "fa",
        "fai",
        "yaml_path",
        "annotation_yaml",
        "ablation_yaml",
        "bw_dir",
        "merged_bw_dir",
    ):
        if getattr(a, field):
            setattr(a, field, path(getattr(a, field)))
    finalize(a, explicit)
    if a.multi:
        prepare_multi(a, explicit, "schema_version" in doc)
    return a


def has_kmer(a):
    def is_token(s):
        return s.lower() == "all_kmer" or bool(re.fullmatch(r"\d+-?k?mer", s.lower()))

    primary = any(is_token(t) for t in tokens(a.features))
    extra = False
    if "ablate" in a.analyses and a.ablation_yaml:
        recipe = read_yaml(a.ablation_yaml)
        seen = []
        aliases = recipe.get("aliases", {}) or {}
        check(isinstance(recipe["layers"], list) and recipe["layers"], "Empty ablation recipe")
        for layer in recipe["layers"]:
            check(
                layer["name"] not in seen and isinstance(layer["features"], list) and layer["features"],
                "Invalid or repeated ablation layer",
            )
            seen.append(layer["name"])
            for value in layer["features"]:
                for token in aliases.get(value, [value]):
                    if is_token(token):
                        extra = True
        a.layers = len(seen)
    return primary or extra


def finalize(a, explicit):
    multi = a.task == "multi_species"
    check(
        a.task in TASKS and a.split in SPLITS and a.plt in ("YES", "NO", "BOTH"),
        "Invalid task, split or plot mode",
    )
    check(a.task == "structure" or a.group is None, "--GROUP requires --TASK structure")
    check(
        not multi or not ({"mode", "tier_configs", "group", "annotation_yaml"} & explicit),
        "--MODE, --TIER_CONFIGS, --GROUP and annotations are for single references",
    )
    check(not multi or a.multi or a.plt == "YES", "multi_species requires --config")
    check(multi or a.split == "chromosome", "holdout_species requires multi_species")
    check(multi or "split" not in explicit, "--SPLIT applies to multi_species only")
    check(not a.matched or a.task == "standard", "matched evaluation applies to standard models")
    check(not a.matched or a.annotation_yaml or a.plt == "YES", "--matched needs --annotation_yaml")
    check(
        not (a.task == "standard" and a.annotation_yaml and not a.matched),
        "Use --matched to enable the paired control evaluation",
    )
    check(
        a.mode in ("hierarchical", "all") or "tier_configs" not in explicit,
        "tiers require hierarchical or all",
    )
    a.groups = []
    if a.task == "structure":
        a.groups = list(GROUPS) if a.group in (None, "all") else tokens(a.group)
        check(
            a.groups and len(a.groups) == len(set(a.groups)) and set(a.groups) <= set(GROUPS),
            "Expected all or a unique list of A_A,B_B,inTAD,outTAD",
        )
        check(
            a.annotation_yaml or a.start_step > 2 or a.plt == "YES",
            "structure needs --annotation_yaml or a sample sheet",
        )
    if a.annotations:
        for sample, files in a.annotations["files"].items():
            for group in GROUPS if a.matched else a.groups:
                key = "compartment" if group in GROUPS[:2] else "tad"
                check(files[key], f"{sample} requires {key} for {group}")
    check(a.sites in (None, "YES", "NO"), 'Quote YAML gatc as "YES" or "NO"')
    a.layers = 0
    uses = has_kmer(a) if a.plt != "YES" else False
    seq = "hybrid_cnn" in tokens(a.models) or (
        "ablate" in a.analyses and "hybrid_cnn" in tokens(a.ablation_models)
    )
    a.gatc = a.sites != "NO" and (uses or seq and a.sites == "YES")
    if a.sites == "YES" and not a.gatc and a.plt != "YES":
        print("GATC skipped: neither k-mer features nor a sequence model selected")
    check(a.min_gatc >= 0 and (a.gatc or not a.no_match_gatc), "Invalid GATC control options")
    if (a.matched and not a.gatc) and not a.config and "plt" not in explicit:
        a.plt = "NO"
    if (a.matched and not a.gatc) and not a.config and not a.ablation_yaml and "stop_step" not in explicit:
        a.analyses = []
    shortfall = "site_matched" if a.gatc else "keep_partial" if (a.matched and not a.gatc) else "fail"
    check(
        getattr(a, "shortfall", None) in (None, shortfall),
        f"Selected sampler requires shortfall={shortfall}. Omit shortfall to inherit it.",
    )
    a.shortfall = shortfall
    if not multi and not a.fai and a.fa:
        a.fai = a.fa + ".fai"
    if a.track_dirs and not a.merged_bw_dir:
        if len(set(a.track_dirs.values())) == 1:
            a.merged_bw_dir = next(iter(a.track_dirs.values()))
        else:
            a.merged_bw_dir = str(Path(a.output_root) / "step1_links")
    if a.merged_bw_dir and not a.bw_dir or multi:
        a.start_step = max(2, a.start_step)
    if "stop_step" not in explicit:
        a.stop_step = 8 if "ablate" in a.analyses else 7 if "explain" in a.analyses else 6
    if a.plt == "YES":
        a.steps = []
        return
    check(a.start_step <= a.stop_step, "--start-step must not exceed --stop-step")
    check(not (a.start_step == 1 and a.track_dirs), "Use either existing tracks or raw Step1 inputs")
    check(
        a.cpus > 0
        and a.cv >= 2
        and a.inner_cv >= 2
        and a.bootstrap > 0
        and a.negative_multiplier >= 1
        and 0 < a.test_fraction < 1
        and a.match_attempts > 0
        and (a.n_iter is None or a.n_iter >= 1),
        "Invalid computing or sampling parameter",
    )
    for selected in [tokens(a.models), tokens(a.ablation_models)]:
        check(
            selected and set(selected) <= MODELS and len(selected) == len(set(selected)),
            f"Invalid models {selected}",
        )
    a.steps = [
        n
        for n in range(a.start_step, a.stop_step + 1)
        if n <= 6 or n == 7 and "explain" in a.analyses or n == 8 and "ablate" in a.analyses
    ]
    check(
        a.steps and a.stop_step in a.steps,
        "Requested step disabled. Enable explain or supply an ablation recipe.",
    )
    if not multi and (a.start_step <= 5 or a.matched and 6 in a.steps):
        check(
            a.loop and a.fa and a.fai and a.samples,
            "Need --loop, --Fa, --Fai and --Sample or a project YAML",
        )
        check(
            a.start_step > 1 or a.bw_dir,
            "Step1 needs --bw_DIR. For existing tracks provide --merged_bw_dir.",
        )
    if a.samples:
        valid_ids(tokens(a.samples), "samples")
    valid_ids(tokens(a.omics_types), "omics")
    tiers = [t.rsplit(":", 1) for t in tokens(a.tier_configs)]
    valid_ids([t[0] for t in tiers], "tier names")
    check(all(len(t) == 2 and int(t[1]) >= 1 for t in tiers), "Invalid tier specification")
    if not multi and a.samples and a.mode in ("hierarchical", "all") and 2 in a.steps:
        check(
            max(int(t[1]) for t in tiers) <= len(tokens(a.samples)),
            "Tier support exceeds sample count. Use --TIER_CONFIGS.",
        )
    k = [int(i) for i in tokens(a.k_sizes)]
    check(k and len(set(k)) == len(k) and all(1 <= v <= 8 for v in k), "Expected unique k_sizes in 1..8")
    for f in tokens(a.features):
        if re.fullmatch(r"\d+mer", f):
            check(int(f[:-3]) in k, f"Add {f} to --k_sizes")


def prepare_multi(a, explicit, v2):
    cfg = a.multi
    settings = cfg.setdefault("settings", {})
    check(len(tokens(a.models)) == 1, "multi_species uses one --model per run")
    check(
        "ablate" not in a.analyses or a.ablation_models in ("xgboost", "lightgbm"),
        "multi-species Step8 requires one xgboost or lightgbm estimator",
    )
    for key in (
        "bw_dir",
        "merged_bw_dir",
        "fa",
        "fai",
        "loop",
        "samples",
        "bw_suffix",
        "shap_samples",
        "shap_background",
        "shap_rounds",
        "top_features",
        "patience",
        "predict_batch",
        "allow_partial_seeds",
        "learning_curve_models",
        "interpret_seed",
        "write_train_alias",
        "epoch_log_every",
        "bin_size",
        "min_valid_reps",
        "sparse_threshold",
        "chunk_size",
    ):
        check(key not in explicit, f"Single-reference parameter {key} cannot override multi_species")
    fields = dict(
        features="features",
        radius="radius",
        k_sizes="k_sizes",
        window_size="window_size",
        dedup_distance="dedup_distance",
        negative_multiplier="negative_multiplier",
        negative_oversample="negative_oversample",
        step2_seed="negative_seed",
        batch_rows="batch_rows",
        cv="cv",
        inner_cv="inner_cv",
        seeds="seeds",
        n_iter="n_iter",
        torch_trials="torch_trials",
        permutations="permutations",
        bootstrap="bootstrap",
        search_verbose="search_verbose",
        learning_curve_fractions="learning_curve_fractions",
        step8_seed="ablation_seed",
    )
    for field, name in fields.items():
        if not v2 and field not in explicit:
            continue
        value = getattr(a, field)
        if value is not None:
            settings[name] = list(map(int, tokens(value))) if field in ("k_sizes", "seeds") else value
    if v2 or "omics_types" in explicit:
        cfg["omics"] = tokens(a.omics_types)
    if v2 and "ablate" in a.analyses:
        settings["ablation_estimator"] = a.ablation_models
    if v2 or "ablation_yaml" in explicit:
        if a.ablation_yaml:
            cfg["ablation_yaml"] = a.ablation_yaml
    if a.yaml_path:
        cfg["hyperparameters"] = a.yaml_path
    for field, key in (("test_fraction", "test_fraction"), ("split_seed", "seed")):
        if field in explicit:
            cfg["split"][key] = getattr(a, field)
    if a.gatc:
        settings["site_control"] = {"min_gatc": a.min_gatc, "no_match_gatc": a.no_match_gatc}
    else:
        settings.pop("site_control", None)
    check(settings.get("training_weight", "none") in ("equal_species", "none"), "Invalid training_weight")
    if a.split == "holdout_species":
        sides = cfg["split"]["holdout_species"]
        train, test = sides["train"], sides["test"]
        valid_ids(train + test, "disjoint holdout species")
        check(train and test and set(train + test) <= set(cfg["species"]), "Empty or unknown species split")
    for name, s in cfg["species"].items():
        valid_ids([name], "species")
        check(
            0 < s.get("min_support", 1) <= len(s.get("loop_samples", s["samples"])),
            f"{name}: bad min_support",
        )
