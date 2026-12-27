"""PredLoop task selection, run records and restart support."""

import argparse
import json
import os
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

import yaml

from predloop.pipeline.plan import MODULES, check_steps, jobs
from predloop.utils.arguments import check, options, path, read_yaml, resolve, tokens


def describe(a):
    print(
        f"Experiment {a.experiment or 'CLI'} | TASK {a.task} | GATC {'YES' if a.gatc else 'NO'} "
        f"| output {a.output_root}"
    )
    if a.plt == "YES":
        print("Plot only")
        return
    print("Steps", ",".join(map(str, a.steps)), "| shortfall", a.shortfall, "| models", a.models)
    if a.multi:
        print("Step2:", a.split, "-> per-reference matching, Step5: pool references")
        count = 1
    else:
        selection = a.mode + (" | GROUP " + ",".join(a.groups) if a.groups else "")
        sampling = "within-group matching" if a.groups else "pooled sampling"
        print(f"Step2: {selection} -> {sampling}, Step5: chromosome split")
        count = 0
        if a.mode in ("hierarchical", "all"):
            count += len(tokens(a.tier_configs))
        if a.mode in ("common", "all"):
            count += 1
        if a.mode in ("specific", "all"):
            count += len(tokens(a.samples)) if a.samples else 0
        count *= len(a.groups) or 1
    if count:
        seeds = a.multi.get("settings", {}).get("seeds", a.seeds) if a.multi else a.seeds
        print(
            f"Datasets {count}, primary model/seed combinations {count * len(tokens(a.models)) * len(tokens(seeds))}, "
            f"ablation model/layer combinations {count * len(tokens(a.ablation_models)) * a.layers}"
        )
    if a.matched:
        print("Step6: matched controls with the frozen primary model")


def required_paths(a):
    if a.multi:
        for sp in a.multi["species"].values():
            for key in ("fasta", "fai", "loop_file"):
                yield Path(path(sp[key], Path(a.config_base)))
            for track, directory in sp["samples"].items():
                for omic in a.multi["omics"]:
                    yield Path(path(directory, Path(a.config_base))) / f"{track}.{omic}.10bp.bw"
        for key in ("hyperparameters", "ablation_yaml"):
            if a.multi.get(key):
                yield Path(path(a.multi[key], Path(a.config_base)))
    else:
        for name in [a.fa, a.fai, a.loop, a.yaml_path, a.ablation_yaml]:
            if name:
                yield Path(name)
        if a.annotation_yaml:
            config = a.annotations or read_yaml(a.annotation_yaml)
            folder = Path(a.annotation_yaml).parent / Path(config["annotation_root"]).expanduser()
            for track in tokens(a.samples):
                choices = config["samples"][track]
                for choice in [choices] if isinstance(choices, str) else choices:
                    for key in config["files"][choice].values():
                        if key:
                            yield folder / key
        if a.bw_dir and 1 in a.steps:
            check(Path(a.bw_dir).is_dir(), f"Not a directory: {a.bw_dir}")
        else:
            for track in tokens(a.samples):
                folder = a.track_dirs.get(track) or a.merged_bw_dir or Path(a.output_root) / "step1_merged"
                for omic in tokens(a.omics_types):
                    yield Path(folder) / f"{track}.{omic}{a.bw_suffix}"


def check_files(a):
    missing = [str(p) for p in required_paths(a) if not p.is_file()]
    check(not missing, "Missing input files:\n" + "\n".join(missing[:15]))


def store(filename, value):
    tmp = filename.with_name(f".{filename.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    os.replace(tmp, filename)


def prepare(a, spec):
    root = Path(a.output_root)
    current = root / "config" / "run_manifest.json"
    if current.exists():
        old = json.loads(current.read_text(encoding="utf8"))
        fields = ["task", "gatc", "split", "matched", "groups", "mode"]
        if min(a.steps or [9]) <= 5:
            fields += [
                "loop",
                "fa",
                "fai",
                "samples",
                "tier_configs",
                "step2_seed",
                "min_gatc",
                "no_match_gatc",
                "dedup_distance",
                "negative_multiplier",
                "negative_oversample",
                "window_size",
                "annotations",
                "annotation_yaml",
                "features",
                "k_sizes",
                "radius",
                "test_fraction",
                "split_seed",
                "omics_types",
            ]
        for field in fields:
            check(
                old.get(field) == getattr(a, field),
                f"Output directory has a different {field}. Choose a new one.",
            )
    if 2 in a.steps:
        for g in a.groups or [""]:
            check(
                not (root / "step2_datasets" / g).exists() and not (root / "step5_ready" / g).exists(),
                "Step2 data already exist. Use a new directory or continue at a later step.",
            )
    if 1 in a.steps:
        d = Path(a.merged_bw_dir) if a.merged_bw_dir else root / "step1_merged"
        check(
            not d.exists() or not any(d.glob("*.bw")),
            "Existing merged tracks detected. Use --start-step 2 to reuse them.",
        )
    root.mkdir(exist_ok=True, parents=True)
    if a.annotations:
        dest = Path(a.annotation_yaml)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_text(yaml.safe_dump(a.annotations, sort_keys=False), encoding="utf8")
        check(read_yaml(dest) == a.annotations, "Annotation mapping differs from the existing run")
    if a.track_dirs and a.merged_bw_dir == str(root / "step1_links"):
        for sample, folder in a.track_dirs.items():
            for omic in tokens(a.omics_types):
                name = f"{sample}.{omic}{a.bw_suffix}"
                source, target = Path(folder) / name, root / "step1_links" / name
                check(source.is_file(), f"Missing merged track {source}")
                target.parent.mkdir(exist_ok=True)
                if not target.exists():
                    target.symlink_to(source)
                check(target.resolve() == source.resolve(), f"Conflicting track {target}")
    spec.parent.mkdir(exist_ok=True, parents=True)
    store(spec, vars(a))
    if a.plt != "YES" and not current.exists():
        current.parent.mkdir(parents=True, exist_ok=True)
        (current.parent / "parameters.yaml").write_text(
            yaml.safe_dump(vars(a), allow_unicode=True, sort_keys=False), encoding="utf8"
        )
        store(current, vars(a))


def execute(a, preview=False):
    if a.files and a.plt != "YES":
        check_files(a)
    check_steps(a)
    describe(a)
    root = Path(a.output_root)
    spec = root / "config" / "launches" / (str(time.time_ns()) + ".json")
    planned = list(jobs(a))
    if a.multi and a.steps and max(a.steps) >= 6 and a.plt == "BOTH" and not a.plot_as_you_go:
        planned.append((0, "", ""))
    if preview or a.dry_run:
        for n, group, mode in planned:
            print(
                MODULES[n - 1] if n else "predloop.analysis.plotting",
                group,
                mode if not a.multi else a.split,
            )
        return 0
    if a.plt == "YES":
        check(root.is_dir(), f"No results directory {root}")
    prepare(a, spec)
    package_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(x for x in [package_root, env.get("PYTHONPATH")] if x)
    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    log = []
    for n, group, mode in planned:
        label = MODULES[n - 1] if n else "predloop.analysis.plotting"
        cmd = [sys.executable, "-m", "predloop.pipeline.worker", str(spec), str(n), group, mode]
        print(f"\n[{label}] {group} {mode if not a.multi else a.split}", flush=True)
        filename = log_dir / f"{spec.stem}.{len(log) + 1:03d}.{label.split('.')[-1]}.log"
        item = dict(
            step=label,
            group=group,
            mode=mode,
            started=time.time(),
            log_file=str(filename.relative_to(root)),
        )
        log.append(item)
        store(spec.with_suffix(".status.json"), log)
        with (
            filename.open("w", encoding="utf8", buffering=1) as stream,
            subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf8",
                errors="replace",
            ) as process,
        ):
            for line in process.stdout:
                stream.write(line)
                print(line, end="", flush=True)
            code = process.wait()
        item.update(returncode=code, finished=time.time())
        store(spec.with_suffix(".status.json"), log)
        if code:
            print(f"Log: {filename}", file=sys.stderr)
            raise subprocess.CalledProcessError(code, cmd)
    if a.plt != "YES" and not getattr(a, "analysis_only", False):
        store(root / "config" / "last_run.json", vars(a))
    return 0


def reopen(action, argv):

    p = argparse.ArgumentParser(prog=f"run_pipeline.py {action}")
    p.add_argument("folder", type=Path)
    p.add_argument("--CPUS", "--cpus", type=int)
    p.add_argument("--start-step", type=int, choices=range(1, 9))
    p.add_argument("--stop-step", type=int, choices=range(1, 9))
    p.add_argument("--tasks", choices=["explain", "ablate"])
    p.add_argument("--models")
    p.add_argument("--dry-run", action="store_true")
    opt = p.parse_args(argv)
    root = opt.folder.resolve()
    a = Namespace(**json.loads((root / "config" / "run_manifest.json").read_text(encoding="utf8")))
    check(root == Path(a.output_root), "Use the saved run directory")
    if opt.CPUS is not None:
        check(opt.CPUS > 0, "Invalid CPU count")
        a.cpus = opt.CPUS
    a.dry_run = opt.dry_run
    if action == "plot":
        a.plt, a.steps = "YES", []
    else:
        if action == "analyze":
            a.analysis_only = True
            check(opt.tasks in a.analyses, "Choose one planned analysis with --tasks")
            first = last = 7 if opt.tasks == "explain" else 8
            if opt.models:
                check(
                    not a.multi
                    and set(tokens(opt.models))
                    <= set(tokens(a.ablation_models if first == 8 else a.models)),
                    "Specify a subset of planned single-reference models",
                )
                if first == 8:
                    a.ablation_models = opt.models
                else:
                    a.models = opt.models
        else:
            previous = root / "config" / "last_run.json"
            first = opt.start_step or (
                max(json.loads(previous.read_text())["steps"]) + 1 if previous.exists() else a.start_step
            )
            last = opt.stop_step or (8 if "ablate" in a.analyses else 7 if "explain" in a.analyses else 6)
        if a.multi:
            first = max(2, first)
        a.steps = [
            i
            for i in range(first, last + 1)
            if i <= 6 or i == 7 and "explain" in a.analyses or i == 8 and "ablate" in a.analyses
        ]
        check(a.steps, "No remaining steps selected")
        a.start_step, a.stop_step = first, last
    return execute(a)


def dispatch(argv):
    action = argv.pop(0) if argv and not argv[0].startswith("-") else "run"
    if action in ("plot", "analyze", "resume"):
        return reopen(action, argv)
    check(action in ("run", "plan", "check"), f"Unknown command {action}")
    if not argv:
        from predloop.utils.arguments import parser

        parser().print_help()
        return 0
    a, explicit = options(argv)
    # Reuse the exact task and branch that produced the tables, even if a
    # plot-only invocation did not repeat the feature or task arguments.
    existing = Path(a.output_root).expanduser() / "config" / "run_manifest.json"
    if action == "run" and a.plt.upper() == "YES" and existing.is_file():
        saved = Namespace(**json.loads(existing.read_text(encoding="utf8")))
        check(saved.output_root == str(existing.resolve().parent.parent), "Use the saved run directory")
        check(a.task in (None, saved.task), "Plot task does not match the saved experiment")
        check(a.experiment in (None, saved.experiment), "Plot experiment does not match this run")
        saved.plt, saved.steps, saved.dry_run, saved.files = "YES", [], a.dry_run, False
        return execute(saved)
    if action == "check" and a.config and not a.experiment and not a.task and not a.split:
        conf = read_yaml(a.config)
        if "experiments" in conf:
            for name in conf["experiments"]:
                item, fields = options(argv + ["-e", name])
                resolve(item, fields)
                if item.files:
                    check_files(item)
                describe(item)
            print("OK")
            return 0
    a = resolve(a, explicit)
    if action == "check" or "--check-inputs" in argv:
        if a.files:
            check_files(a)
        describe(a)
        return 0
    return execute(a, action == "plan")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args[:1] == ["compare"]:
            from predloop.utils.compare import compare

            return compare(args[1:])
        return dispatch(args)
    except subprocess.CalledProcessError as exc:
        print(f"Step exited with status {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def run_one(step):
    if not sys.argv[1:]:
        return main(["--help"])
    return main([*sys.argv[1:], "--start-step", str(step), "--stop-step", str(step)])
