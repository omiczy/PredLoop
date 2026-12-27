"""Build independent jobs by stage, label mode and structure group."""

from argparse import Namespace
from pathlib import Path

from predloop.utils.arguments import check, csv_list, path, tokens
from predloop.utils.layout import Layout

MODULES = [
    "predloop.pipeline.step1_merge_omics",
    "predloop.pipeline.step2_build_datasets",
    "predloop.pipeline.step3_check_integrity",
    "predloop.pipeline.step4_extract_features",
    "predloop.pipeline.step5_prepare_data",
    "predloop.pipeline.step6_train_evaluate",
    "predloop.pipeline.step7_interpret",
    "predloop.pipeline.step8_ablation",
]


def jobs(a):
    if a.plt == "YES":
        yield 0, "", ""
        return
    for number in a.steps:
        for group in a.groups if number >= 2 and a.groups else [""]:
            for mode in (
                ["hierarchical", "common", "specific"] if a.mode == "all" and number >= 6 else [a.mode]
            ):
                yield number, group, mode


def parameters(a, n, group, mode):
    """Resolve per-step paths and parameter names without modifying the requested plan."""
    layout = Layout(Path(a.output_root), group)
    data = vars(a).copy()
    folder = layout.stage(n)
    if n >= 6 and a.mode == "all":
        folder = folder / mode
    bw = a.merged_bw_dir or str(layout.stage(1))
    suffix = mode if a.mode == "all" else ""
    base = Path(a.config_base)
    shared = a.multi or {}
    controls = shared.get("settings", {})
    hp = (
        a.yaml_path
        or shared.get("hyperparameters")
        or str(Path(__file__).resolve().parents[1] / "config/hyperparameters.yaml")
    )
    data.update(
        num_cpus=a.cpus,
        out_dir=str(folder),
        bw_dir=bw,
        fa_file=a.fa,
        fai_file=a.fai,
        step2_dir=str(layout.stage(2)),
        step4_dir=str(layout.stage(4)),
        mode=mode,
        hyperparams=path(hp, base),
        training_weight=controls.get("training_weight", "none"),
        no_plot=a.plt == "NO",
        datasets="",
    )
    if n == 1:
        data.update(input_dir=a.bw_dir, out_dir=bw, num_procs=a.cpus, yes=True)
    elif n == 2:
        data.update(loop_file=a.loop, seed=a.step2_seed)
    elif n == 3:
        data["report_file"] = str(folder / "integrity.txt")
    elif n == 5:
        data["seed"] = a.split_seed
    elif n >= 6:
        root = layout.stage(5) if a.multi else layout.stage(5) / mode
        data.update(input_dir=str(root), data_dir=str(root), model_dir=str(layout.models / suffix))
        if mode == "hierarchical" and not a.multi:
            data["datasets"] = ",".join(t.split(":", 1)[0] for t in tokens(a.tier_configs))
        if a.multi:
            for key in (
                "cv",
                "inner_cv",
                "bootstrap",
                "permutations",
                "search_verbose",
                "torch_trials",
                "learning_curve_fractions",
            ):
                data[key] = controls.get(key, data[key])
            data["seeds"] = csv_list(controls.get("seeds", a.seeds))
            data["no_plot"] = not (a.plot_as_you_go and a.plt == "BOTH")
        if n == 6:
            data.update(
                n_iter=controls.get("n_iter", a.n_iter or 20),
                annotation_yaml=a.annotation_yaml if a.matched else None,
                match_loops=a.loop,
                match_fasta=a.fa,
                match_fai=a.fai,
                match_bw_dir=bw,
                match_bw_suffix=a.bw_suffix,
                match_seed=a.step2_seed,
                match_window=a.window_size,
                match_dedup=a.dedup_distance,
            )
        elif n == 7:
            data.update(seed=a.interpret_seed)
        else:
            data.update(
                seed=controls.get("ablation_seed", a.step8_seed),
                n_iter=controls.get("ablation_n_iter", 12 if a.multi else a.n_iter or 12),
                models=a.ablation_models,
                estimator=a.ablation_models,
                matrix_dtype=controls.get("ablation_matrix_dtype", "float64"),
            )
    return Namespace(**data)


def check_steps(a):
    check(
        a.cpus >= 1 and a.predict_batch >= 1 and a.torch_trials >= 1 and a.patience >= 1,
        "Invalid compute parameters",
    )
    check(min(a.shap_samples, a.shap_background, a.shap_rounds) > 0, "Invalid SHAP settings")
    if 6 in a.steps and a.matched:
        check(
            a.annotation_yaml and a.loop and a.fa and a.fai,
            "Paired controls require annotations, loops and FASTA with index",
        )
