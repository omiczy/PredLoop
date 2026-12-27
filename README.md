# PredLoop

PredLoop trains chromatin loop prediction models from a reference genome, observed loops and multi-omics tracks. It supports single-reference prediction, separate models for spatial groups, and joint or transfer learning across species.

[Workflow](docs/workflow.md) | [Inputs and parameters](docs/parameters.md) | [Outputs and reproducibility](docs/validation.md)

## Requirements

- Python 3.11 or later
- Linux

PredLoop was tested on Linux with Python 3.11.8 and the package versions in [requirements.txt](requirements.txt).

## Quick start

Run these commands from the repository root. To check a configuration and preview a plan, you only need PyYAML. You can run both commands without experimental data.

```bash
python -m pip install PyYAML
python run_pipeline.py check -c examples/project.yaml
python run_pipeline.py plan -c examples/project.yaml --TASK structure --GROUP A_A,B_B
```

### Run a small experiment with synthetic data

Install the pinned dependencies, generate two synthetic samples and train LightGBM with a small search space. Use fresh directories for each run.

```bash
python -m pip install -r requirements.txt
python tests/fixture.py runs/demo_input
python run_pipeline.py run -c runs/demo_input/project.yaml -e single \
  -o runs/demo --CPUS 2 --n_iter 1 --plt NO
```

The independent test predictions are in `runs/demo/step6_reports/tier_one/independent_test_lightgbm_primary.csv`. To generate figures from the saved results, run `python run_pipeline.py plot runs/demo`.

To install the command-line entry point, run `python -m pip install .` from the repository root. You can then use `predloop` in place of `python run_pipeline.py`.

## Select a task

The three tasks diverge in Step 2, when PredLoop constructs the datasets. Select a named experiment with `-e` or use the task options below. The example names come from [examples/project.yaml](examples/project.yaml).

| Prediction task | Experiment | Options | Training unit |
| --- | --- | --- | --- |
| Single reference | `single` | `--TASK standard --MODE hierarchical` | One model per support tier |
| Spatial groups | `spatial` | `--TASK structure --GROUP A_A,B_B` | One model per group and label set |
| Joint multi-species | `joint` | `--TASK multi_species --SPLIT chromosome` | Pool species after holding out chromosomes within each species |
| Cross-species transfer | `transfer` | `--TASK multi_species --SPLIT holdout_species` | Train on selected species and test on held-out species |

- `--MODE` defines positive labels for single-reference tasks. Choose `hierarchical`, `common`, `specific` or `all`.
- `--GROUP` accepts `A_A`, `B_B`, `inTAD`, `outTAD` or a comma-separated combination. The structure task builds an independent dataset for each group. To evaluate the same frozen model on all four sets of matched controls, use `--TASK standard --matched`.
- `--GATC YES|NO` also accepts the spelling `--GTAC`. GATC control defaults to `YES` when the primary model or a planned ablation layer uses k-mers. Both multi-species examples set it to `"NO"` explicitly. Command-line values take precedence.

## Loop input format

The following excerpt contains the original header and the first three data rows of `Loop.H379.filtered.txt`. The file is tab-delimited. Each row describes one pair of anchors.

```tsv
chrom1	start1	end1	chrom2	start2	end2	H379_CK_12h_HiC_state	H379_ET_12h_HiC_state	H379_CK_12h_HiC_PET	H379_ET_12h_HiC_PET
Gbar_A01	117000	120000	Gbar_A01	153000	156000	YES	NO	35	25
Gbar_A01	174000	177000	Gbar_A01	195000	198000	YES	NO	40	37
Gbar_A01	204000	207000	Gbar_A01	252000	255000	YES	YES	18	17
```

| Columns | Meaning |
| --- | --- |
| `chrom1`, `start1`, `end1` | Chromosome, start and end of the first anchor |
| `chrom2`, `start2`, `end2` | Chromosome, start and end of the second anchor |
| `<sample>_state` | One column per sample. `YES` means the sample supports the loop |
| `<sample>_PET` | Paired-end tag count for the sample. The mean count determines priority during deduplication |

The sample prefixes here are `H379_CK_12h_HiC` and `H379_ET_12h_HiC`. Each of the first two rows has one supporting sample. The third has two. Support counts come from the `YES` values in the state columns. A sample marked `NO` can have a nonzero PET count.

Keep the full loop tables and bigWig files locally. In the project YAML, point `references.<reference_id>.loops` to the loop table and list its sample prefixes in `loop_samples`. Use [samples.tsv](examples/samples.tsv) to map samples to tracks and annotation files.

## Run with your own data

Copy the [project configuration](examples/project.yaml), [sample sheet](examples/samples.tsv) and [ablation recipe](examples/ablation.yaml) into a local directory. The example paths are placeholders. Relative data paths resolve from the directory containing the project YAML. Git ignores `local/` and `runs/`.

```bash
mkdir -p local
cp examples/project.yaml examples/samples.tsv examples/ablation.yaml local/
```

Edit the local copies, check your input files, then choose the experiment you want to run.

```bash
python run_pipeline.py check -c local/project.yaml -e single --files
python run_pipeline.py run -c local/project.yaml -e single -o runs/single --CPUS 8
python run_pipeline.py run -c local/project.yaml -e spatial --GROUP A_A,B_B -o runs/spatial
python run_pipeline.py run -c local/project.yaml -e joint -o runs/joint
python run_pipeline.py run -c local/project.yaml -e transfer -o runs/transfer
```

The [example scripts](examples/) preview the plan by default. To train models for the two TAD groups, run `CONFIG=local/project.yaml OUT=runs/tad bash examples/structure.sh run --GROUP inTAD,outTAD`.

## Repository layout

| Path | Contents |
| --- | --- |
| [run_pipeline.py](run_pipeline.py) | Command-line entry point |
| [predloop/pipeline/](predloop/pipeline/) | Task planning, execution and the eight individual steps |
| [sampling/](predloop/sampling/) and [features/](predloop/features/) | Positive and negative pairs, matching, GATC control, spatial groups and feature extraction |
| [models/](predloop/models/) and [training/](predloop/training/) | Estimators, tuning, cross-validation, weights, thresholds and metrics |
| [analysis/](predloop/analysis/) | SHAP, permutations, matched evaluation, ablation and plotting |
| [config/](predloop/config/) and [utils/](predloop/utils/) | Default hyperparameters, schemas, argument parsing and file handling |
| [examples/](examples/) | YAML templates, sample sheet and task launchers |
| [docs/](docs/) and [tests/](tests/) | User guides, unit tests, synthetic data generator and end-to-end tests |

## License

PredLoop is licensed under the [MIT License](LICENSE).
