# Outputs and reproducibility

[Overview](../README.md) | [Inputs and parameters](parameters.md) | [Workflow](workflow.md)

## Locate results

```text
runs/<experiment>/
|-- config/
|   |-- parameters.yaml      Resolved parameters for the first invocation
|   |-- run_manifest.json    Settings used by resume, analyze and plot
|   |-- last_run.json        Most recent successful pipeline invocation
|   +-- launches/            Invocation settings, status and log paths
|-- step1_merged/            Merged tracks from raw replicates
|-- step2_datasets/          Balanced pairs and matching records
|-- step3_integrity/         Input and label checks
|-- step4_features/          Feature matrices and column metadata
|-- step5_ready/             train_dev.csv, test.csv, scaler_meta.pkl and meta.json
|-- step6_models/            Fitted trees or neural network weights
|-- step6_reports/           Predictions, CV metrics, confidence intervals and learning curves
|-- step7_interpretation/    Feature attributions, group summaries and permutations
|-- step8_ablation/          Feature layers, tuning results and ablation metrics
+-- logs/                    One log per execution unit
```

PredLoop creates directories as they are needed. A single-reference run using multiple merged-track directories creates links in `step1_links/`. Structure runs place group names inside each step directory. With `--MODE all`, Steps 6 through 8 also separate label modes within each group.

| Result | Example relative path |
| --- | --- |
| Standard training data | `step5_ready/hierarchical/1_Common_Core/train_dev.csv` |
| Compartment A test data | `step5_ready/A_A/hierarchical/1_Common_Core/test.csv` |
| Compartment A predictions for one label mode | `step6_reports/A_A/tier_1_Common_Core/independent_test_lightgbm_primary.csv` |
| Compartment A matched controls for a standard model | `step6_reports/tier_1_Common_Core/A_A/metrics.csv` |
| Multi-species training data | `step5_ready/multi_species/train_dev.csv` |
| Multi-species predictions | `step6_reports/tier_multi_species/independent_test_lightgbm_primary.csv` |

The `tier_` prefix identifies datasets in reports. To reproduce a prediction, read the corresponding `Model_Reproducibility.json`. Compare labels, sample names, chromosomes, row order and per-row probabilities in `independent_test_<model>_primary.csv`. Two runs can have the same overall AUC even when individual predictions differ.

## Resume a run or regenerate figures

A single step uses the same configuration as the full pipeline. These commands stop after Step 5 and run Step 6 separately. You can also run `python run_pipeline.py resume runs/spatial --stop-step 6` for the second command.

```bash
python run_pipeline.py run -c local/project.yaml -e spatial -o runs/spatial --stop-step 5
python predloop/pipeline/step6_train_evaluate.py -c local/project.yaml -e spatial -o runs/spatial
```

For a run called `runs/single`, choose the commands that match the available results and planned analyses.

```bash
# Preview the remaining steps and resume a partial run
python run_pipeline.py resume runs/single --dry-run
python run_pipeline.py resume runs/single --CPUS 8

# Run the planned ablation once Step 5 is complete
python run_pipeline.py analyze runs/single --tasks ablate

# Explain one frozen model after Step 6
python run_pipeline.py analyze runs/single --tasks explain --models lightgbm

# Redraw figures from saved results
python run_pipeline.py plot runs/single
```

By default, `resume` starts after the last step of the most recent successful pipeline invocation. If a run fails, check `logs/` and `config/launches/*.status.json`. Use `--start-step` to select the next step for which all inputs are complete. Step 2 stops if the dataset directory already exists. If Step 2 was interrupted, use a fresh output directory. Saved metadata may contain absolute paths, so resume in the original run directory.

## Compare result tables

```bash
python run_pipeline.py compare runs/reference runs/candidate --steps 2,4,5,6,7,8
python run_pipeline.py compare runs/reference runs/candidate --steps 2,4,5 --strict
python run_pipeline.py compare runs/reference runs/candidate --json
```

The comparison command matches CSV files by relative path, aligns columns by name and compares values as strings in row order. Missing files or columns, row count differences and changed values cause a nonzero exit status. By default, PredLoop reports additional tables, extra columns and changes to the four fit and score timing columns in random search tables separately.

Use `--strict` to require the same CSV file set and byte-for-byte equality. This comparison covers CSVs only. Model binaries, figures and logs are outside its scope.

## Test a local installation

Run these checks from the repository root. The unit tests require PyYAML. The end-to-end tests require the [compute dependencies](../requirements.txt). They generate synthetic FASTA, bigWig, loop and annotation files in a temporary directory and clean them up when the test ends.

```bash
python -m unittest discover -s tests
python tests/smoke.py
```

The synthetic tests cover track merging, all three tasks, both multi-species splits, GATC control, matched evaluation, ablation and resuming a run. For real-data comparisons, keep the reference version, sample order, omics order, seeds, splits, search spaces, thread counts and software versions fixed. Use an independent test set to assess predictive performance.
