# Inputs and parameters

[Overview](../README.md) | [Workflow](workflow.md) | [Outputs and reproducibility](validation.md)

## Configuration files

Start with [project.yaml](../examples/project.yaml) and [samples.tsv](../examples/samples.tsv). A project with `schema_version: 2` can define several experiments. Set up the references, sample sheet and shared options first. Then specify the task and analyses for each entry in `experiments`.

| File | Purpose |
| --- | --- |
| [project.yaml](../examples/project.yaml) | Four experiments covering three tasks. The names are `single`, `spatial`, `joint` and `transfer`. |
| [samples.tsv](../examples/samples.tsv) | Map reference IDs and track prefixes to bigWig and annotation paths. |
| [annotation.yaml](../examples/annotation.yaml) | Map samples to spatial annotations when passing inputs directly with `--annotation_yaml`. |
| [multi_species.yaml](../examples/multi_species.yaml) | Define a standalone multi-species experiment. Pass it with `-c` and select the split with `--SPLIT`. |
| [hyperparameters.yaml](../predloop/config/hyperparameters.yaml) | Default model search spaces. Use `--yaml` to supply another file. |
| [ablation.yaml](../examples/ablation.yaml) | One ablation recipe shared across tasks. Select it with `analysis.ablate.file` or `--ablation_yaml`. |

Explicit command-line options take precedence over the project configuration, which takes precedence over built-in defaults. Relative paths in the project and sample sheet resolve from the project YAML directory. Command-line paths resolve from the current working directory. Set the output directory with `-o`. Use a new directory when changing the task, groups, features or sampling policy.

## Data formats

1. **Reference sequence.** Provide a FASTA and its matching index. If `fai` is omitted, PredLoop appends `.fai` to the FASTA filename. Chromosome identifiers and lengths must agree across the reference, tracks and annotations.
2. **Loop table.** See the [H379 header and first three records](../README.md#loop-input-format). Separate columns with tabs and preserve case in the header. The midpoint of the first anchor is `(start1 + end1) // 2`. The second uses the same rule. Supply six coordinate columns and one `<sample>_state` column for each loop source. Include `<sample>_PET` where available. Missing PET values count as zero. Support is the number of `YES` calls. Coordinates and PET counts help construct the dataset and are excluded from the prediction features.
3. **Omics tracks.** Fill in exactly one of `raw_bw_dir` or `merged_bw_dir` on each sample-sheet row. Use `-` for an unused field. Raw replicates have names such as `a1_R1.ATAC.bw` and `a1_R2.ATAC.bw`. A merged track might be named `a1.ATAC.10bp.bw`. Put the raw replicates for one single-reference experiment in a common directory. Multi-species experiments require merged tracks.
4. **Spatial annotations.** Supply sorted, contiguous intervals starting at zero. The last interval on each chromosome must end at its reference length. Compartment tables require `chrom`, `start`, `end` and `E1`. Positive E1 indicates A and negative E1 indicates B. TAD tables require `chrom`, `start`, `end`, `is_bad_bin`, `log2_insulation_score_100000` and `is_boundary_100000`. Use `True` or `False` for both flags. You may omit the unused annotation type when selecting only compartment groups or only TAD groups. Matched evaluation requires both types and a valid `observed_loop_sample` mapping.
5. **Sample names.** For a single reference, use matching prefixes in `loop_samples` and `track_sample`. Multi-species projects can define loop sources separately from track prefixes. For example, two loop sources can share one set of tracks. The `train_loops` and `test_loops` caps apply to distinct, deduplicated positive pairs before expansion over track samples.

## Tasks and labels

| Option | Values and behavior |
| --- | --- |
| `--TASK` | `standard`, `structure` or `multi_species` |
| `--MODE` | Single-reference label mode. Choose `hierarchical`, `common`, `specific` or `all`. |
| `--TIER_CONFIGS` | Comma-separated tier names and minimum support counts, e.g. `core:4,shared:2,any:1`. Tiers can overlap. Minimum support cannot exceed the sample count. |
| `--GROUP` | A nonempty subset of `A_A,B_B,inTAD,outTAD` for the structure task. Defaults to `all`. |
| `--SPLIT` | `chromosome` or `holdout_species` for the multi-species task. The latter requires disjoint training and test species. |
| `--matched` | Evaluate the frozen primary model on matched controls in Step 6 of the standard task. `--match_attempts` defaults to 512. |
| `--GATC` and `--GTAC` | Two spellings of one switch. If supplied together, their values must agree. Quote `"YES"` or `"NO"` in YAML. |

The default hierarchical tiers require at least four loop sources. With one sample, set `--TIER_CONFIGS 4_Individual_All:1` or configure a single tier with support 1 in `labels.tiers`. For the two samples in the H379 excerpt, `--TIER_CONFIGS shared:2,any:1` creates one tier for shared loops and another for all supported loops. Omit tier settings for `common` and `specific`.

## Sampling and features

| Option | Default and meaning |
| --- | --- |
| `--window_size` and `--radius` | The matching window is 3000 bp and the feature radius is 1500 bp. The project field `features.window_bp` sets both. |
| `--dedup_distance` | 1500 bp. When both anchor positions fall within this distance on the same chromosome pair, the loop with higher mean PET takes priority. |
| `--negative_multiplier` and `--negative_oversample` | Target one negative per positive and oversample candidates by a factor of four within each joint bin. |
| `--min_gatc` | Two complete sites per anchor when GATC control is active. Setting this to zero removes only the minimum count. |
| `--no_match_gatc` | Disable GATC bin matching while retaining the count filter and sequence mask. Requires active GATC control. |
| `--features` | Defaults to `all_omics,all_kmer,gc,log_dist`. You can select individual omics types, `3mer`, `gc1`, `gc2`, `cis` or `seq`. Include at least one numerical feature. |
| `--k_sizes` | Defaults to 3. Use `3,4` for multiple lengths. Include every k-mer size requested by the primary model. Ablation layers can recompute k-mers from saved anchor sequences. |
| `--step2_seed` and `--split_seed` | Both default to 42. They control negative sampling and chromosome splitting, respectively. |
| `--test_fraction` | Defaults to 0.15. The split targets a whole-chromosome count first, then seeks a total held-out length close to the requested fraction. |

Sampling retains cis loops on chromosomes at least 1 Mb long. Negative anchors avoid the 10 kb regions around observed anchors. Standard joint GC matching fails if it cannot fill the requested bins. With GATC disabled, a matched-control experiment can keep the negatives found so far. With GATC enabled, a stall at the idle-attempt threshold triggers selection of complete matched sets within each joint bin. PredLoop saves the omitted positives separately. The execution plan reports the effective shortfall policy.

## Models and analyses

- `--MODELS` accepts a subset of `xgboost,lightgbm,randomforest,catboost,mlp,transformer,hybrid_cnn`. Multi-species runs select one primary estimator at a time. `--CPUS` defaults to 4.
- `--seeds` defaults to `42,1024,2023,8888,2024`. Both `--cv` and `--inner_cv` default to 5. Provide enough training groups for the selected fold count. Without an explicit `--n_iter`, single-reference tree searches use 20 iterations in Step 6 and 12 in Step 8. `--torch_trials` defaults to 12.
- Single-reference models use a classification threshold of 0.5. Multi-species training supports `equal_species` to balance total species weights within each training fold. Step 6 selects the threshold that maximizes macro-averaged balanced accuracy across species using out-of-fold training predictions. The independent test set is reserved for evaluation.
- Select `matched`, `explain` or `ablate` under `experiments.<name>.analyses`. Settings under `analysis` apply when the corresponding analysis is enabled. Step 7 reads frozen models. Step 8 refits each layer on the same Step 5 splits. Multi-species ablation uses one `lightgbm` or `xgboost` estimator.
- The ablation example uses six omics types. If a track is missing, remove that type from the recipe's `aliases` and `layers`, or remove `ablate` from the experiment's `analyses`.
- `--plt BOTH` runs computations and generates figures. `--plt NO` runs computations only. Use `plot <run_directory>` to rebuild figures from saved results. Both `--start-step` and `--stop-step` are inclusive.

## Command examples

```bash
# Evaluate matched controls using a standard model
python run_pipeline.py plan -c examples/project.yaml -e single --matched --GATC NO

# Create per-sample label sets within each TAD group
python run_pipeline.py plan -c examples/project.yaml -e spatial --GROUP inTAD,outTAD --MODE specific

# Use direct inputs for a single reference with pre-merged tracks
python run_pipeline.py plan --TASK structure --MODE common --GROUP A_A,B_B \
  --Sample a1,a2,a3,a4 --merged_bw_dir examples/data/a/merged \
  --loop examples/data/a/loops.tsv --Fa examples/data/a/genome.fa \
  --annotation_yaml examples/annotation.yaml --MODELS lightgbm --GTAC YES -o runs/ab

# Use the standalone multi-species configuration
python run_pipeline.py plan -c examples/multi_species.yaml --SPLIT holdout_species --GATC NO
```
