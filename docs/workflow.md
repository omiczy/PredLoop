# From input data to independent testing

[Overview](../README.md) | [Inputs and parameters](parameters.md) | [Outputs and reproducibility](validation.md)

PredLoop resolves the task, label mode, input files, grouping and GATC policy before running any steps. **The first task-specific processing happens in Step 2.** Single-reference experiments with raw replicates run Step 1 once. Experiments with merged tracks and all multi-species experiments start at Step 2.

```text
                       +-----------------------------------+
                       |          run_pipeline.py          |
                       | Read settings and build the plan  |
                       +-----------------+-----------------+
                                         |
                       +-----------------v-----------------+
                       | Step 1  Merge bigWigs (optional)  |
                       +-----------------+-----------------+
                                         |
            +----------------------------+----------------------------+
            v                            v                            v
+------------------------+   +------------------------+   +------------------------+
| standard               |   | structure              |   | multi_species          |
| Step 2  Apply MODE     |   | Step 2  Apply MODE     |   | Step 2  Apply SPLIT    |
| Label positive pairs   |   | Filter by GROUP        |   | Assign train/test roles|
| Match negatives        |   | Match within groups    |   | Match by species/role  |
+-----------+------------+   +-----------+------------+   +-----------+------------+
            +----------------------------+----------------------------+
                                         |
                       +-----------------v-----------------+
                       | Step 3  Check data integrity      |
                       | Step 4  Extract features          |
                       +-----------------+-----------------+
                                         |
                     +-------------------+-------------------+
                     v                                       v
       +---------------------------+           +---------------------------+
       | Step 5  Single reference  |           | Step 5  Multiple species  |
       | Split by chromosome       |           | Align and pool features   |
       | Keep groups separate      |           | Keep Step 2 assignments   |
       +-------------+-------------+           +-------------+-------------+
                     +-------------------+-------------------+
                                         v
                             +-----------------------+
                             |  train_dev and test   |
                             +-----------+-----------+
                     +-------------------+-------------------+
                     v                                       v
       +---------------------------+           +---------------------------+
       | Step 6  Tune, fit, test   |           | Step 8  Refit each layer  |
       | Optional matched controls |           | Use Step 5 data directly  |
       +-------------+-------------+           +---------------------------+
                     v
       +---------------------------+
       | Step 7  Explain models    |
       | SHAP and permutation      |
       +---------------------------+
```

The diagram shows data dependencies. A full run executes enabled steps in numerical order. Step 7 needs the frozen models saved by Step 6. Step 8 can run as soon as Step 5 is complete.

## Labels, spatial groups and splits

- **Labels.** For `--MODE hierarchical`, each tier defines a minimum number of supporting samples. `common` requires support from every sample. `specific` makes a separate label set for each sample using its own `YES` calls. A loop can belong to multiple sets. `all` runs all three modes.
- **Spatial groups.** For `--TASK structure`, `A_A` and `B_B` require both anchors in the indicated compartment. `inTAD` requires both anchors in the same valid domain. `outTAD` requires anchors in different valid domains. Compartment and domain annotations can overlap.
- **Multi-species splits.** With `--SPLIT chromosome`, each species contributes training and held-out chromosomes. With `--SPLIT holdout_species`, the configuration specifies disjoint training and test species. Step 2 assigns roles before sampling and generates negatives separately for each species and role.

For example, `--TASK structure --GROUP A_A,B_B --MODE hierarchical` with four support tiers produces eight independent datasets. Each selected model and seed runs on every dataset. With `--TASK standard --matched`, PredLoop freezes the primary model for each label set and scores matched controls for all four groups.

## GATC control

```text
   Primary features and planned ablation layers
                       |
             Explicit --GATC or --GTAC?
                /                 \
              Yes                  No
               |                    |
         Use YES or NO        Enable for k-mers
                \                  /
                 Save effective policy
                          |
            +-------------+--------------+
            v             v              v
          Step 2        Step 4        Steps 5-8
         Site count    Mask sites    Check the policy
         and matching  Count k-mers  for downstream use
```

When enabled, the default minimum is two complete GATC sites per anchor window. PredLoop replaces each GATC with NNNN in sequence inputs and excludes k-mer windows spanning a masked position. GC uses the original sequence. A Hybrid CNN experiment without k-mer features can explicitly enable the control for its sequence input. For a purely numerical experiment without sequence or k-mer features, the control is skipped.

To change the GATC policy, choose a new output directory and rebuild the datasets from Step 2.
