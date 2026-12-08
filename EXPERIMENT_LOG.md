# Experiment Log 

This file is the master index for the experiment documentation in the INASS research repository. Each detailed log documents the purpose, configuration, artifacts, results, and limitations of one experiment stage.

## Experiment sequence

| ID | Experiment | Main artifact directory | Detailed log |
|---|---|---|---|
| EXP-01 | Model Development & Selection | `output/` | [Open EXP-01 log](experiments/EXP-01_Model_Development/EXPERIMENT_LOG.md) |
| EXP-02 | Independent Test Validation | `FINAL_MODEL_TEST_VALIDATION/FINAL_MODEL_TEST_VALIDATION/` | [Open EXP-02 log](experiments/EXP-02_Test_Validation/EXPERIMENT_LOG.md) |
| EXP-03 | Global, Local & Regional SHAP | `EXP_SHAP_LIGHTGBM_33/` | [Open EXP-03 log](experiments/EXP-03_Global_Local_SHAP/EXPERIMENT_LOG.md) |
| EXP-04 | Leakage-Aware Regional SHAP | `EXP4B_LeakageAware_Regional_SHAP/` | [Open EXP-04 log](experiments/EXP-04_Regional_SHAP/EXPERIMENT_LOG.md) |
| EXP-05 | Bootstrap CI & Rank Correlation | `EXP4C_Bootstrap_CI_RankCorrelation/` | [Open EXP-05 log](experiments/EXP-05_Bootstrap_Rank_Correlation/EXPERIMENT_LOG.md) |

## Research workflow at a glance

1. **Model development:** compare five machine-learning classifiers using leakage-aware stratified 5-fold cross-validation and OOF threshold selection.
2. **Independent test validation:** evaluate the selected LightGBM model on the held-out test set at threshold 0.20.
3. **SHAP interpretation:** examine global importance, selected local explanations (TP/TN/FP/FN), and regional summaries.
4. **Regional comparison:** analyze feature-importance rankings and their consistency across 36 provinces.
5. **Uncertainty and rank correlation:** estimate within-province bootstrap confidence intervals and compare provincial rankings using Spearman correlation.

## Selected model snapshot

The saved configuration in `output/Experiment_Configuration.json` records:

| Parameter | Value |
|---|---|
| Model | LightGBM |
| Threshold | 0.20 |
| Selected model features | 33 |
| Cross-validation | Stratified 5-Fold |
| Minimum recall constraint | 0.75 |
| Random state | 42 |

The independent-test validation artifact reports recall 0.770376, ROC-AUC 0.817613, PR-AUC 0.517680, and Brier score 0.121069. Full metrics and confusion matrix are documented in EXP-02.

## Important scope distinction

- EXP-03 explains the 33-feature model and includes `P101` among its SHAP feature outputs while also grouping results by province.
- EXP-04 metadata also records 33 model features and uses `P101` as the regional column; its regional feature-ranking output includes `P101`.
- EXP-05 explicitly treats `P101` as a province identifier only and excludes it from the 32 SHAP features.

Consequently, EXP-04 and EXP-05 do not use identical feature sets. Their rankings should not be compared as if they were calculated from the same set of predictors.

## Artifact availability

The five experiment directories and their result files are included in the repository archive reviewed for this documentation. The raw dataset and reconstructed train/test CSVs are referenced by the workflow but are not included in that archive.

Permutation-importance code is present in the notebook, but a corresponding permutation-importance result directory was not present in the reviewed repository archive. It is therefore not listed as a completed experiment stage here.

## How to read these logs

Each detailed log separates:
- configuration recorded in metadata or code;
- output files actually present in the repository;
- numerical results read from those output files;
- interpretation notes and limitations.

When reproducing an experiment, preserve the model, configuration, feature list, data split, and result files from the same run.
