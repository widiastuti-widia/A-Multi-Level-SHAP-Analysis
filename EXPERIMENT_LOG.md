# Experiment Log

This file is the master index for the experiment documentation in this repository. Each detailed experiment log is stored inside its corresponding artifact directory and documents the purpose, configuration, available artifacts, results, and limitations of that stage.

## Experiment Sequence

| ID | Experiment | Main artifact directory | Detailed log |
|---|---|---|---|
| EXP-01 | Model Development and Selection | `output/` | [Open EXP-01 log](output/EXPERIMENT_LOG.md) |
| EXP-02 | Independent Test Validation | `FINAL_MODEL_TEST_VALIDATION/` | [Open EXP-02 log](FINAL_MODEL_TEST_VALIDATION/EXPERIMENT_LOG.md) |
| EXP-03 | Global, Local, and Regional SHAP Analysis | `EXP_SHAP_LIGHTGBM_33/` | [Open EXP-03 log](EXP_SHAP_LIGHTGBM_33/EXPERIMENT_LOG.md) |
| EXP-04 | Leakage-Aware Regional SHAP Analysis | `EXP4B_LeakageAware_Regional_SHAP/` | [Open EXP-04 log](EXP4B_LeakageAware_Regional_SHAP/EXPERIMENT_LOG.md) |
| EXP-05 | Bootstrap Confidence Intervals and Rank Correlation | `EXP4C_Bootstrap_CI_RankCorrelation/` | [Open EXP-05 log](EXP4C_Bootstrap_CI_RankCorrelation/EXPERIMENT_LOG.md) |

## Research Workflow at a Glance

1. **EXP-01 — Model development:** compare five classifiers using leakage-aware preprocessing and stratified 5-fold cross-validation; select a classification threshold from OOF predictions under a minimum-recall constraint.
2. **EXP-02 — Independent test validation:** evaluate the selected LightGBM model on the held-out test partition at threshold `0.20`.
3. **EXP-03 — SHAP interpretation:** examine global feature importance, selected local explanations for TP/TN/FP/FN cases, and regional summaries.
4. **EXP-04 — Regional comparison:** examine province-level SHAP contributions, feature rankings, and ranking consistency across 36 provinces.
5. **EXP-05 — Uncertainty and rank correlation:** estimate within-province bootstrap confidence intervals and compare provincial feature rankings using Spearman rank correlation.

## Selected Model Snapshot

The saved configuration in `output/Experiment_Configuration.json` records:

| Parameter | Value |
|---|---|
| Model | LightGBM |
| Threshold | `0.20` |
| Selected model features | `33` |
| Cross-validation | Stratified 5-Fold |
| Minimum recall constraint | `0.75` |
| Random state | `42` |

The independent-test validation artifact reports:

| Metric | Value |
|---|---:|
| Accuracy | 0.724723 |
| Precision | 0.390339 |
| Recall / Sensitivity | 0.770376 |
| Specificity | 0.713866 |
| NPV | 0.928942 |
| F1-score | 0.518142 |
| ROC-AUC | 0.817613 |
| PR-AUC / Average Precision | 0.517680 |
| Brier score | 0.121069 |

The validation confusion matrix is:

| | Predicted non-stunting | Predicted stunting |
|---|---:|---:|
| Actual non-stunting | TN = 28,434 | FP = 11,397 |
| Actual stunting | FN = 2,175 | TP = 7,297 |

See the EXP-02 detailed log for the validation configuration, output inventory, and reproducibility checks.

## Important Feature-Scope Distinction

The regional experiments do not all use an identical feature scope:

- **EXP-03:** explains the 33-feature model and includes `P101` among its SHAP feature outputs while also grouping results by province.
- **EXP-04:** metadata records 33 model features and uses `P101` as the regional column; the regional feature-ranking output includes `P101`.
- **EXP-05:** explicitly treats `P101` as a province identifier only and excludes it from the 32 SHAP features.

Therefore, EXP-04 and EXP-05 should not be compared as if their feature rankings were calculated from identical predictor sets.

## Artifact Availability and Repository Layout

The supplied project archive contains the following experiment directories:

- `output/` — model-development outputs and the EXP-01 detailed log.
- `FINAL_MODEL_TEST_VALIDATION/` — independent-test validation outputs and the EXP-02 detailed log.
- `EXP_SHAP_LIGHTGBM_33/` — global, local, and regional SHAP outputs and the EXP-03 detailed log.
- `EXP4B_LeakageAware_Regional_SHAP/` — leakage-aware regional SHAP outputs and the EXP-04 detailed log.
- `EXP4C_Bootstrap_CI_RankCorrelation/` — bootstrap confidence-interval and rank-correlation outputs and the EXP-05 detailed log.

There is no separate `experiments/` directory in the supplied archive. The detailed logs are kept alongside the artifacts they describe.

The raw dataset (`Stunting_Raw_Dataset.csv`) and reconstructed training/test CSV files are referenced by the workflow but are not included in the supplied archive.

Permutation-importance code is present in the notebook, but a corresponding permutation-importance result directory was not present in the supplied archive. It is therefore not listed as a completed experiment stage.

## How to Read the Detailed Logs

Each detailed log distinguishes:

- configuration recorded in metadata or code;
- output files actually present in the corresponding directory;
- numerical results read from those output files;
- interpretation notes, reproducibility checks, and limitations.

When reproducing an experiment, preserve the model, configuration, selected-feature list, data split, preprocessing, and result files from the same run. Do not combine artifacts from different experiment variants without checking their metadata.
