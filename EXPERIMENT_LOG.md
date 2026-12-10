# Experiment Log

This file is the master index for the experiment documentation in this repository. Each detailed experiment log is stored inside its corresponding artifact directory and documents the purpose, configuration, available artifacts, results, and limitations of that stage.

## Experiment Sequence

| ID | Experiment | Main artifact directory | Detailed log |
|---|---|---|---|
| EXP-01 | Model Development and Selection | `EXP_LEAKAGE_AWARE_RESULTS/` | [Open EXP-01 log](EXP_LEAKAGE_AWARE_RESULTS/EXPERIMENT_LOG.md) |
| EXP-02 | Independent Test Validation | `FINAL_MODEL_TEST_VALIDATION/` | [Open EXP-02 log](FINAL_MODEL_TEST_VALIDATION/EXPERIMENT_LOG.md) |
| EXP-03 | Global, Local, and Regional SHAP Analysis | `EXP_SHAP_LIGHTGBM_33/` | [Open EXP-03 log](EXP_SHAP_LIGHTGBM_33/EXPERIMENT_LOG.md) |
| EXP-04 | Leakage-Aware Regional SHAP Analysis | `EXP4B_LeakageAware_Regional_SHAP/` | [Open EXP-04 log](EXP4B_LeakageAware_Regional_SHAP/EXPERIMENT_LOG.md) |
| EXP-05 | Bootstrap Confidence Intervals and Rank Correlation | `EXP4C_Bootstrap_CI_RankCorrelation/` | [Open EXP-05 log](EXP4C_Bootstrap_CI_RankCorrelation/EXPERIMENT_LOG.md) |
| EXP-06 | Baseline Reconstruction and Grouped Permutation Importance | `Grouped_Permutation_Results/` | [Open EXP-06 log](Grouped_Permutation_Results/EXPERIMENT_LOG.md) |
| EXP-07 | Model Development Without P1509 — OOF Threshold Selection | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` | [Open EXP-07 log](EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/EXPERIMENT_LOG.md) |
| EXP-08 | Model Development Without P1509 — Fixed Threshold 0.20 | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` | [Open EXP-08 log](EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/EXPERIMENT_LOG.md) |

## Research Workflow at a Glance

1. **EXP-01 — Model development:** compare five classifiers using leakage-aware preprocessing and stratified 5-fold cross-validation; select a classification threshold from OOF predictions under a minimum-recall constraint.
2. **EXP-02 — Independent test validation:** evaluate the selected LightGBM model on the held-out test partition at threshold `0.20`.
3. **EXP-03 — SHAP interpretation:** examine global feature importance, selected local explanations for TP/TN/FP/FN cases, and regional summaries.
4. **EXP-04 — Regional comparison:** examine province-level SHAP contributions, feature rankings, and ranking consistency across 36 provinces.
5. **EXP-05 — Uncertainty and rank correlation:** estimate within-province bootstrap confidence intervals and compare provincial feature rankings using Spearman rank correlation.
6. **EXP-06 — Permutation analysis:** reconstruct the independent-test baseline, verify it against stored reference metrics, and calculate single-feature and grouped permutation importance.
7. **EXP-07 — P1509-excluded model scenario:** compare models using five-fold OOF results and select a threshold subject to minimum recall; XGBoost is selected at `0.16`.
8. **EXP-08 — P1509-excluded fixed-threshold scenario:** compare models at fixed threshold `0.20` without threshold optimization or a minimum-recall constraint; XGBoost is selected.

## Selected Model Snapshot

The saved configuration in `EXP_LEAKAGE_AWARE_RESULTS/Experiment_Configuration.json` records:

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

## Important Feature-Scope Distinction

The regional experiments do not all use an identical feature scope:

- **EXP-03:** explains the 33-feature model and includes `P101` among its SHAP feature outputs while also grouping results by province.
- **EXP-04:** metadata records 33 model features and uses `P101` as the regional column; the regional feature-ranking output includes `P101`.
- **EXP-05:** explicitly treats `P101` as a province identifier only and excludes it from the 32 SHAP features.

Therefore, EXP-04 and EXP-05 should not be compared as if their feature rankings were calculated from identical predictor sets.

## EXP-06 — Baseline Reconstruction and Grouped Permutation Importance

### Purpose

The script `reconstruct_baseline_and_grouped_permutation.py` reconstructs the model's preprocessing using training data only, loads the saved LightGBM model and configuration, recalculates independent-test predictions, and verifies the reconstructed baseline against reference results before running permutation importance.

The validation gate is intentional. If the baseline metrics exceed the configured tolerance or the confusion-matrix counts do not match, the script raises an error and stops before permutation importance is executed.

### Recorded configuration

| Parameter | Value |
|---|---|
| Model | `lightgbm.sklearn.LGBMClassifier` |
| Threshold | `0.20` (from saved configuration unless overridden) |
| Training observations | 197,208 (expected matching reconstructed split) |
| Independent test observations | 49,303 |
| Repeats per feature/group | 30 |
| Random state | `42` |
| Primary metric | Average Precision (AP) |
| Secondary metric | ROC-AUC |
| Continuous metric tolerance | `0.01` |
| Evaluated rows | 38 (33 individual features and 5 predefined groups, subject to feature availability) |

The five predefined groups are:

1. DPT-HB-Hib booster + MR booster: `P1002FK2`, `P1002KK2`
2. Child weight + DPT-HB-Hib booster: `P1509`, `P1002FK2`
3. Child weight + MR booster: `P1509`, `P1002KK2`
4. Child weight + Deworming medicine: `P1509`, `P1301GK2`
5. Birth weight + Birth length: `P915FK3`, `P915GK3`

The script also evaluates selected features individually.

### Baseline reconstruction

The output `Reconstructed_Baseline_Metrics.csv` records:

| Metric | Reconstructed value |
|---|---:|
| Threshold | 0.20 |
| Accuracy | 0.724723 |
| Precision | 0.390339 |
| Recall | 0.770376 |
| Specificity | 0.713866 |
| F1-score | 0.518142 |
| ROC-AUC | 0.817613 |
| Average Precision | 0.517680 |
| Brier score | 0.121069 |
| TN | 28,434 |
| FP | 11,397 |
| FN | 2,175 |
| TP | 7,297 |

These values match the previously recorded independent-test baseline in the included run. The accompanying `Run_Notes.txt` states that baseline validation passed before permutation importance was run.

### Permutation procedure

For each individual feature or predefined group, the script performs 30 repeats. For a group, all member columns are jointly permuted using the same row permutation. The model is not retrained, and the preprocessing is not refitted during permutation.

Importance is calculated as:

`Importance = Baseline metric - Permuted metric`

Positive values indicate a decrease in the metric after permutation.

### Selected results

The results in `Grouped_Permutation_Importance.csv`, ranked by Average Precision mean drop, include:

| Feature/group | AP mean drop | ROC-AUC mean drop |
|---|---:|---:|
| Single feature: `P1509` | 0.261384 | 0.209583 |
| Child weight + MR booster | 0.255672 | 0.203861 |
| Child weight + Deworming medicine | 0.255434 | 0.205893 |
| Child weight + DPT-HB-Hib booster | 0.254214 | 0.205543 |
| DPT-HB-Hib booster + MR booster | 0.078251 | 0.046130 |

These are observed permutation-based performance drops for this model and test set. They should not be interpreted as causal effects or as evidence that the corresponding feature groups independently cause stunting.

### Output inventory

The `Grouped_Permutation_Results/` directory contains:

- `Grouped_Permutation_Importance.csv` — main 38-row result table.
- `Grouped_Permutation_Importance1.csv` — additional CSV export; inspect its delimiter/format before using it in automated processing.
- `Grouped_Permutation_Importance1.xlsx` — spreadsheet version of the grouped permutation table.
- `Reconstructed_Baseline_Metrics.csv` — reconstructed baseline metrics.
- `Reconstructed_Test_Predictions.csv` — row-level test predictions and probabilities.
- `Run_Notes.txt` — run configuration and interpretation notes.

### Interpretation and limitations

- The predefined groups overlap; their importance values are not additive.
- Joint permutation may create unrealistic combinations of feature values.
- The standard deviation across 30 permutation repeats reflects repeat-to-repeat permutation variability, not a population-level confidence interval.
- Permutation importance measures model reliance under the chosen metric, dataset, and permutation scheme. It does not establish causality.
- The result is conditional on the saved model, threshold, selected features, preprocessing reconstruction, and independent test split.
- The script's baseline validation gate should be retained for reproducibility. Do not bypass it to force the permutation stage to run.

## EXP-07 and EXP-08 — Alternative Scenarios Without P1509

Both experiments exclude `P1509` and record 44 selected features. They are separate scenario runs rather than sequential steps.

| Item | EXP-07 | EXP-08 |
|---|---|---|
| Result folder | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` |
| Selected model | XGBoost | XGBoost |
| Threshold policy | OOF threshold search | Fixed threshold |
| Selected threshold | 0.16 | 0.20 |
| Minimum recall constraint | 0.75 | None |
| Test recall | 0.766681 | 0.660895 |
| Test accuracy | 0.596475 | 0.673854 |
| Test PR-AUC | 0.405448 | 0.405448 |

EXP-07 meets its recorded minimum-recall constraint. EXP-08 does not apply such a constraint, so its recall is an observed metric rather than a constraint failure. See each detailed log for full metrics, configuration, artifact inventory, and limitations.

## Artifact Availability and Repository Layout

The supplied archive contains the following experiment directories:

- `EXP_LEAKAGE_AWARE_RESULTS/` — model-development outputs and EXP-01 detailed log.
- `FINAL_MODEL_TEST_VALIDATION/` — independent-test validation outputs and EXP-02 detailed log.
- `EXP_SHAP_LIGHTGBM_33/` — global, local, and regional SHAP outputs and EXP-03 detailed log.
- `EXP4B_LeakageAware_Regional_SHAP/` — leakage-aware regional SHAP outputs and EXP-04 detailed log.
- `EXP4C_Bootstrap_CI_RankCorrelation/` — bootstrap confidence-interval and rank-correlation outputs and EXP-05 detailed log.
- `Grouped_Permutation_Results/` — baseline reconstruction and grouped permutation outputs (EXP-06).
- `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` — P1509-excluded model development with OOF-selected threshold (EXP-07).
- `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` — P1509-excluded model development with fixed threshold 0.20 (EXP-08).

Two standalone scripts are present at the repository root:

- `SHAP_LightGBM_33_LeakageAware.py` — standalone leakage-aware SHAP analysis.
- `reconstruct_baseline_and_grouped_permutation.py` — baseline reconstruction and grouped permutation analysis.

The raw dataset (`Stunting_Raw_Dataset.csv`) and reconstructed training/test CSV files are referenced by the workflow but are not included in the supplied archive.

## How to Read the Detailed Logs

Each detailed log distinguishes:

- configuration recorded in metadata or code;
- output files actually present in the corresponding directory;
- numerical results read from those output files;
- interpretation notes, reproducibility checks, and limitations.

When reproducing an experiment, preserve the model, configuration, selected-feature list, data split, preprocessing, and result files from the same run. Do not combine artifacts from different experiment variants without checking their metadata.
