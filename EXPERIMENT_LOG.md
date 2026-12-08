# Experiment Log

This log records the experiment artifacts included in the repository ZIP and distinguishes them from additional analyses that are implemented in the notebook but whose result folders are not included in the archive.

## 1. Selected experiment snapshot

The current `output/Experiment_Configuration.json` records:

| Parameter | Saved value |
|---|---|
| Training file | `Train_Reconstructed_80.csv` |
| Test file | `Test_Reconstructed_20.csv` |
| Random state | `42` |
| Cross-validation | Stratified 5-Fold |
| Minimum recall constraint | `0.75` |
| Threshold grid | `0.05`–`0.50`, step `0.01` |
| Selected model | LightGBM |
| Selected threshold | `0.20` |
| Selected feature count | 33 |
| Statistical p-value threshold | `0.05` |
| NZV frequency ratio | `19` |
| NZV unique percentage | `10%` |
| Numeric correlation threshold | `0.90` |
| Cumulative gain threshold | `0.95` |

The ordered selected feature list is saved in `output/Final_Selected_Features.json`.

## 2. Independent-test result

Source: `output/Independent_Test_Metrics.csv`

| Metric | Value |
|---|---:|
| Accuracy | 0.724723 |
| Precision | 0.390339 |
| Recall | 0.770376 |
| Specificity | 0.713866 |
| F1-score | 0.518142 |
| ROC-AUC | 0.817613 |
| PR-AUC | 0.517680 |
| Brier score | 0.121069 |
| Threshold | 0.20 |
| Recall constraint met | True |

Confusion-matrix counts in the same CSV:
- TN: 28,434
- FP: 11,397
- FN: 2,175
- TP: 7,297

These values are transcribed from the supplied CSV artifact.

## 3. Cross-validation summary

Source: `output/CV_Mean_SD_Threshold020.csv`

The table below shows mean metrics across the five folds at threshold 0.20.

| Model | Accuracy (mean) | Precision (mean) | Recall (mean) | F1 (mean) | ROC-AUC (mean) | PR-AUC (mean) | Brier (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.703557 | 0.358328 | 0.686682 | 0.470918 | 0.768011 | 0.440547 | 0.131839 |
| Random Forest | 0.688902 | 0.359555 | 0.792705 | 0.494714 | 0.805380 | 0.497479 | 0.124277 |
| XGBoost | 0.725975 | 0.390773 | 0.762510 | 0.516727 | 0.818271 | 0.520260 | 0.120836 |
| LightGBM | 0.725914 | 0.390773 | 0.763038 | 0.516848 | 0.818013 | 0.520207 | 0.120914 |
| CatBoost | 0.722172 | 0.386899 | 0.762906 | 0.513419 | 0.815750 | 0.515438 | 0.121531 |

These are cross-validation summary values, not independent-test metrics. LightGBM is the model recorded as selected in the saved configuration; the table should not be interpreted as showing that it has the highest value on every metric.

## 4. Files currently present in `output/`

| File | Recorded content |
|---|---|
| `CV_Feature_Counts_By_Fold.csv` | Feature counts at screening stages for each fold |
| `CV_Fold_Metrics_Threshold020.csv` | Per-fold metrics for the five compared models |
| `CV_Mean_SD_Threshold020.csv` | Mean and standard deviation of CV metrics |
| `CV_Selected_Features_By_Fold.csv` | Selected features for each fold |
| `Experiment_Configuration.json` | Selected model, threshold, feature list, split and screening settings |
| `Final_LightGBM_Gain.csv` | LightGBM gain, gain share, and cumulative gain |
| `Final_Selected_Features.json` | Ordered list of 33 selected features |
| `Final_Selected_Model.pkl` | Serialized selected model |
| `Final_Statistical_Screening.csv` | Statistical screening method, p-value, and effect size |
| `Independent_Test_Metrics.csv` | Independent-test evaluation metrics |
| `Independent_Test_Predictions.csv` | Actual labels and model predictions for test observations |
| `OOF_Threshold_Selection.csv` | Threshold-selection summary based on OOF predictions |
| `Training_OOF_Probabilities.csv` | OOF probabilities for the training observations |

## 5. Additional experiment variants in the notebook

The notebook contains additional code paths beyond the selected artifact snapshot:

| Notebook section | Experiment/output directory named in code | Purpose |
|---|---|---|
| Model development variant | `EXP_LEAKAGE_AWARE_RESULTS_baru` | Leakage-aware CV and threshold selection |
| Model development without `P1509` | `EXP_LEAKAGE_AWARE_RESULTS_TanpaP1509` | Feature-inclusion scenario comparison |
| Fixed threshold variant | `EXP_LEAKAGE_AWARE_RESULTS_TanpaP1509_Threshold_0.20` | Model comparison at fixed threshold 0.20 |
| Test validation | `FINAL_MODEL_TEST_VALIDATION` | Independent-test metrics, predictions, confusion matrix, and curves |
| Validation without `P1509` | `FINAL_MODEL_TEST_VALIDATION_TANPA_P1509` | Alternative validation scenario |
| SHAP analysis | `EXP_SHAP_LIGHTGBM_33` | Global, regional, local, and bootstrap SHAP outputs |
| Regional SHAP analysis | `EXP4B_LeakageAware_Regional_SHAP` | Regional feature values/ranking and workbook summaries |
| Bootstrap and rank correlation | `EXP4C_Bootstrap_CI_RankCorrelation` | Bootstrap confidence intervals and rank-correlation outputs |
| Grouped permutation | `Grouped_Permutation_Results` | Individual/grouped permutation-importance outputs |

These are output paths specified by notebook code. The corresponding folders are **not included** in the current ZIP, except for the root-level `output/` artifact folder described above. Do not mark these additional analyses as completed based on code presence alone.

## 6. Data and artifact availability

- `Stunting_Raw_Dataset.csv` is referenced by the notebook but is not included in the ZIP.
- `Train_Reconstructed_80.csv` and `Test_Reconstructed_20.csv` are generated by the notebook but are not included in the ZIP.
- The selected model, selected features, configuration, OOF files, CV summaries, and independent-test outputs are included under `output/`.
- SHAP and permutation-importance output directories are not included in the ZIP.

## 7. Notes and checks before calling the experiment final

1. The saved configuration selects LightGBM with threshold 0.20 and 33 features.
2. The selected feature list includes `P1509` and `P101`.
3. `P101` is also used as a province identifier in regional analyses. Confirm that its predictor role and grouping role are handled intentionally before interpreting regional SHAP results.
4. Keep the selected model, configuration, selected features, and metrics from the same run together.
5. The current independent-test CSV reports recall 0.770376, satisfying the configured minimum recall of 0.75.
6. The current ZIP does not contain SHAP or permutation-importance result files, even though related analysis code exists in the notebook.

## 8. Template for future runs

Append one entry for each new run rather than overwriting an earlier record.

```text
### EXP-XX — [Experiment name]

Date:
Notebook cell / script:
Input dataset:
Train split:
Test split:
P1509 included?:
Selected model:
Selected features:
Cross-validation:
Threshold:
Minimum recall:
Random state:

Metrics:
- Accuracy:
- Precision:
- Recall:
- F1:
- ROC-AUC:
- PR-AUC / Average Precision:
- Brier score:

Output directory:
Files generated:
Status: Planned / Running / Completed / Failed
Notes:
```
