# EXP-08 — Leakage-Aware Model Development Without P1509 (Fixed Threshold 0.20)

## 1. Purpose

This experiment evaluates the leakage-aware model-development workflow after excluding `P1509`, with the classification threshold fixed at `0.20` throughout model comparison and independent-test evaluation.

Unlike EXP-07, this scenario does not search for an OOF threshold and does not apply a minimum-recall constraint. The threshold is fixed by design, and model comparison uses training OOF metrics at that threshold.

## 2. Input Data and Target

The configuration records:

- `Train_Reconstructed_80_1_P1509.csv`
- `Test_Reconstructed_20_1_P1509.csv`

Target mapping:

- `Status = 1`: stunting (positive class)
- `Status = 2`: non-stunting (negative class)

The reconstructed datasets are not included in the supplied result archive.

## 3. Configuration

| Parameter | Recorded value |
|---|---|
| Excluded predictor | `P1509` |
| Training observations | 197,208 (matching reconstructed split) |
| Independent test observations | 49,303 |
| Cross-validation | Stratified 5-Fold |
| Random state | `42` |
| Threshold selection | Fixed threshold; no optimization |
| Fixed threshold | `0.20` |
| Model selection criteria | F1, Precision, ROC-AUC |
| Selected model | XGBoost |
| Selected threshold | `0.20` |
| Selected feature count | 44 |

The saved configuration records the same general screening settings as EXP-07: statistical screening p-value `0.05`, near-zero-variance frequency ratio `19`, unique-value percentage `10%`, numeric correlation threshold `0.90`, and cumulative LightGBM gain threshold `0.95`.

## 4. Cross-Validation Model Comparison

The `OOF_Model_Comparison_Threshold020.csv` file compares the five models at the fixed threshold:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.674379 | 0.316483 | 0.599161 | 0.414188 | 0.705025 | 0.367270 |
| Random Forest | 0.633286 | 0.302268 | 0.694600 | 0.421230 | 0.720089 | 0.389348 |
| XGBoost | 0.674927 | 0.327889 | 0.659180 | 0.437939 | 0.733138 | 0.400987 |
| LightGBM | 0.674582 | 0.327225 | 0.657015 | 0.436869 | 0.732617 | 0.399661 |
| CatBoost | 0.672640 | 0.325467 | 0.656329 | 0.435149 | 0.730480 | 0.397752 |

XGBoost has the highest recorded F1 and ROC-AUC among the listed models in this OOF comparison, consistent with the selected model in the saved configuration.

## 5. Independent-Test Results

The supplied `Independent_Test_Metrics.csv` reports:

| Metric | Value |
|---|---:|
| Threshold | 0.20 |
| Model | XGBoost |
| Accuracy | 0.673854 |
| Precision | 0.327269 |
| Recall | 0.660895 |
| Specificity | 0.676935 |
| F1-score | 0.437762 |
| ROC-AUC | 0.732770 |
| PR-AUC / Average Precision | 0.405448 |
| Brier score | 0.137002 |

Confusion matrix:

| | Predicted non-stunting | Predicted stunting |
|---|---:|---:|
| Actual non-stunting | TN = 26,963 | FP = 12,868 |
| Actual stunting | FN = 3,212 | TP = 6,260 |

No minimum-recall constraint is recorded for this fixed-threshold scenario. Its independent-test recall is therefore reported as observed, not as a constraint-passing result.

## 6. Output Inventory

The supplied `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` archive contains:

- `Experiment_Configuration.json`
- `Final_Selected_Features.json`
- `Final_Selected_Model_P1509_0.20.pkl`
- `Final_Statistical_Screening.csv`
- `Final_LightGBM_Gain.csv`
- `CV_Feature_Counts_By_Fold.csv`
- `CV_Selected_Features_By_Fold.csv`
- `CV_Fold_Metrics_Threshold020.csv`
- `CV_Mean_SD_Threshold020.csv`
- `CV_Mean_SD_Threshold020_Display.csv`
- `OOF_Model_Comparison_Threshold020.csv`
- `Training_OOF_Probabilities.csv`
- `Independent_Test_Metrics.csv`
- `Independent_Test_Predictions.csv`

## 7. Interpretation and Limitations

- This is a separate scenario from EXP-07: threshold `0.20` is fixed and is not optimized using OOF predictions.
- No minimum-recall constraint is applied in this experiment.
- The selected model is XGBoost with 44 features after excluding `P1509`.
- The independent-test recall (0.660895) is below 0.75, but 0.75 is not a target constraint in this fixed-threshold scenario.
- EXP-07 and EXP-08 use the same stated reconstructed train/test filenames and selected feature list, but differ in threshold policy and selected threshold.
- The archive does not include reconstructed input CSVs; reproducibility requires the matching input data and code.
- Permutation-based or SHAP interpretation results should not be attributed to this model unless they are generated using this exact saved model and feature configuration.
