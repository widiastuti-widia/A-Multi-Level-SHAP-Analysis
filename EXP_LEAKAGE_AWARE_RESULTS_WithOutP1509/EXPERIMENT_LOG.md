# EXP-07 — Leakage-Aware Model Development Without P1509 (OOF Threshold Selection)

## 1. Purpose

This experiment evaluates the leakage-aware model-development workflow after excluding `P1509` from the predictor set. It uses a stratified five-fold cross-validation workflow, generates out-of-fold (OOF) probabilities, selects a threshold subject to a minimum-recall constraint, and evaluates the selected model on the independent test set.

This is an alternative modeling scenario to the original 33-feature LightGBM configuration. It should not be treated as a continuation of that original model or as a direct replacement without comparing the experiment scope and validation results.

## 2. Input Data and Target

The configuration records these reconstructed data files:

- `Train_Reconstructed_80_1_P1509.csv`
- `Test_Reconstructed_20_1_P1509.csv`

The target is `Status`, mapped as:

- `1` = stunting (positive class)
- `2` = non-stunting (negative class)

The supplied archive does not include the reconstructed datasets themselves.

## 3. Configuration

| Parameter | Recorded value |
|---|---|
| Excluded predictor | `P1509` |
| Training observations | 197,208 (matching reconstructed split) |
| Independent test observations | 49,303 |
| Cross-validation | Stratified 5-Fold |
| Random state | `42` |
| Threshold grid | `0.05`–`0.50`, step `0.01` |
| Minimum recall constraint | `0.75` |
| Selected model | XGBoost |
| Selected threshold | `0.16` |
| Selected feature count | 44 |
| Model selection outcome | Selected from OOF/model-development workflow |

The configuration retains the screening settings: statistical screening p-value `0.05`, near-zero-variance frequency ratio `19`, unique-value percentage `10%`, numeric correlation threshold `0.90`, and cumulative LightGBM gain threshold `0.95`.

## 4. Independent-Test Results

The included `Independent_Test_Metrics.csv` reports:

| Metric | Value |
|---|---:|
| Threshold | 0.16 |
| Model | XGBoost |
| Accuracy | 0.596475 |
| Precision | 0.291097 |
| Recall | 0.766681 |
| Specificity | 0.556000 |
| F1-score | 0.421976 |
| ROC-AUC | 0.732770 |
| PR-AUC / Average Precision | 0.405448 |
| Brier score | 0.137002 |

Confusion matrix:

| | Predicted non-stunting | Predicted stunting |
|---|---:|---:|
| Actual non-stunting | TN = 22,146 | FP = 17,685 |
| Actual stunting | FN = 2,210 | TP = 7,262 |

The recorded recall constraint is met (`Recall_Constraint_Met = True`). The selected threshold is derived from the OOF threshold-selection process, not optimized on the independent test set.

## 5. Cross-Validation Comparison

The supplied `CV_Mean_SD_Threshold020.csv` contains fold-aggregated model metrics at the 0.20 comparison threshold. It reports the following ROC-AUC means:

| Model | ROC-AUC mean | PR-AUC mean | Recall mean |
|---|---:|---:|---:|
| XGBoost | 0.733151 | 0.401394 | 0.659180 |
| LightGBM | 0.732630 | 0.400099 | 0.657015 |
| CatBoost | 0.730494 | 0.398096 | 0.656329 |
| Random Forest | 0.720110 | 0.389610 | 0.694600 |
| Logistic Regression | 0.705043 | 0.367491 | 0.599161 |

These comparison metrics are recorded at threshold 0.20 and should not be conflated with the selected independent-test threshold of 0.16.

## 6. Output Inventory

The supplied `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` archive contains:

- `Experiment_Configuration.json`
- `Final_Selected_Features.json`
- `Final_Selected_Model_P1509.pkl`
- `Final_Statistical_Screening.csv`
- `Final_LightGBM_Gain.csv`
- `CV_Feature_Counts_By_Fold.csv`
- `CV_Selected_Features_By_Fold.csv`
- `CV_Fold_Metrics_Threshold020.csv`
- `CV_Mean_SD_Threshold020.csv`
- `OOF_Threshold_Selection.csv`
- `Training_OOF_Probabilities.csv`
- `Independent_Test_Metrics.csv`
- `Independent_Test_Predictions.csv`

## 7. Interpretation and Limitations

- Removing `P1509` changes the predictor set and therefore defines a separate modeling scenario.
- The model selected in this archive is XGBoost, not the LightGBM selected in the original 33-feature configuration.
- The independent-test recall meets the configured minimum of 0.75, but accuracy and precision are lower than the original model's reported independent-test values. These are different model scenarios and should be compared with care.
- The CV comparison file is labeled `Threshold020`; its metrics should not be presented as if they were calculated at the selected threshold of 0.16.
- The archive does not contain the reconstructed input CSVs, so complete reproduction requires the matching data files and code.
- This experiment is predictive and explanatory; it does not establish causal effects.
