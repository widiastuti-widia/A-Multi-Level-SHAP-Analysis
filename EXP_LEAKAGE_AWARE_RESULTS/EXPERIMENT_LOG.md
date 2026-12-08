# EXP-01 — Model Development & Selection

## 1. Objective

Develop and compare binary classifiers for stunting prediction, apply leakage-aware preprocessing and feature screening within cross-validation, and select a model and decision threshold using out-of-fold (OOF) predictions.

## 2. Input and split

The saved experiment configuration in `EXP_LEAKAGE_AWARE_RESULTS/Experiment_Configuration.json` references:

- Training file: `Train_Reconstructed_80.csv`
- Test file: `Test_Reconstructed_20.csv`
- Random state: `42`
- Cross-validation: stratified 5-fold

The target is `Status`, mapped as `1 = stunting` (positive class) and `2 = non-stunting` (negative class).

## 3. Models compared

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

The saved CV summary evaluates all five models at threshold 0.20. Threshold selection is also recorded separately in `OOF_Threshold_Selection.csv`.

## 4. Leakage-aware feature screening

The experiment configuration records:

| Setting | Value |
|---|---:|
| Statistical screening p-value | 0.05 |
| NZV frequency ratio | 19 |
| NZV unique percentage | 10% |
| Numeric correlation threshold | 0.90 |
| LightGBM cumulative gain threshold | 0.95 |

Preprocessing and screening are performed within the training folds. The independent test partition is not used to select features or tune the threshold.

## 5. Threshold selection and selected model

The OOF threshold grid ranges from 0.05 to 0.50 in increments of 0.01, with a minimum recall constraint of 0.75.

The saved configuration identifies:

| Item | Selected value |
|---|---|
| Model | LightGBM |
| Threshold | 0.20 |
| Selected features | 33 |
| Minimum recall constraint | 0.75 |
| Random state | 42 |

The ordered feature list is stored in `EXP_LEAKAGE_AWARE_RESULTS/Final_Selected_Features.json`. The model is stored in `EXP_LEAKAGE_AWARE_RESULTS/Final_Selected_Model.pkl`.

## 6. Cross-validation results

Source: `EXP_LEAKAGE_AWARE_RESULTS/CV_Mean_SD_Threshold020.csv`. Values below are fold means at threshold 0.20.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.703557 | 0.358328 | 0.686682 | 0.470918 | 0.768011 | 0.440547 | 0.131839 |
| Random Forest | 0.688902 | 0.359555 | 0.792705 | 0.494714 | 0.805380 | 0.497479 | 0.124277 |
| XGBoost | 0.725975 | 0.390773 | 0.762510 | 0.516727 | 0.818271 | 0.520260 | 0.120836 |
| LightGBM | 0.725914 | 0.390773 | 0.763038 | 0.516848 | 0.818013 | 0.520207 | 0.120914 |
| CatBoost | 0.722172 | 0.386899 | 0.762906 | 0.513419 | 0.815750 | 0.515438 | 0.121531 |

These are cross-validation means, not independent-test metrics. LightGBM is the model recorded in the saved configuration; it does not lead every CV metric.

## 7. Output artifacts

Files in `EXP_LEAKAGE_AWARE_RESULTS/`:

| File | Description |
|---|---|
| `CV_Feature_Counts_By_Fold.csv` | Feature counts across screening stages and folds |
| `CV_Fold_Metrics_Threshold020.csv` | Metrics for each model and fold |
| `CV_Mean_SD_Threshold020.csv` | Mean and standard deviation of CV metrics |
| `CV_Selected_Features_By_Fold.csv` | Features selected in each fold |
| `Experiment_Configuration.json` | Split, screening, model, and threshold configuration |
| `Final_LightGBM_Gain.csv` | LightGBM gain-based feature importance |
| `Final_Selected_Features.json` | Ordered list of 33 selected features |
| `Final_Selected_Model.pkl` | Serialized selected LightGBM model |
| `Final_Statistical_Screening.csv` | Statistical screening results |
| `Independent_Test_Metrics.csv` | Independent-test metric record generated with this run |
| `Independent_Test_Predictions.csv` | Independent-test predictions |
| `OOF_Threshold_Selection.csv` | OOF threshold-selection summary |
| `Training_OOF_Probabilities.csv` | OOF probabilities for training observations |

## 8. Reproducibility notes

- Keep the model, feature list, configuration, and evaluation outputs from the same run together.
- The selected feature list contains `P1509` and `P101`.
- Other notebook variants exist, including scenarios without `P1509` and fixed-threshold runs. They are not interchangeable with this saved configuration.
- The raw dataset and reconstructed split CSV files are referenced by the workflow but are not included in the supplied repository ZIP.

## 9. Status

**Artifact status:** Saved model-development artifacts are present in the repository's `EXP_LEAKAGE_AWARE_RESULTS/` directory.

**Interpretation:** The selected model and threshold are those recorded in the saved experiment configuration. Do not infer that LightGBM is best on every metric from the CV table.
