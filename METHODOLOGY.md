# Methodology

This document describes the methodology implemented in `Experiment_INASS_New_Scenario.ipynb` and the experiment artifacts included in the `A-Multi-Level-SHAP-Analysis` repository.

The study focuses on stunting-status classification using machine learning, model evaluation on an independent test set, and model interpretability through global, local, and regional SHAP analysis. Further analyses examine feature-ranking stability, bootstrap confidence intervals, cross-provincial Spearman rank correlation, and grouped permutation importance. The notebook also contains two alternative leakage-aware model-development scenarios that exclude `P1509`.

> **Scope:** This document distinguishes the stored model configuration, the analysis procedures used in each experiment, and the results that are actually available as artifacts. Results from one experiment should not automatically be assumed to apply to another experiment.

## 1. Research Objectives

The objectives of this study are to:

1. Develop and compare machine-learning models for stunting-status classification.
2. Reduce the risk of data leakage by conducting preprocessing and feature screening using training data.
3. Select the model and classification threshold based on out-of-fold (OOF) predictions while considering a minimum recall constraint.
4. Evaluate the selected model using an independent test set.
5. Explain feature contributions to model predictions using SHAP at the global and local levels.
6. Analyze feature-contribution patterns across provinces and assess feature-ranking stability using bootstrap resampling and Spearman correlation.

This study is an experimental machine-learning workflow, not a clinical prediction application.

## 2. Dataset and Target Definition

### 2.1 Dataset

The notebook refers to the SSGI 2024 dataset, with `Stunting_Raw_Dataset.csv` as the initial input file. The raw dataset is not included in the repository archive that was inspected. Access to the dataset must therefore be provided separately, in accordance with applicable data-use and privacy requirements.

### 2.2 Target variable

The target column is `Status`, mapped as follows:

| Original value | Category | Binary label |
|---|---|---:|
| `1` | Stunting | `1` (positive class) |
| `2` | Non-stunting | `0` (negative class) |

Under this mapping, stunting is treated as the positive class when calculating precision, recall, F1-score, and the confusion matrix.

### 2.3 Potential leakage variables

The code checks variables identified as target-derived or potentially associated with data leakage:

- `P1512`
- `P404_Anak`
- `P4072_Anak`

In the SHAP audit, none of these variables was found in the list of 33 selected features (`leakage_features_found_in_selected_list` was empty).

## 3. Dataset Splitting

The notebook reconstructs the data split using the following configuration:

| Parameter | Configuration |
|---|---|
| Training set | 80% |
| Independent test set | 20% |
| Splitting method | Stratified train-test split |
| Stratification target | `Status` |
| Random state | `42` |

The reconstructed files referenced by the configuration are:

- `Train_Reconstructed_80.csv`
- `Test_Reconstructed_20.csv`

According to the validation metadata, the number of observations is:

| Partition | Number of observations |
|---|---:|
| Training | 197,208 |
| Independent test | 49,303 |
| Total | 246,511 |

The independent test set contains 9,472 stunting observations and 39,831 non-stunting observations.

## 4. Leakage-Aware Preprocessing and Feature Screening

Model development uses stratified 5-fold cross-validation. Preprocessing and feature screening are performed on the training portion of each fold and then applied to that fold's validation portion to obtain out-of-fold (OOF) predictions.

The screening configuration stored in `EXP_LEAKAGE_AWARE_RESULTS/Experiment_Configuration.json` includes:

| Stage | Configuration |
|---|---:|
| Statistical screening p-value | `0.05` |
| Near-zero-variance frequency ratio | `19` |
| Near-zero-variance unique-value percentage | `10%` |
| Numeric correlation threshold | `0.90` |
| LightGBM cumulative gain threshold | `0.95` |

The procedures recorded in the code include:

1. Median imputation for numerical features.
2. Most-frequent-value imputation for categorical features.
3. Statistical screening using tests selected according to feature type, including the Mann–Whitney U test, chi-square test, and point-biserial correlation.
4. Near-zero-variance screening.
5. Correlation screening for numerical features.
6. Feature selection based on cumulative LightGBM gain.

The screening and feature-selection results are stored in:

- `EXP_LEAKAGE_AWARE_RESULTS/Final_Statistical_Screening.csv`
- `EXP_LEAKAGE_AWARE_RESULTS/Final_LightGBM_Gain.csv`
- `EXP_LEAKAGE_AWARE_RESULTS/CV_Feature_Counts_By_Fold.csv`
- `EXP_LEAKAGE_AWARE_RESULTS/CV_Selected_Features_By_Fold.csv`
- `EXP_LEAKAGE_AWARE_RESULTS/Final_Selected_Features.json`

The selected-feature list stored in the main model configuration contains 33 features.

## 5. Model Development and Selection

### 5.1 Algorithms

The notebook compares five classification algorithms:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM
5. CatBoost

### 5.2 Cross-validation

Model-development evaluation uses `StratifiedKFold` with the following configuration:

- Number of folds: `5`
- Shuffling: enabled
- Random state: `42`

Cross-validation metrics are calculated for each fold and summarized using the mean and standard deviation.

Available artifacts:

- `EXP_LEAKAGE_AWARE_RESULTS/CV_Fold_Metrics_Threshold020.csv`
- `EXP_LEAKAGE_AWARE_RESULTS/CV_Mean_SD_Threshold020.csv`
- `EXP_LEAKAGE_AWARE_RESULTS/Training_OOF_Probabilities.csv`

### 5.3 Threshold selection

The main experiment configuration uses OOF probabilities to evaluate candidate classification thresholds:

- Threshold range: `0.05` to `0.50`
- Step size: `0.01`
- Minimum recall constraint: `0.75`

The threshold is selected using OOF predictions on the training data, rather than by optimizing results on the independent test set.

The threshold-selection results are stored in `EXP_LEAKAGE_AWARE_RESULTS/OOF_Threshold_Selection.csv`.

### 5.4 Selected model

The configuration stored in `EXP_LEAKAGE_AWARE_RESULTS/Experiment_Configuration.json` records the following:

| Parameter | Value |
|---|---|
| Selected model | LightGBM |
| Selected threshold | `0.20` |
| Selected feature count | `33` |
| Cross-validation | Stratified 5-Fold |
| Minimum recall constraint | `0.75` |
| Random state | `42` |

The corresponding model artifacts and selected-feature list are:

- `EXP_LEAKAGE_AWARE_RESULTS/Final_Selected_Model.pkl`
- `EXP_LEAKAGE_AWARE_RESULTS/Final_Selected_Features.json`
- `EXP_LEAKAGE_AWARE_RESULTS/Experiment_Configuration.json`

This configuration serves as the reference for subsequent validation and model-interpretation experiments, provided that the artifacts originate from the same run.

## 6. Independent Test Validation

The selected model is evaluated using an independent test set that was not used for feature selection, model selection, or threshold optimization.

According to `Validation_Run_Notes.txt`, preprocessing for validation is reconstructed under the following conditions:

- Imputers and encoders are fitted on the training data only.
- The fitted training transformations are applied to the independent test data.
- The independent test set is used for final evaluation.
- The validated model is LightGBM with a threshold of `0.20`.
- The model uses 33 features: 4 numerical and 29 categorical features.

The calculated metrics include:

- Accuracy
- Precision
- Recall / Sensitivity
- Specificity
- Negative Predictive Value (NPV)
- F1-score
- ROC-AUC
- PR-AUC / Average Precision
- Brier score
- Confusion matrix

### 6.1 Independent test results

According to `FINAL_MODEL_TEST_VALIDATION/FINAL_MODEL_TEST_VALIDATION/Independent_Test_Validation_Metrics.csv`, the evaluation results are:

| Metric | Result |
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
| Threshold | 0.20 |

Confusion matrix:

| | Predicted non-stunting | Predicted stunting |
|---|---:|---:|
| Actual non-stunting | TN = 28,434 | FP = 11,397 |
| Actual stunting | FN = 2,175 | TP = 7,297 |

The independent-test recall is 0.770376, meeting the minimum recall constraint of 0.75 recorded in the experiment configuration.

### 6.2 Validation outputs

The folder `FINAL_MODEL_TEST_VALIDATION/FINAL_MODEL_TEST_VALIDATION/` contains:

- `Independent_Test_Validation_Metrics.csv`
- `Independent_Test_Validation_Predictions.csv`
- `Independent_Test_Confusion_Matrix.csv`
- `Independent_Test_ROC_Curve.png`
- `Independent_Test_PR_Curve.png`
- `Independent_Test_Calibration_Curve.png`
- `Validation_Run_Notes.txt`

## 7. Global and Local SHAP Analysis

The `EXP_SHAP_LIGHTGBM_33` experiment explains predictions from the selected LightGBM model using SHAP.

The audit recorded in `SHAP_Analysis_Audit.json` contains:

| Parameter | Value |
|---|---|
| Model | LightGBM |
| Selected threshold | `0.20` |
| Training observations | 197,208 |
| Independent test observations | 49,303 |
| Selected features | 33 |
| Random state | `42` |
| Minimum province sample size | `30` |
| Bootstrap replicates (audit configuration) | `1,000` |

### 7.1 Global SHAP

Global feature importance is calculated using mean absolute SHAP values. The results are used to rank the overall contribution of each feature.

Main files:

- `EXP_SHAP_LIGHTGBM_33/Global_SHAP_Importance.csv`
- `EXP_SHAP_LIGHTGBM_33/Global_SHAP_Bar.png`
- `EXP_SHAP_LIGHTGBM_33/Global_SHAP_Summary.png`

In the included global-importance file, `P1509` is recorded as the feature with the highest mean absolute SHAP value.

### 7.2 Local SHAP

Local analysis explains feature contributions for individual observations. The audit records the selection of one observation for each available outcome category: TP, TN, FP, and FN. Each observation is selected based on having a predicted probability closest to the fixed threshold.

The resulting files include:

- `Local_SHAP_Waterfall_TP.png`
- `Local_SHAP_Waterfall_TN.png`
- `Local_SHAP_Waterfall_FP.png`
- `Local_SHAP_Waterfall_FN.png`
- `Local_TP_TN_FP_FN_Contributions.csv`

The SHAP-sign interpretation in the audit states that a positive SHAP value moves the model output toward the stunting class, whereas a negative value moves the output away from the stunting class. For tree-based models, SHAP values may be expressed in raw model-output units (often log-odds), depending on the versions of SHAP and LightGBM used.

### 7.3 SHAP values and regional outputs

Additional artifacts in this folder include:

- `SHAP_Values_Independent_Test.csv`
- `SHAP_Values_Independent_Test.npy`
- `Regional_SHAP_Importance.csv`
- `Regional_SHAP_MeanAbs_Wide.csv`
- `Regional_SHAP_Heatmap.png`
- `Regional_Bootstrap_CI_Rank_Stability.csv`
- `Regional_Rank_Spearman_Pairwise.csv`

This folder contains global, local, and regional analyses from one SHAP workflow. The more structured and separately documented regional analyses are described in the following sections.

## 8. Leakage-Aware Regional SHAP Analysis

The `EXP4B_LeakageAware_Regional_SHAP` experiment focuses on comparing feature contributions across provinces.

According to `EXP4B_Run_Metadata.csv`, the analysis configuration is:

| Parameter | Value |
|---|---|
| Model class | `LGBMClassifier` |
| Training observations | 197,208 |
| Independent test observations | 49,303 |
| Number of model features | 33 |
| Number of regions | 36 |
| Threshold | `0.20` |
| Target column | `Status` |
| Region column | `P101` |
| Preprocessing | Median imputation for numerical features; most-frequent imputation and `OrdinalEncoder` for categorical features, fitted on training data |

The analysis calculates mean absolute SHAP values and feature rankings for each province. The results are also summarized to assess ranking consistency across regions.

Main artifacts:

- `EXP4B_Run_Metadata.csv`
- `Regional_SHAP_Individual_Values.csv`
- `Regional_SHAP_Individual_Values1.csv`
- `Regional_SHAP_Individual_Values1.xlsx`
- `Regional_SHAP_Feature_Ranking.xlsx`
- `Regional_SHAP_Importance_Percentage.xlsx`
- `Regional_SHAP_MeanAbsolute_Matrix.xlsx`
- `Regional_SHAP_Ranking_Stability.xlsx`
- `Regional_SHAP_Top10.xlsx`
- `Regional_SHAP_Top10_Consistency.xlsx`

The included regional results cover 36 provinces. The ranking-stability summary reports mean rank, median rank, rank standard deviation, and the number and percentage of provinces in which a feature appears in the Top 5 or Top 10.

## 9. Bootstrap Confidence Intervals and Rank Correlation

The `EXP4C_Bootstrap_CI_RankCorrelation` experiment extends the regional analysis by estimating uncertainty in mean absolute SHAP values and feature-ranking stability.

The configuration recorded in the `EXP4C_Metadata` sheet of the resulting workbook is:

| Parameter | Value |
|---|---|
| Input file | `Regional_SHAP_Individual_Values1.xlsx` |
| Province identifier | `P101` |
| Number of SHAP features | `32` |
| Number of provinces | `36` |
| Independent test observations | 49,303 |
| Bootstrap iterations | 1,000 |
| Confidence level | 95% |
| Random seed | 42 |
| Minimum province sample size | 30 |
| Bootstrap method | Row-level nonparametric bootstrap within each province |
| Model retraining | No |
| Threshold optimization | No |

### 9.1 Bootstrap confidence intervals

Bootstrap resampling is performed at the observation level within each province to estimate the distribution of mean absolute SHAP values and their 95% confidence intervals.

Main files:

- `EXP4C_Bootstrap_Feature_CI.csv`
- `EXP4C_Bootstrap_Rank_CI.csv`
- `EXP4C_Bootstrap_CI_RankCorrelation_Results.xlsx`

### 9.2 Feature-rank stability

Ranking stability is summarized using observed rank, bootstrap rank, and the probability of a feature appearing in the Top 5 or Top 10.

Main files:

- `EXP4C_Rank_Summary.csv`
- `EXP4C_Rank_Matrix.csv`
- `Figure2_Top10_Rank_Bootstrap_CI.png`
- `Figure4_Top10_Ranking_Probability.png`

### 9.3 Cross-provincial rank correlation

Spearman correlation is used to compare feature-importance orderings across provinces.

Main files:

- `EXP4C_Pairwise_Spearman.csv`
- `EXP4C_Spearman_Matrix.csv`
- `Figure1_Spearman_Rank_Correlation_Heatmap.png`

The analysis of `P1509` also has separate outputs:

- `Figure3_P1509_SHAP_Bootstrap_CI.png`
- The `P1509_CI` sheet in the results workbook.

### 9.4 Important distinction in feature scope

The number of features differs between the EXP4B and EXP4C metadata:

- EXP4B records 33 model features.
- EXP4C records 32 SHAP features and explicitly identifies `P101` as the province identifier excluded from the SHAP features.

Therefore, EXP4C results should be interpreted as an analysis of 32 SHAP features after `P101` is treated as a regional identifier. This distinction must be preserved when reporting the experiments; the feature counts should not be treated as identical.

## 10. Permutation Importance

The notebook and standalone script contain code for individual and grouped permutation importance, using changes in metrics such as Average Precision and ROC-AUC to measure performance decreases after feature shuffling. The completed outputs are documented in `Grouped_Permutation_Results/` and its experiment log.

Grouped feature sets may overlap. Grouped permutation-importance values are not necessarily additive and should not be summed as total contributions.

## 11. Alternative Model-Development Scenarios Without P1509

Two additional model-development result sets are included. Both exclude `P1509` from the selected predictor list and record 44 selected features. They are separate scenarios and should not be merged into the original 33-feature LightGBM results.

### 11.1 EXP-07 — OOF-selected threshold

The `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` configuration records five-fold stratified cross-validation, random state `42`, an OOF threshold grid from `0.05` to `0.50` in increments of `0.01`, and a minimum-recall constraint of `0.75`. The selected model is XGBoost and the selected threshold is `0.16`.

Independent-test metrics include accuracy `0.596475`, precision `0.291097`, recall `0.766681`, F1-score `0.421976`, ROC-AUC `0.732770`, PR-AUC `0.405448`, and Brier score `0.137002`. The recorded recall constraint is met.

### 11.2 EXP-08 — Fixed threshold 0.20

The `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` configuration fixes the threshold at `0.20` and explicitly records no threshold optimization. No minimum-recall constraint is applied. Model selection is based on OOF F1, precision, and ROC-AUC; XGBoost is selected.

Independent-test metrics include accuracy `0.673854`, precision `0.327269`, recall `0.660895`, F1-score `0.437762`, ROC-AUC `0.732770`, PR-AUC `0.405448`, and Brier score `0.137002`.

### 11.3 Comparison and interpretation

EXP-07 and EXP-08 use the same named reconstructed training/test files and the same 44-feature selected list, but the threshold policy differs. EXP-07 prioritizes satisfying the minimum-recall constraint through OOF threshold selection; EXP-08 evaluates a fixed threshold of `0.20` without that constraint. The independent-test recall values are therefore not directly interpreted as constraint outcomes under a common protocol.

## 12. Experiment Sequence and Artifact Organization

The repository experiments are organized into five documentation stages:

| Experiment ID | Stage | Folder/artifact |
|---|---|---|
| EXP-01 | Model Development and Selection | `EXP_LEAKAGE_AWARE_RESULTS/` |
| EXP-02 | Independent Test Validation | `FINAL_MODEL_TEST_VALIDATION/` |
| EXP-03 | Global, Local, and Regional SHAP | `EXP_SHAP_LIGHTGBM_33/` |
| EXP-04 | Leakage-Aware Regional SHAP | `EXP4B_LeakageAware_Regional_SHAP/` |
| EXP-05 | Bootstrap CI and Rank Correlation | `EXP4C_Bootstrap_CI_RankCorrelation/` |
| EXP-06 | Baseline Reconstruction and Grouped Permutation Importance | `Grouped_Permutation_Results/` |
| EXP-07 | Model Development Without P1509; OOF Threshold Selection | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` |
| EXP-08 | Model Development Without P1509; Fixed Threshold 0.20 | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` |

Each stage has separate output files and an experiment log. The root-level `EXPERIMENT_LOG.md` serves as a summary index that directs readers to the detailed log for each stage.

## 13. Reproducibility and Interpretation Notes

1. Use the model, feature list, configuration, training data, and test data from the same experiment run.
2. The independent test set must only be used for final evaluation, not for feature selection, model selection, or threshold optimization.
3. Fit preprocessing and feature selection using training data only.
4. Record whether `P1509` is included and which threshold is used for each scenario.
5. Distinguish the 33 model features used in EXP4B from the 32 SHAP features used in EXP4C, according to the metadata for each experiment.
6. `P101` is used as the province identifier in EXP4B/EXP4C; its role must be considered when comparing feature lists and ranking results.
7. SHAP explains feature contributions to model outputs; it does not establish causal relationships.
8. Bootstrap confidence intervals describe statistical uncertainty in SHAP summaries under the specified resampling procedure; they are not intervals of clinical uncertainty.
9. Permutation importance is not reported as an available result because its output artifacts were not found in the latest archive.
10. Full reproducibility requires the raw dataset and reconstructed training/test files from the same version used in the stored model run.

## 14. Limitations

- The raw dataset is not included in the repository archive.
- Reported results apply only to the experiment artifacts and configurations specified in this document.
- The difference in feature scope between EXP4B and EXP4C must be considered when comparing regional results.
- SHAP and permutation importance interpret model behavior; they do not provide causal evidence.
- The repository is a machine-learning research project and is not intended to function as a diagnostic system or replace assessment by healthcare professionals.
- EXP-07 and EXP-08 are separate P1509-excluded scenarios; their threshold policies and metrics must be reported separately.
