# Methodology

This document describes the workflow implemented in `Ujicoba_INASS_Scenario_baru.ipynb` and the selected experiment artifacts currently stored in `output/`.

## 1. Research objective

The notebook develops binary machine-learning classifiers for individual-level stunting prediction using the SSGI 2024 dataset. It compares five model families, evaluates a selected model on an independent test set, and includes model-interpretation analyses using SHAP and permutation importance.

## 2. Dataset and target

The initial data-preparation cell reads `Stunting_Raw_Dataset.csv`.

- Target column: `Status`
- `Status = 1`: stunting, encoded as positive class `1`
- `Status = 2`: non-stunting, encoded as negative class `0`

The split-preparation code checks for target-derived or potentially leakage-related variables named `P1512`, `P4072_Anak`, and `P404_Anak`.

The current selected feature configuration contains 33 features. The exact ordered list is stored in `output/Final_Selected_Features.json` and repeated in `output/Experiment_Configuration.json`.

## 3. Train-test split

The notebook reconstructs the split before preprocessing and model evaluation:

| Parameter | Value |
|---|---|
| Training proportion | 80% |
| Test proportion | 20% |
| Split method | Stratified train-test split |
| Stratification target | `Status` |
| Random state | `42` |

The split code writes `Train_Reconstructed_80.csv` and `Test_Reconstructed_20.csv`. The raw dataset and reconstructed split CSV files are not included in the supplied repository ZIP.

## 4. Leakage-aware cross-validation and feature screening

The model-development workflow uses stratified 5-fold cross-validation. Preprocessing and feature screening are performed using each fold's training partition, with the validation partition held out for out-of-fold predictions.

The screening configuration recorded in `Experiment_Configuration.json` includes:

| Screening step | Configuration |
|---|---:|
| Statistical screening p-value threshold | 0.05 |
| Near-zero-variance frequency ratio | 19 |
| Near-zero-variance unique-value percentage | 10% |
| Numeric correlation threshold | 0.90 |
| LightGBM cumulative gain threshold | 0.95 |

The workflow records screening and feature-selection information in:

- `Final_Statistical_Screening.csv`
- `Final_LightGBM_Gain.csv`
- `CV_Feature_Counts_By_Fold.csv`
- `CV_Selected_Features_By_Fold.csv`
- `Final_Selected_Features.json`

The selected feature list has 33 entries. The configuration includes `P1509` and `P101`. Since `P101` is also used as a province identifier in regional analyses, its role should be explicitly checked and documented when interpreting regional SHAP results.

## 5. Model development

The notebook compares five classifiers:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM
5. CatBoost

The cross-validation configuration is `StratifiedKFold` with 5 splits, shuffling enabled, and `random_state=42`.

The saved cross-validation summaries are:

- `CV_Fold_Metrics_Threshold020.csv`
- `CV_Mean_SD_Threshold020.csv`
- `Training_OOF_Probabilities.csv`

The current saved experiment identifies LightGBM as the selected model. The serialized estimator is `Final_Selected_Model.pkl`.

## 6. Threshold selection

The selected experiment uses out-of-fold predicted probabilities to assess candidate thresholds under a minimum-recall constraint.

- Candidate threshold range: 0.05 to 0.50
- Step size: 0.01
- Minimum recall constraint: 0.75
- Selected model in the saved configuration: LightGBM
- Selected threshold: 0.20

The selected threshold is recorded in `Experiment_Configuration.json`. OOF threshold-selection results for the compared models are stored in `OOF_Threshold_Selection.csv`.

The notebook also contains other experiment variants, including a fixed-threshold scenario and alternative threshold validation cells. Those variants must be treated separately from the selected artifact described here.

## 7. Independent test evaluation

The selected model is evaluated on the independent test partition using the saved threshold. The artifact files are:

- `Independent_Test_Metrics.csv`
- `Independent_Test_Predictions.csv`

The independent-test metrics currently recorded are:

| Metric | Value |
|---|---:|
| Accuracy | 0.724723 |
| Precision | 0.390339 |
| Recall | 0.770376 |
| Specificity | 0.713866 |
| F1-score | 0.518142 |
| ROC-AUC | 0.817613 |
| PR-AUC / Average Precision | 0.517680 |
| Brier score | 0.121069 |

The saved metrics indicate that the minimum recall constraint of 0.75 was met (`Recall_Constraint_Met = True`).

## 8. SHAP interpretation

The notebook contains SHAP analysis code for the selected LightGBM model. The intended analysis includes:

- Global feature importance based on mean absolute SHAP values.
- Regional feature-contribution summaries.
- Local explanations for selected individual predictions.
- Bootstrap-based uncertainty summaries and feature-rank stability.
- Pairwise Spearman rank comparisons across provinces.

The SHAP cells define output directories such as `EXP_SHAP_LIGHTGBM_33`, `EXP4B_LeakageAware_Regional_SHAP`, and `EXP4C_Bootstrap_CI_RankCorrelation`.

These SHAP output directories are not present in the supplied ZIP. The methodology is implemented in the notebook, but the corresponding generated result files should only be reported as completed after the relevant cells have been run and their outputs checked.

## 9. Feature missingness and association

The notebook contains additional analysis of missing values and pairwise feature associations. Depending on variable types, the code uses measures such as Spearman correlation, Cramér's V, and correlation ratio.

These are descriptive association analyses and do not establish causality. Their generated files are not included in the current ZIP.

## 10. Permutation importance

The notebook includes individual and grouped permutation-importance workflows. The code evaluates changes in Average Precision and ROC-AUC after permuting features or feature groups.

Two implementations use different repeat counts:
- One grouped permutation workflow uses 100 repeats.
- A baseline-reconstruction/grouped workflow uses 30 repeats.

The relevant notebook cells use output locations such as `Grouped_Permutation_Results`. The generated permutation-importance outputs are not present in the supplied ZIP. Baseline checks must pass before interpreting the importance results.

Grouped feature sets may overlap; grouped importance values are therefore not necessarily additive.

## 11. Reproducibility considerations

1. Keep `Final_Selected_Model.pkl`, `Final_Selected_Features.json`, `Experiment_Configuration.json`, and the corresponding evaluation files from the same run.
2. Use the exact dataset version and split that correspond to the selected model.
3. Fit preprocessing and feature selection on training data only.
4. Do not tune the model or threshold using independent-test labels.
5. Record whether `P1509` is included and which threshold is applied in each experimental variant.
6. Check the role of `P101` in both the selected feature list and regional grouping before interpreting regional explanations.
7. Distinguish implemented notebook code from output artifacts that have actually been generated and verified.

## 12. Limitations

This document is based on the notebook and files included in the supplied repository archive. The raw dataset is not included. The `output/` directory contains model-development and independent-test artifacts, but it does not contain the generated SHAP or permutation-importance result folders. The reported metrics describe only the saved selected experiment and should not be generalized to other notebook variants.
