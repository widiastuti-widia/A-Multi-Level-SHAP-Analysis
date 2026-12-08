# A-Multi-Level-SHAP-Analysis

## Overview

This repository contains a machine-learning research workflow for individual-level stunting-status classification using the SSGI 2024 dataset. It includes data preparation, leakage-aware preprocessing and feature screening, comparison of five classifiers, out-of-fold (OOF) threshold selection, independent test validation, and model interpretation using SHAP.

The interpretation experiments cover global and local SHAP explanations, province-level SHAP summaries, leakage-aware regional feature ranking, bootstrap confidence intervals, and cross-provincial Spearman rank correlation.

This repository is intended for research and experimentation. It is not a deployed prediction application or a clinical diagnostic system.

## Target Definition

The target variable is `Status`, mapped as follows:

| Original value | Class | Binary label |
|---|---|---:|
| `1` | Stunting | `1` (positive class) |
| `2` | Non-stunting | `0` (negative class) |

Stunting is treated as the positive class when calculating classification metrics.

## Main Workflow

1. Reconstruct a stratified 80:20 training-test split using `random_state=42`.
2. Perform preprocessing and feature screening within the training folds to reduce data-leakage risk.
3. Compare Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost using stratified 5-fold cross-validation.
4. Select a classification threshold from OOF predictions while applying a minimum-recall constraint.
5. Evaluate the selected model on an independent test set.
6. Perform global and local SHAP analysis for the selected LightGBM model.
7. Examine SHAP feature contributions and feature rankings across provinces.
8. Estimate within-province bootstrap confidence intervals and compare provincial feature rankings using Spearman rank correlation.

For the detailed methodology, see [METHODOLOGY.md](METHODOLOGY.md). For the experiment sequence and links to the detailed experiment logs, see [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## Selected Model Configuration

The saved configuration in `output/Experiment_Configuration.json` records:

| Parameter | Value |
|---|---|
| Selected model | LightGBM |
| Selected threshold | `0.20` |
| Selected feature count | `33` |
| Cross-validation | Stratified 5-Fold |
| Minimum-recall constraint | `0.75` |
| Random state | `42` |

LightGBM is the model recorded in the saved configuration. It should not be interpreted as the best-performing model on every cross-validation metric; consult `output/CV_Mean_SD_Threshold020.csv` and the EXP-01 log for the model comparison.

## Independent Test Validation

The independent test validation artifacts are stored directly in `FINAL_MODEL_TEST_VALIDATION/`.

The validation set contains 49,303 observations. The recorded results are:

| Metric | Value |
|---|---:|
| Accuracy | 0.724723 |
| Precision | 0.390339 |
| Recall / Sensitivity | 0.770376 |
| Specificity | 0.713866 |
| Negative Predictive Value (NPV) | 0.928942 |
| F1-score | 0.518142 |
| ROC-AUC | 0.817613 |
| PR-AUC / Average Precision | 0.517680 |
| Brier score | 0.121069 |
| Classification threshold | `0.20` |

Confusion matrix:

| | Predicted non-stunting | Predicted stunting |
|---|---:|---:|
| Actual non-stunting | 28,434 | 11,397 |
| Actual stunting | 2,175 | 7,297 |

The recorded recall is above the configured minimum-recall constraint of `0.75`. The validation folder also contains prediction-level results, a confusion-matrix CSV, and ROC, precision-recall, and calibration plots. See [EXP-02 — Independent Test Validation](FINAL_MODEL_TEST_VALIDATION/EXPERIMENT_LOG.md) for the validation details and reproducibility checks.

## SHAP and Regional Experiments

### EXP-03 — Global, Local, and Regional SHAP

The `EXP_SHAP_LIGHTGBM_33/` folder contains global feature-importance results, SHAP summary and bar plots, local waterfall plots for TP, TN, FP, and FN examples, SHAP values for independent-test observations, and regional summaries.

The audit records a 33-feature LightGBM model with threshold `0.20`. In this experiment, `P101` appears among the model's SHAP feature outputs and is also used to group results by province.

See [EXP-03 experiment log](EXP_SHAP_LIGHTGBM_33/EXPERIMENT_LOG.md).

### EXP-04 — Leakage-Aware Regional SHAP

The `EXP4B_LeakageAware_Regional_SHAP/` folder contains regional SHAP values, feature-ranking workbooks, importance percentages, ranking-stability summaries, and Top-10 consistency outputs.

The metadata records 33 model features across 36 provinces. `P101` is used as the regional column, and it is also present in the regional feature-ranking output.

See [EXP-04 experiment log](EXP4B_LeakageAware_Regional_SHAP/EXPERIMENT_LOG.md).

### EXP-05 — Bootstrap Confidence Intervals and Rank Correlation

The `EXP4C_Bootstrap_CI_RankCorrelation/` folder contains bootstrap confidence intervals for SHAP importance and feature ranks, rank summaries, pairwise Spearman correlations, correlation matrices, a results workbook, and four figures.

The metadata records 32 SHAP features across 36 provinces, 1,000 bootstrap iterations, and a 95% confidence level. In this experiment, `P101` is used only as the province identifier and is excluded from the 32 SHAP features.

See [EXP-05 experiment log](EXP4C_Bootstrap_CI_RankCorrelation/EXPERIMENT_LOG.md).

### Important Feature-Scope Distinction

The feature scope differs across the regional experiments:

- EXP-03 uses the 33-feature model and includes `P101` in the SHAP feature outputs while grouping observations by province.
- EXP-04 records 33 model features and uses `P101` as the regional column; its regional feature-ranking output includes `P101`.
- EXP-05 treats `P101` only as a province identifier and excludes it from the 32 SHAP features.

Therefore, EXP-04 and EXP-05 do not use identical feature sets. Their feature rankings should not be compared as though they were calculated from the same predictors.

## Repository Structure

The following tree reflects the files and folders present in the supplied project archive:

```text
A-Multi-Level-SHAP-Analysis/
├── README.md
├── METHODOLOGY.md
├── EXPERIMENT_LOG.md
├── LICENSE
├── requirements.txt
├── Ujicoba_INASS_Scenario_baru.ipynb
├── output/
│   ├── EXPERIMENT_LOG.md
│   ├── CV_Feature_Counts_By_Fold.csv
│   ├── CV_Fold_Metrics_Threshold020.csv
│   ├── CV_Mean_SD_Threshold020.csv
│   ├── CV_Selected_Features_By_Fold.csv
│   ├── Experiment_Configuration.json
│   ├── Final_LightGBM_Gain.csv
│   ├── Final_Selected_Features.json
│   ├── Final_Selected_Model.pkl
│   ├── Final_Statistical_Screening.csv
│   ├── Independent_Test_Metrics.csv
│   ├── Independent_Test_Predictions.csv
│   ├── OOF_Threshold_Selection.csv
│   └── Training_OOF_Probabilities.csv
├── FINAL_MODEL_TEST_VALIDATION/
│   ├── EXPERIMENT_LOG.md
│   ├── Independent_Test_Calibration_Curve.png
│   ├── Independent_Test_Confusion_Matrix.csv
│   ├── Independent_Test_PR_Curve.png
│   ├── Independent_Test_ROC_Curve.png
│   ├── Independent_Test_Validation_Metrics.csv
│   ├── Independent_Test_Validation_Predictions.csv
│   └── Validation_Run_Notes.txt
├── EXP_SHAP_LIGHTGBM_33/
│   ├── EXPERIMENT_LOG.md
│   ├── Global_SHAP_Bar.png
│   ├── Global_SHAP_Importance.csv
│   ├── Global_SHAP_Summary.png
│   ├── Local_SHAP_Waterfall_*.png
│   ├── Local_TP_TN_FP_FN_Contributions.csv
│   ├── Regional_*.csv
│   ├── Regional_SHAP_Heatmap.png
│   ├── SHAP_Analysis_Audit.json
│   ├── SHAP_Values_Independent_Test.csv
│   └── SHAP_Values_Independent_Test.npy
├── EXP4B_LeakageAware_Regional_SHAP/
│   ├── EXPERIMENT_LOG.md
│   ├── EXP4B_Run_Metadata.csv
│   └── Regional_SHAP_*.csv / *.xlsx
└── EXP4C_Bootstrap_CI_RankCorrelation/
    ├── EXPERIMENT_LOG.md
    ├── EXP4C_*.csv
    ├── EXP4C_Bootstrap_CI_RankCorrelation_Results.xlsx
    └── Figure*.png
```

**Note:** The detailed experiment logs are stored inside their corresponding artifact folders. There is no separate `experiments/` directory in the supplied project archive. The root-level `EXPERIMENT_LOG.md` is the master index, while `output/EXPERIMENT_LOG.md` documents EXP-01.

## Input Data and Model Artifacts

The notebook's initial data-preparation workflow expects:

- `Stunting_Raw_Dataset.csv`

The raw dataset and reconstructed train/test CSV files are not included in the supplied project archive. They must be provided separately, subject to applicable data-access, privacy, and research-ethics requirements.

Later validation and interpretation steps also depend on matching reconstructed training/test files and saved model artifacts. Use files from the same experiment run; do not mix artifacts from different configurations.

## Requirements

The notebook uses Python packages listed in `requirements.txt`.

Install them with:

```bash
pip install -r requirements.txt
```

The notebook was prepared for Google Colab and can also be run in a local Jupyter environment with the required files and compatible package versions.

## How to Run

### Option 1: Google Colab

1.  Open the notebook using the Colab badge at the top of this README.
2.  Make the required dataset and model-artifact files accessible to the
    Colab runtime.
3.  Check the input paths and filenames in the notebook cells.
4.  Run the notebook sections in order, beginning with dataset
    preparation when reconstructing the experiment from the raw dataset.
5.  For later validation and interpretation sections, ensure that the
    corresponding training data, test data, model, feature list, and
    configuration files are available.
6.  Review the output folder and saved evaluation or interpretation
    files.

### Option 2: Local Jupyter Notebook

1.  Clone or download this repository.
2.  Install the dependencies listed above.
3.  Place the required data and model-artifact files in the paths
    expected by the notebook, or update the path configuration in the
    relevant cells.
4.  Start Jupyter Notebook or JupyterLab.
5.  Open `Ujicoba_INASS_Scenario_baru.ipynb`.
6.  Run the cells in the appropriate experiment sequence.

## Reproducibility Notes

- Keep the model, selected-feature list, configuration, train/test split, and prediction files from the same run together.
- Do not use the independent test set for feature selection, model selection, or threshold optimization.
- Fit preprocessing and feature screening using training data only.
- Record the model, threshold, feature scope, and data split used for each experiment.
- Do not combine results from different experiment variants without checking their metadata and logs.
- Use `output/Experiment_Configuration.json` as the configuration reference for the main saved model artifact.
- Preserve the distinction between the 33-feature scope in EXP-03/EXP-04 and the 32 SHAP features in EXP-05.
- SHAP values describe contributions to model outputs; they do not establish causal relationships.
- Bootstrap confidence intervals describe uncertainty under the specified resampling procedure; they are not clinical uncertainty intervals.
- Permutation-importance code is present in the notebook, but no corresponding result directory was present in the supplied project archive.

## Data, Privacy, and Limitations

This repository documents an experimental machine-learning workflow. Its outputs describe model performance and model behavior for the data and configurations used in the experiments. They should not be interpreted as causal evidence, clinical diagnoses, or a substitute for assessment by qualified healthcare professionals.

The raw dataset and reconstructed train/test files are not distributed in the supplied archive. Reproducing the complete workflow therefore requires access to the corresponding input data and matching experiment artifacts.

The validation run notes also identify a preprocessing-equivalence check: confirm that the reconstructed validation preprocessing matches the original model-training implementation before claiming exact reproducibility.

## Citation

If you use this notebook or adapt its workflow, cite the associated
project or research publication when one is available. Add the final
bibliographic reference here once the publication details have been
established.
