# A-Multi-Level-SHAP-Analysis

## Overview

This repository contains a machine-learning research workflow for individual-level stunting-status classification using the SSGI 2024 dataset. The workflow covers data preparation, leakage-aware preprocessing and feature screening, comparison of five classifiers, out-of-fold (OOF) threshold selection, independent test validation, and model interpretation using SHAP.

The repository also includes standalone Python scripts for reproducing leakage-aware SHAP analysis and reconstructing the independent-test baseline before grouped permutation importance. The notebook additionally records two alternative model-development scenarios that exclude `P1509`: an OOF-selected threshold scenario and a fixed-threshold (`0.20`) scenario.

The interpretation and feature-importance analyses include global and local SHAP explanations, province-level SHAP summaries, leakage-aware regional feature ranking, bootstrap confidence intervals, cross-provincial Spearman rank correlation, and grouped permutation importance.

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
9. Reconstruct and validate the independent-test baseline, then calculate single-feature and grouped permutation importance.
10. Evaluate an alternative 44-feature scenario without `P1509` using OOF threshold selection (EXP-07).
11. Evaluate the same `P1509`-excluded feature scenario at a fixed threshold of `0.20` without threshold optimization (EXP-08).

For detailed procedures, see [METHODOLOGY.md](METHODOLOGY.md). For the experiment sequence and links to the detailed experiment logs, see [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## Selected Model Configuration

The saved configuration in `EXP_LEAKAGE_AWARE_RESULTS/Experiment_Configuration.json` records:

| Parameter | Value |
|---|---|
| Selected model | LightGBM |
| Selected threshold | `0.20` |
| Selected feature count | `33` |
| Cross-validation | Stratified 5-Fold |
| Minimum-recall constraint | `0.75` |
| Random state | `42` |

LightGBM is the model recorded in the saved configuration. It should not be interpreted as the best-performing model on every cross-validation metric; consult `EXP_LEAKAGE_AWARE_RESULTS/CV_Mean_SD_Threshold020.csv` and the EXP-01 log for the model comparison.

## Independent Test Validation

The independent test validation artifacts are stored in `FINAL_MODEL_TEST_VALIDATION/`.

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

The recorded recall is above the configured minimum-recall constraint of `0.75`. The validation folder contains prediction-level results, a confusion-matrix CSV, and ROC, precision-recall, and calibration plots. See [EXP-02 — Independent Test Validation](FINAL_MODEL_TEST_VALIDATION/EXPERIMENT_LOG.md).

## SHAP and Regional Experiments

### EXP-03 — Global, Local, and Regional SHAP

The `EXP_SHAP_LIGHTGBM_33/` folder contains global feature-importance results, SHAP summary and bar plots, local waterfall plots for TP, TN, FP, and FN examples, SHAP values for independent-test observations, and regional summaries.

The audit records a 33-feature LightGBM model with threshold `0.20`. In this experiment, `P101` appears among the model's SHAP feature outputs and is also used to group results by province.

A standalone script, `SHAP_LightGBM_33_LeakageAware.py`, is included at the repository root. It reconstructs preprocessing from training data only, checks the selected feature list and potential leakage variables, and produces SHAP outputs for the independent test set. Its input and output paths are configured in the script.

See [EXP-03 experiment log](EXP_SHAP_LIGHTGBM_33/EXPERIMENT_LOG.md).

### EXP-04 — Leakage-Aware Regional SHAP

The `EXP4B_LeakageAware_Regional_SHAP/` folder contains regional SHAP values, feature-ranking workbooks, importance percentages, ranking-stability summaries, and Top-10 consistency outputs.

The metadata records 33 model features across 36 provinces. `P101` is used as the regional column, and it is also present in the regional feature-ranking output.

See [EXP-04 experiment log](EXP4B_LeakageAware_Regional_SHAP/EXPERIMENT_LOG.md).

### EXP-05 — Bootstrap Confidence Intervals and Rank Correlation

The `EXP4C_Bootstrap_CI_RankCorrelation/` folder contains bootstrap confidence intervals for SHAP importance and feature ranks, rank summaries, pairwise Spearman correlations, correlation matrices, a results workbook, and figures.

The metadata records 32 SHAP features across 36 provinces, 1,000 bootstrap iterations, and a 95% confidence level. In this experiment, `P101` is used only as the province identifier and is excluded from the 32 SHAP features.

See [EXP-05 experiment log](EXP4C_Bootstrap_CI_RankCorrelation/EXPERIMENT_LOG.md).

### Important Feature-Scope Distinction

The feature scope differs across the regional experiments:

- EXP-03 uses the 33-feature model and includes `P101` in the SHAP feature outputs while grouping observations by province.
- EXP-04 records 33 model features and uses `P101` as the regional column; its regional feature-ranking output includes `P101`.
- EXP-05 treats `P101` only as a province identifier and excludes it from the 32 SHAP features.

Therefore, EXP-04 and EXP-05 do not use identical feature sets. Their feature rankings should not be compared as though they were calculated from the same predictors.

## EXP-06 — Grouped Permutation Importance

The root-level script `reconstruct_baseline_and_grouped_permutation.py` reconstructs the training-only preprocessing, loads the saved LightGBM model and configuration, and recalculates the independent-test baseline before running permutation importance.

The script contains a validation gate: if the reconstructed baseline does not match the stored reference metrics within the configured tolerance (or if the confusion-matrix counts differ), it stops before permutation importance is executed.

The included `Grouped_Permutation_Results/` directory contains the run outputs. The recorded run uses:

| Parameter | Value |
|---|---|
| Model | LightGBM (`LGBMClassifier`) |
| Threshold | `0.20` |
| Test observations | 49,303 |
| Repeats per feature/group | 30 |
| Random state | `42` |
| Primary metric | Average Precision (AP) |
| Secondary metric | ROC-AUC |
| Number of evaluated feature/group rows | 38 |

Importance is calculated as the baseline metric minus the metric after permutation. Single features are evaluated individually, and five predefined feature groups are jointly permuted using the same row permutation.

The top AP mean-drop results in `Grouped_Permutation_Importance.csv` include:

| Feature/group | AP mean drop | ROC-AUC mean drop |
|---|---:|---:|
| `P1509` | 0.261384 | 0.209583 |
| Child weight + MR booster | 0.255672 | 0.203861 |
| Child weight + Deworming medicine | 0.255434 | 0.205893 |
| Child weight + DPT-HB-Hib booster | 0.254214 | 0.205543 |
| DPT-HB-Hib booster + MR booster | 0.078251 | 0.046130 |

These values are permutation-based performance drops, not causal effects. The predefined groups overlap, so their importance values are not additive. The repeat standard deviation measures variability across permutation repeats; it is not a population-level confidence interval.

See [EXP-06 experiment log](Grouped_Permutation_Results/EXPERIMENT_LOG.md) for the configuration, validation gate, output inventory, and interpretation notes.

## EXP-07 and EXP-08 — Alternative Scenarios Without P1509

Two additional result archives document alternative leakage-aware model-development scenarios in which `P1509` is excluded from the selected predictors. Both configurations record 44 selected features and select XGBoost, but their threshold policies differ.

### EXP-07 — OOF threshold selection

`EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` records an OOF threshold search from `0.05` to `0.50` in increments of `0.01`, subject to a minimum recall of `0.75`. The saved configuration selects XGBoost at threshold `0.16`. On the independent test set, recall is `0.766681`, accuracy is `0.596475`, and PR-AUC is `0.405448`.

See [EXP-07 experiment log](EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/EXPERIMENT_LOG.md).

### EXP-08 — Fixed threshold 0.20

`EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` fixes the threshold at `0.20` for model comparison and independent-test evaluation. No threshold optimization or minimum-recall constraint is applied. XGBoost is selected from the OOF comparison. Independent-test recall is `0.660895`, accuracy is `0.673854`, and PR-AUC is `0.405448`.

See [EXP-08 experiment log](EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/EXPERIMENT_LOG.md).

These are alternative scenarios, not sequential stages. Their results should be compared as a threshold-policy sensitivity analysis, while keeping the model, data split, and feature scope explicit.

## Repository Structure

The following tree reflects the supplied project archive, with `.git` internals omitted:

```text
A-Multi-Level-SHAP-Analysis/
├── README.md
├── METHODOLOGY.md
├── EXPERIMENT_LOG.md
├── LICENSE
├── requirements.txt
├── Experiment_INASS_New_Scenario.ipynb
├── SHAP_LightGBM_33_LeakageAware.py
├── reconstruct_baseline_and_grouped_permutation.py
├── EXP_LEAKAGE_AWARE_RESULTS/
│   ├── EXPERIMENT_LOG.md
│   ├── Experiment_Configuration.json
│   ├── Final_Selected_Features.json
│   ├── Final_Selected_Model.pkl
│   └── artefak CV, OOF, screening, dan independent test
├── FINAL_MODEL_TEST_VALIDATION/
│   ├── EXPERIMENT_LOG.md
│   ├── metrik dan prediksi validasi
│   └── confusion matrix, ROC, PR, dan calibration plot
├── EXP_SHAP_LIGHTGBM_33/
│   ├── EXPERIMENT_LOG.md
│   ├── hasil SHAP global dan lokal
│   └── hasil SHAP regional dan audit
├── EXP4B_LeakageAware_Regional_SHAP/
│   ├── EXPERIMENT_LOG.md
│   └── tabel, workbook, dan keluaran SHAP regional
├── EXP4C_Bootstrap_CI_RankCorrelation/
│   ├── EXPERIMENT_LOG.md
│   └── hasil bootstrap, ranking, korelasi, dan gambar
├── Grouped_Permutation_Results/
│   ├── Grouped_Permutation_EXPERIMENT_LOG.md
│   └── hasil baseline reconstruction dan permutation
├── EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/
│   ├── EXPERIMENT_LOG.md
│   └── artefak skenario EXP-07
└── EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/
    ├── EXPERIMENT_LOG.md
    └── artefak skenario EXP-08
```

The detailed logs are stored alongside their corresponding experiment artifacts. The root-level `EXPERIMENT_LOG.md` is the master index.

## Input Data and Model Artifacts

The scripts and notebook expect the reconstructed training and test datasets and saved model artifacts, including:

- `Train_Reconstructed_80.csv`
- `Test_Reconstructed_20.csv`
- `Final_Selected_Model.pkl`
- `Final_Selected_Features.json`
- `Experiment_Configuration.json`

The notebook's initial data-preparation workflow also expects `Stunting_Raw_Dataset.csv`.

These data files are not included in the supplied repository archive. They must be provided separately, subject to applicable data-access, privacy, and research-ethics requirements. Use data and model artifacts from the same experiment run; do not mix files from different configurations.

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
5.  Open `Experiment_INASS_New_Scenario.ipynb`.
6.  Run the cells in the appropriate experiment sequence.

### Standalone SHAP Script

`SHAP_LightGBM_33_LeakageAware.py` expects the reconstructed train/test files and a folder named `EXP_LEAKAGE_AWARE_RESULTS/` containing the selected model, feature list, and experiment configuration. Update the paths at the top of the script if your local directory layout differs.

### Grouped Permutation Script

`reconstruct_baseline_and_grouped_permutation.py` currently uses `/content` as its base directory. Place the reconstructed train/test files and model artifacts in that location, or edit `BASE_DIR` and the associated paths before running it.

The script validates the reconstructed independent-test baseline before it runs grouped permutation importance. Do not remove or bypass this validation gate when reproducing the experiment.

## Reproducibility Notes

- Keep the model, selected-feature list, configuration, train/test split, preprocessing, and result files from the same run together.
- Do not use the independent test set for feature selection, model selection, or threshold optimization.
- Fit preprocessing and feature screening using training data only.
- Record the model, threshold, feature scope, data split, and random seed for each experiment.
- Do not combine results from different experiment variants without checking their metadata and logs.
- Preserve the distinction between the 33-feature scope in EXP-03/EXP-04 and the 32 SHAP features in EXP-05.
- Grouped permutation importance measures changes in predictive performance after feature shuffling; it does not establish causal relationships.
- Overlapping feature groups are not additive, and permutation may create unrealistic feature combinations.
- The standard deviation across permutation repeats is not a population confidence interval.

## Data, Privacy, and Limitations

This repository documents an experimental machine-learning workflow. Its outputs describe model performance and model behavior for the data and configurations used in the experiments. They should not be interpreted as causal evidence, clinical diagnoses, or a substitute for assessment by qualified healthcare professionals.

The raw dataset and reconstructed train/test files are not distributed in the supplied archive. Reproducing the complete workflow therefore requires access to the corresponding input data and matching model artifacts.

The validation run notes identify a preprocessing-equivalence check: confirm that reconstructed preprocessing matches the original model-training implementation before claiming exact reproducibility.

## Citation

If you use this notebook or adapt its workflow, cite the associated
project or research publication when one is available. Add the final
bibliographic reference here once the publication details have been
established.
