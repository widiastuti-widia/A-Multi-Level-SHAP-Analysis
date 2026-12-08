# A-Multi-Level-SHAP-Analysis

## Overview

This repository contains a machine-learning research workflow for individual-level stunting classification using the SSGI 2024 dataset. The notebook compares five classifiers, applies leakage-aware preprocessing and feature screening, evaluates a selected model on an independent test set, and includes further analysis scripts for SHAP interpretation and permutation importance.

This is a research and experimentation repository, not a deployed prediction application.

## Target

The notebook uses `Status` as the target:

| Original value | Class | Binary label |
|---|---|---:|
| `1` | Stunting | `1` (positive) |
| `2` | Non-stunting | `0` (negative) |

## Main workflow

1. Reconstruct a stratified 80:20 train-test split (`random_state=42`).
2. Compare Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost using stratified 5-fold cross-validation.
3. Perform preprocessing and feature screening within the training folds.
4. Select a decision threshold using out-of-fold (OOF) predictions with a minimum-recall constraint.
5. Evaluate the selected model on an independent test set.
6. Run model interpretation and feature-importance analyses, including global, regional, and local SHAP and permutation importance.

## Selected experiment artifacts currently included

The `output/` directory in this repository contains the saved artifacts for the selected experiment:

- Selected model: **LightGBM**
- Selected threshold: **0.20**
- Number of selected features: **33**
- Cross-validation: **Stratified 5-Fold**
- Minimum-recall target used during threshold selection: **0.75**
- Random state: **42**

The independent-test metrics recorded in `output/Independent_Test_Metrics.csv` are:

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

These values describe the artifact currently included in `output/`. They should not be assumed to describe every experimental variant in the notebook.

## Repository structure

```text
A-Multi-Level-SHAP-Analysis/
├── README.md
├── requirements.txt
├── METHODOLOGY.md
├── EXPERIMENT_LOG.md
├── LICENSE
├── Ujicoba_INASS_Scenario_baru.ipynb
└── output/
    ├── CV_Feature_Counts_By_Fold.csv
    ├── CV_Fold_Metrics_Threshold020.csv
    ├── CV_Mean_SD_Threshold020.csv
    ├── CV_Selected_Features_By_Fold.csv
    ├── Experiment_Configuration.json
    ├── Final_LightGBM_Gain.csv
    ├── Final_Selected_Features.json
    ├── Final_Selected_Model.pkl
    ├── Final_Statistical_Screening.csv
    ├── Independent_Test_Metrics.csv
    ├── Independent_Test_Predictions.csv
    ├── OOF_Threshold_Selection.csv
    └── Training_OOF_Probabilities.csv
```

### What is in `output/`?

| File | Description |
|---|---|
| `CV_Feature_Counts_By_Fold.csv` | Number of features remaining after screening at each fold stage |
| `CV_Fold_Metrics_Threshold020.csv` | Evaluation metrics for each model and CV fold at threshold 0.20 |
| `CV_Mean_SD_Threshold020.csv` | Mean and standard deviation of cross-validation metrics |
| `CV_Selected_Features_By_Fold.csv` | Features selected in each fold |
| `Experiment_Configuration.json` | Model, threshold, feature list, split, and screening configuration |
| `Final_LightGBM_Gain.csv` | LightGBM gain-based feature importance and cumulative gain |
| `Final_Selected_Features.json` | Ordered list of the 33 selected features |
| `Final_Selected_Model.pkl` | Serialized selected LightGBM model |
| `Final_Statistical_Screening.csv` | Statistical screening results, including p-values and effect sizes |
| `Independent_Test_Metrics.csv` | Final independent-test metrics for the selected artifact |
| `Independent_Test_Predictions.csv` | Actual labels, predicted probabilities, predicted labels, and threshold |
| `OOF_Threshold_Selection.csv` | OOF-based threshold-selection results for the compared models |
| `Training_OOF_Probabilities.csv` | Out-of-fold probabilities for the training observations |

The notebook also contains cells that generate additional validation, SHAP, regional-analysis, and permutation-importance outputs. Those generated result folders are **not included in the current ZIP's `output/` directory**. Run the corresponding notebook sections to create them.

## Input data and model artifacts

The notebook's initial split-reconstruction step expects:

- `Stunting_Raw_Dataset.csv`

Later validation and interpretation sections may require the reconstructed train/test CSV files and the saved model artifacts. The raw dataset is not included in this repository archive. Provide it separately only where data access and sharing are permitted.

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

## Reproducibility notes

- Keep the model, feature list, configuration, train/test split, and prediction files from the same run together.
- Do not use the independent test set for feature selection, model selection, or threshold tuning.
- Fit preprocessing and feature screening using training data only.
- Record whether `P1509` is included and which threshold is used for every experiment.
- The notebook contains multiple experiment variants. Do not mix their outputs.
- The current `output/` folder represents one saved experiment configuration; use `Experiment_Configuration.json` as the source of truth for that artifact.

## Data and Privacy

The notebook references SSGI 2024 stunting data. The dataset and
serialized model artifacts are not included automatically with the
notebook. Add them separately only where sharing and access are
permitted, and follow the applicable data-use, privacy, and
research-ethics requirements.

## Limitations

-   The notebook represents an experimental research workflow; it is not
    a deployed clinical decision-support system.
-   Model predictions and SHAP explanations describe model behavior and
    should not be interpreted as causal effects.
-   Results depend on the dataset, preprocessing reconstruction,
    selected features, model artifact, and threshold used.
-   Different experiment variants may produce different results and
    should be reported separately.

## Citation

If you use this notebook or adapt its workflow, cite the associated
project or research publication when one is available. Add the final
bibliographic reference here once the publication details have been
established.
