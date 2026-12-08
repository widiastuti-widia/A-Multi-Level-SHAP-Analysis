# EXP-02 — Independent Test Validation

## 1. Objective

Evaluate the selected LightGBM model on the independent test partition using the saved threshold and feature configuration. This stage is intended as final model evaluation, not as a stage for model or threshold tuning.

## 2. Validation configuration

Source: `FINAL_MODEL_TEST_VALIDATION/FINAL_MODEL_TEST_VALIDATION/Validation_Run_Notes.txt`.

| Parameter | Value |
|---|---|
| Model | LightGBM |
| Threshold | 0.20 |
| Training observations | 197,208 |
| Independent test observations | 49,303 |
| Selected features | 33 |
| Numeric features | 4 |
| Categorical features | 29 |
| Encoded features | 33 |

The validation notes state that imputers and encoder were fitted on training data only and that the independent test set was used for final evaluation only.

The notes also request verification that reconstructed preprocessing exactly matches the original model-training implementation. This remains an important reproducibility check.

## 3. Independent-test results

Source: `Independent_Test_Validation_Metrics.csv`.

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

Confusion matrix:

| | Predicted non-stunting | Predicted stunting |
|---|---:|---:|
| Actual non-stunting | TN = 28,434 | FP = 11,397 |
| Actual stunting | FN = 2,175 | TP = 7,297 |

The independent test set contains 9,472 stunting observations and 39,831 non-stunting observations. The recorded recall meets the configured minimum recall constraint of 0.75.

## 4. Output artifacts

Directory: `FINAL_MODEL_TEST_VALIDATION/FINAL_MODEL_TEST_VALIDATION/`

| File | Description |
|---|---|
| `Independent_Test_Validation_Metrics.csv` | Evaluation metrics and confusion-matrix counts |
| `Independent_Test_Validation_Predictions.csv` | Actual labels, predictions, and probabilities |
| `Independent_Test_Confusion_Matrix.csv` | Confusion matrix |
| `Independent_Test_ROC_Curve.png` | ROC curve |
| `Independent_Test_PR_Curve.png` | Precision-recall curve |
| `Independent_Test_Calibration_Curve.png` | Calibration curve |
| `Validation_Run_Notes.txt` | Model, threshold, sample counts, and preprocessing notes |

## 5. Interpretation notes

- Recall of 0.770376 indicates that the model identifies approximately 77% of positive-class observations in this test set at threshold 0.20.
- Precision is 0.390339; therefore, a substantial portion of positive predictions are false positives.
- ROC-AUC and PR-AUC describe ranking/discrimination performance, while Brier score assesses probability prediction error.
- These results apply to the supplied model artifact, test partition, preprocessing reconstruction, and threshold. They should not be generalized to other experiment variants without checking consistency.

## 6. Reproducibility check

The validation notes explicitly request checking that the reconstructed preprocessing matches the original model-training implementation. Before claiming exact reproducibility, verify:

1. Training and test files correspond to the saved model.
2. Feature order matches `Final_Selected_Features.json`.
3. Numeric and categorical feature assignments match the original training code.
4. Imputers and encoder are fitted only on training data.
5. Threshold 0.20 is applied consistently.

## 7. Status

**Artifact status:** Validation metrics, predictions, confusion matrix, and three evaluation plots are included in the supplied experiment archive.

**Caveat:** The preprocessing-equivalence check is called out in the run notes and should be confirmed independently.
