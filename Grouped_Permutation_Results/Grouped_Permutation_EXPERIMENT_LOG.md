# EXP-06 — Baseline Reconstruction and Grouped Permutation Importance

## 1. Purpose

This experiment reconstructs the preprocessing and independent-test predictions of the saved LightGBM model, verifies that the reconstructed baseline matches the stored reference results, and then evaluates single-feature and predefined feature-group permutation importance.

The validation step is a required gate. If the reconstructed baseline does not match the reference metrics within the configured tolerance, the script stops and does not execute permutation importance.

## 2. Implementation

Main script:

- `reconstruct_baseline_and_grouped_permutation.py` (repository root)

The script uses:

- the saved LightGBM estimator;
- the saved selected-feature list;
- the saved experiment configuration;
- reconstructed training and independent-test CSV files.

Preprocessing is reconstructed using training data only:

- numerical features: median imputation;
- categorical features: string conversion, most-frequent imputation, and ordinal encoding;
- unseen test categories: encoded as `-1`.

The script does not retrain the model. It applies the existing model to the reconstructed independent-test features.

## 3. Configuration

| Parameter | Value |
|---|---|
| Model class | `lightgbm.sklearn.LGBMClassifier` |
| Target column | `Status` |
| Target mapping | `1` = stunting; `2` = non-stunting |
| Threshold | `0.20` from saved configuration |
| Training observations | 197,208 (expected split size) |
| Independent test observations | 49,303 |
| Repeats per feature/group | 30 |
| Random state | `42` |
| Primary metric | Average Precision (AP) |
| Secondary metric | ROC-AUC |
| Continuous baseline tolerance | `0.01` |
| Individual features | All available selected model features |
| Predefined groups | 5 |

The five predefined groups are:

| Group | Features |
|---|---|
| DPT-HB-Hib booster + MR booster | `P1002FK2`, `P1002KK2` |
| Child weight + DPT-HB-Hib booster | `P1509`, `P1002FK2` |
| Child weight + MR booster | `P1509`, `P1002KK2` |
| Child weight + Deworming medicine | `P1509`, `P1301GK2` |
| Birth weight + Birth length | `P915FK3`, `P915GK3` |

The groups intentionally overlap. The script jointly permutes the columns within each group using the same row permutation.

## 4. Baseline Validation

The script first calculates independent-test probabilities and predictions at threshold `0.20`. It compares continuous metrics with the stored reference values using an absolute tolerance of `0.01` and requires exact agreement for the confusion-matrix counts.

The recorded baseline is:

| Metric | Value |
|---|---:|
| Accuracy | 0.724723 |
| Precision | 0.390339 |
| Recall | 0.770376 |
| Specificity | 0.713866 |
| F1-score | 0.518142 |
| ROC-AUC | 0.817613 |
| Average Precision | 0.517680 |
| Brier score | 0.121069 |
| TN | 28,434 |
| FP | 11,397 |
| FN | 2,175 |
| TP | 7,297 |

The included `Run_Notes.txt` records: **“Baseline validation passed before permutation importance.”**

This confirms that the script passed its implemented baseline gate for the run represented by the supplied artifacts. It does not independently prove that every upstream preprocessing decision is identical to the original training pipeline; that equivalence should still be checked when reproducing the experiment.

## 5. Permutation Procedure

The script evaluates:

- individual selected features (`INCLUDE_SINGLE_FEATURES = True`);
- five predefined feature groups.

For each feature or group, the script performs 30 repeats. The model and preprocessing remain fixed. For group permutation, all columns in the group receive the same row permutation.

Importance is defined as:

\[
I = S_{\text{baseline}} - S_{\text{permuted}}
\]

where \(S\) is Average Precision or ROC-AUC. A positive value indicates that the metric decreases after the feature or group is permuted.

The main output contains 38 result rows: 33 individual features and 5 predefined groups.

## 6. Results

The main result file is `Grouped_Permutation_Importance.csv`. It is sorted by Average Precision mean drop.

| Feature/group | AP mean drop | AP repeat SD | ROC-AUC mean drop |
|---|---:|---:|---:|
| Single feature: `P1509` | 0.261384 | 0.002354 | 0.209583 |
| Child weight + MR booster | 0.255672 | 0.002782 | 0.203861 |
| Child weight + Deworming medicine | 0.255434 | 0.002179 | 0.205893 |
| Child weight + DPT-HB-Hib booster | 0.254214 | 0.002665 | 0.205543 |
| DPT-HB-Hib booster + MR booster | 0.078251 | 0.002128 | 0.046130 |

The single-feature result for `P1509` has the largest AP mean drop in the included output table. Several two-feature groups containing `P1509` also have large performance drops. These observations describe model reliance under this permutation scheme; they do not establish causal effects.

## 7. Output Files

| File | Description |
|---|---|
| `Grouped_Permutation_Importance.csv` | Main grouped and single-feature permutation table (38 rows, 12 columns) |
| `Grouped_Permutation_Importance1.csv` | Additional CSV export; this file uses a semicolon-delimited representation and should be parsed accordingly |
| `Grouped_Permutation_Importance1.xlsx` | Spreadsheet export of the permutation table |
| `Reconstructed_Baseline_Metrics.csv` | Reconstructed independent-test baseline metrics |
| `Reconstructed_Test_Predictions.csv` | Test-set predictions, probabilities, and threshold |
| `Run_Notes.txt` | Run status, model, threshold, repeat count, metrics, and interpretation notes |

## 8. Interpretation Notes and Limitations

1. **Not causal:** permutation importance measures how much the fitted model's predictive score changes when feature values are shuffled. It does not estimate causal effects.
2. **Overlapping groups:** predefined groups share features. Their importance values are not additive and must not be summed.
3. **Potentially unrealistic combinations:** joint or individual permutation can create feature combinations that may not occur naturally in the population.
4. **Repeat variability:** the reported standard deviation across 30 repeats is permutation-repeat variability, not a population-level confidence interval.
5. **Model- and data-dependent:** importance depends on the saved model, selected features, preprocessing, test set, threshold-independent scoring metrics, and permutation design.
6. **Validation gate:** do not remove or bypass the baseline comparison. If the baseline fails, investigate model/data/configuration consistency before interpreting permutation results.

## 9. Reproduction Requirements

The script currently sets `BASE_DIR = '/content'` and expects the following files there:

- `Train_Reconstructed_80.csv`
- `Test_Reconstructed_20.csv`
- `Final_Selected_Model.pkl`
- `Final_Selected_Features.json`
- `Experiment_Configuration.json`

Update `BASE_DIR` or the file paths if running outside the expected Google Colab layout. Keep these files from the same experiment run. The script writes outputs to `Grouped_Permutation_Results/`.

The root-level `README.md` and `EXPERIMENT_LOG.md` describe how this experiment fits into the overall repository workflow.
