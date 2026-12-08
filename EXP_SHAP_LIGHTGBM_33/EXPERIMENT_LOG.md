# EXP-03 — Global, Local & Regional SHAP Analysis

## 1. Objective

Explain the selected LightGBM model using SHAP values. This experiment includes global feature importance, local explanations for representative prediction cases, and regional summaries across provinces.

## 2. Model and data configuration

Source: `EXP_SHAP_LIGHTGBM_33/SHAP_Analysis_Audit.json`.

| Parameter | Value |
|---|---|
| Selected model | LightGBM |
| Threshold | 0.20 |
| Training observations | 197,208 |
| Independent test observations | 49,303 |
| Selected model features | 33 |
| Random state | 42 |
| Minimum province sample size | 30 |
| Bootstrap replicates in audit configuration | 1,000 |

The audit records that the selected feature list does not contain the checked potential leakage variables `P1512`, `P404_Anak`, and `P4072_Anak`.

The audit describes positive SHAP values as pushing model output toward the stunting class and negative values as pushing away from it. For tree models, SHAP values may be expressed in raw model-output units (often log-odds), depending on the installed SHAP and LightGBM versions.

## 3. Global SHAP

Global importance is summarized using mean absolute SHAP values.

Source: `Global_SHAP_Importance.csv`.

Top 10 features in the supplied output:

| Rank | Feature | Mean absolute SHAP | Relative contribution |
|---:|---|---:|---:|
| 1 | P1509 | 0.869986 | 26.6927% |
| 2 | P1301GK2 | 0.268576 | 8.2404% |
| 3 | P1106 | 0.197370 | 6.0557% |
| 4 | P1002FK2 | 0.161089 | 4.9425% |
| 5 | P101 | 0.157814 | 4.8420% |
| 6 | P1002KK2 | 0.157455 | 4.8310% |
| 7 | P1203B | 0.142346 | 4.3674% |
| 8 | P915FK3 | 0.140987 | 4.3257% |
| 9 | P915GK3 | 0.098110 | 3.0102% |
| 10 | P409_IBU | 0.083451 | 2.5604% |

These are model-attribution summaries, not causal effects.

## 4. Local SHAP

The audit states that one observation from each available TP, TN, FP, and FN category was selected, choosing the observation with predicted probability closest to the fixed threshold.

Files:
- `Local_SHAP_Waterfall_TP.png`
- `Local_SHAP_Waterfall_TN.png`
- `Local_SHAP_Waterfall_FP.png`
- `Local_SHAP_Waterfall_FN.png`
- `Local_TP_TN_FP_FN_Contributions.csv`

The contribution CSV includes prediction class, probability, threshold, province code, SHAP values, encoded values, and raw feature values for the selected cases.

## 5. Regional SHAP

The regional output summarizes feature contributions by province using `P101` as the province code.

Files:
- `Regional_SHAP_Importance.csv`
- `Regional_SHAP_MeanAbs_Wide.csv`
- `Regional_SHAP_Heatmap.png`
- `Regional_Bootstrap_CI_Rank_Stability.csv`
- `Regional_Rank_Spearman_Pairwise.csv`

The regional importance CSV contains 1,188 rows, corresponding to 36 regions and 33 features. The pairwise rank-correlation CSV contains 630 province pairs.

The regional SHAP outputs in this experiment retain `P101` in the 33-feature model explanation while also using province code for grouping. This should be distinguished from EXP-05, where `P101` is explicitly excluded from the SHAP feature set and used only as the region identifier.

## 6. Complete output inventory

Directory: `EXP_SHAP_LIGHTGBM_33/`

- `Global_SHAP_Bar.png`
- `Global_SHAP_Importance.csv`
- `Global_SHAP_Summary.png`
- `Independent_Test_Metrics_Rechecked.csv`
- `Independent_Test_Predictions_Rechecked.csv`
- `Local_SHAP_Waterfall_FN.png`
- `Local_SHAP_Waterfall_FP.png`
- `Local_SHAP_Waterfall_TN.png`
- `Local_SHAP_Waterfall_TP.png`
- `Local_TP_TN_FP_FN_Contributions.csv`
- `Regional_Bootstrap_CI_Rank_Stability.csv`
- `Regional_Rank_Spearman_Pairwise.csv`
- `Regional_SHAP_Heatmap.png`
- `Regional_SHAP_Importance.csv`
- `Regional_SHAP_MeanAbs_Wide.csv`
- `SHAP_Analysis_Audit.json`
- `SHAP_Values_Independent_Test.csv`
- `SHAP_Values_Independent_Test.npy`

## 7. Status and interpretation

**Artifact status:** Global, local, and regional SHAP outputs, audit metadata, and rechecked independent-test outputs are present in the supplied archive.

**Interpretation caution:** SHAP values describe how the fitted model distributes contributions to its predictions. They do not establish that a feature causes stunting. The use of `P101` both as a model feature and a regional identifier should be considered when interpreting regional patterns.
