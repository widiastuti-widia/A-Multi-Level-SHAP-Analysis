# EXP-04 — Leakage-Aware Regional SHAP Analysis

## 1. Objective

Examine how SHAP feature contributions and feature rankings vary across provinces using the selected LightGBM model and the regional SHAP output generated for the independent test observations.

## 2. Run metadata

Source: `EXP4B_Run_Metadata.csv`.

| Parameter | Value |
|---|---|
| Model class | LGBMClassifier |
| Model file | `Final_Selected_Model.pkl` |
| Training file | `Train_Reconstructed_80.csv` |
| Test file | `Test_Reconstructed_20.csv` |
| Configuration | `Experiment_Configuration.json` |
| Feature list | `Final_Selected_Features.json` |
| Training observations | 197,208 |
| Test observations | 49,303 |
| Model features | 33 |
| Regions | 36 |
| Threshold | 0.20 |
| Target | `Status` |
| Region column | `P101` |
| Preprocessing | Numeric median imputation; categorical most-frequent imputation and OrdinalEncoder fitted on training only |

## 3. Regional SHAP calculation and summaries

The experiment contains individual SHAP values for independent-test observations and derived regional summaries. The main ranking workbook includes, for each region and feature:

- Number of observations in the region.
- Mean absolute SHAP.
- Importance percentage.
- Cumulative importance percentage.
- Feature rank.

The regional ranking table contains 1,188 records (36 regions × 33 features).

## 4. Cross-region ranking consistency

Source: `Regional_SHAP_Top10_Consistency.xlsx`.

The top features by mean regional rank include:

| Feature | Mean rank | Top-10 regions |
|---|---:|---:|
| P1509 | 1.000 | 36 / 36 |
| P1106 | 2.000 | 36 / 36 |
| P1301GK2 | 3.139 | 36 / 36 |
| P1002KK2 | 5.361 | 36 / 36 |
| P411_anak | 6.306 | 33 / 36 |
| P1002FK2 | 6.333 | 36 / 36 |
| P1203B | 7.306 | 36 / 36 |
| P101 | 8.417 | 26 / 36 |
| P915FK3 | 8.500 | 35 / 36 |
| P915GK3 | 11.389 | 22 / 36 |

The ranking consistency workbook reports the proportion of regions where a feature appears in the Top 10. These summaries describe rank recurrence, not causal or population-level effects.

## 5. Output inventory

Directory: `EXP4B_LeakageAware_Regional_SHAP/`

- `EXP4B_Run_Metadata.csv`
- `Regional_SHAP_Feature_Ranking.xlsx`
- `Regional_SHAP_Importance_Percentage.xlsx`
- `Regional_SHAP_Individual_Values.csv`
- `Regional_SHAP_Individual_Values1.csv`
- `Regional_SHAP_Individual_Values1.xlsx`
- `Regional_SHAP_MeanAbsolute_Matrix.xlsx`
- `Regional_SHAP_Ranking_Stability.xlsx`
- `Regional_SHAP_Top10.xlsx`
- `Regional_SHAP_Top10_Consistency.xlsx`

**File-format note:** `Regional_SHAP_Individual_Values1.csv` is stored with semicolon-separated fields. When reading it with pandas, specify `sep=';'` rather than relying on the default comma delimiter.

## 6. Feature-scope caution

EXP4B metadata records 33 model features, and `P101` is also recorded as the region column. The regional ranking output includes `P101` among the features. This is different from EXP-05: the EXP4C metadata explicitly states that `P101` is a province identifier only and is excluded from its 32 SHAP features.

Do not compare the EXP4B and EXP4C feature rankings as if they were calculated over identical feature sets.

## 7. Status

**Artifact status:** Regional SHAP values, feature-ranking workbooks, importance percentages, and ranking-stability summaries are included in the supplied archive.
