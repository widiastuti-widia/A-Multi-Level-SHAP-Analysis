# EXP-05 — Bootstrap Confidence Interval & Rank Correlation

## 1. Objective

Quantify uncertainty in regional mean absolute SHAP values and feature ranks using within-province nonparametric bootstrap. Compare feature-importance rankings between provinces using Spearman rank correlation.

This experiment extends the regional SHAP analysis. It does not retrain the model or optimize the decision threshold.

## 2. Configuration

Source: `EXP4C_Bootstrap_CI_RankCorrelation_Results.xlsx`, sheet `EXP4C_Metadata`.

| Parameter | Value |
|---|---|
| Input file | `Regional_SHAP_Individual_Values1.xlsx` |
| Province identifier | `P101` |
| SHAP features | 32 |
| Provinces | 36 |
| Independent test observations | 49,303 |
| Bootstrap iterations | 1,000 |
| Confidence level | 95% |
| Random seed | 42 |
| Minimum province sample size | 30 |
| Bootstrap method | Row-level nonparametric bootstrap within province |
| Model retraining | No |
| Threshold optimization | No |
| P101 treatment | Province identifier only; excluded from SHAP features |

## 3. Bootstrap confidence intervals for SHAP importance

`EXP4C_Bootstrap_Feature_CI.csv` contains 1,152 records (36 provinces × 32 SHAP features). For each province-feature pair, the file records:

- Number of observations (`N`).
- Observed mean absolute SHAP.
- Lower and upper 95% confidence interval bounds.
- Confidence interval width.

The workbook provides the corresponding `Bootstrap_Feature_CI` sheet.

## 4. Bootstrap uncertainty in feature ranks

`EXP4C_Bootstrap_Rank_CI.csv` contains the observed rank and bootstrap rank summaries for each province-feature pair, including:

- Observed rank.
- Bootstrap mean and median rank.
- Bootstrap rank standard deviation.
- 95% rank interval.
- Probability of appearing in the Top 5.
- Probability of appearing in the Top 10.

The overall `EXP4C_Rank_Summary.csv` reports cross-province summaries. Top entries include:

| Feature | Mean observed rank | Mean bootstrap rank | Mean Top-5 probability | Mean Top-10 probability |
|---|---:|---:|---:|---:|
| P1509 | 1.000 | 1.002 | 1.000 | 1.000 |
| P1106 | 2.000 | 1.998 | 1.000 | 1.000 |
| P1301GK2 | 3.056 | 3.055 | 1.000 | 1.000 |
| P1002KK2 | 4.861 | 4.838 | 0.842 | 1.000 |
| P1002FK2 | 5.778 | 5.775 | 0.329 | 1.000 |
| P411_anak | 5.806 | 5.840 | 0.593 | 0.971 |
| P1203B | 6.722 | 6.724 | 0.152 | 1.000 |

These are mean probabilities across the 36 provinces, not probabilities for a single pooled population.

## 5. Cross-provincial Spearman rank correlation

The experiment compares the ranking of the 32 SHAP features between all pairs of 36 provinces.

Source: `EXP4C_Bootstrap_CI_RankCorrelation_Results.xlsx`, sheet `Spearman_Summary`.

| Summary | Value |
|---|---:|
| Number of provinces | 36 |
| Number of province pairs | 630 |
| Mean Spearman rho | 0.911374 |
| Median Spearman rho | 0.920088 |
| Standard deviation | 0.049628 |
| Minimum rho | 0.740103 |
| Maximum rho | 0.991202 |
| Pairs with rho ≥ 0.70 | 630 |
| Pairs with rho ≥ 0.80 | 613 |
| Pairs with rho ≥ 0.90 | 388 |

The pairwise output includes the two province identifiers, number of common features, Spearman rho, and p-value. These correlations describe similarity of feature rankings, not similarity of stunting prevalence or causal mechanisms.

## 6. P1509-specific interval analysis

The workbook includes a `P1509_CI` sheet and the archive includes `Figure3_P1509_SHAP_Bootstrap_CI.png`, providing a focused view of P1509's regional SHAP magnitude and confidence intervals.

## 7. Output inventory

Directory: `EXP4C_Bootstrap_CI_RankCorrelation/`

- `EXP4C_Bootstrap_CI_RankCorrelation_Results.xlsx`
- `EXP4C_Bootstrap_Feature_CI.csv`
- `EXP4C_Bootstrap_Rank_CI.csv`
- `EXP4C_Global_Importance.csv`
- `EXP4C_Pairwise_Spearman.csv`
- `EXP4C_Rank_Matrix.csv`
- `EXP4C_Rank_Summary.csv`
- `EXP4C_Spearman_Matrix.csv`
- `Figure1_Spearman_Rank_Correlation_Heatmap.png`
- `Figure2_Top10_Rank_Bootstrap_CI.png`
- `Figure3_P1509_SHAP_Bootstrap_CI.png`
- `Figure4_Top10_Ranking_Probability.png`

## 8. Interpretation and limitations

- Bootstrap intervals quantify sampling variability under the specified resampling procedure; they are not clinical uncertainty intervals.
- Bootstrap is performed within province at the observation level.
- The model is not retrained and the threshold is not re-optimized in this experiment.
- `P101` is used only as the province identifier and excluded from the 32 SHAP features in EXP4C.
- EXP4C's 32-feature set therefore differs from EXP4B's 33-feature regional output.

## 9. Status

**Artifact status:** Bootstrap confidence-interval tables, rank-stability tables, Spearman correlation outputs, workbook summaries, and four figures are included in the supplied archive.
