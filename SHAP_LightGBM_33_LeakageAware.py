# -*- coding: utf-8 -*-
"""
SHAP ANALYSIS FOR THE FINAL LEAKAGE-AWARE LIGHTGBM MODEL (33 FEATURES)

Inputs (place these files in the same folder as this script):
  Train_Reconstructed_80.csv
  Test_Reconstructed_20.csv
  EXP_LEAKAGE_AWARE_RESULTS/
      Final_Selected_Model.pkl
      Final_Selected_Features.json
      Experiment_Configuration.json

The script:
  1. Reconstructs the numeric/categorical preprocessing using TRAINING data only.
  2. Checks the saved model, selected features, target coding, and leakage variables.
  3. Computes SHAP values for the independent test set.
  4. Produces global, province-level, bootstrap, and local TP/TN/FP/FN analyses.

Target coding in the source workflow:
  Status = 1 -> stunting class (positive class, y=1)
  Status = 2 -> non-stunting class (negative class, y=0)

Important:
  - SHAP is post-hoc: it does not change the model or threshold.
  - This script uses the already-saved final model and threshold.
  - Do not use the independent test set to retrain the model or select features.
  - Ordinal-encoded feature values are shown in local waterfall plots because
    the fitted LightGBM model receives numeric encoded inputs. The CSV with
    local contributions also includes original/raw predictor values.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss
)

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "Train_Reconstructed_80.csv"
TEST_FILE = BASE_DIR / "Test_Reconstructed_20.csv"

ARTIFACT_DIR = BASE_DIR / "EXP_LEAKAGE_AWARE_RESULTS"
OUTPUT_DIR = BASE_DIR / "EXP_SHAP_LIGHTGBM_33"

TARGET = "Status"
PROVINCE_COL = "P101"

RANDOM_STATE = 42
N_BOOTSTRAP = 1000
MIN_PROVINCE_N = 30
TOP_K_VALUES = (5, 10)

NUMERIC_COLS = [
    "P915FK3", "P915GK3", "P1509",
    "P4073_IBU", "P4073_AYAH"
]

LEAKAGE_FEATURES = {
    "P1512", "P4072_Anak", "P404_Anak"
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_artifact(filename):
    path = ARTIFACT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {path}\n"
            "Check that EXP_LEAKAGE_AWARE_RESULTS and its files are in the "
            "same working directory as this script."
        )
    return path


def fit_encode_features(X_fit, X_apply, features):
    """
    Match the preprocessing routine in the leakage-aware model script:
    numeric predictors -> median imputation;
    categorical predictors -> string conversion, most-frequent imputation,
    then ordinal encoding with unknown categories encoded as -1.
    All fitted preprocessing parameters come from X_fit (training data).
    """
    missing_fit = [c for c in features if c not in X_fit.columns]
    missing_apply = [c for c in features if c not in X_apply.columns]
    if missing_fit:
        raise ValueError(f"Features missing from training data: {missing_fit}")
    if missing_apply:
        raise ValueError(f"Features missing from test data: {missing_apply}")

    X_fit = X_fit[features].copy()
    X_apply = X_apply[features].copy()
    num_cols = [c for c in features if c in NUMERIC_COLS]
    cat_cols = [c for c in features if c not in NUMERIC_COLS]

    fit_parts, apply_parts = {}, {}

    if num_cols:
        fit_num = X_fit[num_cols].apply(pd.to_numeric, errors="coerce")
        apply_num = X_apply[num_cols].apply(pd.to_numeric, errors="coerce")
        usable_num = [c for c in num_cols if fit_num[c].notna().any()]
        if usable_num:
            imputer_num = SimpleImputer(strategy="median")
            fit_arr = imputer_num.fit_transform(fit_num[usable_num])
            apply_arr = imputer_num.transform(apply_num[usable_num])
            for j, col in enumerate(usable_num):
                fit_parts[col] = fit_arr[:, j]
                apply_parts[col] = apply_arr[:, j]

    if cat_cols:
        fit_cat = X_fit[cat_cols].copy()
        apply_cat = X_apply[cat_cols].copy()
        for col in cat_cols:
            fit_cat[col] = fit_cat[col].map(
                lambda v: np.nan if pd.isna(v) else str(v)
            )
            apply_cat[col] = apply_cat[col].map(
                lambda v: np.nan if pd.isna(v) else str(v)
            )

        usable_cat = [c for c in cat_cols if fit_cat[c].notna().any()]
        if usable_cat:
            imputer_cat = SimpleImputer(strategy="most_frequent")
            fit_cat_imp = imputer_cat.fit_transform(fit_cat[usable_cat])
            apply_cat_imp = imputer_cat.transform(apply_cat[usable_cat])
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            fit_enc = encoder.fit_transform(fit_cat_imp)
            apply_enc = encoder.transform(apply_cat_imp)
            for j, col in enumerate(usable_cat):
                fit_parts[col] = fit_enc[:, j]
                apply_parts[col] = apply_enc[:, j]

    usable_features = [c for c in features if c in fit_parts]
    fit_encoded = pd.DataFrame(
        {c: fit_parts[c] for c in usable_features}, index=X_fit.index
    )
    apply_encoded = pd.DataFrame(
        {c: apply_parts[c] for c in usable_features}, index=X_apply.index
    )
    return fit_encoded, apply_encoded, usable_features


def get_positive_class_shap(explainer, X):
    """Return an (n_rows, n_features) SHAP matrix for positive class y=1."""
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        # Common layouts: (rows, features, classes) or (classes, rows, features)
        if values.shape[0] == len(X) and values.shape[1] == X.shape[1]:
            values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
        elif values.shape[1] == len(X) and values.shape[2] == X.shape[1]:
            values = values[1] if values.shape[0] > 1 else values[0]
        else:
            raise ValueError(f"Unexpected 3-D SHAP shape: {values.shape}")
    if values.shape != (len(X), X.shape[1]):
        raise ValueError(
            f"Unexpected SHAP matrix shape {values.shape}; expected "
            f"{(len(X), X.shape[1])}."
        )
    return values


def rank_table(values, feature_names):
    means = np.mean(np.abs(values), axis=0)
    signed = np.mean(values, axis=0)
    total = means.sum()
    relative = (means / total * 100) if total > 0 else np.zeros_like(means)
    table = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Abs_SHAP": means,
        "Mean_Signed_SHAP": signed,
        "Relative_Contribution_Percent": relative,
    })
    table = table.sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    table.insert(0, "Rank", np.arange(1, len(table) + 1))
    return table


def main():
    print("=" * 76)
    print("SHAP ANALYSIS: FINAL LEAKAGE-AWARE LIGHTGBM MODEL")
    print("=" * 76)

    for file in (TRAIN_FILE, TEST_FILE):
        if not Path(file).exists():
            raise FileNotFoundError(
                f"Input file not found: {file}\n"
                "Place this script beside the two CSV files, or edit TRAIN_FILE "
                "and TEST_FILE near the top of the script."
            )

    train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
    test_df = pd.read_csv(TEST_FILE, low_memory=False)
    model = joblib.load(resolve_artifact("Final_Selected_Model.pkl"))
    features = read_json(resolve_artifact("Final_Selected_Features.json"))
    config = read_json(resolve_artifact("Experiment_Configuration.json"))

    if not isinstance(features, list) or not features:
        raise ValueError("Final_Selected_Features.json must contain a non-empty list.")

    if len(features) != 33:
        warnings.warn(
            f"The saved feature list has {len(features)} features, not 33. "
            "The script will use the saved feature list; verify this is the "
            "intended final experiment."
        )

    leaked = sorted(set(features) & LEAKAGE_FEATURES)
    if leaked:
        raise ValueError(
            "Leakage-defining variables were found in the selected predictors: "
            f"{leaked}. Stop and verify the feature list before interpreting SHAP."
        )

    if TARGET not in train_df.columns or TARGET not in test_df.columns:
        raise ValueError(f"Both CSV files must contain target column '{TARGET}'.")
    for name, df in (("training", train_df), ("testing", test_df)):
        if df[TARGET].isna().any():
            raise ValueError(f"Missing target values in {name} data.")
        observed = set(pd.to_numeric(df[TARGET], errors="coerce").dropna().unique())
        if not observed.issubset({1, 2}):
            raise ValueError(
                f"Unexpected target values in {name} data: {sorted(observed)}"
            )

    if PROVINCE_COL not in test_df.columns:
        raise ValueError(
            f"Province column '{PROVINCE_COL}' was not found in the test CSV. "
            "Regional analyses require the original P101 column."
        )

    threshold = config.get("selected_threshold", 0.20)
    threshold = float(threshold)
    selected_model = str(config.get("selected_model", "LightGBM"))
    if "lightgbm" not in selected_model.lower():
        warnings.warn(
            f"Configuration labels the selected model as '{selected_model}', "
            "not LightGBM. Check that the loaded model is the intended final model."
        )

    print(f"Training rows: {len(train_df):,}")
    print(f"Independent test rows: {len(test_df):,}")
    print(f"Selected features: {len(features)}")
    print(f"Decision threshold from saved configuration: {threshold:.4f}")

    # Match the target mapping and preprocessing used during model development.
    y_train = train_df[TARGET].map({1: 1, 2: 0}).astype(int)
    y_test = test_df[TARGET].map({1: 1, 2: 0}).astype(int)
    X_train_raw = train_df.drop(columns=[TARGET]).copy()
    X_test_raw = test_df.drop(columns=[TARGET]).copy()

    X_train_enc, X_test_enc, encoded_features = fit_encode_features(
        X_train_raw, X_test_raw, features
    )

    # A saved estimator was fitted on the exact encoded feature columns.
    # Align to the model's expected feature order if the estimator exposes it.
    expected_names = getattr(model, "feature_name_", None)
    if expected_names:
        if set(expected_names).issubset(set(X_test_enc.columns)):
            X_test_enc = X_test_enc[expected_names]
            X_train_enc = X_train_enc[expected_names]
            encoded_features = list(expected_names)

    if hasattr(model, "n_features_in_") and model.n_features_in_ != X_test_enc.shape[1]:
        raise ValueError(
            f"Model expects {model.n_features_in_} features but preprocessing "
            f"produced {X_test_enc.shape[1]}. The saved model and feature list "
            "may not belong to the same experiment."
        )

    probabilities = model.predict_proba(X_test_enc)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "Model": selected_model,
        "Threshold": threshold,
        "N_Test": int(len(y_test)),
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "PR_AUC_Average_Precision": average_precision_score(y_test, probabilities),
        "Brier_Score": brier_score_loss(y_test, probabilities),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "Independent_Test_Metrics_Rechecked.csv", index=False)
    pred_df = pd.DataFrame({
        "Test_Row_Index": test_df.index,
        "Status_Original": test_df[TARGET].values,
        "y_true": y_test.values,
        "probability_stunting": probabilities,
        "threshold": threshold,
        "y_pred": predictions,
        "case_type": np.select(
            [
                (y_test.values == 1) & (predictions == 1),
                (y_test.values == 0) & (predictions == 0),
                (y_test.values == 0) & (predictions == 1),
                (y_test.values == 1) & (predictions == 0),
            ], ["TP", "TN", "FP", "FN"], default="Unknown"
        ),
        "province_P101": test_df[PROVINCE_COL].astype(str).values,
    })
    pred_df.to_csv(OUTPUT_DIR / "Independent_Test_Predictions_Rechecked.csv", index=False)

    print("\nIndependent-test metrics rechecked:")
    for key in ("Accuracy", "Precision", "Recall", "Specificity", "F1",
                "ROC_AUC", "PR_AUC_Average_Precision", "Brier_Score"):
        print(f"  {key}: {metrics[key]:.6f}")
    print(f"  TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")

    # ---------------------- SHAP calculation -------------------------
    print("\nComputing SHAP values for the independent test set...")
    explainer = shap.TreeExplainer(model)
    shap_values = get_positive_class_shap(explainer, X_test_enc)
    np.save(OUTPUT_DIR / "SHAP_Values_Independent_Test.npy", shap_values)
    pd.DataFrame(shap_values, columns=encoded_features).to_csv(
        OUTPUT_DIR / "SHAP_Values_Independent_Test.csv", index=False
    )

    # ---------------------- Global SHAP ------------------------------
    global_table = rank_table(shap_values, encoded_features)
    global_table.to_csv(OUTPUT_DIR / "Global_SHAP_Importance.csv", index=False)

    plt.figure(figsize=(9, max(6, len(encoded_features) * 0.23)))
    plt.barh(
        global_table["Feature"].iloc[::-1],
        global_table["Mean_Abs_SHAP"].iloc[::-1]
    )
    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("Feature")
    plt.title("Global SHAP Feature Importance — Final LightGBM Model")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "Global_SHAP_Bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, X_test_enc, feature_names=encoded_features,
                      show=False, max_display=len(encoded_features))
    plt.title("SHAP Summary Plot — Independent Test Set")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "Global_SHAP_Summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ---------------------- Regional SHAP ----------------------------
    province = test_df[PROVINCE_COL].astype(str).fillna("Missing").to_numpy()
    regional_rows = []
    regional_vectors = {}
    for prov in sorted(pd.unique(province)):
        idx = np.flatnonzero(province == prov)
        if len(idx) < MIN_PROVINCE_N:
            continue
        vals = shap_values[idx]
        abs_mean = np.mean(np.abs(vals), axis=0)
        signed_mean = np.mean(vals, axis=0)
        regional_vectors[prov] = abs_mean
        ranks = pd.Series(abs_mean, index=encoded_features).rank(
            ascending=False, method="min"
        )
        for j, feat in enumerate(encoded_features):
            regional_rows.append({
                "Province_P101": prov,
                "N": int(len(idx)),
                "Feature": feat,
                "Mean_Abs_SHAP": float(abs_mean[j]),
                "Mean_Signed_SHAP": float(signed_mean[j]),
                "Rank": int(ranks[feat]),
            })

    regional_df = pd.DataFrame(regional_rows)
    regional_df.to_csv(OUTPUT_DIR / "Regional_SHAP_Importance.csv", index=False)

    if regional_vectors:
        reg_wide = pd.DataFrame(regional_vectors, index=encoded_features).T
        reg_wide.index.name = "Province_P101"
        reg_wide.to_csv(OUTPUT_DIR / "Regional_SHAP_MeanAbs_Wide.csv")

        # Pairwise Spearman rank correlations between provincial feature profiles.
        reg_rank = reg_wide.rank(axis=1, ascending=False, method="average")
        corr_rows = []
        provinces = list(reg_rank.index)
        for i in range(len(provinces)):
            for j in range(i + 1, len(provinces)):
                a, b = provinces[i], provinces[j]
                rho, pval = spearmanr(reg_rank.loc[a].values, reg_rank.loc[b].values)
                corr_rows.append({
                    "Province_A": a, "Province_B": b,
                    "Spearman_Rank_Correlation": rho,
                    "P_Value": pval,
                })
        pd.DataFrame(corr_rows).to_csv(
            OUTPUT_DIR / "Regional_Rank_Spearman_Pairwise.csv", index=False
        )

        # Heatmap of provincial importance profiles (rows=province, columns=features).
        plt.figure(figsize=(max(12, len(encoded_features) * 0.32),
                            max(7, len(reg_wide) * 0.30)))
        plt.imshow(reg_wide.values, aspect="auto", interpolation="nearest")
        plt.colorbar(label="Mean absolute SHAP value")
        plt.yticks(np.arange(len(reg_wide.index)), reg_wide.index, fontsize=7)
        plt.xticks(np.arange(len(encoded_features)), encoded_features,
                   rotation=90, fontsize=7)
        plt.xlabel("Feature")
        plt.ylabel("Province (P101)")
        plt.title("Regional Mean Absolute SHAP Values")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "Regional_SHAP_Heatmap.png", dpi=300, bbox_inches="tight")
        plt.close()

        # ---------------- Regional bootstrap ------------------------
        print(f"\nRunning {N_BOOTSTRAP} within-province bootstrap replicates...")
        rng = np.random.default_rng(RANDOM_STATE)
        boot_rows = []
        boot_summary_rows = []
        for prov in sorted(regional_vectors):
            idx = np.flatnonzero(province == prov)
            vals = shap_values[idx]
            n = len(idx)
            boot_means = np.empty((N_BOOTSTRAP, len(encoded_features)), dtype=float)
            boot_ranks = np.empty_like(boot_means)
            for b in range(N_BOOTSTRAP):
                sample_idx = rng.integers(0, n, size=n)
                sample_mean = np.mean(np.abs(vals[sample_idx]), axis=0)
                boot_means[b] = sample_mean
                # Rank 1 is the most important feature.
                order = np.argsort(-sample_mean, kind="stable")
                ranks = np.empty(len(encoded_features), dtype=int)
                ranks[order] = np.arange(1, len(encoded_features) + 1)
                boot_ranks[b] = ranks

            point_mean = np.mean(np.abs(vals), axis=0)
            point_order = np.argsort(-point_mean, kind="stable")
            point_rank = np.empty(len(encoded_features), dtype=int)
            point_rank[point_order] = np.arange(1, len(encoded_features) + 1)

            top_sets = {}
            for k in TOP_K_VALUES:
                top_sets[k] = np.argsort(-boot_means, axis=1)[:, :min(k, len(encoded_features))]

            for j, feat in enumerate(encoded_features):
                boot_rows.append({
                    "Province_P101": prov,
                    "N": n,
                    "Feature": feat,
                    "Point_Mean_Abs_SHAP": float(point_mean[j]),
                    "Point_Rank": int(point_rank[j]),
                    "Bootstrap_Mean_Abs_SHAP": float(np.mean(boot_means[:, j])),
                    "SHAP_CI_2.5": float(np.percentile(boot_means[:, j], 2.5)),
                    "SHAP_CI_97.5": float(np.percentile(boot_means[:, j], 97.5)),
                    "Bootstrap_Mean_Rank": float(np.mean(boot_ranks[:, j])),
                    "Rank_CI_2.5": float(np.percentile(boot_ranks[:, j], 2.5)),
                    "Rank_CI_97.5": float(np.percentile(boot_ranks[:, j], 97.5)),
                    "Top5_Probability": float(np.mean(boot_ranks[:, j] <= 5)),
                    "Top10_Probability": float(np.mean(boot_ranks[:, j] <= 10)),
                })

        bootstrap_df = pd.DataFrame(boot_rows)
        bootstrap_df.to_csv(OUTPUT_DIR / "Regional_Bootstrap_CI_Rank_Stability.csv", index=False)

    else:
        warnings.warn(
            "No province had at least MIN_PROVINCE_N test observations. "
            "Regional SHAP and bootstrap outputs were not generated."
        )

    # ---------------------- Local TP/TN/FP/FN ------------------------
    print("\nGenerating local explanations for one test case per outcome type...")
    local_indices = {}
    for case in ("TP", "TN", "FP", "FN"):
        candidates = np.flatnonzero(pred_df["case_type"].to_numpy() == case)
        if len(candidates):
            # Select the case with probability closest to the decision threshold;
            # this is a reproducible, transparent rule rather than cherry-picking.
            chosen = candidates[np.argmin(np.abs(probabilities[candidates] - threshold))]
            local_indices[case] = int(chosen)

    local_rows = []
    for case, idx in local_indices.items():
        base_values = explainer.expected_value
        if isinstance(base_values, (list, np.ndarray)):
            base_arr = np.asarray(base_values).reshape(-1)
            base_value = float(base_arr[1] if len(base_arr) > 1 else base_arr[0])
        else:
            base_value = float(base_values)

        explanation = shap.Explanation(
            values=shap_values[idx],
            base_values=base_value,
            data=X_test_enc.iloc[idx].to_numpy(dtype=float),
            feature_names=encoded_features,
        )
        plt.figure()
        shap.plots.waterfall(explanation, max_display=min(15, len(encoded_features)), show=False)
        plt.title(f"Local SHAP Waterfall — {case}")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"Local_SHAP_Waterfall_{case}.png",
                    dpi=300, bbox_inches="tight")
        plt.close()

        row = {
            "Case_Type": case,
            "Test_Row_Index": int(test_df.index[idx]),
            "Status_Original": int(test_df.iloc[idx][TARGET]),
            "y_true": int(y_test.iloc[idx]),
            "y_pred": int(predictions[idx]),
            "Predicted_Probability": float(probabilities[idx]),
            "Threshold": threshold,
            "Province_P101": str(test_df.iloc[idx][PROVINCE_COL]),
        }
        for feat in encoded_features:
            j = encoded_features.index(feat)
            row[f"SHAP_{feat}"] = float(shap_values[idx, j])
            row[f"EncodedValue_{feat}"] = float(X_test_enc.iloc[idx, j])
            raw_value = X_test_raw.iloc[idx][feat]
            row[f"RawValue_{feat}"] = None if pd.isna(raw_value) else str(raw_value)
        local_rows.append(row)

    pd.DataFrame(local_rows).to_csv(OUTPUT_DIR / "Local_TP_TN_FP_FN_Contributions.csv", index=False)

    # ---------------------- Audit / metadata -------------------------
    audit = {
        "model_file": str(resolve_artifact("Final_Selected_Model.pkl")),
        "feature_file": str(resolve_artifact("Final_Selected_Features.json")),
        "configuration_file": str(resolve_artifact("Experiment_Configuration.json")),
        "selected_model_in_configuration": selected_model,
        "threshold_used": threshold,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_selected_features": int(len(features)),
        "selected_features": features,
        "encoded_features_used": encoded_features,
        "target_mapping": {"Status=1": "stunting (positive class)", "Status=2": "non-stunting (negative class)"},
        "leakage_features_checked": sorted(LEAKAGE_FEATURES),
        "leakage_features_found_in_selected_list": leaked,
        "shap_interpretation": "Positive SHAP values push the model output toward the stunting class; negative values push away from it. For tree models, SHAP values may be in raw model-output units (often log-odds), depending on the installed SHAP/LightGBM versions.",
        "regional_minimum_n": MIN_PROVINCE_N,
        "bootstrap_replicates": N_BOOTSTRAP,
        "random_state": RANDOM_STATE,
        "local_case_selection": "For each available TP/TN/FP/FN category, the observation with predicted probability closest to the fixed threshold was selected.",
        "outputs_directory": str(OUTPUT_DIR),
    }
    with open(OUTPUT_DIR / "SHAP_Analysis_Audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 76)
    print("SHAP ANALYSIS COMPLETED")
    print("=" * 76)
    print(f"Output folder: {OUTPUT_DIR.resolve()}")
    print("Key outputs:")
    print("  - Global_SHAP_Importance.csv")
    print("  - Global_SHAP_Bar.png")
    print("  - Global_SHAP_Summary.png")
    print("  - Regional_SHAP_Importance.csv")
    print("  - Regional_Rank_Spearman_Pairwise.csv")
    print("  - Regional_Bootstrap_CI_Rank_Stability.csv")
    print("  - Local_SHAP_Waterfall_TP.png / TN.png / FP.png / FN.png (when cases exist)")
    print("  - Local_TP_TN_FP_FN_Contributions.csv")
    print("  - SHAP_Analysis_Audit.json")


if __name__ == "__main__":
    main()
