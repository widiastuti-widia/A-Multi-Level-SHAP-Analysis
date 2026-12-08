# ================================================================
# BASELINE REPRODUCTION + GROUPED PERMUTATION IMPORTANCE
# SSGI 2024 stunting prediction
#
# Reconstructs the training script's preprocessing using TRAIN data only,
# validates the independent-test baseline, and only then runs permutation.
# If baseline validation fails, the script stops and does NOT run permutation.
# ================================================================
import os, json, warnings, joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix)
warnings.filterwarnings('ignore')

# ---------------- CONFIGURATION ----------------
BASE_DIR = '/content'
TRAIN_FILE = os.path.join(BASE_DIR, 'Train_Reconstructed_80.csv')
TEST_FILE = os.path.join(BASE_DIR, 'Test_Reconstructed_20.csv')
MODEL_FILE = os.path.join(BASE_DIR, 'Final_Selected_Model.pkl')
FEATURES_FILE = os.path.join(BASE_DIR, 'Final_Selected_Features.json')
CONFIG_FILE = os.path.join(BASE_DIR, 'Experiment_Configuration.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'Grouped_Permutation_Results')
os.makedirs(OUTPUT_DIR, exist_ok=True)
TARGET = 'Status'
N_REPEATS = 30
RANDOM_STATE = 42
THRESHOLD_OVERRIDE = None  # None uses selected_threshold from config

# Reference independent-test results. The script deliberately stops if they
# do not match. Do not remove this validation gate.
EXPECTED = {
    'AP': 0.517680, 'ROC_AUC': 0.817613, 'Brier': 0.121069,
    'Recall': 0.770376, 'Accuracy': 0.724723, 'Precision': 0.390339,
    'Specificity': 0.713866, 'F1': 0.518142,
    'TN': 28434, 'FP': 11397, 'FN': 2175, 'TP': 7297,
}
CONTINUOUS_TOLERANCE = 0.01

# Dependence-diagnostic groups. Groups intentionally may overlap, so their
# importance values are not additive. Edit only if the analysis plan changes.
GROUPS = {
    'DPT_HB_Hib_booster + MR_booster': ['P1002FK2', 'P1002KK2'],
    'Child_weight + DPT_HB_Hib_booster': ['P1509', 'P1002FK2'],
    'Child_weight + MR_booster': ['P1509', 'P1002KK2'],
    'Child_weight + Deworming_medicine': ['P1509', 'P1301GK2'],
    'Birth_weight + Birth_length': ['P915FK3', 'P915GK3'],
}
INCLUDE_SINGLE_FEATURES = True

# ---------------- LOAD FILES / VALIDATE ----------------
for p in [TRAIN_FILE, TEST_FILE, MODEL_FILE, FEATURES_FILE, CONFIG_FILE]:
    if not os.path.exists(p):
        raise FileNotFoundError(f'Required file not found: {p}. Check /content paths.')
train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)
model = joblib.load(MODEL_FILE)
with open(FEATURES_FILE, encoding='utf-8') as f:
    selected_features = json.load(f)
with open(CONFIG_FILE, encoding='utf-8') as f:
    config = json.load(f)

for name, df in [('training', train_df), ('testing', test_df)]:
    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' missing from {name} data.")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({1, 2}):
        raise ValueError(f'{name} Status must contain only nonmissing original values 1 and 2.')
X_train = train_df.drop(columns=[TARGET]).copy()
X_test = test_df.drop(columns=[TARGET]).copy()
y_test = test_df[TARGET].map({1: 1, 2: 0}).astype(int).to_numpy()
if set(X_train.columns) != set(X_test.columns):
    raise ValueError('Train/test predictor columns differ. Check the CSV files.')
X_test = X_test[X_train.columns]

numeric_cols = config.get('numeric_features',
    ['P915FK3', 'P915GK3', 'P1509', 'P4073_IBU', 'P4073_AYAH'])
numeric_cols = [c for c in numeric_cols if c in X_train.columns]
missing_features = [c for c in selected_features if c not in X_train.columns]
if missing_features:
    raise ValueError(f'Selected features absent from training CSV: {missing_features}')

# Mirrors fit_encode_features() in EXP_LEAKAGE_AWARE_5MODEL_CV_REPORT.py.
def fit_encode_features_like_training(X_fit, X_apply, features, numeric_cols):
    X_fit, X_apply = X_fit[features].copy(), X_apply[features].copy()
    num_cols = [c for c in features if c in numeric_cols]
    cat_cols = [c for c in features if c not in numeric_cols]
    fit_parts, apply_parts = {}, {}
    if num_cols:
        fit_num = X_fit[num_cols].apply(pd.to_numeric, errors='coerce')
        apply_num = X_apply[num_cols].apply(pd.to_numeric, errors='coerce')
        usable_num = [c for c in num_cols if fit_num[c].notna().any()]
        if usable_num:
            imp = SimpleImputer(strategy='median')
            fit_arr = imp.fit_transform(fit_num[usable_num])
            apply_arr = imp.transform(apply_num[usable_num])
            for j, c in enumerate(usable_num):
                fit_parts[c], apply_parts[c] = fit_arr[:, j], apply_arr[:, j]
    if cat_cols:
        fit_cat, apply_cat = X_fit[cat_cols].copy(), X_apply[cat_cols].copy()
        for c in cat_cols:
            fit_cat[c] = fit_cat[c].map(lambda v: np.nan if pd.isna(v) else str(v))
            apply_cat[c] = apply_cat[c].map(lambda v: np.nan if pd.isna(v) else str(v))
        usable_cat = [c for c in cat_cols if fit_cat[c].notna().any()]
        if usable_cat:
            imp = SimpleImputer(strategy='most_frequent')
            fit_imp = imp.fit_transform(fit_cat[usable_cat])
            apply_imp = imp.transform(apply_cat[usable_cat])
            enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            fit_enc = enc.fit_transform(fit_imp)
            apply_enc = enc.transform(apply_imp)
            for j, c in enumerate(usable_cat):
                fit_parts[c], apply_parts[c] = fit_enc[:, j], apply_enc[:, j]
    usable = [c for c in features if c in fit_parts]
    fit_out = pd.DataFrame({c: fit_parts[c] for c in usable}, index=X_fit.index)
    apply_out = pd.DataFrame({c: apply_parts[c] for c in usable}, index=X_apply.index)
    return fit_out, apply_out, usable

X_train_enc, X_test_enc, encoded_features = fit_encode_features_like_training(
    X_train, X_test, selected_features, numeric_cols)
configured_order = config.get('encoded_features')
if configured_order:
    if set(configured_order) != set(encoded_features):
        raise ValueError('Reconstructed encoded features differ from config encoded_features.')
    X_train_enc, X_test_enc = X_train_enc[configured_order], X_test_enc[configured_order]
    encoded_features = list(configured_order)
model_n = getattr(model, 'n_features_in_', None)
if model_n is not None and model_n != X_test_enc.shape[1]:
    raise ValueError(f'Model expects {model_n} features; reconstructed data has {X_test_enc.shape[1]}.')
if X_test_enc.isna().any().any():
    raise ValueError('Missing values remain after preprocessing. Stop and investigate.')

print('=' * 76)
print('PREPROCESSING RECONSTRUCTION')
print('=' * 76)
print('Training rows:', len(X_train_enc), '| Test rows:', len(X_test_enc))
print('Selected/encoded features:', len(selected_features), '/', len(encoded_features))
print('Model:', type(model))

# ---------------- REPRODUCE INDEPENDENT TEST BASELINE ----------------
if not hasattr(model, 'predict_proba'):
    raise TypeError('Loaded model has no predict_proba() method.')
probabilities = model.predict_proba(X_test_enc)[:, 1]
threshold = float(THRESHOLD_OVERRIDE if THRESHOLD_OVERRIDE is not None
                  else config.get('selected_threshold', 0.20))
predicted = (probabilities >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
specificity = tn / (tn + fp) if (tn + fp) else 0.0
baseline = {
    'Threshold': threshold,
    'Accuracy': float(accuracy_score(y_test, predicted)),
    'Precision': float(precision_score(y_test, predicted, zero_division=0)),
    'Recall': float(recall_score(y_test, predicted, zero_division=0)),
    'Specificity': float(specificity),
    'F1': float(f1_score(y_test, predicted, zero_division=0)),
    'ROC_AUC': float(roc_auc_score(y_test, probabilities)),
    'AP': float(average_precision_score(y_test, probabilities)),
    'Brier': float(brier_score_loss(y_test, probabilities)),
    'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
}
baseline_path = os.path.join(OUTPUT_DIR, 'Reconstructed_Baseline_Metrics.csv')
pd.DataFrame([baseline]).to_csv(baseline_path, index=False)
print('\n' + '=' * 76 + '\nRECONSTRUCTED INDEPENDENT-TEST BASELINE\n' + '=' * 76)
for k, v in baseline.items():
    print(f'{k:16s}: {v:.6f}' if isinstance(v, float) else f'{k:16s}: {v}')

mismatches = []
for k in ['AP', 'ROC_AUC', 'Brier', 'Recall', 'Accuracy', 'Precision', 'Specificity', 'F1']:
    delta = abs(baseline[k] - EXPECTED[k])
    if delta > CONTINUOUS_TOLERANCE:
        mismatches.append(f'{k}: obtained={baseline[k]:.6f}, expected={EXPECTED[k]:.6f}, abs_diff={delta:.6f}')
for k in ['TN', 'FP', 'FN', 'TP']:
    if baseline[k] != EXPECTED[k]:
        mismatches.append(f'{k}: obtained={baseline[k]}, expected={EXPECTED[k]}')
if mismatches:
    raise RuntimeError(
        'BASELINE VALIDATION FAILED. Permutation importance was NOT run.\n'
        'Do not disable this check. Confirm the model, train/test CSVs, feature JSON, '
        'configuration, and preprocessing all come from the same experiment.\n- '
        + '\n- '.join(mismatches) + f'\nMetrics saved to: {baseline_path}')
print('\nBaseline validation PASSED. Running grouped permutation importance.')

# ---------------- GROUPED PERMUTATION IMPORTANCE ----------------
# Jointly permute all columns in a group using the same row permutation.
# No model refitting; preprocessing remains fixed. Importance = baseline score
# minus permuted score. Positive values indicate a performance drop.
rng = np.random.default_rng(RANDOM_STATE)
groups_to_run = {}
if INCLUDE_SINGLE_FEATURES:
    for feat in encoded_features:
        groups_to_run[f'Single feature: {feat}'] = [feat]
for name, members in GROUPS.items():
    absent = [f for f in members if f not in encoded_features]
    if absent:
        print(f"Skipping '{name}'; feature(s) not selected: {absent}")
    else:
        groups_to_run[name] = members

rows = []
for group_name, features in groups_to_run.items():
    ap_drops, auc_drops, perm_ap_scores, perm_auc_scores = [], [], [], []
    for _ in range(N_REPEATS):
        permuted_X = X_test_enc.copy()
        order = rng.permutation(len(permuted_X))
        permuted_X.loc[:, features] = X_test_enc.iloc[order][features].to_numpy()
        perm_prob = model.predict_proba(permuted_X)[:, 1]
        perm_ap = average_precision_score(y_test, perm_prob)
        perm_auc = roc_auc_score(y_test, perm_prob)
        perm_ap_scores.append(perm_ap)
        perm_auc_scores.append(perm_auc)
        ap_drops.append(baseline['AP'] - perm_ap)
        auc_drops.append(baseline['ROC_AUC'] - perm_auc)
    rows.append({
        'Group': group_name, 'Features': ' + '.join(features), 'N_Features': len(features),
        'Baseline_AP': baseline['AP'], 'Permuted_AP_Mean': float(np.mean(perm_ap_scores)),
        'AP_Importance_MeanDrop': float(np.mean(ap_drops)),
        'AP_Importance_SD_Repeats': float(np.std(ap_drops, ddof=1)) if N_REPEATS > 1 else 0.0,
        'Baseline_ROC_AUC': baseline['ROC_AUC'], 'Permuted_ROC_AUC_Mean': float(np.mean(perm_auc_scores)),
        'ROC_AUC_Importance_MeanDrop': float(np.mean(auc_drops)),
        'ROC_AUC_Importance_SD_Repeats': float(np.std(auc_drops, ddof=1)) if N_REPEATS > 1 else 0.0,
        'N_Repeats': N_REPEATS,
    })
importance_df = pd.DataFrame(rows).sort_values('AP_Importance_MeanDrop', ascending=False)
importance_path = os.path.join(OUTPUT_DIR, 'Grouped_Permutation_Importance.csv')
importance_df.to_csv(importance_path, index=False)
pd.DataFrame({
    'Status_Original': test_df[TARGET].to_numpy(), 'Actual_Stunting': y_test,
    'Predicted_Probability': probabilities, 'Predicted_Stunting': predicted,
    'Threshold': threshold,
}).to_csv(os.path.join(OUTPUT_DIR, 'Reconstructed_Test_Predictions.csv'), index=False)
with open(os.path.join(OUTPUT_DIR, 'Run_Notes.txt'), 'w', encoding='utf-8') as f:
    f.write('Baseline validation passed before permutation importance.\n')
    f.write(f'Model type: {type(model)}\nThreshold: {threshold}\nRepeats per group: {N_REPEATS}\n')
    f.write('Primary metric: Average Precision (AP); secondary: ROC-AUC.\n')
    f.write('Importance = baseline score minus score after joint permutation.\n')
    f.write('Repeat SD is permutation variability, not a population confidence interval.\n')
    f.write('Groups may overlap; their importances are not additive. Permutation may create unrealistic feature combinations.\n')
print('\nGROUPED PERMUTATION IMPORTANCE (ranked by AP mean drop)')
print(importance_df.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
print('\nCompleted. Outputs:')
print('Baseline:', baseline_path)
print('Importance:', importance_path)
print('Folder:', OUTPUT_DIR)
