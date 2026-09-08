#!/usr/bin/env python3
"""
Threshold and calibration analysis for the baseline model.
Evaluates F1 at optimal threshold (with and without probability calibration)
under LOSO cross-validation.
"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import LeaveOneGroupOut
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# ========================
# 1. Load data
# ========================
df = pd.read_csv("h3n2_epitope_dataset.csv")

feature_cols = [
    "degree",
    "clustering",
    "avg_neighbor_degree",
    "coreness",
    "surface_score",
    "hydro_score",
    "approx_sasa",
]
region_dummies = pd.get_dummies(df["region_label"], prefix="region")
X = pd.concat([df[feature_cols], region_dummies], axis=1).values
y = df["epitope_label"].values
groups = df["pdb_id"].values

# ========================
# 2. LOSO cross-validation
# ========================
logo = LeaveOneGroupOut()

# Storage for per-fold results
f1_05_raw_list = []
f1_opt_raw_list = []
f1_05_cal_list = []
f1_opt_cal_list = []

print("Starting LOSO with threshold and calibration analysis...\n")

for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    if np.sum(y_test) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes in test, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    # ---- Standard preprocessing ----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=154, k_neighbors=6)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

    # ---- MLP ----
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        max_iter=500,
        random_state=623,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False,
        alpha=0.001
    )
    mlp.fit(X_train_res, y_train_res)
    y_prob_mlp_train = mlp.predict_proba(X_train_scaled)[:, 1]
    y_prob_mlp_test = mlp.predict_proba(X_test_scaled)[:, 1]

    # ---- Random Forest ----
    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=22,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)   # RF uses unscaled data
    y_prob_rf_train = rf.predict_proba(X_train)[:, 1]
    y_prob_rf_test = rf.predict_proba(X_test)[:, 1]

    # ---- Raw ensemble probabilities ----
    y_prob_train_raw = (y_prob_mlp_train + y_prob_rf_train) / 2
    y_prob_test_raw = (y_prob_mlp_test + y_prob_rf_test) / 2

    # ---- Calibration (Platt scaling) using training set ----
    calibrator = LogisticRegression(C=1e6, solver='lbfgs')
    calibrator.fit(y_prob_train_raw.reshape(-1, 1), y_train)
    y_prob_test_cal = calibrator.predict_proba(y_prob_test_raw.reshape(-1, 1))[:, 1]

    # ---- Metrics at threshold 0.5 ----
    f1_05_raw = f1_score(y_test, (y_prob_test_raw >= 0.5).astype(int))
    f1_05_cal = f1_score(y_test, (y_prob_test_cal >= 0.5).astype(int))
    f1_05_raw_list.append(f1_05_raw)
    f1_05_cal_list.append(f1_05_cal)

    # ---- Optimal threshold (maximizing F1) for raw probabilities ----
    prec, rec, thresholds = precision_recall_curve(y_test, y_prob_test_raw)
    f1_scores = 2 * (prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = np.argmax(f1_scores)
    best_thr_raw = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    y_pred_opt_raw = (y_prob_test_raw >= best_thr_raw).astype(int)
    f1_opt_raw = f1_score(y_test, y_pred_opt_raw)
    f1_opt_raw_list.append(f1_opt_raw)

    # ---- Optimal threshold for calibrated probabilities ----
    prec_cal, rec_cal, thresholds_cal = precision_recall_curve(y_test, y_prob_test_cal)
    f1_scores_cal = 2 * (prec_cal[:-1] * rec_cal[:-1]) / (prec_cal[:-1] + rec_cal[:-1] + 1e-12)
    best_idx_cal = np.argmax(f1_scores_cal)
    best_thr_cal = thresholds_cal[best_idx_cal] if best_idx_cal < len(thresholds_cal) else 0.5
    y_pred_opt_cal = (y_prob_test_cal >= best_thr_cal).astype(int)
    f1_opt_cal = f1_score(y_test, y_pred_opt_cal)
    f1_opt_cal_list.append(f1_opt_cal)

    print(f"  Raw:    F1@0.5={f1_05_raw:.3f}, F1@opt={f1_opt_raw:.3f} (thr={best_thr_raw:.2f})")
    print(f"  Calibr: F1@0.5={f1_05_cal:.3f}, F1@opt={f1_opt_cal:.3f} (thr={best_thr_cal:.2f})")

# ========================
# 3. Summary
# ========================
print("\n" + "="*60)
print("THRESHOLD AND CALIBRATION SUMMARY")
print("="*60)
print(f"Number of folds: {len(f1_05_raw_list)}")

print("\nRaw probabilities (no calibration):")
print(f"  F1 at threshold 0.5: {np.mean(f1_05_raw_list):.3f} ± {np.std(f1_05_raw_list):.3f}")
print(f"  F1 at optimal threshold: {np.mean(f1_opt_raw_list):.3f} ± {np.std(f1_opt_raw_list):.3f}")

print("\nCalibrated probabilities (Platt scaling):")
print(f"  F1 at threshold 0.5: {np.mean(f1_05_cal_list):.3f} ± {np.std(f1_05_cal_list):.3f}")
print(f"  F1 at optimal threshold: {np.mean(f1_opt_cal_list):.3f} ± {np.std(f1_opt_cal_list):.3f}")

# Save results
results_df = pd.DataFrame({
    "f1_05_raw": f1_05_raw_list,
    "f1_opt_raw": f1_opt_raw_list,
    "f1_05_cal": f1_05_cal_list,
    "f1_opt_cal": f1_opt_cal_list,
})
results_df.to_csv("threshold_calibration_results.csv", index=False)
print("\nDetailed results saved to threshold_calibration_results.csv")