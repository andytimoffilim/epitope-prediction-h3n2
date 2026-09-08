#!/usr/bin/env python3
"""
Compute additional metrics: MCC, Balanced Accuracy, Precision, Recall
for the baseline model under LOSO cross-validation.
"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    matthews_corrcoef, balanced_accuracy_score, precision_score, recall_score
)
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
results = {
    "test_pdb": [],
    "roc_auc": [],
    "pr_auc": [],
    "f1_05": [],
    "f1_opt": [],
    "mcc_05": [],
    "mcc_opt": [],
    "balanced_acc_05": [],
    "balanced_acc_opt": [],
    "precision_05": [],
    "recall_05": [],
    "precision_opt": [],
    "recall_opt": [],
    "optimal_threshold": [],
}

print("Computing additional metrics under LOSO...\n")

for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    if np.sum(y[test_idx]) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # ---- Preprocessing ----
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
    y_prob_mlp = mlp.predict_proba(X_test_scaled)[:, 1]

    # ---- Random Forest ----
    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=22,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_prob_rf = rf.predict_proba(X_test)[:, 1]

    # ---- Ensemble ----
    y_prob = (y_prob_mlp + y_prob_rf) / 2

    # ---- Optimal threshold (maximising F1) ----
    thresholds = np.linspace(0.01, 0.99, 99)
    best_f1 = 0
    best_thr = 0.5
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        if np.sum(y_pred) == 0:
            continue
        f1 = f1_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    # ---- Predictions at threshold 0.5 ----
    y_pred_05 = (y_prob >= 0.5).astype(int)

    # ---- Predictions at optimal threshold ----
    y_pred_opt = (y_prob >= best_thr).astype(int)

    # ---- Metrics at 0.5 ----
    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    f1_05 = f1_score(y_test, y_pred_05)
    mcc_05 = matthews_corrcoef(y_test, y_pred_05)
    bal_acc_05 = balanced_accuracy_score(y_test, y_pred_05)
    prec_05 = precision_score(y_test, y_pred_05, zero_division=0)
    rec_05 = recall_score(y_test, y_pred_05, zero_division=0)

    # ---- Metrics at optimal threshold ----
    f1_opt = f1_score(y_test, y_pred_opt)
    mcc_opt = matthews_corrcoef(y_test, y_pred_opt)
    bal_acc_opt = balanced_accuracy_score(y_test, y_pred_opt)
    prec_opt = precision_score(y_test, y_pred_opt, zero_division=0)
    rec_opt = recall_score(y_test, y_pred_opt, zero_division=0)

    # ---- Store results ----
    results["test_pdb"].append(test_pdb)
    results["roc_auc"].append(roc)
    results["pr_auc"].append(pr)
    results["f1_05"].append(f1_05)
    results["f1_opt"].append(f1_opt)
    results["mcc_05"].append(mcc_05)
    results["mcc_opt"].append(mcc_opt)
    results["balanced_acc_05"].append(bal_acc_05)
    results["balanced_acc_opt"].append(bal_acc_opt)
    results["precision_05"].append(prec_05)
    results["recall_05"].append(rec_05)
    results["precision_opt"].append(prec_opt)
    results["recall_opt"].append(rec_opt)
    results["optimal_threshold"].append(best_thr)

    print(f"  F1@0.5={f1_05:.3f}, F1@opt={f1_opt:.3f} (thr={best_thr:.2f}), MCC@0.5={mcc_05:.3f}")

# ========================
# 3. Summary
# ========================
print("\n" + "="*60)
print("ADDITIONAL METRICS SUMMARY (mean ± std over {} folds)".format(len(results["test_pdb"])))
print("="*60)

metrics = {
    "ROC-AUC": results["roc_auc"],
    "PR-AUC": results["pr_auc"],
    "F1 (0.5)": results["f1_05"],
    "F1 (optimal)": results["f1_opt"],
    "MCC (0.5)": results["mcc_05"],
    "MCC (optimal)": results["mcc_opt"],
    "Balanced Accuracy (0.5)": results["balanced_acc_05"],
    "Balanced Accuracy (optimal)": results["balanced_acc_opt"],
    "Precision (0.5)": results["precision_05"],
    "Recall (0.5)": results["recall_05"],
    "Precision (optimal)": results["precision_opt"],
    "Recall (optimal)": results["recall_opt"],
}

for name, values in metrics.items():
    print(f"{name}: {np.mean(values):.3f} ± {np.std(values):.3f}")

# Save per-fold results
results_df = pd.DataFrame(results)
results_df.to_csv("additional_metrics_results.csv", index=False)
print("\nDetailed results saved to additional_metrics_results.csv")