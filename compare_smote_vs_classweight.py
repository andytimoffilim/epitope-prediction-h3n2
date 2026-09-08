#!/usr/bin/env python3
"""
Compare SMOTE vs class_weight='balanced' for the baseline MLP+RF ensemble.
Runs LOSO cross-validation and reports ROC-AUC, PR-AUC, F1 for both strategies.
"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# ========================
# 1. Load data
# ========================
df = pd.read_csv("h3n2_epitope_dataset.csv")

# Use the same 7 features as in the baseline model
feature_cols = [
    "degree",
    "clustering",
    "avg_neighbor_degree",
    "coreness",
    "surface_score",
    "hydro_score",
    "approx_sasa",
]

# One-hot encoding for region labels (as in baseline)
region_dummies = pd.get_dummies(df["region_label"], prefix="region")
X = pd.concat([df[feature_cols], region_dummies], axis=1).values
y = df["epitope_label"].values
groups = df["pdb_id"].values

# ========================
# 2. Cross-validation (LOSO)
# ========================
logo = LeaveOneGroupOut()

results_smote = {"roc_auc": [], "pr_auc": [], "f1": []}
results_cw = {"roc_auc": [], "pr_auc": [], "f1": []}

print("Starting LOSO comparison: SMOTE vs class_weight...\n")

for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Skip folds with no epitopes in test (same as baseline)
    if np.sum(y_test) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes in test, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    # -------- SMOTE variant (as in baseline) --------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=154, k_neighbors=6)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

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

    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=22,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)   # Note: RF uses original unscaled data, as in baseline
    y_prob_rf = rf.predict_proba(X_test)[:, 1]

    y_prob_ens = (y_prob_mlp + y_prob_rf) / 2
    y_pred_ens = (y_prob_ens > 0.5).astype(int)

    roc = roc_auc_score(y_test, y_prob_ens)
    pr = average_precision_score(y_test, y_prob_ens)
    f1 = f1_score(y_test, y_pred_ens)

    results_smote["roc_auc"].append(roc)
    results_smote["pr_auc"].append(pr)
    results_smote["f1"].append(f1)

    # -------- class_weight variant (no SMOTE) --------
    # Re-initialize models with class_weight for MLP (via sample_weight) and RF (class_weight)
    # For MLP, we use class_weight='balanced' via sample_weight
    # For RF, we keep class_weight='balanced' (already set)
    # Note: we use the same scaled data as above, but without SMOTE oversampling.
    mlp_cw = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        max_iter=500,
        random_state=623,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False,
        alpha=0.001
    )
    # Compute sample weights for balanced classes
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    sample_weights = np.array([weights[int(cls)] for cls in y_train])  # map each sample to its weight

    mlp_cw.fit(X_train_scaled, y_train, sample_weight=sample_weights)
    y_prob_mlp_cw = mlp_cw.predict_proba(X_test_scaled)[:, 1]

    # RF already uses class_weight='balanced', so no change needed
    rf_cw = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=22,
        n_jobs=-1
    )
    rf_cw.fit(X_train, y_train)   # original unscaled data
    y_prob_rf_cw = rf_cw.predict_proba(X_test)[:, 1]

    y_prob_ens_cw = (y_prob_mlp_cw + y_prob_rf_cw) / 2
    y_pred_ens_cw = (y_prob_ens_cw > 0.5).astype(int)

    roc_cw = roc_auc_score(y_test, y_prob_ens_cw)
    pr_cw = average_precision_score(y_test, y_prob_ens_cw)
    f1_cw = f1_score(y_test, y_pred_ens_cw)

    results_cw["roc_auc"].append(roc_cw)
    results_cw["pr_auc"].append(pr_cw)
    results_cw["f1"].append(f1_cw)

    print(f"  SMOTE:      ROC={roc:.3f}, PR={pr:.3f}, F1={f1:.3f}")
    print(f"  class_weight: ROC={roc_cw:.3f}, PR={pr_cw:.3f}, F1={f1_cw:.3f}")
    print()

# ========================
# 3. Summary statistics
# ========================
print("="*60)
print("SUMMARY COMPARISON")
print("="*60)
print(f"Number of folds with epitopes: {len(results_smote['roc_auc'])}")

for method, res in [("SMOTE", results_smote), ("class_weight", results_cw)]:
    print(f"\n{method}:")
    print(f"  ROC-AUC: {np.mean(res['roc_auc']):.3f} ± {np.std(res['roc_auc']):.3f}")
    print(f"  PR-AUC:  {np.mean(res['pr_auc']):.3f} ± {np.std(res['pr_auc']):.3f}")
    print(f"  F1:      {np.mean(res['f1']):.3f} ± {np.std(res['f1']):.3f}")

# Save detailed results
pd.DataFrame({
    "fold": range(1, len(results_smote['roc_auc'])+1),
    "smote_roc": results_smote['roc_auc'],
    "smote_pr": results_smote['pr_auc'],
    "smote_f1": results_smote['f1'],
    "cw_roc": results_cw['roc_auc'],
    "cw_pr": results_cw['pr_auc'],
    "cw_f1": results_cw['f1'],
}).to_csv("smote_vs_classweight_results.csv", index=False)

print("\nDetailed results saved to smote_vs_classweight_results.csv")