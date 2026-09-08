#!/usr/bin/env python3
"""
Simple baselines for epitope prediction:
1. SASA threshold: use approx_sasa with optimal threshold (maximizing F1 on training set)
2. Random baseline: predict epitopes with probability equal to training prevalence

Both evaluated under LOSO cross-validation on the same folds as the main model.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
import warnings
warnings.filterwarnings("ignore")

# ========================
# 1. Load data
# ========================
df = pd.read_csv("h3n2_epitope_dataset.csv")

# Use only approx_sasa as the feature for SASA threshold baseline
X_sasa = df["approx_sasa"].values.reshape(-1, 1)
y = df["epitope_label"].values
groups = df["pdb_id"].values

# ========================
# 2. LOSO cross-validation
# ========================
logo = LeaveOneGroupOut()

results_sasa = {"roc_auc": [], "pr_auc": [], "f1": []}
results_random = {"roc_auc": [], "pr_auc": [], "f1": []}

print("Starting LOSO simple baselines...\n")

for fold, (train_idx, test_idx) in enumerate(logo.split(X_sasa, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    X_train, X_test = X_sasa[train_idx], X_sasa[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    if np.sum(y_test) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes in test, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    # -------- SASA threshold baseline --------
    # Find optimal threshold on training data (maximizing F1)
    best_f1 = 0.0
    best_thr = 0.5
    # Try thresholds from 0.1 to 0.9 in steps of 0.01
    for thr in np.arange(0.1, 0.9, 0.01):
        y_pred_train = (X_train.flatten() >= thr).astype(int)
        if np.sum(y_pred_train) == 0:
            continue
        f1_train = f1_score(y_train, y_pred_train)
        if f1_train > best_f1:
            best_f1 = f1_train
            best_thr = thr

    y_pred_test = (X_test.flatten() >= best_thr).astype(int)
    y_prob_test = X_test.flatten()  # use SASA value as score

    roc = roc_auc_score(y_test, y_prob_test)
    pr = average_precision_score(y_test, y_prob_test)
    f1 = f1_score(y_test, y_pred_test)

    results_sasa["roc_auc"].append(roc)
    results_sasa["pr_auc"].append(pr)
    results_sasa["f1"].append(f1)

    # -------- Random baseline --------
    # Predict epitope probability as random uniform, then threshold at 0.5
    # (or we can use random labels matched to training prevalence)
    # We'll use random probabilities from uniform [0,1], which is a standard random classifier.
    np.random.seed(42 + fold)  # for reproducibility
    y_prob_random = np.random.rand(len(y_test))
    y_pred_random = (y_prob_random > 0.5).astype(int)

    roc_rand = roc_auc_score(y_test, y_prob_random)
    pr_rand = average_precision_score(y_test, y_prob_random)
    f1_rand = f1_score(y_test, y_pred_random)

    results_random["roc_auc"].append(roc_rand)
    results_random["pr_auc"].append(pr_rand)
    results_random["f1"].append(f1_rand)

    print(f"  SASA threshold (thr={best_thr:.2f}): ROC={roc:.3f}, PR={pr:.3f}, F1={f1:.3f}")
    print(f"  Random: ROC={roc_rand:.3f}, PR={pr_rand:.3f}, F1={f1_rand:.3f}")
    print()

# ========================
# 3. Summary statistics
# ========================
print("="*60)
print("SUMMARY OF SIMPLE BASELINES")
print("="*60)
print(f"Number of folds with epitopes: {len(results_sasa['roc_auc'])}")

for name, res in [("SASA threshold", results_sasa), ("Random", results_random)]:
    print(f"\n{name}:")
    print(f"  ROC-AUC: {np.mean(res['roc_auc']):.3f} ± {np.std(res['roc_auc']):.3f}")
    print(f"  PR-AUC:  {np.mean(res['pr_auc']):.3f} ± {np.std(res['pr_auc']):.3f}")
    print(f"  F1:      {np.mean(res['f1']):.3f} ± {np.std(res['f1']):.3f}")

# Save detailed results
pd.DataFrame({
    "fold": range(1, len(results_sasa['roc_auc'])+1),
    "sasa_roc": results_sasa['roc_auc'],
    "sasa_pr": results_sasa['pr_auc'],
    "sasa_f1": results_sasa['f1'],
    "random_roc": results_random['roc_auc'],
    "random_pr": results_random['pr_auc'],
    "random_f1": results_random['f1'],
}).to_csv("simple_baselines_results.csv", index=False)

print("\nDetailed results saved to simple_baselines_results.csv")