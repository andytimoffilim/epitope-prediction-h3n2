#!/usr/bin/env python3
"""
Quick baseline: Logistic Regression with class_weight='balanced'
under LOSO cross-validation.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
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

roc_scores = []
pr_scores = []
f1_scores = []

print("Running Logistic Regression baseline under LOSO...\n")

for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    if np.sum(y[test_idx]) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42,
        C=1.0
    )
    lr.fit(X_train_scaled, y_train)
    y_prob = lr.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)

    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)

    roc_scores.append(roc)
    pr_scores.append(pr)
    f1_scores.append(f1)

    print(f"  ROC-AUC: {roc:.3f}, PR-AUC: {pr:.3f}, F1: {f1:.3f}")

# ========================
# 3. Summary
# ========================
print("\n" + "="*60)
print("LOGISTIC REGRESSION BASELINE (mean ± std over {} folds)".format(len(roc_scores)))
print("="*60)
print(f"ROC-AUC: {np.mean(roc_scores):.3f} ± {np.std(roc_scores):.3f}")
print(f"PR-AUC:  {np.mean(pr_scores):.3f} ± {np.std(pr_scores):.3f}")
print(f"F1:      {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")