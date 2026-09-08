#!/usr/bin/env python3
"""
Nested LOSO to select SMOTE k_neighbors.
For each outer fold, perform inner CV on training data to find best k.
"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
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
# 2. Nested LOSO
# ========================
outer_cv = LeaveOneGroupOut()
k_values = [3, 5, 6, 7, 9]
best_k_per_fold = []

print("Nested LOSO for SMOTE k selection...\n")

for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    if np.sum(y[test_idx]) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes in test, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    X_train = X[train_idx]
    y_train = y[train_idx]

    # Inner CV to select k
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    k_scores = []

    for k in k_values:
        pr_scores = []
        for inner_train_idx, inner_val_idx in inner_cv.split(X_train, y_train):
            X_inner_train = X_train[inner_train_idx]
            X_inner_val = X_train[inner_val_idx]
            y_inner_train = y_train[inner_train_idx]
            y_inner_val = y_train[inner_val_idx]

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_inner_train)
            X_val_scaled = scaler.transform(X_inner_val)

            smote = SMOTE(random_state=154, k_neighbors=k)
            X_res, y_res = smote.fit_resample(X_scaled, y_inner_train)

            mlp = MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                max_iter=500,
                random_state=623,
                early_stopping=True,
                validation_fraction=0.1,
                verbose=False,
                alpha=0.001
            )
            mlp.fit(X_res, y_res)
            y_prob = mlp.predict_proba(X_val_scaled)[:, 1]
            pr = average_precision_score(y_inner_val, y_prob)
            pr_scores.append(pr)

        k_scores.append((k, np.mean(pr_scores)))

    # Select best k for this fold
    best_k = max(k_scores, key=lambda x: x[1])[0]
    best_k_per_fold.append(best_k)
    print(f"  Best k: {best_k} (scores: {k_scores})")

# ========================
# 3. Summary
# ========================
print("\n" + "="*60)
print("SMOTE k STABILITY ACROSS FOLDS")
print("="*60)
print(f"Best k per fold: {best_k_per_fold}")
print(f"Most frequent k: {max(set(best_k_per_fold), key=best_k_per_fold.count)}")
print(f"Stability: {best_k_per_fold.count(6)} out of {len(best_k_per_fold)} folds chose k=6")