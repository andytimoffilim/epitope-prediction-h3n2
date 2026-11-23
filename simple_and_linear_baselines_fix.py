#!/usr/bin/env python3
"""
Step 2B (FIXED): Evaluate simple and linear baselines under LOSO cross-validation
using strictly the 7 interpretable features (Comment 12).
Models:
1. SASA-threshold baseline (approx_sasa only, threshold tuned on training fold)
2. L2-regularized Logistic Regression (class_weight='balanced')
3. L1-regularized Logistic Regression (class_weight='balanced')
4. Shallow Decision Tree (max_depth=3, class_weight='balanced')
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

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

X = df[feature_cols].values
y = df["epitope_label"].values
groups = df["pdb_id"].values
sasa_idx = feature_cols.index("approx_sasa")

logo = LeaveOneGroupOut()

metrics = {
    "SASA_threshold": {"roc": [], "pr": [], "f1": []},
    "LogReg_L2": {"roc": [], "pr": [], "f1": []},
    "LogReg_L1": {"roc": [], "pr": [], "f1": []},
    "DecisionTree_d3": {"roc": [], "pr": [], "f1": []},
}

for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    y_train, y_test = y[train_idx], y[test_idx]
    if np.sum(y_test) == 0:
        continue

    X_train, X_test = X[train_idx], X[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 1. SASA-threshold baseline
    sasa_tr = X_train[:, sasa_idx]
    sasa_te = X_test[:, sasa_idx]
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 19):
        f1_tr = f1_score(y_train, (sasa_tr >= th).astype(int), zero_division=0)
        if f1_tr > best_f1:
            best_f1 = f1_tr
            best_th = th
    metrics["SASA_threshold"]["roc"].append(roc_auc_score(y_test, sasa_te))
    metrics["SASA_threshold"]["pr"].append(average_precision_score(y_test, sasa_te))
    metrics["SASA_threshold"]["f1"].append(f1_score(y_test, (sasa_te >= best_th).astype(int), zero_division=0))

    # 2. L2 Logistic Regression
    lr_l2 = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    lr_l2.fit(X_train_scaled, y_train)
    p_l2 = lr_l2.predict_proba(X_test_scaled)[:, 1]
    metrics["LogReg_L2"]["roc"].append(roc_auc_score(y_test, p_l2))
    metrics["LogReg_L2"]["pr"].append(average_precision_score(y_test, p_l2))
    metrics["LogReg_L2"]["f1"].append(f1_score(y_test, (p_l2 > 0.5).astype(int), zero_division=0))

    # 3. L1 Logistic Regression
    lr_l1 = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    lr_l1.fit(X_train_scaled, y_train)
    p_l1 = lr_l1.predict_proba(X_test_scaled)[:, 1]
    metrics["LogReg_L1"]["roc"].append(roc_auc_score(y_test, p_l1))
    metrics["LogReg_L1"]["pr"].append(average_precision_score(y_test, p_l1))
    metrics["LogReg_L1"]["f1"].append(f1_score(y_test, (p_l1 > 0.5).astype(int), zero_division=0))

    # 4. Shallow Decision Tree (max_depth=3)
    dt = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42)
    dt.fit(X_train, y_train)
    p_dt = dt.predict_proba(X_test)[:, 1]
    metrics["DecisionTree_d3"]["roc"].append(roc_auc_score(y_test, p_dt))
    metrics["DecisionTree_d3"]["pr"].append(average_precision_score(y_test, p_dt))
    metrics["DecisionTree_d3"]["f1"].append(f1_score(y_test, (p_dt > 0.5).astype(int), zero_division=0))

print("=" * 70)
print("SIMPLE & LINEAR BASELINES SUMMARY (mean ± std across 10 folds, 7 features)")
print("=" * 70)
rows = []
for name, m in metrics.items():
    roc_m, roc_s = np.mean(m["roc"]), np.std(m["roc"])
    pr_m, pr_s = np.mean(m["pr"]), np.std(m["pr"])
    f1_m, f1_s = np.mean(m["f1"]), np.std(m["f1"])
    print(f"{name:18s} | ROC-AUC: {roc_m:.3f} ± {roc_s:.3f} | PR-AUC: {pr_m:.3f} ± {pr_s:.3f} | F1: {f1_m:.3f} ± {f1_s:.3f}")
    rows.append({
        "Model": name,
        "ROC-AUC": f"{roc_m:.3f} ± {roc_s:.3f}",
        "PR-AUC": f"{pr_m:.3f} ± {pr_s:.3f}",
        "F1": f"{f1_m:.3f} ± {f1_s:.3f}",
    })

pd.DataFrame(rows).to_csv("baselines_summary_fix.csv", index=False)
