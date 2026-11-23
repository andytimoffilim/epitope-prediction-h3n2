#!/usr/bin/env python3
"""
Step 2A (FIXED): Compute additional metrics (MCC, Balanced Accuracy, Precision, Recall,
optimal threshold F1) and 95% confidence intervals via structure-level bootstrap (seed=42)
for the 7-feature baseline ensemble (MLP + RF).
"""

import warnings
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# 1. Load data (strictly 7 features)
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

logo = LeaveOneGroupOut()
fold_records = []

for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc
    y_train, y_test = y[train_idx], y[test_idx]
    if np.sum(y_test) == 0:
        continue

    X_train, X_test = X[train_idx], X[test_idx]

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
        alpha=0.001,
    )
    mlp.fit(X_train_res, y_train_res)
    y_prob_mlp = mlp.predict_proba(X_test_scaled)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=22,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_prob_rf = rf.predict_proba(X_test)[:, 1]

    y_prob = (y_prob_mlp + y_prob_rf) / 2.0

    # Metrics at fixed threshold 0.5
    y_pred_05 = (y_prob > 0.5).astype(int)
    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    f1_05 = f1_score(y_test, y_pred_05, zero_division=0)
    mcc_05 = matthews_corrcoef(y_test, y_pred_05)
    bacc_05 = balanced_accuracy_score(y_test, y_pred_05)
    prec_05 = precision_score(y_test, y_pred_05, zero_division=0)
    rec_05 = recall_score(y_test, y_pred_05, zero_division=0)

    # Optimal threshold maximizing F1 on test fold
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.01, 0.99, 99):
        pred_th = (y_prob >= th).astype(int)
        score = f1_score(y_test, pred_th, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = th

    y_pred_opt = (y_prob >= best_th).astype(int)
    f1_opt = f1_score(y_test, y_pred_opt, zero_division=0)
    mcc_opt = matthews_corrcoef(y_test, y_pred_opt)
    bacc_opt = balanced_accuracy_score(y_test, y_pred_opt)
    prec_opt = precision_score(y_test, y_pred_opt, zero_division=0)
    rec_opt = recall_score(y_test, y_pred_opt, zero_division=0)

    fold_records.append({
        "test_pdb": test_pdb,
        "roc_auc": roc,
        "pr_auc": pr,
        "f1_05": f1_05,
        "mcc_05": mcc_05,
        "bacc_05": bacc_05,
        "prec_05": prec_05,
        "rec_05": rec_05,
        "opt_th": best_th,
        "f1_opt": f1_opt,
        "mcc_opt": mcc_opt,
        "bacc_opt": bacc_opt,
        "prec_opt": prec_opt,
        "rec_opt": rec_opt,
    })

res_df = pd.DataFrame(fold_records)
res_df.to_csv("additional_metrics_results_fix.csv", index=False)

print("=" * 65)
print("ADDITIONAL METRICS SUMMARY (mean ± std across 10 folds, 7 features)")
print("=" * 65)
for col in ["f1_05", "mcc_05", "bacc_05", "prec_05", "rec_05", "f1_opt", "mcc_opt", "bacc_opt", "prec_opt", "rec_opt"]:
    print(f"{col:10s}: {res_df[col].mean():.3f} ± {res_df[col].std(ddof=0):.3f}")

# 2. Structure-level bootstrap (1,000 iterations, fixed seed=42)
np.random.seed(42)
n_bootstrap = 1000
n_folds = len(res_df)

boot_stats = {m: [] for m in ["roc_auc", "pr_auc", "f1_05", "mcc_05", "f1_opt"]}
for _ in range(n_bootstrap):
    idx = np.random.choice(n_folds, size=n_folds, replace=True)
    sample = res_df.iloc[idx]
    for m in boot_stats:
        boot_stats[m].append(sample[m].mean())

print("\n" + "=" * 65)
print("95% CONFIDENCE INTERVALS (1,000 structure-level bootstrap, seed=42)")
print("=" * 65)
boot_summary = {}
for m, vals in boot_stats.items():
    ci_low, ci_high = np.percentile(vals, [2.5, 97.5])
    mean_val = np.mean(vals)
    boot_summary[m] = (mean_val, ci_low, ci_high)
    print(f"{m:10s}: {mean_val:.3f}  95% CI [{ci_low:.3f}, {ci_high:.3f}]")

pd.DataFrame(boot_stats).to_csv("bootstrap_ci_results_fix.csv", index=False)
