#!/usr/bin/env python3
"""
Final script to compare approx_sasa vs real SASA.
Computes real SASA using Biopython if not already present in the dataset,
then runs LOSO comparison and outputs results.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from Bio.PDB import PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa
import warnings
warnings.filterwarnings("ignore")

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from imblearn.over_sampling import SMOTE

print("="*60)
print("COMPARING approx_sasa vs REAL SASA")
print("="*60)

# ========================
# 1. Load dataset and compute real SASA if needed
# ========================
df = pd.read_csv("h3n2_epitope_dataset.csv")

if "real_sasa" not in df.columns:
    print("\nreal_sasa not found. Computing using Biopython (Shrake-Rupley)...")
    parser = PDBParser(QUIET=True)
    sr = ShrakeRupley()
    pdb_chains = df.groupby(["pdb_id", "chain"]).size().reset_index()[["pdb_id", "chain"]]
    real_sasa_dict = {}

    for _, row in pdb_chains.iterrows():
        pdb_id = row["pdb_id"]
        chain_id = row["chain"]
        # Special handling for 6WXY: dataset uses chain B
        if pdb_id == "6WXY":
            chain_id = "B"
        pdb_file = f"{pdb_id}.pdb"
        if not Path(pdb_file).exists():
            print(f"  Warning: {pdb_file} not found, skipping {pdb_id}.")
            continue
        try:
            structure = parser.get_structure(pdb_id, pdb_file)
            model = structure[0]
            if chain_id not in model:
                print(f"  Chain {chain_id} not found in {pdb_id}, skipping.")
                continue
            chain = model[chain_id]
            sr.compute(chain, level="R")
            for residue in chain:
                if is_aa(residue):
                    res_id = residue.id[1]
                    sasa = residue.sasa if hasattr(residue, 'sasa') else np.nan
                    if not np.isnan(sasa):
                        real_sasa_dict[(pdb_id, chain_id, res_id)] = sasa
            print(f"  Computed SASA for {pdb_id} chain {chain_id}")
        except Exception as e:
            print(f"  Error processing {pdb_id}: {e}")


    def get_real_sasa(row):
        pdb_id = row["pdb_id"]
        chain_id = row["chain"]
        # Match special handling for 6WXY (dataset stores chain A, but SASA was computed on chain B)
        if pdb_id == "6WXY":
            chain_id = "B"
        key = (pdb_id, chain_id, row["res_id"])
        return real_sasa_dict.get(key, np.nan)

    df["real_sasa"] = df.apply(get_real_sasa, axis=1)
    missing = df["real_sasa"].isna().sum()
    if missing > 0:
        print(f"  Warning: {missing} residues have no real SASA. Filling with approx_sasa.")
        df["real_sasa"] = df["real_sasa"].fillna(df["approx_sasa"])
    df.to_csv("h3n2_epitope_dataset_with_real_sasa.csv", index=False)
    print("  Saved dataset with real SASA to h3n2_epitope_dataset_with_real_sasa.csv")
else:
    print("\nreal_sasa already present in dataset.")

# ========================
# 2. Prepare features
# ========================
feature_cols = [
    "degree",
    "clustering",
    "avg_neighbor_degree",
    "coreness",
    "surface_score",
    "hydro_score",
    "approx_sasa",
]
feature_cols_real = [
    "degree",
    "clustering",
    "avg_neighbor_degree",
    "coreness",
    "surface_score",
    "hydro_score",
    "real_sasa",
]

region_dummies = pd.get_dummies(df["region_label"], prefix="region")
X_baseline = pd.concat([df[feature_cols], region_dummies], axis=1).values
X_real = pd.concat([df[feature_cols_real], region_dummies], axis=1).values
y = df["epitope_label"].values
groups = df["pdb_id"].values

# ========================
# 3. LOSO cross-validation
# ========================
logo = LeaveOneGroupOut()
results_baseline = {"roc_auc": [], "pr_auc": [], "f1": []}
results_real = {"roc_auc": [], "pr_auc": [], "f1": []}

print("\nStarting LOSO comparison: approx_sasa vs real SASA...\n")

for fold, (train_idx, test_idx) in enumerate(logo.split(X_baseline, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    if np.sum(y[test_idx]) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    # -------- Baseline (approx_sasa) --------
    X_train_b = X_baseline[train_idx]
    X_test_b = X_baseline[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    scaler = StandardScaler()
    X_train_scaled_b = scaler.fit_transform(X_train_b)
    X_test_scaled_b = scaler.transform(X_test_b)

    smote = SMOTE(random_state=154, k_neighbors=6)
    X_train_res_b, y_train_res = smote.fit_resample(X_train_scaled_b, y_train)

    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        max_iter=500,
        random_state=623,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False,
        alpha=0.001
    )
    mlp.fit(X_train_res_b, y_train_res)
    y_prob_mlp_b = mlp.predict_proba(X_test_scaled_b)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=22,
        n_jobs=-1
    )
    rf.fit(X_train_b, y_train)
    y_prob_rf_b = rf.predict_proba(X_test_b)[:, 1]

    y_prob_ens_b = (y_prob_mlp_b + y_prob_rf_b) / 2
    y_pred_b = (y_prob_ens_b > 0.5).astype(int)

    roc_b = roc_auc_score(y_test, y_prob_ens_b)
    pr_b = average_precision_score(y_test, y_prob_ens_b)
    f1_b = f1_score(y_test, y_pred_b)
    results_baseline["roc_auc"].append(roc_b)
    results_baseline["pr_auc"].append(pr_b)
    results_baseline["f1"].append(f1_b)

    # -------- Real SASA variant --------
    X_train_r = X_real[train_idx]
    X_test_r = X_real[test_idx]

    scaler_r = StandardScaler()
    X_train_scaled_r = scaler_r.fit_transform(X_train_r)
    X_test_scaled_r = scaler_r.transform(X_test_r)

    smote_r = SMOTE(random_state=154, k_neighbors=6)
    X_train_res_r, y_train_res_r = smote_r.fit_resample(X_train_scaled_r, y_train)

    mlp_r = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        max_iter=500,
        random_state=623,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False,
        alpha=0.001
    )
    mlp_r.fit(X_train_res_r, y_train_res_r)
    y_prob_mlp_r = mlp_r.predict_proba(X_test_scaled_r)[:, 1]

    rf_r = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=22,
        n_jobs=-1
    )
    rf_r.fit(X_train_r, y_train)
    y_prob_rf_r = rf_r.predict_proba(X_test_r)[:, 1]

    y_prob_ens_r = (y_prob_mlp_r + y_prob_rf_r) / 2
    y_pred_r = (y_prob_ens_r > 0.5).astype(int)

    roc_r = roc_auc_score(y_test, y_prob_ens_r)
    pr_r = average_precision_score(y_test, y_prob_ens_r)
    f1_r = f1_score(y_test, y_pred_r)

    results_real["roc_auc"].append(roc_r)
    results_real["pr_auc"].append(pr_r)
    results_real["f1"].append(f1_r)

    print(f"  approx_sasa: ROC={roc_b:.3f}, PR={pr_b:.3f}, F1={f1_b:.3f}")
    print(f"  real SASA:   ROC={roc_r:.3f}, PR={pr_r:.3f}, F1={f1_r:.3f}")

# ========================
# 4. Summary
# ========================
print("\n" + "="*60)
print("COMPARISON: approx_sasa vs real SASA")
print("="*60)
print(f"Number of folds with epitopes: {len(results_baseline['roc_auc'])}")

for name, res in [("approx_sasa", results_baseline), ("real SASA", results_real)]:
    print(f"\n{name}:")
    print(f"  ROC-AUC: {np.mean(res['roc_auc']):.3f} ± {np.std(res['roc_auc']):.3f}")
    print(f"  PR-AUC:  {np.mean(res['pr_auc']):.3f} ± {np.std(res['pr_auc']):.3f}")
    print(f"  F1:      {np.mean(res['f1']):.3f} ± {np.std(res['f1']):.3f}")

pd.DataFrame({
    "fold": range(1, len(results_baseline['roc_auc'])+1),
    "approx_roc": results_baseline['roc_auc'],
    "approx_pr": results_baseline['pr_auc'],
    "approx_f1": results_baseline['f1'],
    "real_roc": results_real['roc_auc'],
    "real_pr": results_real['pr_auc'],
    "real_f1": results_real['f1'],
}).to_csv("real_sasa_comparison_results_final.csv", index=False)

print("\nDetailed results saved to real_sasa_comparison_results_final.csv")
print("\n" + "="*60)
print("DONE.")