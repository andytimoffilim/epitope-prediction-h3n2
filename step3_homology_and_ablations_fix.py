#!/usr/bin/env python3
"""
Step 3 (FIXED):
1. Homology-aware validation (Leave-One-Cluster-Out at 90% sequence identity threshold) for Comment 1.
2. SMOTE vs class_weight='balanced' comparison on strictly 7 features.
3. Hydrophilicity scale ablation on strictly 7 features for Comment 11.
"""

import warnings
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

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


def run_mlp_rf(X_tr, y_tr, X_te, y_te, use_smote=True):
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    if use_smote:
        smote = SMOTE(random_state=154, k_neighbors=6)
        X_mlp, y_mlp = smote.fit_resample(X_tr_sc, y_tr)
    else:
        pos_idx = np.where(y_tr == 1)[0]
        neg_idx = np.where(y_tr == 0)[0]
        rep_factor = max(1, len(neg_idx) // max(1, len(pos_idx)))
        rng = np.random.RandomState(154)
        pos_resampled = rng.choice(pos_idx, size=len(pos_idx) * rep_factor, replace=True)
        bal_idx = np.concatenate([neg_idx, pos_resampled])
        X_mlp, y_mlp = X_tr_sc[bal_idx], y_tr[bal_idx]

    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        max_iter=500,
        random_state=623,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False,
        alpha=0.001,
    )
    mlp.fit(X_mlp, y_mlp)
    p_mlp = mlp.predict_proba(X_te_sc)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=22,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    p_rf = rf.predict_proba(X_te)[:, 1]

    p_ens = (p_mlp + p_rf) / 2.0
    pred_ens = (p_ens > 0.5).astype(int)
    return (
        roc_auc_score(y_te, p_ens),
        average_precision_score(y_te, p_ens),
        f1_score(y_te, pred_ens, zero_division=0),
    )


# ==============================================================================
# 1. Homology-filtered LOSO (>90% identity homologs excluded from training)
# ==============================================================================
id_df = pd.read_csv("sequence_identity_matrix.csv", index_col=0)
valid_pdbs = [p for p in id_df.index if p in set(groups)]
id_df = id_df.loc[valid_pdbs, valid_pdbs]

logo = LeaveOneGroupOut()
hom_roc, hom_pr, hom_f1 = [], [], []
print("=" * 70)
print("1. HOMOLOGY-FILTERED LOSO (>90% identity homologs excluded from training)")
print("=" * 70)

for train_idx, test_idx in logo.split(X, y, groups):
    test_pdb = str(df.iloc[test_idx]["pdb_id"].iloc[0])
    y_test = y[test_idx]
    if np.sum(y_test) == 0:
        continue

    homologs = [
        p for p in valid_pdbs
        if p != test_pdb and pd.notna(id_df.loc[test_pdb, p]) and float(id_df.loc[test_pdb, p]) > 0.90
    ]
    filtered_train_mask = np.isin(groups[train_idx], homologs, invert=True)
    clean_train_idx = train_idx[filtered_train_mask]

    roc, pr, f1 = run_mlp_rf(X[clean_train_idx], y[clean_train_idx], X[test_idx], y_test, use_smote=True)
    hom_roc.append(roc)
    hom_pr.append(pr)
    hom_f1.append(f1)
    if homologs:
        print(f"Test {test_pdb} (excluded homologs: {homologs}) -> ROC-AUC: {roc:.3f}, PR-AUC: {pr:.3f}, F1: {f1:.3f}")

print("\nHomology-filtered mean ± std (10 folds):")
print(f"ROC-AUC: {np.mean(hom_roc):.3f} ± {np.std(hom_roc):.3f}")
print(f"PR-AUC:  {np.mean(hom_pr):.3f} ± {np.std(hom_pr):.3f}")
print(f"F1:      {np.mean(hom_f1):.3f} ± {np.std(hom_f1):.3f}")

# ==============================================================================
# 2. SMOTE vs Class-Weighting (no synthetic samples) on 7 features
# ==============================================================================
cw_roc, cw_pr, cw_f1 = [], [], []
for train_idx, test_idx in logo.split(X, y, groups):
    if np.sum(y[test_idx]) == 0:
        continue
    roc, pr, f1 = run_mlp_rf(X[train_idx], y[train_idx], X[test_idx], y[test_idx], use_smote=False)
    cw_roc.append(roc)
    cw_pr.append(pr)
    cw_f1.append(f1)

print("\n" + "=" * 70)
print("2. CLASS-WEIGHTED LEARNING (NO SMOTE) ON 7 FEATURES")
print("=" * 70)
print(f"ROC-AUC: {np.mean(cw_roc):.3f} ± {np.std(cw_roc):.3f}")
print(f"PR-AUC:  {np.mean(cw_pr):.3f} ± {np.std(cw_pr):.3f}")
print(f"F1:      {np.mean(cw_f1):.3f} ± {np.std(cw_f1):.3f}")

# ==============================================================================
# 3. Hydrophilicity scale ablation on 7 features (Comment 11)
# ==============================================================================
KD_INV = {
    "ILE": -4.5, "VAL": -4.2, "LEU": -3.8, "PHE": -2.8, "CYS": -2.5,
    "MET": -1.9, "ALA": -1.8, "GLY": 0.4, "THR": 0.7, "SER": 0.8,
    "TRP": 0.9, "TYR": 1.3, "PRO": 1.6, "HIS": 3.2, "GLU": 3.5,
    "GLN": 3.5, "ASP": 3.5, "ASN": 3.5, "LYS": 3.9, "ARG": 4.5,
}
HOPP_WOODS = {
    "ARG": 3.0, "ASP": 3.0, "GLU": 3.0, "LYS": 3.0, "SER": 0.3,
    "ASN": 0.2, "GLN": 0.2, "GLY": 0.0, "PRO": 0.0, "THR": -0.4,
    "ALA": -0.5, "HIS": -0.5, "CYS": -1.0, "MET": -1.3, "VAL": -1.5,
    "ILE": -1.8, "LEU": -1.8, "TYR": -2.3, "PHE": -2.5, "TRP": -3.4,
}
EISENBERG_INV = {
    "ILE": -1.38, "PHE": -1.19, "VAL": -1.08, "LEU": -1.06, "TRP": -0.81,
    "MET": -0.64, "ALA": -0.62, "GLY": -0.48, "CYS": -0.29, "TYR": -0.26,
    "PRO": -0.12, "THR": 0.05, "SER": 0.18, "HIS": 0.40, "GLU": 0.74,
    "ASN": 0.78, "GLN": 0.85, "ASP": 0.90, "LYS": 1.50, "ARG": 2.53,
}
JANIN = {
    "CYS": -0.9, "ILE": -0.7, "VAL": -0.6, "LEU": -0.5, "PHE": -0.5,
    "MET": -0.4, "ALA": -0.3, "GLY": -0.3, "TRP": -0.3, "HIS": 0.1,
    "SER": 0.1, "THR": 0.2, "PRO": 0.3, "TYR": 0.4, "ASN": 0.5,
    "ASP": 0.6, "GLN": 0.7, "GLU": 0.7, "LYS": 1.8, "ARG": 1.4,
}

scales = {
    "Custom hydro_score": df["hydro_score"].values,
    "Kyte-Doolittle (inv)": df["aa"].map(KD_INV).fillna(0.0).values,
    "Hopp-Woods": df["aa"].map(HOPP_WOODS).fillna(0.0).values,
    "Eisenberg (inv)": df["aa"].map(EISENBERG_INV).fillna(0.0).values,
    "Janin": df["aa"].map(JANIN).fillna(0.0).values,
}

hydro_idx = feature_cols.index("hydro_score")
print("\n" + "=" * 70)
print("3. HYDROPHILICITY SCALE ABLATION ON 7 FEATURES (Comment 11)")
print("=" * 70)
ablation_rows = []
for s_name, s_vals in scales.items():
    X_mod = X.copy()
    X_mod[:, hydro_idx] = s_vals
    s_roc, s_pr, s_f1 = [], [], []
    for train_idx, test_idx in logo.split(X_mod, y, groups):
        if np.sum(y[test_idx]) == 0:
            continue
        roc, pr, f1 = run_mlp_rf(X_mod[train_idx], y[train_idx], X_mod[test_idx], y[test_idx], use_smote=True)
        s_roc.append(roc)
        s_pr.append(pr)
        s_f1.append(f1)
    print(f"{s_name:22s} | ROC-AUC: {np.mean(s_roc):.3f} ± {np.std(s_roc):.3f} | PR-AUC: {np.mean(s_pr):.3f} ± {np.std(s_pr):.3f} | F1: {np.mean(s_f1):.3f} ± {np.std(s_f1):.3f}")
    ablation_rows.append({
        "Scale": s_name,
        "ROC-AUC": f"{np.mean(s_roc):.3f} ± {np.std(s_roc):.3f}",
        "PR-AUC": f"{np.mean(s_pr):.3f} ± {np.std(s_pr):.3f}",
        "F1": f"{np.mean(s_f1):.3f} ± {np.std(s_f1):.3f}",
    })

pd.DataFrame(ablation_rows).to_csv("supplementary_table3_hydro_ablation_fix.csv", index=False)
