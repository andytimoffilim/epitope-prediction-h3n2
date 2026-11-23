#!/usr/bin/env python3
import os, warnings
import numpy as np, pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

df_file = "h3n2_epitope_dataset_with_real_sasa.csv" if os.path.exists("h3n2_epitope_dataset_with_real_sasa.csv") else "h3n2_epitope_dataset.csv"
df = pd.read_csv(df_file)

feature_cols = ["degree", "clustering", "avg_neighbor_degree", "coreness", "surface_score", "hydro_score", "approx_sasa"]
X = df[feature_cols].values
y = df["epitope_label"].values
groups = df["pdb_id"].values
logo = LeaveOneGroupOut()

def eval_loso(X_mat):
    rocs, prs, f1s, per_pdb = [], [], [], {}
    for tr, te in logo.split(X_mat, y, groups):
        if np.sum(y[te]) == 0:
            continue
        pdb = str(df.iloc[te]["pdb_id"].iloc[0])
        sc = StandardScaler()
        X_tr_s, X_te_s = sc.fit_transform(X_mat[tr]), sc.transform(X_mat[te])
        X_res, y_res = SMOTE(random_state=154, k_neighbors=6).fit_resample(X_tr_s, y[tr])
        mlp = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500, random_state=623, early_stopping=True, validation_fraction=0.1, alpha=0.001)
        mlp.fit(X_res, y_res)
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=22, n_jobs=-1)
        rf.fit(X_mat[tr], y[tr])
        p = (mlp.predict_proba(X_te_s)[:, 1] + rf.predict_proba(X_mat[te])[:, 1]) / 2.0
        roc, pr, f1 = roc_auc_score(y[te], p), average_precision_score(y[te], p), f1_score(y[te], (p > 0.5).astype(int), zero_division=0)
        rocs.append(roc); prs.append(pr); f1s.append(f1)
        per_pdb[pdb] = (roc, pr, f1)
    return np.mean(rocs), np.std(rocs), np.mean(prs), np.std(prs), np.mean(f1s), np.std(f1s), per_pdb

r_m, r_s, p_m, p_s, f_m, f_s, per_pdb = eval_loso(X)
print(f"approx_sasa -> ROC-AUC: {r_m:.3f} ± {r_s:.3f}, PR-AUC: {p_m:.3f} ± {p_s:.3f}, F1: {f_m:.3f} ± {f_s:.3f}")

pre2010 = ["1TI8", "2IBX", "3HMX"]
post2010 = [k for k in per_pdb if k not in pre2010]
print(f"Pre-2010 (n={len(pre2010)})  -> ROC-AUC: {np.mean([per_pdb[k][0] for k in pre2010]):.3f}, PR-AUC: {np.mean([per_pdb[k][1] for k in pre2010]):.3f}")
print(f"Post-2010 (n={len(post2010)}) -> ROC-AUC: {np.mean([per_pdb[k][0] for k in post2010]):.3f}, PR-AUC: {np.mean([per_pdb[k][1] for k in post2010]):.3f}")

real_col = [c for c in df.columns if "real_sasa" in c or "freesasa" in c]
if real_col:
    X_real = X.copy()
    X_real[:, feature_cols.index("approx_sasa")] = df[real_col[0]].values
    rr_m, rr_s, rp_m, rp_s, rf_m, rf_s, _ = eval_loso(X_real)
    print(f"real_sasa   -> ROC-AUC: {rr_m:.3f} ± {rr_s:.3f}, PR-AUC: {rp_m:.3f} ± {rp_s:.3f}, F1: {rf_m:.3f} ± {rf_s:.3f}")
else:
    print("Column real_sasa not found in CSV.")
