#!/usr/bin/env python3
"""
Ablation experiment: compare hydro_score with alternative hydrophilicity scales.
"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings("ignore")

# ========================
# 1. Define hydrophilicity scales
# ========================
# Values for standard amino acids (one-letter code)
aa_list = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
           'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

# Our custom hydro_score (from Table 1)
custom_hydro = {
    'K': 4.0, 'R': 3.8, 'D': 3.5, 'E': 3.5, 'N': 2.8,
    'Q': 2.6, 'P': 2.0, 'S': 1.8, 'T': 1.6, 'G': 1.0,
    'H': 0.5, 'Y': 0.2, 'C': 0.1, 'A': 0.0, 'V': -0.5,
    'M': -1.0, 'I': -1.2, 'L': -1.5, 'F': -2.0, 'W': -2.5
}

# Kyte-Doolittle hydrophobicity (higher = more hydrophobic)
# We'll invert it for consistency (higher = more hydrophilic)
kd_original = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}
# Invert to get hydrophilicity (more negative = more hydrophobic -> invert)
kd_hydrophilicity = {aa: -kd_original[aa] for aa in aa_list}

# Hopp-Woods hydrophilicity (original scale, higher = more hydrophilic)
hw = {
    'A': -0.5, 'R': 3.0, 'N': 0.2, 'D': 3.0, 'C': -1.0,
    'Q': 0.2, 'E': 3.0, 'G': 0.0, 'H': -0.5, 'I': -1.8,
    'L': -1.8, 'K': 3.0, 'M': -1.3, 'F': -2.5, 'P': 0.0,
    'S': 0.3, 'T': -0.4, 'W': -3.4, 'Y': -2.3, 'V': -1.5
}

# Eisenberg hydrophobicity (inverted to hydrophilicity)
eisenberg_orig = {
    'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29,
    'Q': -0.85, 'E': -0.74, 'G': 0.48, 'H': -0.40, 'I': 0.73,
    'L': 0.53, 'K': -1.10, 'M': 0.26, 'F': 0.61, 'P': -0.07,
    'S': -0.18, 'T': -0.05, 'W': 0.37, 'Y': 0.02, 'V': 0.54
}
eisenberg = {aa: -eisenberg_orig[aa] for aa in aa_list}

# Janin hydrophilicity
janin = {
    'A': 0.7, 'R': 3.0, 'N': 1.6, 'D': 2.8, 'C': 0.5,
    'Q': 1.6, 'E': 2.8, 'G': 0.5, 'H': 1.4, 'I': 0.5,
    'L': 0.5, 'K': 2.8, 'M': 0.4, 'F': 0.5, 'P': 1.4,
    'S': 1.3, 'T': 1.0, 'W': 0.3, 'Y': 0.6, 'V': 0.5
}

scales = {
    "custom": custom_hydro,
    "Kyte-Doolittle (inv)": kd_hydrophilicity,
    "Hopp-Woods": hw,
    "Eisenberg (inv)": eisenberg,
    "Janin": janin
}

# ========================
# 2. Load dataset
# ========================
df = pd.read_csv("h3n2_epitope_dataset.csv")

# Mapping three-letter to one-letter amino acid codes
AA3_TO_1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}

# Map amino acid three-letter codes to one-letter for scoring
# The dataset has 'aa' column with one-letter codes
# We'll need to add hydrophilicity scores based on 'aa'

# ========================
# 3. Prepare features for each scale
# ========================
base_features = [
    "degree",
    "clustering",
    "avg_neighbor_degree",
    "coreness",
    "surface_score",
    "approx_sasa"
]
region_dummies = pd.get_dummies(df["region_label"], prefix="region")

results = {}

for scale_name, scale_dict in scales.items():
    print(f"\nEvaluating scale: {scale_name}")

    # Add hydrophilicity column
    df_scale = df.copy()

    df_scale["aa_1letter"] = df_scale["aa"].map(AA3_TO_1)
    df_scale["hydro_score_temp"] = df_scale["aa_1letter"].map(scale_dict)

    # Fill missing with 0 (e.g., for rare amino acids)
    df_scale["hydro_score_temp"] = df_scale["hydro_score_temp"].fillna(0)

    print(f"  Mean = {df_scale['hydro_score_temp'].mean():.4f}, "
          f"std = {df_scale['hydro_score_temp'].std():.4f}, "
          f"min = {df_scale['hydro_score_temp'].min():.4f}, "
          f"max = {df_scale['hydro_score_temp'].max():.4f}")

    # Feature matrix
    feature_cols = base_features + ["hydro_score_temp"]
    X = pd.concat([df_scale[feature_cols], region_dummies], axis=1).values
    y = df_scale["epitope_label"].values
    groups = df_scale["pdb_id"].values

    # LOSO
    logo = LeaveOneGroupOut()
    pr_scores = []
    f1_scores = []
    fold_count = 0

    for train_idx, test_idx in logo.split(X, y, groups):
        test_pdb = df_scale.iloc[test_idx]["pdb_id"].iloc[0]
        if np.sum(y[test_idx]) == 0:
            continue
        fold_count += 1

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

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
        rf.fit(X_train, y_train)
        y_prob_rf = rf.predict_proba(X_test)[:, 1]

        y_prob = (y_prob_mlp + y_prob_rf) / 2
        y_pred = (y_prob > 0.5).astype(int)

        pr = average_precision_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)

        pr_scores.append(pr)
        f1_scores.append(f1)

    results[scale_name] = {
        "PR-AUC": np.mean(pr_scores),
        "F1": np.mean(f1_scores),
        "PR-AUC_std": np.std(pr_scores),
        "F1_std": np.std(f1_scores),
        "n_folds": fold_count
    }
    print(f"  PR-AUC: {np.mean(pr_scores):.3f} ± {np.std(pr_scores):.3f}")
    print(f"  F1:     {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")

# ========================
# 4. Summary table
# ========================
print("\n" + "=" * 60)
print("ABLATION: HYDROPHILICITY SCALES")
print("=" * 60)
summary_df = pd.DataFrame(results).T
print(summary_df.round(3))
summary_df.to_csv("hydro_score_ablation_results.csv")
print("\nResults saved to hydro_score_ablation_results.csv")