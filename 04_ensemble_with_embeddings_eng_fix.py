#!/usr/bin/env python3
"""
Step 4 (FIXED): Extended ensemble model (MLP, RF, XGBoost, LightGBM, CatBoost) with ESM-2 embeddings.
Fixes:
1. Uses strictly the 7 informative local features (region_dummies removed).
2. Fits PCA strictly inside each LOSO training fold on unique structure embeddings to prevent data leakage.
"""

from pathlib import Path
import pickle
import warnings
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ========================
# 1. Load data (strictly 7 features)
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

X_local = df[feature_cols].values
y = df["epitope_label"].values
groups = df["pdb_id"].values

# ========================
# 2. Load ESM-2 embeddings
# ========================
EMB_FILE = "new_ha_embeddings_enhanced.pkl"
emb_dict = None
if Path(EMB_FILE).exists():
    with open(EMB_FILE, "rb") as f:
        emb_dict = pickle.load(f)
    dummy_dim = list(emb_dict.values())[0].shape[0]
    print(f"Loaded ESM-2 embeddings (dimension: {dummy_dim})")
else:
    print(f"File {EMB_FILE} not found. Experiments with embeddings will be skipped.")

# ========================
# 3. Experiment configurations
# ========================
experiments = [{"name": "no_emb", "n_components": None}]
if emb_dict is not None:
    experiments.extend([
        {"name": "emb_1", "n_components": 1},
        {"name": "emb_2", "n_components": 2},
        {"name": "emb_4", "n_components": 4},
        {"name": "emb_8", "n_components": 8},
        {"name": "emb_16", "n_components": 16},
    ])

# ========================
# 4. Initialize boosters
# ========================
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CAT_AVAILABLE = True
except ImportError:
    CAT_AVAILABLE = False

all_results = {}

for exp in experiments:
    print(f"\n\n{'='*60}")
    print(f"Experiment: {exp['name']}")
    print("=" * 60)

    logo = LeaveOneGroupOut()
    f1_scores, roc_auc_scores, pr_auc_scores = [], [], []
    results_per_fold = []

    for fold, (train_idx, test_idx) in enumerate(logo.split(X_local, y, groups)):
        test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
        print(f"\n--- Fold {fold+1}: test on {test_pdb} ---")

        y_train, y_test = y[train_idx], y[test_idx]
        if np.sum(y_test) == 0:
            print("   No epitopes in test, skipping.")
            continue

        X_train_local, X_test_local = X_local[train_idx], X_local[test_idx]

        # Fit PCA strictly inside the training fold on unique structure embeddings
        if exp["n_components"] is None:
            X_train = X_train_local.copy()
            X_test = X_test_local.copy()
        else:
            train_pdbs = df.iloc[train_idx]["pdb_id"].unique()
            train_unique_embs = np.array([
                emb_dict.get(pid, np.zeros(dummy_dim)) for pid in train_pdbs
            ])

            max_comp = min(exp["n_components"], train_unique_embs.shape[0])
            pca = PCA(n_components=max_comp, random_state=42)
            pca.fit(train_unique_embs)

            train_emb_matrix = np.array([
                emb_dict.get(pid, np.zeros(dummy_dim)) for pid in df.iloc[train_idx]["pdb_id"]
            ])
            test_emb_matrix = np.array([
                emb_dict.get(pid, np.zeros(dummy_dim)) for pid in df.iloc[test_idx]["pdb_id"]
            ])

            X_train = np.hstack([X_train_local, pca.transform(train_emb_matrix)])
            X_test = np.hstack([X_test_local, pca.transform(test_emb_matrix)])

        # Normalization (for MLP)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # SMOTE for MLP
        smote = SMOTE(random_state=14, k_neighbors=6)
        X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

        # --- MLP ---
        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            alpha=0.001,
            max_iter=500,
            random_state=23,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=False,
        )
        mlp.fit(X_train_res, y_train_res)
        y_prob_mlp = mlp.predict_proba(X_test_scaled)[:, 1]

        # --- Random Forest ---
        rf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=442,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        y_prob_rf = rf.predict_proba(X_test)[:, 1]

        prob_list = [y_prob_mlp, y_prob_rf]

        # --- XGBoost ---
        if XGB_AVAILABLE:
            neg_count = np.sum(y_train == 0)
            pos_count = np.sum(y_train == 1)
            scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
            xgb_model = xgb.XGBClassifier(
                n_estimators=100,
                scale_pos_weight=scale_pos_weight,
                random_state=242,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
            )
            xgb_model.fit(X_train, y_train)
            prob_list.append(xgb_model.predict_proba(X_test)[:, 1])

        # --- LightGBM ---
        if LGBM_AVAILABLE:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=242,
                verbose=-1,
            )
            lgb_model.fit(X_train, y_train)
            prob_list.append(lgb_model.predict_proba(X_test)[:, 1])

        # --- CatBoost ---
        if CAT_AVAILABLE:
            neg_count = np.sum(y_train == 0)
            pos_count = np.sum(y_train == 1)
            class_weights = [1.0, neg_count / pos_count] if pos_count > 0 else [1.0, 1.0]
            cat_model = CatBoostClassifier(
                iterations=100,
                class_weights=class_weights,
                random_seed=342,
                verbose=0,
                allow_writing_files=False,
            )
            cat_model.fit(X_train, y_train)
            prob_list.append(cat_model.predict_proba(X_test)[:, 1])

        # Ensemble average
        y_prob_ensemble = np.mean(prob_list, axis=0)
        y_pred_ensemble = (y_prob_ensemble > 0.5).astype(int)

        roc_auc = roc_auc_score(y_test, y_prob_ensemble)
        pr_auc = average_precision_score(y_test, y_prob_ensemble)
        f1 = f1_score(y_test, y_pred_ensemble)

        f1_scores.append(f1)
        roc_auc_scores.append(roc_auc)
        pr_auc_scores.append(pr_auc)

        print(f"   ROC-AUC: {roc_auc:.3f}, PR-AUC: {pr_auc:.3f}, F1: {f1:.3f}")

        results_per_fold.append({
            "test_pdb": test_pdb,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "f1": f1,
        })

    fold_df = pd.DataFrame(results_per_fold)
    fold_df.to_csv(f"results_{exp['name']}_folds_fix.csv", index=False)

    mean_roc = np.mean(roc_auc_scores) if roc_auc_scores else np.nan
    std_roc = np.std(roc_auc_scores) if roc_auc_scores else np.nan
    mean_pr = np.mean(pr_auc_scores) if pr_auc_scores else np.nan
    std_pr = np.std(pr_auc_scores) if pr_auc_scores else np.nan
    mean_f1 = np.mean(f1_scores) if f1_scores else np.nan
    std_f1 = np.std(f1_scores) if f1_scores else np.nan

    all_results[exp["name"]] = {
        "ROC-AUC_mean": mean_roc,
        "ROC-AUC_std": std_roc,
        "PR-AUC_mean": mean_pr,
        "PR-AUC_std": std_pr,
        "F1_mean": mean_f1,
        "F1_std": std_f1,
    }

    print(f"\n>>> Results for {exp['name']}:")
    print(f"   ROC-AUC: {mean_roc:.3f} ± {std_roc:.3f}")
    print(f"   PR-AUC:  {mean_pr:.3f} ± {std_pr:.3f}")
    print(f"   F1:      {mean_f1:.3f} ± {std_f1:.3f}")

# ========================
# 6. Summary table
# ========================
summary_df = pd.DataFrame(all_results).T.round(3)
print("\n\n" + "=" * 60)
print("SUMMARY TABLE (FIXED)")
print("=" * 60)
print(summary_df)
summary_df.to_csv("experiment_summary_fix.csv")
print("\nSummary table saved to experiment_summary_fix.csv")
