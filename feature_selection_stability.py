#!/usr/bin/env python3
"""
Analyze stability of feature selection across LOSO folds.
For each fold, train Random Forest on training data only,
compute feature importance, and check which features are selected.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
import warnings
warnings.filterwarnings("ignore")

# ========================
# 1. Load data
# ========================
df = pd.read_csv("h3n2_epitope_dataset.csv")

# All features that were in the initial set before feature selection
base_features = [
    "degree",
    "clustering",
    "avg_neighbor_degree",
    "coreness",
    "surface_score",
    "hydro_score",
    "approx_sasa",
    "conservation"
]
# One-hot for amino acids (20 columns)
aa_oh_cols = [f"aa_oh_{i}" for i in range(20)]
# Region dummies
region_dummies = pd.get_dummies(df["region_label"], prefix="region")
region_cols = region_dummies.columns.tolist()

# Construct full feature matrix
X = pd.concat([df[base_features + aa_oh_cols], region_dummies], axis=1)
y = df["epitope_label"].values
groups = df["pdb_id"].values

# Expected features (the 7 we use in the final model)
expected_features = [
    "degree",
    "clustering",
    "avg_neighbor_degree",
    "coreness",
    "surface_score",
    "hydro_score",
    "approx_sasa"
]

# ========================
# 2. LOSO with feature importance per fold
# ========================
logo = LeaveOneGroupOut()

fold_importances = []
fold_selected_features = []
fold_test_pdbs = []

print("Analyzing feature selection stability across LOSO folds...\n")

for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    test_pdb = df.iloc[test_idx]["pdb_id"].iloc[0]
    if np.sum(y[test_idx]) == 0:
        print(f"Fold {fold+1}: {test_pdb} – no epitopes in test, skipping.")
        continue

    print(f"Fold {fold+1}: test on {test_pdb}")

    X_train = X.iloc[train_idx]
    y_train = y[train_idx]

    # Train Random Forest with class_weight='balanced' (as in original analysis)
    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # Get feature importances
    importances = rf.feature_importances_
    feature_names = X_train.columns

    imp_series = pd.Series(importances, index=feature_names)

    # Features with non-zero importance
    non_zero = imp_series[imp_series > 0].index.tolist()
    print(f"  Non-zero importance: {len(non_zero)} features")

    # Check if expected features are present
    missing = [f for f in expected_features if f not in non_zero]
    if missing:
        print(f"  Missing expected features: {missing}")

    fold_importances.append(imp_series)
    fold_selected_features.append(non_zero)
    fold_test_pdbs.append(test_pdb)

# ========================
# 3. Summarize stability
# ========================
feature_counts = {}
for imp_series in fold_importances:
    for feat in imp_series[imp_series > 0].index:
        feature_counts[feat] = feature_counts.get(feat, 0) + 1

count_df = pd.DataFrame(list(feature_counts.items()), columns=["feature", "count"])
count_df = count_df.sort_values("count", ascending=False)

print("\n" + "="*60)
print("FEATURE SELECTION STABILITY ACROSS FOLDS")
print("="*60)
print(f"Number of folds with epitopes: {len(fold_importances)}")
print("\nFeatures with non-zero importance (sorted by frequency):")
print(count_df.to_string(index=False))

# Check stability of the 7 expected features
print("\nStability of the 7 expected features:")
for feat in expected_features:
    count = sum(1 for selected in fold_selected_features if feat in selected)
    print(f"  {feat}: present in {count}/{len(fold_selected_features)} folds")

# Check if all expected features are selected in all folds
all_selected = all(
    all(feat in selected for selected in fold_selected_features)
    for feat in expected_features
)
if all_selected:
    print("\n✓ All 7 expected features are selected in every fold.")
else:
    print("\n⚠ Some expected features are missing in some folds.")

# Additional features selected in all folds
all_features = set.intersection(*[set(selected) for selected in fold_selected_features])
extra_features = all_features - set(expected_features)
if extra_features:
    print(f"\nAdditional features selected in all folds: {extra_features}")
else:
    print("\nNo additional features selected in all folds.")

# Save results
selected_df = pd.DataFrame({
    "fold": range(1, len(fold_test_pdbs)+1),
    "test_pdb": fold_test_pdbs,
    "selected_features": [", ".join(selected) for selected in fold_selected_features]
})
selected_df.to_csv("feature_selection_per_fold.csv", index=False)

count_df.to_csv("feature_selection_counts.csv", index=False)

print("\nDetailed results saved to feature_selection_per_fold.csv and feature_selection_counts.csv")