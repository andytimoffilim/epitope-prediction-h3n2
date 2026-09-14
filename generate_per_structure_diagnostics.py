#!/usr/bin/env python3
"""
Generate per-structure diagnostics for Supplementary Table 2.
Combines per-fold metrics from experiments with PDB metadata.
Computes correlations and temporal holdout analysis.
"""

import pandas as pd
import numpy as np
import requests
import json
import time
from scipy.stats import spearmanr

# ========================
# 1. Load data
# ========================
df = pd.read_csv("h3n2_epitope_dataset.csv")

# Load per-fold metrics from SMOTE vs class_weight experiment
# (we'll use the SMOTE results as baseline)
smote_results = pd.read_csv("smote_vs_classweight_results.csv")

# Load per-fold simple baselines (optional)
baselines = pd.read_csv("simple_baselines_results.csv")

# Load threshold calibration results (optional)
threshold_results = pd.read_csv("threshold_calibration_results.csv")

# ========================
# 2. Compute per-structure epitope prevalence
# ========================
prevalence = df.groupby("pdb_id")["epitope_label"].agg(["sum", "count"])
prevalence.columns = ["n_epitopes", "total_residues"]
prevalence["prevalence"] = prevalence["n_epitopes"] / prevalence["total_residues"]

# ========================
# 3. Fetch PDB metadata (year, resolution)
# ========================
def fetch_pdb_metadata(pdb_id):
    """Fetch deposition year and resolution from RCSB PDB API."""
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.lower()}"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            year = int(data.get("rcsb_accession_info", {}).get("deposit_date", "1970-01-01")[:4])
            resolution = data.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0]
            return year, resolution
        else:
            return None, None
    except:
        return None, None

# Fetch metadata for all PDBs in the dataset
pdb_list = prevalence.index.tolist()
metadata = {}
print("Fetching PDB metadata from RCSB...")
for pdb in pdb_list:
    year, resolution = fetch_pdb_metadata(pdb)
    metadata[pdb] = {"year": year, "resolution": resolution}
    print(f"  {pdb}: year={year}, resolution={resolution}")
    time.sleep(0.5)  # avoid rate limiting

# Add metadata to prevalence DataFrame
prevalence["year"] = [metadata[pdb]["year"] for pdb in prevalence.index]
prevalence["resolution"] = [metadata[pdb]["resolution"] for pdb in prevalence.index]

# ========================
# 4. Merge with per-fold metrics (SMOTE results)
# ========================
# We have 10 folds; each fold corresponds to a test PDB.
# Fold order in smote_vs_classweight_results.csv: 1TI8, 2IBX, 2YPG, 3HMX, 3ZNZ, 4FNK, 5FTG, 5HMB, 6WXY, 6XPO
# We'll extract the SMOTE metrics from that file (columns: smote_roc, smote_pr, smote_f1)
# If the file doesn't have these columns, we'll use the ones from the results summary.
# But we have the per-fold results from the run, which we can reconstruct.

# For reproducibility, we'll manually create the per-fold DataFrame from the known results.
# (Alternatively, we could modify the previous script to save per-fold metrics in a structured way.)
# Since we have the summary from the run, we'll use that.

# Load per-fold metrics from the actual SMOTE baseline run
smote_df = pd.read_csv("smote_vs_classweight_results.csv")
# Fold order in smote_vs_classweight_results.csv: 1TI8, 2IBX, 2YPG, 3HMX, 3ZNZ, 4FNK, 5FTG, 5HMB, 6WXY, 6XPO
smote_fold_order = ["1TI8", "2IBX", "2YPG", "3HMX", "3ZNZ", "4FNK", "5FTG", "5HMB", "6WXY", "6XPO"]
per_fold = pd.DataFrame({
    "pdb_id": smote_fold_order,
    "roc_auc": smote_df["smote_roc"].values,
    "pr_auc":  smote_df["smote_pr"].values,
    "f1":      smote_df["smote_f1"].values,
})
print("Loaded per-fold metrics from smote_vs_classweight_results.csv:")
print(per_fold.to_string(index=False))

# Merge with prevalence and metadata
merged = per_fold.merge(prevalence, on="pdb_id")

# ========================
# 5. Compute correlations
# ========================
metrics = ["roc_auc", "pr_auc", "f1"]
features = ["resolution", "year", "prevalence"]
correlations = {}
for m in metrics:
    for f in features:
        # Drop rows with missing values
        valid = merged[[m, f]].dropna()
        if len(valid) > 2:
            corr, pval = spearmanr(valid[m], valid[f])
            correlations[f"{m}_vs_{f}"] = {"correlation": corr, "p_value": pval}
        else:
            correlations[f"{m}_vs_{f}"] = {"correlation": np.nan, "p_value": np.nan}

print("\nSpearman correlations:")
for key, val in correlations.items():
    print(f"  {key}: r={val['correlation']:.3f}, p={val['p_value']:.3f}")

# ========================
# 6. Temporal holdout (pre-2010 vs post-2010)
# ========================
# Use 2010 as cutoff
merged["period"] = merged["year"].apply(lambda x: "pre-2010" if x < 2010 else "post-2010")
temporal_summary = merged.groupby("period")[metrics].agg(["mean", "std"]).round(3)
print("\nTemporal holdout summary:")
print(temporal_summary)

# ========================
# 7. Prepare Supplementary Table 2
# ========================
# Select columns for the table
table_cols = [
    "pdb_id", "year", "resolution", "roc_auc", "pr_auc", "f1",
    "prevalence", "n_epitopes", "total_residues"
]
supp_table = merged[table_cols].copy()
supp_table["resolution"] = supp_table["resolution"].round(2)
supp_table["prevalence"] = (supp_table["prevalence"] * 100).round(1)  # as percentage

# Sort by year
supp_table = supp_table.sort_values("year")

# Save
supp_table.to_csv("supplementary_table2_per_structure_metrics.csv", index=False)
print("\nSupplementary Table 2 saved to supplementary_table2_per_structure_metrics.csv")
print(supp_table)

# ========================
# 8. Optional: include optimal F1 from threshold experiment
# ========================
# If threshold_calibration_results.csv exists, add optimal F1 and calibrated F1
try:
    thresh = pd.read_csv("threshold_calibration_results.csv")
    # We need to map folds to PDBs (same order)
    thresh["pdb_id"] = ["1TI8", "2IBX", "2YPG", "3HMX", "3ZNZ", "4FNK", "5FTG", "5HMB", "6WXY", "6XPO"]
    merged = merged.merge(thresh[["pdb_id", "f1_opt_raw", "f1_opt_cal", "f1_05_cal"]], on="pdb_id", how="left")
    # Add to table
    supp_table = supp_table.merge(thresh[["pdb_id", "f1_opt_raw", "f1_opt_cal", "f1_05_cal"]], on="pdb_id", how="left")
    supp_table.to_csv("supplementary_table2_per_structure_metrics_with_threshold.csv", index=False)
    print("\nExtended table with threshold analysis saved.")
except:
    print("\nThreshold calibration results not found, skipping.")

print("\nDone.")