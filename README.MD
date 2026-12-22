# Epitope Prediction for H3N2 Hemagglutinin

This repository contains the official code and supplementary analysis scripts for the article **"Prediction of Conformational Epitopes of H3N2 Hemagglutinin Based on Interpretable Structural Features"** (Timofeev et al., *PeerJ Computer Science*, 2026).

https://doi.org/10.5281/zenodo.22894033

## Overview

The pipeline predicts conformational B-cell epitopes on the hemagglutinin (HA) protein of the influenza A (H3N2) virus. It constructs residue interaction networks (RINs) from 3D PDB structures, extracts **7 interpretable structural and physicochemical features**, and trains ensemble classifiers:

- **Baseline ensemble** – Multilayer Perceptron (MLP) + Random Forest (RF) trained strictly on the 7 local interpretable features (`ROC-AUC = 0.741 ± 0.190`, `PR-AUC = 0.233 ± 0.201`, `F1 = 0.229 ± 0.236` at threshold 0.5; `F1 = 0.314 ± 0.209` at optimal threshold).
- **Extended ensemble** – MLP + RF + XGBoost + LightGBM + CatBoost, evaluated without embeddings (`no_emb`: `ROC-AUC = 0.769 ± 0.189`, `PR-AUC = 0.268 ± 0.240`, `F1 = 0.255 ± 0.231`) and with global ESM-2 sequence embeddings reduced via within-fold PCA (`emb_1`: `ROC-AUC = 0.786 ± 0.191`, `PR-AUC = 0.322 ± 0.275`, `F1 = 0.186 ± 0.272`).

All experiments are validated with **Leave-One-Structure-Out (LOSO) cross-validation** across 14 H3N2 structures (10 with experimentally validated epitopes and 4 negative examples), spanning 20 years of structural data (2004–2024), as well as a **homology-filtered LOSO sensitivity check** (>90% sequence identity homologs excluded from training).

## Dataset Information

The pipeline generates a tabular dataset `h3n2_epitope_dataset.csv` containing **4,685 amino acid residues** (after filtering incomplete entries):

| Column | Description | Used in Final 7-Feature Model |
|--------|-------------|-------------------------------|
| `pdb_id` | PDB identifier of the structure | Grouping variable (LOSO) |
| `chain` | Chain identifier (`B` for 6WXY, `A` for all others) | Metadata |
| `res_id` | Residue number in the PDB file | Metadata |
| `aa` | Amino acid type (three-letter PDB code) | Metadata |
| `epitope_label` | Binary target label (`1` = epitope, `0` = non-epitope) | Target |
| `degree` | Node degree in the Cα–Cα (< 8 Å) RIN graph | **Yes (Feature 1)** |
| `clustering` | Local clustering coefficient | **Yes (Feature 2)** |
| `avg_neighbor_degree` | Average degree of neighboring nodes | **Yes (Feature 3)** |
| `coreness` | k-core network embeddedness depth | **Yes (Feature 4)** |
| `surface_score` | Calibrated empirical surface exposure (`max(0, 1.5 - degree/6.5)`) | **Yes (Feature 5)** |
| `approx_sasa` | Calibrated approximate solvent accessibility (`1 - min(degree/12, 1)`) | **Yes (Feature 6)** |
| `hydro_score` | Empirical hydrophilicity score (Table 1 in the manuscript) | **Yes (Feature 7)** |
| `conservation` | Evolutionary conservation score | Excluded (zero importance) |
| `region_label` | Canonical antigenic region annotation | Excluded (redundant with structure) |
| `aa_oh_*` | One-hot encoding of amino acids (20 columns) | Excluded (zero importance) |

## Repository Structure

### 1. Primary Pipeline Scripts (Current / Revised Version)

| File | Description |
|------|-------------|
| `01_generate_dataset_eng.py` | Downloads PDB structures, builds RIN graphs, computes features, and generates `h3n2_epitope_dataset.csv`. |
| `02_extract_embeddings_eng.py` | Extracts 1280-dimensional sequence embeddings using ESM-2 and saves `new_ha_embeddings_enhanced.pkl`. |
| `03_baseline_ensemble_eng_fix.py` | Trains and evaluates the baseline ensemble (`MLP + RF`) strictly on the **7 interpretable features** under LOSO CV. Saves `mlp_rf_ensemble_results_fix.csv`. |
| `04_ensemble_with_embeddings_eng_fix.py` | Evaluates the extended ensemble (`MLP + RF + XGBoost + LightGBM + CatBoost`) across `no_emb` and `emb_1`–`emb_16`, fitting **PCA strictly within each LOSO training fold** to prevent data leakage. Saves `experiment_summary_fix.csv`. |

### 2. Supplementary & Revision Analysis Scripts (Current / Revised Version)

| File | Description |
|------|-------------|
| `additional_metrics_and_bootstrap_fix.py` | Computes MCC, Balanced Accuracy, Precision, Recall (at threshold 0.5 and optimal F1 threshold) and 95% confidence intervals via structure-level bootstrap (1,000 iterations, `seed=42`). |
| `simple_and_linear_baselines_fix.py` | Evaluates four low-capacity baselines under LOSO CV on the 7 features: SASA-threshold, L2 Logistic Regression, L1 Logistic Regression, and Shallow Decision Tree (`max_depth=3`). |
| `step3_homology_and_ablations_fix.py` | Performs (1) homology-filtered LOSO validation (excluding training homologs with >90% sequence identity), (2) SMOTE vs. class-weighted learning comparison, and (3) controlled ablation across 5 hydrophilicity scales (Supplementary Table 3). |
| `step3b_sasa_and_temporal_fix.py` | Compares `approx_sasa` vs. real FreeSASA-derived SASA and performs temporal holdout analysis (pre-2010 vs. post-2010 structures) on the 7-feature model. |
| `sequence_identity_matrix.py` | Computes the pairwise global alignment sequence identity matrix across the 14 H3N2 HA structures (Supplementary Table 2). |
| `Stable_SMOTE_k_neighbors.py` | Evaluates SMOTE `k_neighbors` sensitivity via nested LOSO cross-validation. |
| `feature_selection_stability.py` | Verifies fold-wise stability of Random Forest feature importance across all LOSO training splits. |
| `feature_importance.py` | Computes global Gini impurity and permutation feature importance (Table 4). |
| `generate_annotation_table.py` | Generates the residue-level epitope annotation table (Supplementary Table 1). |
| `visualize_epitopes.py` | Generates linear sequence diagrams and PyMOL (`.pml`) visualization scripts. |

### 3. Legacy Scripts (Initial Submission — Retained for Reference Only)

> **Note:** The scripts below were part of the initial submission prior to the peer-review audit and are retained solely for version history. They included canonical `region_label` dummy variables alongside the 7 structural features or fitted PCA prior to the LOSO loop. All results in the published manuscript are generated exclusively by the `*_fix.py` scripts listed above.

| File | Status | Superseded By |
|------|--------|---------------|
| `03_baseline_ensemble_eng.py` | Legacy | `03_baseline_ensemble_eng_fix.py` |
| `04_ensemble_with_embeddings_eng.py` | Legacy | `04_ensemble_with_embeddings_eng_fix.py` |
| `additional_metrics.py` | Legacy | `additional_metrics_and_bootstrap_fix.py` |
| `bootstrap_ci.py` | Legacy | `additional_metrics_and_bootstrap_fix.py` |
| `logistic_regression_baseline.py` | Legacy | `simple_and_linear_baselines_fix.py` |
| `simple_baselines.py` | Legacy | `simple_and_linear_baselines_fix.py` |
| `hydro_score_ablation.py` | Legacy | `step3_homology_and_ablations_fix.py` |
| `compare_smote_vs_classweight.py` | Legacy | `step3_homology_and_ablations_fix.py` |
| `compare_real_sasa.py` | Legacy | `step3b_sasa_and_temporal_fix.py` |
| `check_chains_from_cif.py` | Legacy | `01_generate_dataset_eng.py` |
| `filtration.py` | Legacy | `01_generate_dataset_eng.py` |

## Usage Instructions

1. **Clone the repository and install dependencies**
   ```bash
   git clone https://github.com
   cd epitope-prediction-h3n2
   pip install -r requirements.txt
   ```

2. **Reproduce the main manuscript tables and results**
   ```bash
   # Baseline ensemble (7 interpretable features, LOSO CV)
   python 03_baseline_ensemble_eng_fix.py

   # Extended ensemble with within-fold PCA ESM-2 embeddings (Table 3)
   python 04_ensemble_with_embeddings_eng_fix.py

   # Additional threshold metrics and 95% bootstrap confidence intervals
   python additional_metrics_and_bootstrap_fix.py

   # Simple and linear baselines comparison
   python simple_and_linear_baselines_fix.py

   # Homology-filtered (>90% identity) check, class-weighting, and hydro_score ablation
   python step3_homology_and_ablations_fix.py

   # Real FreeSASA comparison and temporal split (pre-2010 vs. post-2010)
   python step3b_sasa_and_temporal_fix.py
   ```

## Citation

If you use this code or dataset in your research, please cite:

> Timofeev A., Anufriev A., Isakova-Sivak I. (2026). Prediction of Conformational Epitopes of H3N2 Hemagglutinin Based on Interpretable Structural Features. *PeerJ Computer Science* (in press).

## License

This project is licensed under the MIT License – see the `LICENSE` file for details.