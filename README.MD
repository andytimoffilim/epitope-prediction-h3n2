# Epitope Prediction for H3N2 Hemagglutinin

This repository contains the code for the article **"Prediction of Conformational Epitopes of H3N2 Hemagglutinin Based on Interpretable Structural and Evolutionary Features"** (Timofeev et al., PeerJ Computer Science, 2026).

## Overview

The pipeline predicts conformational B‑cell epitopes on the hemagglutinin (HA) protein of the H3N2 influenza A virus. It builds residue interaction networks (RINs) from PDB structures, extracts interpretable features, and trains an ensemble of classifiers. Two models are provided:

- **Baseline ensemble** – MLP + Random Forest using only local features (7 interpretable features).
- **Extended ensemble** – MLP + Random Forest + XGBoost + LightGBM + CatBoost, optionally enhanced with global sequence embeddings from ESM‑2 (reduced with PCA).

All experiments are validated with **Leave‑One‑Structure‑Out (LOSO) cross‑validation** on 15 H3N2 structures (10 with epitopes, 5 negative examples), spanning 44 years of evolution (1979–2023).

## Dataset Information

The pipeline generates a tabular dataset `h3n2_epitope_dataset.csv` with the following columns:

| Column | Description |
|--------|-------------|
| `pdb_id` | PDB identifier of the structure |
| `chain` | Chain identifier (typically 'A' for HA) |
| `res_id` | Residue number in the PDB file |
| `aa` | Amino acid type (one-letter code) |
| `epitope_label` | Binary label (1 = epitope, 0 = non‑epitope) |
| `degree` | Node degree in the RIN graph |
| `clustering` | Local clustering coefficient |
| `avg_neighbor_degree` | Average degree of neighbors |
| `coreness` | k‑core value |
| `surface_score` | Empirical surface exposure (calibrated) |
| `approx_sasa` | Approximate solvent accessibility (calibrated) |
| `hydro_score` | Hydrophilicity score (empirical scale) |
| `conservation` | Evolutionary conservation score |
| `region_label` | Antigenic region annotation |
| `aa_oh_*` | One‑hot encoding of amino acids (20 columns) |

The dataset contains **4,685 amino acid residues** after filtering incomplete entries.

## Code Information

### Main pipeline scripts

| File | Description |
|------|-------------|
| `01_generate_dataset_eng.py` | Downloads PDB structures, builds RIN graphs, computes all features, and generates `h3n2_epitope_dataset.csv` and `h3n2_gnn_graphs.pt`. |
| `02_extract_embeddings_eng.py` | Uses ESM‑2 to produce 1280‑dimensional sequence embeddings. Saves as `new_ha_embeddings_enhanced.pkl`. |
| `03_baseline_ensemble_eng.py` | Trains the baseline ensemble (MLP + Random Forest) on local features only. Outputs ROC‑AUC, PR‑AUC, and F1 scores with LOSO cross‑validation. |
| `04_ensemble_with_embeddings_eng.py` | Compares configurations with/without ESM‑2 embeddings (no_emb, emb_1, emb_2, emb_4, emb_8, emb_16). Generates per‑fold results and a summary table. |

### Supplementary analysis scripts (added for reviewer responses)

| File | Description |
|------|-------------|
| `additional_metrics.py` | Computes MCC, Balanced Accuracy, Precision, Recall, and optimal threshold F1. |
| `bootstrap_ci.py` | Estimates 95% confidence intervals using structure‑level bootstrap (1,000 iterations). |
| `compare_real_sasa.py` | Compares model performance using `approx_sasa` vs. real FreeSASA‑derived SASA. |
| `compare_smote_vs_classweight.py` | Compares SMOTE oversampling vs. class‑weighted learning. |
| `feature_selection_stability.py` | Repeats feature importance analysis within each LOSO fold to check stability. |
| `generate_annotation_sources.py` | Creates source metadata for supplementary annotation table. |
| `generate_annotation_table.py` | Generates residue‑level annotation table (Supplementary Table 1). |
| `generate_per_structure_diagnostics.py` | Creates per‑structure performance table (Supplementary Table 2). |
| `hydro_score_ablation.py` | Compares custom hydrophilicity scale with four established scales (Supplementary Table 6). |
| `logistic_regression_baseline.py` | Evaluates logistic regression as a simple baseline. |
| `sequence_identity_matrix.py` | Computes pairwise sequence identity for all 15 structures (Supplementary Table 3). |
| `simple_baselines.py` | Implements SASA‑threshold and random baselines. |
| `Stable_SMOTE_k_neighbors.py` | Performs nested LOSO to select optimal SMOTE `k_neighbors`. |
| `threshold_calibration_experiment.py` | Evaluates optimal F1 threshold and Platt scaling calibration. |

### Utility scripts

| File | Description |
|------|-------------|
| `feature_importance.py` | Computes Random Forest feature importance (Gini impurity and permutation importance). |
| `inspect_dataset.py` | Validates the dataset structure, label distribution, and one‑hot encoding. |
| `visualize_epitopes.py` | Generates linear sequence diagrams and PyMOL scripts for epitope visualization. |
| `check_chains_from_cif.py` | (Legacy) Helper for chain detection in CIF files. |
| `filtration.py` | (Legacy) Preliminary data filtering script. |

## Usage Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/andytimoffilim/epitope-prediction-h3n2.git
   cd epitope-prediction-h3n2
Install dependencies

bash
pip install -r requirements.txt
Generate dataset (PDB files are downloaded automatically)

bash
python 01_generate_dataset_eng.py
Extract ESM‑2 embeddings (optional, for extended ensemble)

bash
python 02_extract_embeddings_eng.py
Train baseline model

bash
python 03_baseline_ensemble_eng.py
Train extended ensemble with embeddings

bash
python 04_ensemble_with_embeddings_eng.py
Run supplementary analyses (optional)

bash
python additional_metrics.py
python bootstrap_ci.py
python sequence_identity_matrix.py
# etc.
Requirements
All dependencies are listed in requirements.txt. Key packages include:

Python 3.9+

numpy, pandas, scikit-learn

torch, matplotlib

xgboost, lightgbm, catboost (optional, for extended ensemble)

fair-esm (for ESM‑2 embeddings)

freesasa (for SASA calibration)

requests, biopython

Install with:

bash
pip install -r requirements.txt
Methodology (brief)
RIN construction: Undirected graph with residues as nodes; edges added when Cα–Cα distance < 8 Å.

Features (7 final): degree, clustering coefficient, avg_neighbor_degree, coreness, surface_score (calibrated), approx_sasa (calibrated), hydro_score.

Feature selection: Based on Random Forest importance analysis (zero‑importance features: one‑hot amino acids, region labels, conservation scores).

Class imbalance handling: SMOTE (k_neighbors=6) for MLP; class_weight='balanced' for Random Forest and boosting models.

Validation: Leave‑One‑Structure‑Out (LOSO) — each of the 10 epitope‑containing structures serves as the test set once.

Evaluation metrics: ROC‑AUC, PR‑AUC (justified due to extreme class imbalance), and F1‑score (threshold 0.5). Additional metrics (MCC, Balanced Accuracy, etc.) are computed in supplementary scripts.

Output Files
File	Description
h3n2_epitope_dataset.csv	Tabular dataset (residues × features)
h3n2_gnn_graphs.pt	Graphs for GNN (not used in this work)
new_ha_embeddings_enhanced.pkl	ESM‑2 embeddings (1280‑dim)
mlp_rf_ensemble_results.csv	Per‑fold results for baseline model
results_{config}_folds.csv	Per‑fold results for each configuration
experiment_summary.csv	Summary of all configurations (Table 3 in the article)
*_sequence_epitopes.png	Linear sequence diagrams for visualization
*_view.pml	PyMOL scripts for 3D visualization
Supplementary tables (CSV)	Generated by corresponding scripts (e.g., supplementary_table1_annotations.csv)
Data Availability
The original PDB structures are publicly available from the RCSB Protein Data Bank. The epitope annotations used in this study are based on literature sources and are included in the generation script.

Citation
If you use this code in your research, please cite:

Timofeev A., Anufriev A., Isakova-Sivak I. (2026). Prediction of Conformational Epitopes of H3N2 Hemagglutinin Based on Interpretable Structural and Evolutionary Features. PeerJ Computer Science (in press).

License
This project is licensed under the MIT License – see the LICENSE file for details.

Contribution Guidelines