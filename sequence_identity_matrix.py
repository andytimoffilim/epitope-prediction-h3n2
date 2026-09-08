#!/usr/bin/env python3
"""
Compute pairwise sequence identity matrix for all H3N2 HA structures.
Uses Biopython's pairwise2 for global alignment.
"""

import pandas as pd
import numpy as np
from Bio import pairwise2
from Bio.Seq import Seq
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import PPBuilder, protein_letters_3to1
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ========================
# 1. Load PDBs and extract sequences
# ========================
pdb_ids = [
    "7RS1", "6XPO", "3WHE", "5HMB", "4FNK", "3ZNZ", "2YPG", "3HMX",
    "1TI8", "2IBX", "5FTG", "6WXY", "6MZK", "6WXB", "9CXU"
]

# Chain mapping (same as in dataset)
chain_map = {pdb: "B" if pdb == "6WXY" else "A" for pdb in pdb_ids}

parser = PDBParser(QUIET=True)
ppb = PPBuilder()

def three_to_one(resname):
    """Convert three-letter amino acid code to one-letter code."""
    try:
        return protein_letters_3to1[resname]
    except KeyError:
        return 'X'

sequences = {}
for pdb_id in pdb_ids:
    pdb_file = f"{pdb_id}.pdb"
    try:
        structure = parser.get_structure(pdb_id, pdb_file)
        chain_id = chain_map[pdb_id]
        chain = structure[0][chain_id]
        # Extract sequence using PPBuilder (more reliable)
        seq = ""
        for residue in chain:
            if residue.get_resname() in ["HOH", "WAT"]:
                continue
            if residue.get_id()[0] == " ":
                seq += three_to_one(residue.get_resname())
        sequences[pdb_id] = seq
        print(f"  {pdb_id}: {len(seq)} residues")
    except Exception as e:
        print(f"  Error processing {pdb_id}: {e}")
        sequences[pdb_id] = ""

# ========================
# 2. Compute pairwise identity
# ========================
def identity(seq1, seq2):
    """Compute sequence identity as fraction of identical residues."""
    if not seq1 or not seq2:
        return 0.0
    # Use global alignment with simple scoring
    alignments = pairwise2.align.globalxx(seq1, seq2, one_alignment_only=True)
    if not alignments:
        return 0.0
    aln = alignments[0]
    matches = sum(1 for a, b in zip(aln[0], aln[1]) if a == b and a != '-')
    length = max(len(seq1), len(seq2))
    return matches / length if length > 0 else 0.0

# Compute identity matrix
pdb_list = list(sequences.keys())
n = len(pdb_list)
identity_matrix = np.zeros((n, n))

for i, pdb1 in enumerate(pdb_list):
    for j, pdb2 in enumerate(pdb_list):
        if i <= j:
            if sequences[pdb1] and sequences[pdb2]:
                ident = identity(sequences[pdb1], sequences[pdb2])
                identity_matrix[i, j] = ident
                identity_matrix[j, i] = ident
            else:
                identity_matrix[i, j] = np.nan

# Convert to DataFrame
df_identity = pd.DataFrame(identity_matrix, index=pdb_list, columns=pdb_list)

# Save to CSV
df_identity.to_csv("sequence_identity_matrix.csv")
print("\nSequence identity matrix saved to sequence_identity_matrix.csv")

# ========================
# 3. Summary statistics
# ========================
# Extract upper triangle (excluding diagonal)
upper_tri = df_identity.where(np.triu(np.ones(df_identity.shape), k=1).astype(bool))
identities = upper_tri.stack().values
identities = identities[~np.isnan(identities)]

if len(identities) == 0:
    print("No valid sequences found.")
    exit()

print("\nPairwise sequence identity statistics:")
print(f"  Mean: {np.mean(identities):.3f}")
print(f"  Std:  {np.std(identities):.3f}")
print(f"  Min:  {np.min(identities):.3f}")
print(f"  Max:  {np.max(identities):.3f}")
print(f"  Median: {np.median(identities):.3f}")

# Count pairs with identity > 90%
high_sim = np.sum(identities > 0.90)
print(f"  Pairs with >90% identity: {high_sim} out of {len(identities)}")

# ========================
# 4. Heatmap
# ========================
plt.figure(figsize=(12, 10))
sns.heatmap(df_identity, annot=True, fmt=".2f", cmap="Blues", cbar=True,
            square=True, vmin=0, vmax=1, linewidths=0.5)
plt.title("Pairwise Sequence Identity of H3N2 HA Structures")
plt.tight_layout()
plt.savefig("sequence_identity_heatmap.png", dpi=150)
print("\nHeatmap saved as sequence_identity_heatmap.png")