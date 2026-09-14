import pandas as pd
import numpy as np

# Define the scales (same as in hydro_score_ablation.py)
aa_list = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
           'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

custom_hydro = {
    'K': 4.0, 'R': 3.8, 'D': 3.5, 'E': 3.5, 'N': 2.8,
    'Q': 2.6, 'P': 2.0, 'S': 1.8, 'T': 1.6, 'G': 1.0,
    'H': 0.5, 'Y': 0.2, 'C': 0.1, 'A': 0.0, 'V': -0.5,
    'M': -1.0, 'I': -1.2, 'L': -1.5, 'F': -2.0, 'W': -2.5
}

kd_original = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}
kd_hydrophilicity = {aa: -kd_original[aa] for aa in aa_list}

hw = {
    'A': -0.5, 'R': 3.0, 'N': 0.2, 'D': 3.0, 'C': -1.0,
    'Q': 0.2, 'E': 3.0, 'G': 0.0, 'H': -0.5, 'I': -1.8,
    'L': -1.8, 'K': 3.0, 'M': -1.3, 'F': -2.5, 'P': 0.0,
    'S': 0.3, 'T': -0.4, 'W': -3.4, 'Y': -2.3, 'V': -1.5
}

eisenberg_orig = {
    'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29,
    'Q': -0.85, 'E': -0.74, 'G': 0.48, 'H': -0.40, 'I': 0.73,
    'L': 0.53, 'K': -1.10, 'M': 0.26, 'F': 0.61, 'P': -0.07,
    'S': -0.18, 'T': -0.05, 'W': 0.37, 'Y': 0.02, 'V': 0.54
}
eisenberg = {aa: -eisenberg_orig[aa] for aa in aa_list}

janin = {
    'A': 0.7, 'R': 3.0, 'N': 1.6, 'D': 2.8, 'C': 0.5,
    'Q': 1.6, 'E': 2.8, 'G': 0.5, 'H': 1.4, 'I': 0.5,
    'L': 0.5, 'K': 2.8, 'M': 0.4, 'F': 0.5, 'P': 1.4,
    'S': 1.3, 'T': 1.0, 'W': 0.3, 'Y': 0.6, 'V': 0.5
}

scales = {
    "custom": custom_hydro,
    "Kyte-Doolittle": kd_hydrophilicity,
    "Hopp-Woods": hw,
    "Eisenberg": eisenberg,
    "Janin": janin
}

# Check correlation between scales
print("Pairwise correlation between scales (Spearman):")
for name1, s1 in scales.items():
    for name2, s2 in scales.items():
        if name1 < name2:
            vals1 = [s1[aa] for aa in aa_list]
            vals2 = [s2[aa] for aa in aa_list]
            corr = np.corrcoef(vals1, vals2)[0, 1]
            print(f"  {name1} vs {name2}: r = {corr:.3f}")

# Check if any two scales are identical
print("\nAre any two scales identical?")
names = list(scales.keys())
for i in range(len(names)):
    for j in range(i+1, len(names)):
        if scales[names[i]] == scales[names[j]]:
            print(f"  {names[i]} == {names[j]}")
        else:
            # Check if they are proportional (same ranking)
            vals1 = [scales[names[i]][aa] for aa in aa_list]
            vals2 = [scales[names[j]][aa] for aa in aa_list]
            if np.allclose(np.array(vals1) / np.array(vals2), vals1[0]/vals2[0]):
                print(f"  {names[i]} is proportional to {names[j]}")