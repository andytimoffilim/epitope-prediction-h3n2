#!/usr/bin/env python3
"""
Generate annotation_sources.csv automatically from the dataset.
Uses a predefined mapping for positive and negative structures.
Can be edited manually afterwards if more precise sources are known.
"""

import pandas as pd

def main():
    # 1. Load dataset to get unique PDB IDs
    df = pd.read_csv("h3n2_epitope_dataset.csv")
    all_pdbs = df['pdb_id'].unique()
    print(f"Found {len(all_pdbs)} unique structures")

    # 2. Define positive and negative sets (based on your dataset)
    #    We assume that structures with any epitope_label=1 are positive.
    #    But we also need to know which are explicitly negative controls.
    #    Using your list from H3N2_STRUCTURES:
    positive_pdbs = [
        '7RS1', '6XPO', '3WHE', '5HMB', '4FNK', '3ZNZ',
        '2YPG', '3HMX', '1TI8', '2IBX', '5FTG', '6WXY'
    ]
    negative_pdbs = ['6MZK', '6WXB', '9CXU']

    # 3. Create source mapping
    rows = []
    for pdb in all_pdbs:
        if pdb in positive_pdbs:
            rows.append({
                'pdb_id': pdb,
                'source_reference': 'Burke et al., 2023 (Viruses)',
                'method': 'Literature-based antigenic site mapping',
                'notes': 'epitope residues from H3N2 antigenic site literature'
            })
        elif pdb in negative_pdbs:
            rows.append({
                'pdb_id': pdb,
                'source_reference': 'no known epitope',
                'method': '-',
                'notes': 'negative control (uncharacterized)'
            })
        else:
            # fallback (should not happen)
            rows.append({
                'pdb_id': pdb,
                'source_reference': 'unknown',
                'method': 'unknown',
                'notes': 'source not specified'
            })

    sources = pd.DataFrame(rows)
    sources.to_csv("annotation_sources.csv", index=False)
    print(f"Created annotation_sources.csv with {len(sources)} entries")
    print("\nPreview:")
    print(sources)

if __name__ == "__main__":
    main()