#!/usr/bin/env python3
"""
Generate supplementary annotation table for epitope residues.
Combines dataset with source information to produce a detailed
residue-level annotation table for the manuscript.
"""

import pandas as pd

def main():
    # 1. Load the main dataset
    df = pd.read_csv("h3n2_epitope_dataset.csv")
    print(f"Loaded dataset: {len(df)} rows")

    # 2. Load annotation sources (must be created manually)
    try:
        sources = pd.read_csv("annotation_sources.csv")
        print(f"Loaded sources for {len(sources)} structures")
    except FileNotFoundError:
        print("ERROR: annotation_sources.csv not found. Please create it.")
        return

    # 3. Merge sources into dataset by pdb_id
    #    We need to keep all rows from dataset, so use left join
    df_anno = df.merge(sources, on='pdb_id', how='left')

    # 4. Select columns for the supplementary table
    #    We want: pdb_id, chain, res_id, aa, epitope_label,
    #    source_reference, method, notes
    cols = [
        'pdb_id', 'chain', 'res_id', 'aa', 'epitope_label',
        'source_reference', 'method', 'notes'
    ]
    # Ensure all columns exist; if not, fill with NA
    for col in cols:
        if col not in df_anno.columns:
            df_anno[col] = None

    table = df_anno[cols].copy()

    # 5. Sort by pdb_id, then res_id
    table.sort_values(['pdb_id', 'res_id'], inplace=True)

    # 6. Save as CSV
    output_file = "supplementary_table1_annotations.csv"
    table.to_csv(output_file, index=False)
    print(f"Saved supplementary table to {output_file} with {len(table)} rows")

    # 7. Also save as Excel (optional) for easier viewing
    try:
        table.to_excel("supplementary_table1_annotations.xlsx", index=False)
        print("Excel version saved as supplementary_table1_annotations.xlsx")
    except ImportError:
        print("Excel export skipped (openpyxl not installed)")

    # 8. Print summary
    print("\nSummary of epitope labels per structure:")
    summary = table.groupby('pdb_id')['epitope_label'].sum().reset_index()
    summary.columns = ['pdb_id', 'n_epitopes']
    print(summary)

if __name__ == "__main__":
    main()