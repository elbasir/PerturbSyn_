"""
expression_lookup.py — shared across DeepDDS, SynergyGTN, GraphTranSynergy, DTSyn.
Reads new_exp2.csv (ModelID + 944 gene columns). NUM_GENES=944.
"""
import numpy as np, pandas as pd

NUM_GENES = 944

def load_expression(expression_csv='data/new_exp2.csv', id_col='ModelID'):
    df = pd.read_csv(expression_csv)
    gene_names = [c for c in df.columns if c != id_col]
    assert len(gene_names) == NUM_GENES, f"Expected {NUM_GENES} genes, got {len(gene_names)}"
    cell_to_vector = {}
    for _, row in df.iterrows():
        cell_to_vector[row[id_col]] = row[gene_names].values.astype(np.float32)
    return cell_to_vector, gene_names

def check_coverage(cell_to_vector, required_cell_ids, context_name=''):
    missing = sorted(set(required_cell_ids) - set(cell_to_vector.keys()))
    if missing:
        raise ValueError(f"{context_name}: {len(missing)} cell line(s) missing from expression: {missing}")
    print(f'{context_name}: all {len(set(required_cell_ids))} required cell lines found.')
