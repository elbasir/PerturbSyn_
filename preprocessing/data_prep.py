"""
data_prep.py — Preprocessing pipeline.

Creates:
  data/cell_features.pt       — {cell_id: FloatTensor[n_genes]}
  data/drug_features.pt       — {drug_name: {'graph': Data, 'ecfp': FloatTensor[512]}}
  data/pathway_masks.pt       — {'pathway_names': list[str]} (filtered)
  data/pathways_filtered.pkl  — filtered pathways.pkl
  data/manifest.json

Usage:
    python data_prep.py --expression data/expression_data.csv \\
                        --drug_smiles data/drug_smiles.csv \\
                        --overlap_cutoff 0.5
"""
import argparse, json, os, pickle
import numpy as np, pandas as pd, torch
from drug_graph_features import build_drug_features


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--expression', type=str, default='data/expression_data.csv')
    p.add_argument('--drug_smiles', type=str, default='data/drug_smiles.csv')
    p.add_argument('--ppi_topology', type=str, default='data/ppi_topology.pt')
    p.add_argument('--pathway_subgraphs', type=str, default='data/pathway_subgraphs.pt')
    p.add_argument('--pathways_pkl', type=str, default='data/pathways.pkl')
    p.add_argument('--train_csv', type=str, default='data/train.csv')
    p.add_argument('--val_csv', type=str, default='data/val.csv')
    p.add_argument('--test_csv', type=str, default='data/test.csv')
    p.add_argument('--overlap_cutoff', type=float, default=0.5)
    p.add_argument('--ecfp_nbits', type=int, default=512)
    p.add_argument('--mol_node_dim', type=int, default=92)
    p.add_argument('--mol_edge_dim', type=int, default=10)
    p.add_argument('--out_dir', type=str, default='data')
    return p.parse_args()


def build_cell_features(expression_csv, ppi_topology_path):
    print(f"Loading expression from {expression_csv}...")
    expr_df = pd.read_csv(expression_csv)
    expr_genes = [c for c in expr_df.columns if c != 'ModelID']
    print(f"  {len(expr_df)} cell lines, {len(expr_genes)} genes")
    ppi = torch.load(ppi_topology_path, weights_only=False)
    gene_universe = ppi['gene_universe']
    n_genes = len(gene_universe)
    gene_to_idx = {g: i for i, g in enumerate(gene_universe)}
    overlap = set(expr_genes) & set(gene_universe)
    print(f"  gene_universe: {n_genes} | overlap: {len(overlap)} | "
          f"universe-only (zero-filled): {n_genes - len(overlap)}")
    cell_features = {}
    for _, row in expr_df.iterrows():
        vec = np.zeros(n_genes, dtype=np.float32)
        for gene in expr_genes:
            if gene in gene_to_idx:
                vec[gene_to_idx[gene]] = float(row[gene])
        cell_features[row['ModelID']] = torch.tensor(vec, dtype=torch.float32)
    print(f"  Built {len(cell_features)} cell feature vectors of size {n_genes}")
    return cell_features, n_genes


def filter_pathways_by_overlap(pathway_subgraphs, cutoff):
    print(f"\nFiltering pathways (overlap cutoff: {cutoff:.0%})...")
    pathway_genes = {}
    for name, sg in pathway_subgraphs.items():
        pathway_genes[name] = set(int(g) for g in np.asarray(sg['node_indices']))
    names = list(pathway_genes.keys())
    keep = []
    for name in names:
        shared = set()
        for other in names:
            if other != name:
                shared |= (pathway_genes[name] & pathway_genes[other])
        ratio = len(shared) / len(pathway_genes[name]) if pathway_genes[name] else 0
        tag = "KEEP" if ratio <= cutoff else "DROP"
        if ratio <= cutoff:
            keep.append(name)
        print(f"  {tag}  {name:50s} {len(pathway_genes[name]):4d} genes  {ratio:.0%}")
    print(f"\n  Keeping {len(keep)} / {len(names)} pathways")
    return keep


def validate_splits(cell_features, drug_features, csv_paths):
    all_drugs, all_cells = set(), set()
    for path in csv_paths:
        if not os.path.exists(path): continue
        df = pd.read_csv(path)
        all_drugs |= set(df['drug_a']) | set(df['drug_b'])
        all_cells |= set(df['cell_line'])
    md = sorted(all_drugs - set(drug_features.keys()))
    mc = sorted(all_cells - set(cell_features.keys()))
    if md:
        print(f"  [WARNING] {len(md)} drug(s) missing from drug_features.pt")
        for d in md[:10]: print(f"    - {d}")
        if len(md) > 10: print(f"    ... and {len(md)-10} more")
    if mc:
        print(f"  [WARNING] {len(mc)} cell(s) missing from cell_features.pt")
        for c in mc: print(f"    - {c}")
    if not md and not mc:
        print("  All drugs and cell lines covered.")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("\n" + "="*60 + "\nSTEP 1: cell_features.pt\n" + "="*60)
    cell_features, n_genes = build_cell_features(args.expression, args.ppi_topology)
    torch.save(cell_features, os.path.join(args.out_dir, 'cell_features.pt'))

    print("\n" + "="*60 + "\nSTEP 2: drug_features.pt (graphs + ECFP)\n" + "="*60)
    drug_features = build_drug_features(args.drug_smiles, args.mol_node_dim,
                                         args.mol_edge_dim, args.ecfp_nbits)
    torch.save(drug_features, os.path.join(args.out_dir, 'drug_features.pt'))

    print("\n" + "="*60 + "\nSTEP 3: pathway filtering\n" + "="*60)
    ps = torch.load(args.pathway_subgraphs, weights_only=False)
    kept = filter_pathways_by_overlap(ps, args.overlap_cutoff)
    torch.save({'pathway_names': kept}, os.path.join(args.out_dir, 'pathway_masks.pt'))
    with open(args.pathways_pkl, 'rb') as f: all_pw = pickle.load(f)
    filtered_pw = {k: v for k, v in all_pw.items() if k in set(kept)}
    filt_path = os.path.join(args.out_dir, 'pathways_filtered.pkl')
    with open(filt_path, 'wb') as f: pickle.dump(filtered_pw, f)
    with open(os.path.join(args.out_dir, 'pathway_subset.json'), 'w') as f:
        json.dump(kept, f, indent=2)

    print("\n" + "="*60 + "\nSTEP 4: manifest.json\n" + "="*60)
    manifest = {'n_genes': n_genes, 'n_pathways': len(kept),
                'n_pathways_original': len(ps), 'overlap_cutoff': args.overlap_cutoff,
                'n_cell_lines': len(cell_features), 'n_drugs': len(drug_features),
                'mol_node_dim': args.mol_node_dim, 'mol_edge_dim': args.mol_edge_dim,
                'ecfp_nbits': args.ecfp_nbits, 'kept_pathways': kept}
    with open(os.path.join(args.out_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"  {json.dumps({k:v for k,v in manifest.items() if k!='kept_pathways'}, indent=2)}")

    print("\n" + "="*60 + "\nSTEP 5: validation\n" + "="*60)
    validate_splits(cell_features, drug_features, [args.train_csv, args.val_csv, args.test_csv])
    print("\nDONE.")


if __name__ == "__main__":
    main()
