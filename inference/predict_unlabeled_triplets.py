"""Predict on unlabeled (drug_a, drug_b, cell_line) triplets."""
import argparse, json, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from utils import load_data
from pathway_graph import PathwayGraphBatch, load_canonical_gene_sets
from drug_synergy_classifier import DrugSynergyModelPPINoDrugClassification


class UnlabeledTripletDataset(Dataset):
    def __init__(self, df, cell_features, drug_features, normalize_gene_expr=True):
        required = {'drug_a','drug_b','cell_line'}
        if required - set(df.columns): raise KeyError(f"Missing: {required - set(df.columns)}")
        self.triplets = df.reset_index(drop=True)
        self.cell_features = cell_features
        self.drug_features = drug_features
        self.normalize_gene_expr = normalize_gene_expr
        drugs = set(df['drug_a'])|set(df['drug_b'])
        cells = set(df['cell_line'])
        md = sorted(d for d in drugs if d not in drug_features)
        mc = sorted(c for c in cells if c not in cell_features)
        if md: raise KeyError(f"{len(md)} drugs missing: {md}")
        if mc: raise KeyError(f"{len(mc)} cells missing: {mc}")

    def __len__(self): return len(self.triplets)

    def __getitem__(self, idx):
        row = self.triplets.iloc[idx]
        a, b = self.drug_features[row['drug_a']], self.drug_features[row['drug_b']]
        ge = torch.as_tensor(self.cell_features[row['cell_line']], dtype=torch.float32).view(-1)
        if self.normalize_gene_expr: ge = (ge - ge.mean()) / (ge.std() + 1e-6)
        return {'gene_expr': ge, 'drug_a_ecfp': a['ecfp'].float(), 'drug_a_graph': a['graph'],
                'drug_b_ecfp': b['ecfp'].float(), 'drug_b_graph': b['graph']}

def collate_fn(batch):
    return {'gene_expr': torch.stack([b['gene_expr'] for b in batch]),
            'drug_a_ecfp': torch.stack([b['drug_a_ecfp'] for b in batch]),
            'drug_a_graph': Batch.from_data_list([b['drug_a_graph'] for b in batch]),
            'drug_b_ecfp': torch.stack([b['drug_b_ecfp'] for b in batch]),
            'drug_b_graph': Batch.from_data_list([b['drug_b_graph'] for b in batch])}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--csv', type=str, required=True)
    p.add_argument('--cell_features', type=str, default='data/cell_features.pt')
    p.add_argument('--drug_features', type=str, default='data/drug_features.pt')
    p.add_argument('--pathway_subgraphs', type=str, default='data/pathway_subgraphs.pt')
    p.add_argument('--pathway_masks', type=str, default='data/pathway_masks.pt')
    p.add_argument('--pathway_reference_sizes', type=str, default='data/pathways_filtered.pkl')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--decision_threshold', type=float, default=0.5)
    p.add_argument('--output_csv', type=str, required=True)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = argparse.Namespace(**ckpt['args'])

    cell_features = load_data(args.cell_features)
    drug_features = load_data(args.drug_features)
    ps = load_data(args.pathway_subgraphs); pm = load_data(args.pathway_masks)
    pn = pm['pathway_names']
    if getattr(train_args,'pathway_subset',None):
        with open(train_args.pathway_subset,'r') as f: subset=set(json.load(f))
        pn = [n for n in pn if n in subset]
    try: cgs = load_canonical_gene_sets(args.pathway_reference_sizes)
    except FileNotFoundError: cgs = None
    pg = PathwayGraphBatch(ps, pn, device=device, canonical_gene_sets=cgs)

    model = DrugSynergyModelPPINoDrugClassification(train_args, pg).to(device)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()

    df = pd.read_csv(args.csv)
    ds = UnlabeledTripletDataset(df, cell_features, drug_features,
                                  normalize_gene_expr=getattr(train_args,'normalize_gene_expr',True))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    all_probs = []
    with torch.no_grad():
        for batch in loader:
            out = model(gene_expr=batch['gene_expr'].to(device),
                        drug_a_ecfp=batch['drug_a_ecfp'].to(device),
                        drug_b_ecfp=batch['drug_b_ecfp'].to(device),
                        drug_a_graph=batch['drug_a_graph'].to(device),
                        drug_b_graph=batch['drug_b_graph'].to(device))
            all_probs.extend(out['prob'].cpu().numpy().tolist())

    res = ds.triplets.copy()
    res['predicted_prob'] = all_probs
    res['predicted_label'] = (res['predicted_prob'] >= args.decision_threshold).astype(int)
    res.to_csv(args.output_csv, index=False)
    n_pos = res['predicted_label'].sum()
    print(f"Predicted {len(res)} triplets: {n_pos} syn, {len(res)-n_pos} non-syn -> {args.output_csv}")

if __name__ == "__main__": main()
