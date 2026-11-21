"""Evaluate checkpoint and save per-sample predictions CSV."""
import argparse, json, numpy as np, pandas as pd, torch
from utils import load_data
from pathway_graph import PathwayGraphBatch, load_canonical_gene_sets
from drug_synergy_dataset import get_dataloader_cls
from drug_synergy_classifier import DrugSynergyModelPPINoDrugClassification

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
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--decision_threshold', type=float, default=None)
    p.add_argument('--output', type=str, required=True)
    p.add_argument('--include_metadata', action='store_true')
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = argparse.Namespace(**ckpt['args'])

    cell_features = load_data(args.cell_features)
    drug_features = load_data(args.drug_features)
    pathway_subgraphs = load_data(args.pathway_subgraphs)
    pathway_masks = load_data(args.pathway_masks)
    pathway_names = pathway_masks['pathway_names']
    if getattr(train_args, 'pathway_subset', None):
        with open(train_args.pathway_subset, 'r') as f: subset = set(json.load(f))
        pathway_names = [n for n in pathway_names if n in subset]
    try: cgs = load_canonical_gene_sets(args.pathway_reference_sizes)
    except FileNotFoundError: cgs = None
    pg = PathwayGraphBatch(pathway_subgraphs, pathway_names, device=device, canonical_gene_sets=cgs)

    model = DrugSynergyModelPPINoDrugClassification(train_args, pg).to(device)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    threshold = args.decision_threshold or getattr(train_args, 'decision_threshold', 0.5)

    df = pd.read_csv(args.csv)
    loader = get_dataloader_cls(df, cell_features, drug_features, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        normalize_gene_expr=getattr(train_args,'normalize_gene_expr',True),
        target_column=getattr(train_args,'target_column','synergy_loewe'),
        pos_threshold=getattr(train_args,'pos_threshold',10.0),
        neg_threshold=getattr(train_args,'neg_threshold',0.0),
        use_raw_label=getattr(train_args,'use_raw_label',False))
    filtered_df = loader.dataset.triplets.reset_index(drop=True)

    all_probs, all_trues = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(gene_expr=batch['gene_expr'].to(device),
                        drug_a_ecfp=batch['drug_a_ecfp'].to(device),
                        drug_b_ecfp=batch['drug_b_ecfp'].to(device),
                        drug_a_graph=batch['drug_a_graph'].to(device),
                        drug_b_graph=batch['drug_b_graph'].to(device))
            all_probs.append(out['prob'].cpu().numpy())
            all_trues.append(batch['label'].cpu().numpy())

    ps = np.concatenate(all_probs); tl = np.concatenate(all_trues).astype(int)
    pl = (ps >= threshold).astype(int)
    result = pd.DataFrame({'true_label':tl, 'pred_score':ps, 'pred_label':pl})
    if args.include_metadata:
        result = pd.concat([filtered_df[['drug_a','drug_b','cell_line']], result], axis=1)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")
    print(f"Accuracy: {(pl==tl).sum()}/{len(tl)} ({(pl==tl).mean():.1%})")

if __name__ == "__main__": main()
