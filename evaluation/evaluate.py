"""Standalone evaluation on any CSV split."""
import argparse, json, pandas as pd, torch
from utils import load_data
from pathway_graph import PathwayGraphBatch, load_canonical_gene_sets
from drug_synergy_dataset import get_dataloader_cls
from drug_synergy_classifier import DrugSynergyModelPPINoDrugClassification
from classification_metrics import evaluate_classification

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
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--decision_threshold', type=float, default=None)
    p.add_argument('--output_csv', type=str, default=None)
    return p.parse_args()

def main():
    ea = parse_args()
    device = torch.device(ea.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ea.checkpoint, map_location=device, weights_only=False)
    ta = argparse.Namespace(**ckpt['args'])

    cf = load_data(ea.cell_features); df_feat = load_data(ea.drug_features)
    ps = load_data(ea.pathway_subgraphs); pm = load_data(ea.pathway_masks)
    pn = pm['pathway_names']
    if getattr(ta,'pathway_subset',None):
        with open(ta.pathway_subset,'r') as f: subset=set(json.load(f))
        pn = [n for n in pn if n in subset]
    try: cgs = load_canonical_gene_sets(ea.pathway_reference_sizes)
    except FileNotFoundError: cgs = None
    pg = PathwayGraphBatch(ps, pn, device=device, canonical_gene_sets=cgs)

    df = pd.read_csv(ea.csv)
    loader = get_dataloader_cls(df, cf, df_feat, batch_size=ea.batch_size, shuffle=False,
        num_workers=ea.num_workers, normalize_gene_expr=getattr(ta,'normalize_gene_expr',True),
        target_column=getattr(ta,'target_column','synergy_loewe'),
        pos_threshold=getattr(ta,'pos_threshold',10.0),
        neg_threshold=getattr(ta,'neg_threshold',0.0),
        use_raw_label=getattr(ta,'use_raw_label',False))

    model = DrugSynergyModelPPINoDrugClassification(ta, pg).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    threshold = ea.decision_threshold or getattr(ta,'decision_threshold',0.5)

    if ea.output_csv:
        m, probs, preds, trues = evaluate_classification(model, loader, device, verbose=True,
            threshold=threshold, return_predictions=True)
        fdf = loader.dataset.triplets.reset_index(drop=True)
        pd.DataFrame({'drug_a':fdf['drug_a'],'drug_b':fdf['drug_b'],'cell_line':fdf['cell_line'],
                       'prediction':probs,'true_label':trues}).to_csv(ea.output_csv, index=False)
        print(f"Saved {len(fdf)} predictions to {ea.output_csv}")
    else:
        evaluate_classification(model, loader, device, verbose=True, threshold=threshold)

if __name__ == "__main__": main()
