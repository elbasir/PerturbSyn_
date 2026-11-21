import torch, numpy as np
from tqdm import tqdm
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, balanced_accuracy_score, matthews_corrcoef, f1_score)


@torch.no_grad()
def evaluate_classification(model, loader, device, verbose=True, desc="Evaluating",
                            threshold=0.5, return_predictions=False):
    model.eval()
    probs, trues = [], []
    for batch in tqdm(loader, desc=desc, leave=False, unit="batch"):
        output = model(
            gene_expr=batch['gene_expr'].to(device),
            drug_a_ecfp=batch['drug_a_ecfp'].to(device),
            drug_b_ecfp=batch['drug_b_ecfp'].to(device),
            drug_a_graph=batch['drug_a_graph'].to(device),
            drug_b_graph=batch['drug_b_graph'].to(device))
        probs.extend(output['prob'].cpu().numpy())
        trues.extend(batch['label'].cpu().numpy())

    probs = np.array(probs); trues = np.array(trues).astype(int)
    preds = (probs >= threshold).astype(int)
    n_pos, n_neg = int(trues.sum()), int(len(trues)-trues.sum())

    if n_pos == 0 or n_neg == 0: roc_auc = auprc = float('nan')
    else: roc_auc = roc_auc_score(trues, probs); auprc = average_precision_score(trues, probs)

    mcc = matthews_corrcoef(trues, preds) if (n_pos>0 and n_neg>0) else float('nan')
    spec = recall_score(trues, preds, pos_label=0, zero_division=0) if n_neg>0 else float('nan')

    metrics = {'roc_auc': roc_auc, 'auprc': auprc,
               'accuracy': accuracy_score(trues, preds),
               'precision': precision_score(trues, preds, zero_division=0),
               'recall': recall_score(trues, preds, zero_division=0),
               'balanced_accuracy': balanced_accuracy_score(trues, preds),
               'mcc': mcc, 'f1': f1_score(trues, preds, zero_division=0),
               'specificity': spec, 'n_samples': len(trues), 'n_pos': n_pos, 'n_neg': n_neg}

    if verbose:
        print("="*70)
        for k in ['roc_auc','auprc','accuracy','precision','recall','specificity',
                   'balanced_accuracy','f1','mcc']:
            print(f"  {k:22s}: {metrics[k]:.4f}")
        print(f"  {'n_samples':22s}: {metrics['n_samples']} (pos: {n_pos}, neg: {n_neg})")
        print("="*70)

    if return_predictions: return metrics, probs, preds, trues
    return metrics
