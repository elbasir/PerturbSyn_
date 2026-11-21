"""Training script. AdamW + OneCycleLR (warmup + cosine decay). CrossEntropyLoss."""
import os, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

from config import get_args
from utils import set_seed, load_data, compute_class_weights, EarlyStopping, save_checkpoint
from drug_synergy_dataset import get_dataloader_cls
from pathway_graph import PathwayGraphBatch, load_canonical_gene_sets
from drug_synergy_classifier import DrugSynergyModelPPINoDrugClassification
from classification_metrics import evaluate_classification


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.save_dir, exist_ok=True)

    if args.manifest:
        try:
            with open(args.manifest, 'r') as f: manifest = json.load(f)
            if 'n_genes' in manifest and manifest['n_genes'] != args.n_genes:
                print(f"[manifest] n_genes {args.n_genes} -> {manifest['n_genes']}")
                args.n_genes = manifest['n_genes']
            if 'ecfp_nbits' in manifest and manifest['ecfp_nbits'] != args.ecfp_dim:
                print(f"[manifest] ecfp_dim {args.ecfp_dim} -> {manifest['ecfp_nbits']}")
                args.ecfp_dim = manifest['ecfp_nbits']
        except FileNotFoundError:
            print("[warning] manifest not found, using defaults")

    cell_features = load_data(args.cell_features)
    drug_features = load_data(args.drug_features)
    pathway_subgraphs = load_data(args.pathway_subgraphs)
    pathway_masks = load_data(args.pathway_masks)

    pathway_names = pathway_masks['pathway_names']
    if args.pathway_subset:
        with open(args.pathway_subset, 'r') as f: subset = set(json.load(f))
        pathway_names = [n for n in pathway_names if n in subset]

    canonical_gene_sets = None
    if args.pathway_reference_sizes:
        try: canonical_gene_sets = load_canonical_gene_sets(args.pathway_reference_sizes)
        except FileNotFoundError: pass
    pathway_graph = PathwayGraphBatch(pathway_subgraphs, pathway_names, device=device,
                                      canonical_gene_sets=canonical_gene_sets)

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    test_df = pd.read_csv(args.test_csv)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    lkw = dict(cell_features=cell_features, drug_features=drug_features,
               normalize_gene_expr=args.normalize_gene_expr, target_column=args.target_column,
               mol_node_dim=args.mol_node_dim, mol_edge_dim=args.mol_edge_dim,
               pos_threshold=args.pos_threshold, neg_threshold=args.neg_threshold,
               use_raw_label=args.use_raw_label)
    train_loader = get_dataloader_cls(train_df, batch_size=args.batch_size, shuffle=True,
                                       num_workers=args.num_workers, gene_noise_std=args.gene_noise_std, **lkw)
    val_loader = get_dataloader_cls(val_df, batch_size=args.batch_size, shuffle=False,
                                     num_workers=args.num_workers, **lkw)
    test_loader = get_dataloader_cls(test_df, batch_size=args.batch_size, shuffle=False,
                                      num_workers=args.num_workers, **lkw)

    train_labels = train_loader.dataset.labels.values
    n_pos, n_neg = int((train_labels==1).sum()), int((train_labels==0).sum())
    print(f"Train balance: pos {n_pos} ({n_pos/len(train_labels):.1%}) | neg {n_neg}")

    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(train_labels).to(device)
        print(f"Class weights: neg={class_weights[0]:.3f}, pos={class_weights[1]:.3f}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = DrugSynergyModelPPINoDrugClassification(args, pathway_graph).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # AdamW (decoupled weight decay)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # OneCycleLR: warmup (10%) + cosine decay, stepped per batch
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=steps_per_epoch, pct_start=0.1,
        anneal_strategy='cos')
    print(f"LR schedule: OneCycleLR (warmup 10%, cosine decay, max_lr={args.lr})")

    stopper = EarlyStopping(patience=args.patience, min_delta=args.min_delta, mode='max')
    best_ckpt = os.path.join(args.save_dir, 'best_model.pth')

    print(f"\nTraining (optimizing val {args.selection_metric.upper()})...\n")
    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0.
        train_probs, train_trues = [], []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch", leave=False)
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()

            output = model(
                gene_expr=batch['gene_expr'].to(device),
                drug_a_ecfp=batch['drug_a_ecfp'].to(device),
                drug_b_ecfp=batch['drug_b_ecfp'].to(device),
                drug_a_graph=batch['drug_a_graph'].to(device),
                drug_b_graph=batch['drug_b_graph'].to(device))

            loss = criterion(output['logit'], batch['label'].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()  # per-batch step for OneCycleLR

            total_loss += loss.item()
            train_probs.extend(output['prob'].detach().cpu().numpy())
            train_trues.extend(batch['label'].cpu().numpy())

            current_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{current_lr:.2e}")

            if batch_idx % args.log_every == 0:
                tqdm.write(f"  E{epoch} B{batch_idx}/{len(train_loader)} "
                           f"loss={loss.item():.4f} lr={current_lr:.2e}")

        nb = len(train_loader)
        tp, tt = np.array(train_probs), np.array(train_trues).astype(int)
        tauc = roc_auc_score(tt, tp) if len(set(tt)) > 1 else float('nan')
        tqdm.write(f"\nEpoch {epoch:3d} | Loss {total_loss/nb:.4f} | Train AUC {tauc:.4f}")

        vm = evaluate_classification(model, val_loader, device, verbose=False,
                                      desc=f"E{epoch} [val]", threshold=args.decision_threshold)
        vs = vm[args.selection_metric]
        tqdm.write(f"Epoch {epoch:3d} | Val AUC={vm['roc_auc']:.4f} AUPRC={vm['auprc']:.4f} "
                   f"Acc={vm['accuracy']:.4f} F1={vm['f1']:.4f} MCC={vm['mcc']:.4f}\n")

        if stopper.step(vs):
            save_checkpoint(best_ckpt, model, optimizer, epoch, vs, args,
                            metric_name=f'val_{args.selection_metric}')
            tqdm.write(f"  -> Best model saved (val {args.selection_metric}: {vs:.4f})\n")
        if stopper.should_stop:
            tqdm.write(f"Early stopping at epoch {epoch}"); break

    print("Loading best model for test evaluation...")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded epoch {ckpt['epoch']} ({ckpt['metric_name']}: {ckpt['best_val_score']:.4f})\n")
    print("Val:"); evaluate_classification(model, val_loader, device, verbose=True, threshold=args.decision_threshold)
    print("\nTest:"); evaluate_classification(model, test_loader, device, verbose=True, threshold=args.decision_threshold)


if __name__ == "__main__":
    main()
