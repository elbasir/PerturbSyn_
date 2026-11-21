import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Drug Synergy Prediction Model")

    # --- Data paths ---
    parser.add_argument('--cell_features', type=str, default='data/cell_features.pt')
    parser.add_argument('--drug_features', type=str, default='data/drug_features.pt',
                         help='Precomputed dict {drug_name: {graph: Data, ecfp: Tensor}}')
    parser.add_argument('--pathway_subgraphs', type=str, default='data/pathway_subgraphs.pt')
    parser.add_argument('--pathway_masks', type=str, default='data/pathway_masks.pt')
    parser.add_argument('--ppi_topology', type=str, default='data/ppi_topology.pt')
    parser.add_argument('--manifest', type=str, default='data/manifest.json')
    parser.add_argument('--pathway_reference_sizes', type=str, default='data/pathways_filtered.pkl')
    parser.add_argument('--pathway_subset', type=str, default=None)
    parser.add_argument('--train_csv', type=str, default='data/train.csv')
    parser.add_argument('--val_csv', type=str, default='data/val.csv')
    parser.add_argument('--test_csv', type=str, default='data/test.csv')
    parser.add_argument('--target_column', type=str, default='synergy_zip',
                         choices=['synergy_zip','synergy_loewe','synergy_bliss','label'])

    # --- Classification ---
    parser.add_argument('--use_raw_label', action='store_true', default=False)
    parser.add_argument('--pos_threshold', type=float, default=0.0)
    parser.add_argument('--neg_threshold', type=float, default=-1.0)
    parser.add_argument('--use_class_weights', action='store_true', default=False,
                         help='If set, weight classes in CrossEntropyLoss by inverse frequency. '
                              'Off by default (matching SynergyGTN unweighted CE).')
    parser.add_argument('--decision_threshold', type=float, default=0.5)
    parser.add_argument('--selection_metric', type=str, default='auprc',
                         choices=['roc_auc','auprc','accuracy','precision','recall',
                                  'balanced_accuracy','mcc','f1','specificity'])

    # --- Model architecture ---
    parser.add_argument('--ecfp_dim', type=int, default=512)
    parser.add_argument('--mol_node_dim', type=int, default=92)
    parser.add_argument('--mol_edge_dim', type=int, default=10)
    parser.add_argument('--gt_heads', type=int, default=10)
    parser.add_argument('--gt_dropout', type=float, default=0.05)
    parser.add_argument('--n_genes', type=int, default=16365)
    parser.add_argument('--normalize_gene_expr', action='store_true', default=True)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--gat_hidden_dim', type=int, default=256,
                         help='Internal hidden dim for PPI-GAT layers (separate from global '
                              'hidden_dim to avoid bottleneck before the 1800-dim projection).')
    parser.add_argument('--pool_out_dim', type=int, default=900)
    parser.add_argument('--ppi_out_dim', type=int, default=1800,
                         help='PPI-GAT output projected to this dim per pathway.')
    parser.add_argument('--ppi_pool_in_dim', type=int, default=1100,
                         help='Projection from ppi_out_dim before AttentionPool.')
    parser.add_argument('--pathway_rep_dim', type=int, default=64)
    parser.add_argument('--pool_mode', type=str, default='attention', choices=['attention','concat'])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--gat_dropout', type=float, default=0.1)
    parser.add_argument('--rep_dropout', type=float, default=0.1)
    parser.add_argument('--gene_noise_std', type=float, default=0.0)
    parser.add_argument('--activation', type=str, default='relu')
    parser.add_argument('--norm', action='store_true', default=True)

    # --- Training ---
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--min_delta', type=float, default=1e-4)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--log_every', type=int, default=50)

    args, _ = parser.parse_known_args()
    return args
