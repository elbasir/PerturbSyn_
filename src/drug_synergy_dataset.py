"""
Classification dataset returning ECFP + molecular graph + gene_expr + label.
drug_features: {drug_name: {'graph': Data, 'ecfp': FloatTensor[ecfp_dim]}}
"""
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch, Data


class DrugSynergyClassificationDataset(Dataset):
    def __init__(self, triplets_df, cell_features, drug_features,
                 gene_noise_std=0.0, normalize_gene_expr=True,
                 target_column='synergy_loewe', mol_node_dim=92, mol_edge_dim=10,
                 pos_threshold=0.0, neg_threshold=-1.0, use_raw_label=False):
        self.cell_features = cell_features
        self.drug_features = drug_features
        self.gene_noise_std = gene_noise_std
        self.normalize_gene_expr = normalize_gene_expr
        self.target_column = target_column
        self.use_raw_label = use_raw_label or (target_column == 'label')

        if self.target_column not in triplets_df.columns:
            raise KeyError(f"target_column='{self.target_column}' not in {triplets_df.columns.tolist()}")

        values = triplets_df[self.target_column]

        if self.use_raw_label:
            unique_vals = set(values.dropna().unique().tolist())
            bad_vals = unique_vals - {0, 1, 0.0, 1.0}
            if bad_vals:
                raise ValueError(f"Raw label expects 0/1, found: {sorted(bad_vals)}")
            keep_mask = values.notna()
            n_dropped = int((~keep_mask).sum())
            self.triplets = triplets_df[keep_mask].reset_index(drop=True)
            self.labels = values[keep_mask].astype(int).reset_index(drop=True)
        else:
            is_positive = values > pos_threshold
            is_negative = values <= neg_threshold
            keep_mask = is_positive | is_negative
            n_dropped = int((~keep_mask).sum())
            self.triplets = triplets_df[keep_mask].reset_index(drop=True)
            self.labels = is_positive[keep_mask].astype(int).reset_index(drop=True)

        n_pos = int((self.labels == 1).sum())
        n_neg = len(self.labels) - n_pos
        print(f"Dataset: {len(self.triplets)} samples (dropped {n_dropped}) | "
              f"pos: {n_pos} ({n_pos/max(len(self.labels),1):.1%}) | neg: {n_neg}")

        drugs_here = set(self.triplets['drug_a']) | set(self.triplets['drug_b'])
        missing = sorted(d for d in drugs_here if d not in self.drug_features)
        if missing:
            raise KeyError(f"{len(missing)} drug(s) not in drug_features: {missing}")

        self.per_gene_std = None
        if self.gene_noise_std > 0:
            all_profiles = torch.stack([
                torch.as_tensor(v, dtype=torch.float32).view(-1) for v in cell_features.values()])
            if self.normalize_gene_expr:
                mean = all_profiles.mean(dim=1, keepdim=True)
                std = all_profiles.std(dim=1, keepdim=True)
                all_profiles = (all_profiles - mean) / (std + 1e-6)
            self.per_gene_std = all_profiles.std(dim=0)

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        row = self.triplets.iloc[idx]
        label = self.labels.iloc[idx]
        drug_a, drug_b, cell = row['drug_a'], row['drug_b'], row['cell_line']

        a_info = self.drug_features[drug_a]
        b_info = self.drug_features[drug_b]

        gene_expr = torch.as_tensor(self.cell_features[cell], dtype=torch.float32).view(-1)
        if self.normalize_gene_expr:
            gene_expr = (gene_expr - gene_expr.mean()) / (gene_expr.std() + 1e-6)
        if self.per_gene_std is not None:
            gene_expr = gene_expr + torch.randn_like(gene_expr) * self.per_gene_std * self.gene_noise_std

        return {
            'gene_expr': gene_expr,
            'drug_a_ecfp': a_info['ecfp'].float(),
            'drug_a_graph': a_info['graph'],
            'drug_b_ecfp': b_info['ecfp'].float(),
            'drug_b_graph': b_info['graph'],
            'label': torch.tensor(label, dtype=torch.long),
        }


def collate_fn_cls(batch):
    return {
        'gene_expr': torch.stack([b['gene_expr'] for b in batch]),
        'drug_a_ecfp': torch.stack([b['drug_a_ecfp'] for b in batch]),
        'drug_a_graph': Batch.from_data_list([b['drug_a_graph'] for b in batch]),
        'drug_b_ecfp': torch.stack([b['drug_b_ecfp'] for b in batch]),
        'drug_b_graph': Batch.from_data_list([b['drug_b_graph'] for b in batch]),
        'label': torch.stack([b['label'] for b in batch]),
    }


def get_dataloader_cls(triplets_df, cell_features, drug_features,
                       batch_size=32, shuffle=False, num_workers=2, gene_noise_std=0.0,
                       normalize_gene_expr=True, target_column='synergy_loewe',
                       mol_node_dim=92, mol_edge_dim=10,
                       pos_threshold=10.0, neg_threshold=0.0, use_raw_label=False):
    dataset = DrugSynergyClassificationDataset(
        triplets_df, cell_features, drug_features,
        gene_noise_std=gene_noise_std, normalize_gene_expr=normalize_gene_expr,
        target_column=target_column, mol_node_dim=mol_node_dim, mol_edge_dim=mol_edge_dim,
        pos_threshold=pos_threshold, neg_threshold=neg_threshold, use_raw_label=use_raw_label)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate_fn_cls, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available())
