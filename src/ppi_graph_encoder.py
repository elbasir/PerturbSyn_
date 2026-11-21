"""
PPIAttentionGATNoDrug: GAT over a single unified PPI graph (all pathway genes,
no duplicates). Uses gat_hidden_dim (256) internally for richer representations
before projecting to ppi_out_dim (1800).

No drug context -- node features are purely perturbed gene values.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from pathway_graph import PathwayGraphBatch


class PPIAttentionGATNoDrug(nn.Module):
    """
    Input:  unified_perturbed [batch, n_unique_nodes]
    Output: ppi_reps [batch, n_pathways, ppi_out_dim]
    """

    def __init__(self, args, pathway_graph: PathwayGraphBatch):
        super().__init__()
        self.pathway_graph = pathway_graph
        gat_dim = args.gat_hidden_dim  # 256 (wider than global hidden_dim=128)

        in_dim = 1  # perturbed gene value only
        self.input_proj = nn.Linear(in_dim, gat_dim)
        self.input_dropout = nn.Dropout(args.dropout)
        self.gat1 = GATConv(gat_dim, gat_dim // 4, heads=4,
                            dropout=args.gat_dropout)
        self.gat2 = GATConv(gat_dim, gat_dim, heads=1,
                            dropout=args.gat_dropout)

        # Project from gat_dim to ppi_out_dim (256 -> 1800)
        self.out_proj = nn.Linear(gat_dim, args.ppi_out_dim)
        self.rep_dropout = nn.Dropout(args.rep_dropout)

        print(f"[PPIAttentionGATNoDrug] Unified PPI: {pathway_graph.n_unique_nodes} nodes, "
              f"{pathway_graph.unified_edge_index.size(1)} edges. "
              f"GAT dim: {gat_dim} -> output: {args.ppi_out_dim}")

    def forward(self, unified_perturbed):
        """
        unified_perturbed: [batch, n_unique_nodes]
        Returns: [batch, n_pathways, ppi_out_dim]
        """
        batch_size = unified_perturbed.size(0)
        n_nodes = self.pathway_graph.n_unique_nodes

        node_val = unified_perturbed.unsqueeze(-1)
        x = self.input_dropout(self.input_proj(node_val))    # [batch, n_nodes, gat_dim]
        x = x.reshape(batch_size * n_nodes, -1)

        edge_index = self.pathway_graph.tiled_unified_edge_index(batch_size)

        x = F.elu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)

        x = x.view(batch_size, n_nodes, -1)  # [batch, n_nodes, gat_dim]

        reps = []
        for i in range(self.pathway_graph.n_pathways):
            node_ids = self.pathway_graph.pathway_unified_nodes[i]
            pathway_nodes = x[:, node_ids, :]
            reps.append(pathway_nodes.mean(dim=1))  # [batch, gat_dim]

        reps = torch.stack(reps, dim=1)    # [batch, n_pathways, gat_dim]
        reps = self.out_proj(reps)         # [batch, n_pathways, ppi_out_dim]
        return self.rep_dropout(reps)
