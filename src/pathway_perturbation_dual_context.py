"""
Pathway perturbation with dual drug context. CellContextEncoder has been REMOVED --
the gating network sees [drug_emb, coverage, gene_expr_pathway] only, no cell_ctx.

The unified output (one perturbation per unique gene via first-owner deduplication)
is unchanged.
"""
import torch
import torch.nn as nn

from pathway_graph import PathwayGraphBatch
from model import NormLinear, get_activation_function


class PathwayAttentionDualContext(nn.Module):
    """
    For a SINGLE pathway: given BOTH drugs' context vectors, this pathway's coverage
    ratio, and this pathway's raw gene-expression slice, produces a positive/negative
    gated perturbation. No cell_ctx, no IC50.
    """

    def __init__(self, args, pathway_size):
        super().__init__()
        activation = get_activation_function(args.activation)
        self.dropout = nn.Dropout(args.dropout)
        self.pathway_size = pathway_size

        transform_dim = max(pathway_size // 4, 8)

        # Joint drug context (drug_a_ctx || drug_b_ctx) -> compressed
        # Each drug context is ecfp_dim (512) from ECFPEncoder
        self.drug_transform = nn.Sequential(
            NormLinear(args.ecfp_dim * 2, transform_dim, args.norm),
            activation,
        )

        # Input: drug_emb + coverage(1) + gene_expr_pathway
        # (cell_ctx removed)
        attn_in = transform_dim + 1 + pathway_size
        self.attn_net = nn.Sequential(
            NormLinear(attn_in, pathway_size * 2, args.norm),
            activation,
            nn.Dropout(args.dropout),
            NormLinear(pathway_size * 2, pathway_size * 2, args.norm),
        )

        self.pos_gate = nn.Sigmoid()
        self.neg_gate = nn.Sigmoid()

    def forward(self, drug_a_ctx, drug_b_ctx, coverage, gene_expr_pathway):
        joint_drug_ctx = torch.cat([drug_a_ctx, drug_b_ctx], dim=1)
        drug_emb = self.drug_transform(joint_drug_ctx)

        concat = torch.cat([drug_emb, coverage, gene_expr_pathway], dim=1)
        raw = self.attn_net(concat)
        pos, neg = torch.chunk(raw, 2, dim=1)

        pos_gate = self.pos_gate(pos)
        neg_gate = self.neg_gate(neg)

        perturbed = gene_expr_pathway * pos_gate - gene_expr_pathway * neg_gate * 0.5
        attn = (pos_gate - neg_gate * 0.5).tanh()

        return perturbed, attn


class PathwayPerturbationDualContext(nn.Module):
    """
    Runs 54 independent pathway attention networks, then produces:
      - unified_perturbed [batch, n_unique_nodes]
      - pathway_reps [batch, n_pathways, rep_dim]
      - attn_unified [batch, n_unique_nodes]
    """

    def __init__(self, args, pathway_graph: PathwayGraphBatch):
        super().__init__()
        self.pathway_graph = pathway_graph
        self.n_pathways = pathway_graph.n_pathways
        self.rep_dim = args.pathway_rep_dim

        for i, size in enumerate(pathway_graph.sizes):
            self.add_module(f"pathway_attn_{i}", PathwayAttentionDualContext(args, size))

        self.pool = nn.AdaptiveAvgPool1d(self.rep_dim)
        self.rep_dropout = nn.Dropout(args.rep_dropout)

        n_dupes = pathway_graph.total_nodes - pathway_graph.n_unique_nodes
        print(f"[PathwayPerturbationDualContext] {pathway_graph.n_unique_nodes} unique genes "
              f"across {pathway_graph.n_pathways} pathways ({n_dupes} duplicates -> first-owner). "
              f"No cell_ctx conditioning.")

    def forward(self, gene_expr, drug_a_ctx, drug_b_ctx):
        """
        gene_expr: [batch, n_genes]
        drug_a_ctx: [batch, hidden_dim]
        drug_b_ctx: [batch, hidden_dim]
        (cell_ctx removed)

        Returns:
            unified_perturbed: [batch, n_unique_nodes]
            pathway_reps:      [batch, n_pathways, rep_dim]
            attn_unified:      [batch, n_unique_nodes]
        """
        offsets = self.pathway_graph.offsets
        batch_size = gene_expr.size(0)
        perturbed_list, attn_list = [], []

        for i in range(self.n_pathways):
            start, end = offsets[i], offsets[i + 1]
            gene_ids = self.pathway_graph.gene_index[start:end]
            current = gene_expr[:, gene_ids]

            coverage_i = self.pathway_graph.coverage_ratio[i].expand(batch_size, 1)
            module = getattr(self, f"pathway_attn_{i}")
            perturbed, attn = module(drug_a_ctx, drug_b_ctx, coverage_i, current)

            perturbed_list.append(perturbed)
            attn_list.append(attn)

        perturbed_full = torch.cat(perturbed_list, dim=1)   # [batch, total_nodes]
        attn_full = torch.cat(attn_list, dim=1)             # [batch, total_nodes]

        # Extract unified vectors via first-owner gather
        owner_pos = self.pathway_graph.owner_global_pos
        unified_perturbed = perturbed_full[:, owner_pos]
        attn_unified = attn_full[:, owner_pos]

        # Compute pathway_reps with owner-propagated values
        gene_ids = self.pathway_graph.gene_index
        unified_ids = self.pathway_graph.unified_gene_index
        pos_in_unified = torch.searchsorted(unified_ids, gene_ids)
        propagated = unified_perturbed[:, pos_in_unified]

        rep_list = []
        for i in range(self.n_pathways):
            start, end = offsets[i], offsets[i + 1]
            pathway_slice = propagated[:, start:end]
            rep_list.append(self.pool(pathway_slice.unsqueeze(1)).squeeze(1))

        pathway_reps = self.rep_dropout(torch.stack(rep_list, dim=1))

        return unified_perturbed, pathway_reps, attn_unified
