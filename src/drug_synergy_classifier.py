"""
Two-path classification model:

  Path A (ECFP -> perturbation -> PPI-GAT -> AttentionPool -> "cell"):
    ECFP -> ECFPEncoder (512->512) -> perturbation contexts
    gene_expr + contexts -> PathwayPerturbation -> PPI-GAT(gat_dim=256)
    -> [batch, n_pw, 1800] -> proj(1800->1100) -> AttentionPool(1100->900)
    -> proj(900->512) -> L2 norm -> ReductionWithSkip(512->256) -> cell_vector

  Path B (TransfGNN-style classification):
    drug graphs -> TransformerConv(shared) -> gmp -> x1, x2 (128 each)
    cat(x1, x2, cell_vector) = 512 -> L2 norm -> fc1 -> fc2 -> out(2)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.nn import global_max_pool as gmp

from pathway_graph import PathwayGraphBatch
from pathway_perturbation_dual_context import PathwayPerturbationDualContext
from ppi_graph_encoder import PPIAttentionGATNoDrug
from model import ECFPEncoder, AttentionPool


class ReductionWithSkip(nn.Module):
    """512 -> 256 -> 256 with a residual skip from input (projected to 256)."""
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.main(x) + self.skip(x)


class DrugSynergyModelPPINoDrugClassification(nn.Module):

    def __init__(self, args, pathway_graph: PathwayGraphBatch):
        super().__init__()
        self.args = args
        self.pathway_graph = pathway_graph
        self.n_pathways = pathway_graph.n_pathways
        output_dim = args.hidden_dim  # 128
        gt_dropout = args.gt_dropout  # 0.05

        # ── Path A: ECFP -> perturbation -> PPI -> pool ──────────────────
        self.ecfp_encoder = ECFPEncoder(args)  # 512 -> 512
        self.pathway_pert = PathwayPerturbationDualContext(args, pathway_graph)
        self.ppi_gat = PPIAttentionGATNoDrug(args, pathway_graph)  # gat_dim=256 -> 1800

        # 1800 -> 1100 -> AttentionPool -> 900
        self.ppi_pool_proj = nn.Linear(args.ppi_out_dim, args.ppi_pool_in_dim)  # 1800->1100
        self.ppi_pool = AttentionPool(
            in_dim=args.ppi_pool_in_dim, hidden_dim=args.pool_out_dim,  # 1100->900
            dropout=args.rep_dropout)

        # 900 -> 512, L2 norm, then reduction with skip -> 256
        self.pool_proj = nn.Linear(args.pool_out_dim, 512)  # 900->512
        self.reduction = ReductionWithSkip(512, output_dim * 2, gt_dropout)  # 512->256 with skip

        # ── Path B: TransfGNN classification ─────────────────────────────
        self.drug1_gcn1 = TransformerConv(
            args.mol_node_dim, output_dim, heads=args.gt_heads,
            edge_dim=args.mol_edge_dim, dropout=gt_dropout)
        self.drug1_gcn2 = TransformerConv(
            output_dim * args.gt_heads, output_dim,
            edge_dim=args.mol_edge_dim, dropout=gt_dropout)
        self.drug1_fc_g1 = nn.Linear(output_dim, output_dim)

        # Combined layers (128 + 128 + 256 = 512)
        self.fc1 = nn.Linear(output_dim * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.out = nn.Linear(128, 2)
        self.relu = nn.ReLU()
        self.cls_dropout = nn.Dropout(gt_dropout)

    def _encode_drug_graph(self, data):
        x = data.x.float()
        ei, ea, batch = data.edge_index, data.edge_attr, data.batch
        x = F.relu(self.drug1_gcn1(x, ei, edge_attr=ea))
        x = F.relu(self.drug1_gcn2(x, ei, edge_attr=ea))
        x = F.dropout(x, p=0.1, training=self.training)
        x = gmp(x, batch)
        x = self.relu(self.drug1_fc_g1(x))
        return x  # [batch, 128]

    def forward(self, gene_expr, drug_a_ecfp, drug_b_ecfp,
                drug_a_graph, drug_b_graph, return_attn=False):

        # Path A: ECFP perturbation -> PPI -> pool -> cell
        drug_a_pert_ctx = self.ecfp_encoder(drug_a_ecfp)  # [batch, 512]
        drug_b_pert_ctx = self.ecfp_encoder(drug_b_ecfp)  # [batch, 512]

        unified_perturbed, _, attn_unified = self.pathway_pert(
            gene_expr, drug_a_pert_ctx, drug_b_pert_ctx)

        ppi_reps = self.ppi_gat(unified_perturbed)          # [batch, n_pathways, 1800]
        ppi_reps = self.ppi_pool_proj(ppi_reps)             # [batch, n_pathways, 1100]
        ppi_pooled, ppi_importance = self.ppi_pool(         # [batch, 900]
            ppi_reps, return_weights=True)

        cell = F.normalize(self.pool_proj(ppi_pooled), 2, 1)  # 900->512, L2 norm
        cell_vector = self.reduction(cell)                     # [batch, 256] with skip

        # Path B: TransfGNN classification
        x1 = self._encode_drug_graph(drug_a_graph)  # [batch, 128]
        x2 = self._encode_drug_graph(drug_b_graph)  # [batch, 128]

        # Concat + classify
        xc = torch.cat((x1, x2, cell_vector), 1)  # [batch, 512]
        xc = F.normalize(xc, 2, 1)
        xc = self.fc1(xc)
        xc = self.relu(xc)
        xc = self.cls_dropout(xc)
        xc = self.fc2(xc)
        xc = self.relu(xc)
        logit = self.out(xc)  # [batch, 2]

        out = {
            "logit": logit,
            "prob": F.softmax(logit, dim=1)[:, 1],
        }
        if return_attn:
            out["attention"] = attn_unified
            out["ppi_importance"] = ppi_importance
        return out
