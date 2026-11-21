"""
Core building blocks:
  - NormLinear, get_activation_function
  - ECFPEncoder: ECFP (512) -> 512 (same dim, for pathway perturbation)
  - AttentionPool: pools per-pathway reps -> pool_out_dim
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_activation_function(name='relu'):
    if name.lower() == 'gelu': return nn.GELU()
    return nn.ReLU()


class NormLinear(nn.Module):
    def __init__(self, in_features, out_features, norm=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features) if norm else None

    def forward(self, x):
        x = self.linear(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


class ECFPEncoder(nn.Module):
    """Projects ECFP fingerprint 512 -> 512 for pathway perturbation context."""
    def __init__(self, args):
        super().__init__()
        dim = args.ecfp_dim  # 512
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

    def forward(self, ecfp):
        return self.net(ecfp)


class AttentionPool(nn.Module):
    """Pools [batch, n_items, in_dim] -> [batch, hidden_dim] via learned query attention."""
    def __init__(self, in_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.key_proj = nn.Linear(in_dim, hidden_dim)
        self.value_proj = nn.Linear(in_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.scale = hidden_dim ** 0.5

    def forward(self, x, return_weights=False):
        batch = x.size(0)
        k = self.key_proj(x)
        v = self.value_proj(x)
        q = self.query.expand(batch, -1, -1)
        scores = torch.einsum('bqd,bnd->bqn', q, k) / self.scale
        weights = scores.softmax(dim=-1)
        weights = self.attn_dropout(weights)
        pooled = torch.einsum('bqn,bnd->bqd', weights, v).squeeze(1)
        if return_weights:
            return pooled, weights.squeeze(1)
        return pooled
