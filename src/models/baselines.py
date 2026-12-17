"""Forecasting baselines: Persistence, Per-Edge MLP, and Simple Graph Encoder (Week 4)."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


class PersistencePredictor:
    """Baseline predicting future link utilization equals current observed utilization."""

    def predict_raw(self, raw_data: Data) -> torch.Tensor:
        # Column index 2 in edge_attr is current_utilization.
        return raw_data.edge_attr[:, 2].clone()


class PerEdgeMLPPredictor(nn.Module):
    """Non-graph per-edge MLP baseline using [x_src, x_dst, edge_attr] features."""

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        in_dim = 2 * node_dim + edge_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        src, dst = data.edge_index[0], data.edge_index[1]
        pair_feats = torch.cat([data.x[src], data.x[dst], data.edge_attr], dim=-1)
        return self.net(pair_feats).squeeze(-1)


class SimpleGraphEncoderPredictor(nn.Module):
    """Simpler 1-hop GCN node encoder + linear edge head baseline."""

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.conv1 = GCNConv(node_dim, hidden_dim)
        self.act = nn.GELU()
        self.edge_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        h = self.act(self.conv1(data.x, data.edge_index))
        src, dst = data.edge_index[0], data.edge_index[1]
        feats = torch.cat([h[src], h[dst], data.edge_attr], dim=-1)
        return self.edge_head(feats).squeeze(-1)
