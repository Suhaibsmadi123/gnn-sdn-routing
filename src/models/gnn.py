"""Edge-aware Message Passing GNN and calibrated ensemble uncertainty (Weeks 4 & 6)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing


class EdgeAwareMPLayer(MessagePassing):
    """Directed edge-aware message-passing block updating both node and edge embeddings."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__(aggr="mean")
        self.msg_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        agg = self.propagate(edge_index, h=h, e=e)
        h_next = self.node_norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))

        src, dst = edge_index[0], edge_index[1]
        e_next = self.edge_norm(e + self.edge_mlp(torch.cat([h_next[src], h_next[dst], e], dim=-1)))
        return h_next, e_next

    def message(self, h_i: torch.Tensor, h_j: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return self.msg_mlp(torch.cat([h_i, h_j, e], dim=-1))


class EdgeAwareGNN(nn.Module):
    """Edge-aware message-passing GNN predicting future directed link utilization."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [EdgeAwareMPLayer(hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.decoder = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: Data) -> torch.Tensor:
        h = self.node_encoder(data.x)
        e = self.edge_encoder(data.edge_attr)
        for layer in self.layers:
            h, e = layer(h, data.edge_index, e)
        src, dst = data.edge_index[0], data.edge_index[1]
        edge_repr = torch.cat([h[src], h[dst], e], dim=-1)
        return self.decoder(edge_repr).squeeze(-1)


@dataclass
class ResidualUncertaintyCalibrator:
    """Conformal/residual scaling of ensemble disagreement calibrated on validation topologies."""

    scale_factor: float = 1.0
    epsilon: float = 1e-3
    target_coverage: float = 0.90

    def fit(
        self,
        predictions: Sequence[float] | np.ndarray,
        uncertainties: Sequence[float] | np.ndarray,
        targets: Sequence[float] | np.ndarray,
    ) -> "ResidualUncertaintyCalibrator":
        preds = np.asarray(predictions, dtype=float)
        stds = np.maximum(np.asarray(uncertainties, dtype=float), self.epsilon)
        ys = np.asarray(targets, dtype=float)
        if preds.size == 0:
            raise ValueError("Cannot calibrate uncertainty on empty validation predictions.")
        scores = np.abs(ys - preds) / stds
        self.scale_factor = float(np.quantile(scores, self.target_coverage))
        return self

    def calibrate(self, raw_uncertainty: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(raw_uncertainty, torch.Tensor):
            return self.scale_factor * torch.clamp(raw_uncertainty, min=self.epsilon)
        return self.scale_factor * np.maximum(raw_uncertainty, self.epsilon)

    def save(self, path: str | Path) -> None:
        payload = {
            "scale_factor": self.scale_factor,
            "epsilon": self.epsilon,
            "target_coverage": self.target_coverage,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ResidualUncertaintyCalibrator":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


class GNNEnsemble:
    """Deep ensemble of EdgeAwareGNN checkpoints providing mean predictions and calibrated uncertainty."""

    def __init__(
        self,
        models: Sequence[EdgeAwareGNN],
        calibrator: ResidualUncertaintyCalibrator | None = None,
    ) -> None:
        if not models:
            raise ValueError("GNNEnsemble requires at least one model.")
        self.models = list(models)
        self.calibrator = calibrator or ResidualUncertaintyCalibrator()

    @torch.no_grad()
    def predict(self, data: Data) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mean_prediction, raw_std, calibrated_risk) for each directed edge."""
        preds = []
        for model in self.models:
            model.eval()
            preds.append(model(data))
        stacked = torch.stack(preds, dim=0)
        mean_pred = stacked.mean(dim=0)
        raw_std = stacked.std(dim=0, unbiased=False) if len(self.models) > 1 else torch.zeros_like(mean_pred)
        calibrated_risk = self.calibrator.calibrate(raw_std)
        assert isinstance(calibrated_risk, torch.Tensor)
        return mean_pred, raw_std, calibrated_risk
