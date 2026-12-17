"""Inference wrapper mapping PyG predictions back to directed link keys (Week 5)."""

from __future__ import annotations

from typing import Mapping, Sequence

import networkx as nx
import torch
from torch_geometric.data import Data

from src.dataset.pyg_dataset import build_snapshot_graph_data
from src.dataset.splits import GraphFeatureScaler
from src.models.gnn import EdgeAwareGNN, GNNEnsemble
from src.routing.base import DirectedEdge, FlowDemand, LinkState


def predict_link_utilization(
    model: EdgeAwareGNN | GNNEnsemble,
    graph_data: Data,
) -> dict[DirectedEdge, float]:
    """Run inference on a single PyG Data snapshot and return (src, dst) -> predicted utilization."""
    edge_keys: list[DirectedEdge] = [(str(e[0]), str(e[1])) for e in getattr(graph_data, "edge_keys")]
    if isinstance(model, GNNEnsemble):
        mean_pred, _, _ = model.predict(graph_data)
        preds = mean_pred.cpu().tolist()
    else:
        model.eval()
        with torch.no_grad():
            preds = model(graph_data).cpu().tolist()
    return {edge: float(val) for edge, val in zip(edge_keys, preds)}


class GNNLinkPredictor:
    """Callable predictor adapter connecting GNNEnsemble + GraphFeatureScaler to SDNControlPlane."""

    def __init__(
        self,
        ensemble: GNNEnsemble,
        scaler: GraphFeatureScaler,
    ) -> None:
        self.ensemble = ensemble
        self.scaler = scaler
        self.prev_util: dict[DirectedEdge, float] = {}

    def __call__(
        self,
        topology: nx.Graph,
        link_states: Mapping[DirectedEdge, LinkState],
        flows: Sequence[FlowDemand],
    ) -> tuple[dict[DirectedEdge, float], dict[DirectedEdge, float]]:
        del flows  # Observed topology + link state features drive the state-based GNN.
        deltas = {
            edge: state.utilization - self.prev_util.get(edge, state.utilization)
            for edge, state in link_states.items()
        }
        raw_data = build_snapshot_graph_data(
            topology=topology,
            link_states=link_states,
            util_deltas=deltas,
            include_targets=False,
        )
        scaled_data = self.scaler.transform_graph(raw_data)
        mean_pred, _, cal_risk = self.ensemble.predict(scaled_data)

        edge_keys: list[DirectedEdge] = [(str(e[0]), str(e[1])) for e in raw_data.edge_keys]
        pred_map = {edge: max(0.0, float(val)) for edge, val in zip(edge_keys, mean_pred.cpu().tolist())}
        risk_map = {edge: max(0.0, float(val)) for edge, val in zip(edge_keys, cal_risk.cpu().tolist())}

        for edge, state in link_states.items():
            self.prev_util[edge] = state.utilization

        return pred_map, risk_map
