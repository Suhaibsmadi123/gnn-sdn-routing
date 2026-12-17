"""Tests for telemetry counter math, gap-safe labeling, PyG tensors, and GNN models."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import pytest
import torch

from src.dataset.pyg_dataset import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, build_pyg_dataset
from src.dataset.splits import GraphFeatureScaler, assert_no_topology_leakage
from src.dataset.telemetry import build_future_utilization_labels, utilization_from_counters
from src.models.baselines import PerEdgeMLPPredictor, PersistencePredictor, SimpleGraphEncoderPredictor
from src.models.gnn import EdgeAwareGNN, ResidualUncertaintyCalibrator
from src.models.inference import GNNLinkPredictor, predict_link_utilization
from src.models.train import train_gnn_ensemble, train_model
from src.simulation.runner import run_experiment
from src.topology.capacity import assign_capacities


def test_utilization_from_counters_validation() -> None:
    rate, util = utilization_from_counters(1_000_000, 13_500_000, dt_seconds=5.0, capacity_mbps=100.0)
    assert rate == pytest.approx(20.0)
    assert util == pytest.approx(0.20)

    with pytest.raises(ValueError, match="Counter reset"):
        utilization_from_counters(500, 400, dt_seconds=5.0, capacity_mbps=100.0)

    with pytest.raises(ValueError, match="Bad interval"):
        utilization_from_counters(0, 100, dt_seconds=0.0, capacity_mbps=100.0)


def test_future_labels_respect_timestamp_gaps() -> None:
    # Gap at t=10s: t=0s should NOT pair with t=15s under horizon=10s!
    df = pd.DataFrame(
        [
            {
                "topology_id": "T1",
                "scenario_id": "s1",
                "routing_policy": "dijkstra",
                "traffic_seed": 1,
                "src_switch": "0",
                "dst_switch": "1",
                "port_id": 1,
                "capacity_mbps": 100.0,
                "link_status": 1,
                "tx_bytes": 0,
                "rx_bytes": 0,
                "traffic_mbps": 10.0,
                "utilization": 0.10,
                "timestamp": 0.0,
            },
            {
                "topology_id": "T1",
                "scenario_id": "s1",
                "routing_policy": "dijkstra",
                "traffic_seed": 1,
                "src_switch": "0",
                "dst_switch": "1",
                "port_id": 1,
                "capacity_mbps": 100.0,
                "link_status": 1,
                "tx_bytes": 1000,
                "rx_bytes": 1000,
                "traffic_mbps": 20.0,
                "utilization": 0.20,
                "timestamp": 5.0,
            },
            {
                "topology_id": "T1",
                "scenario_id": "s1",
                "routing_policy": "dijkstra",
                "traffic_seed": 1,
                "src_switch": "0",
                "dst_switch": "1",
                "port_id": 1,
                "capacity_mbps": 100.0,
                "link_status": 1,
                "tx_bytes": 3000,
                "rx_bytes": 3000,
                "traffic_mbps": 50.0,
                "utilization": 0.50,
                "timestamp": 15.0,
            },
        ]
    )
    labeled = build_future_utilization_labels(df, horizon_s=10.0, tolerance_s=0.5)
    # Only t=5.0 -> t=15.0 is an exact 10s match; t=0.0 is excluded due to missing t=10.0.
    assert len(labeled) == 1
    assert float(labeled.iloc[0]["timestamp"]) == 5.0
    assert float(labeled.iloc[0]["future_utilization"]) == pytest.approx(0.50)


def test_no_topology_leakage_assertion() -> None:
    d1 = pd.DataFrame({"topology_id": ["A"]})
    d2 = pd.DataFrame({"topology_id": ["B"]})
    d3 = pd.DataFrame({"topology_id": ["A"]})
    with pytest.raises(ValueError, match="Train/test topology overlap"):
        assert_no_topology_leakage(d1, d2, d3)


def test_pyg_dataset_training_and_gnn_inference() -> None:
    g1 = assign_capacities(nx.cycle_graph(5), seed=11, profile="heterogeneous")
    g1.graph["topology_id"] = "Cycle5"
    g1 = nx.relabel_nodes(g1, {n: str(n) for n in g1.nodes()})

    g2 = assign_capacities(nx.wheel_graph(6), seed=22, profile="heterogeneous")
    g2.graph["topology_id"] = "Wheel6"
    g2 = nx.relabel_nodes(g2, {n: str(n) for n in g2.nodes()})

    t1 = run_experiment("dijkstra", "medium", seed=1, topology=g1, duration_s=35.0, interval_s=5.0).telemetry_df
    t2 = run_experiment("dijkstra", "medium", seed=2, topology=g2, duration_s=35.0, interval_s=5.0).telemetry_df

    l1 = build_future_utilization_labels(t1, horizon_s=10.0)
    l2 = build_future_utilization_labels(t2, horizon_s=10.0)

    train_raw = build_pyg_dataset(l1, {"Cycle5": g1})
    val_raw = build_pyg_dataset(l2, {"Wheel6": g2})
    assert train_raw and val_raw

    scaler = GraphFeatureScaler().fit(train_raw)
    train_sc = scaler.transform(train_raw)
    val_sc = scaler.transform(val_raw)

    mlp_res = train_model(
        lambda: PerEdgeMLPPredictor(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=32),
        train_sc,
        val_sc,
        epochs=6,
    )
    sgnn_res = train_model(
        lambda: SimpleGraphEncoderPredictor(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=32),
        train_sc,
        val_sc,
        epochs=6,
    )
    ens, _ = train_gnn_ensemble(
        NODE_FEATURE_DIM,
        EDGE_FEATURE_DIM,
        train_sc,
        val_sc,
        seeds=(11, 22),
        hidden_dim=32,
        num_layers=2,
        epochs=6,
    )
    assert isinstance(mlp_res.model, PerEdgeMLPPredictor)
    assert isinstance(sgnn_res.model, SimpleGraphEncoderPredictor)
    assert isinstance(ens.calibrator, ResidualUncertaintyCalibrator)
    assert len(PersistencePredictor().predict_raw(val_raw[0])) == val_raw[0].edge_index.size(1)

    pred_map = predict_link_utilization(ens, val_sc[0])
    assert len(pred_map) == val_sc[0].edge_index.size(1)

    # Verify closed-loop GNN routing integration end-to-end.
    predictor = GNNLinkPredictor(ensemble=ens, scaler=scaler)
    sim_res = run_experiment(
        method="gnn_reliable",
        scenario="bursty",
        seed=5,
        topology=g2,
        duration_s=25.0,
        interval_s=5.0,
        predictor_fn=predictor,
    )
    assert sim_res.summary["method"] == "gnn_reliable"
    assert sim_res.summary["throughput_mbps"] > 0.0
