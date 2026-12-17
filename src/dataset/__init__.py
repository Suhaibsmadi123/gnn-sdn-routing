"""Telemetry parsing, future labeling, topology-disjoint splits, and PyG graph dataset."""

from src.dataset.pyg_dataset import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    build_pyg_dataset,
    build_snapshot_graph_data,
    summarize_dataset,
)
from src.dataset.splits import (
    GraphFeatureScaler,
    TopologySplitManifest,
    assert_no_topology_leakage,
    load_split_manifest,
)
from src.dataset.telemetry import (
    build_future_utilization_labels,
    recompute_utilization_from_counters,
    utilization_from_counters,
)

__all__ = [
    "EDGE_FEATURE_DIM",
    "GraphFeatureScaler",
    "NODE_FEATURE_DIM",
    "TopologySplitManifest",
    "assert_no_topology_leakage",
    "build_future_utilization_labels",
    "build_pyg_dataset",
    "build_snapshot_graph_data",
    "load_split_manifest",
    "recompute_utilization_from_counters",
    "summarize_dataset",
    "utilization_from_counters",
]
