"""Convert time-aligned telemetry snapshots into PyTorch Geometric Data tensors."""

from __future__ import annotations

from typing import Mapping, Sequence

import networkx as nx
import pandas as pd
import torch
from torch_geometric.data import Data

from src.routing.base import DirectedEdge, LinkState


NODE_FEATURE_DIM = 6
EDGE_FEATURE_DIM = 6


def build_snapshot_graph_data(
    topology: nx.Graph,
    snapshot_rows: pd.DataFrame | None = None,
    link_states: Mapping[DirectedEdge, LinkState] | None = None,
    util_deltas: Mapping[DirectedEdge, float] | None = None,
    include_targets: bool = True,
) -> Data:
    """Build a directed PyG Data(x, edge_index, edge_attr, y) sample from a snapshot.

    Edge order is kept strictly identical across ``edge_index``, ``edge_attr``, ``y``,
    and ``edge_keys`` so model outputs map unambiguously back to directed links.
    """
    node_ids = sorted(str(n) for n in topology.nodes())
    node_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    num_nodes = len(node_ids)

    row_lookup: dict[DirectedEdge, pd.Series] = {}
    if snapshot_rows is not None:
        for _, row in snapshot_rows.iterrows():
            row_lookup[(str(row["src_switch"]), str(row["dst_switch"]))] = row

    # Enumerate directed edges in canonical sorted order.
    directed_edges: list[DirectedEdge] = []
    if topology.is_directed():
        directed_edges = sorted((str(u), str(v)) for u, v in topology.edges())
    else:
        edge_set: set[DirectedEdge] = set()
        for u, v in topology.edges():
            su, sv = str(u), str(v)
            edge_set.add((su, sv))
            edge_set.add((sv, su))
        directed_edges = sorted(edge_set)

    out_utils: list[list[float]] = [[] for _ in range(num_nodes)]
    in_utils: list[list[float]] = [[] for _ in range(num_nodes)]
    out_caps: list[float] = [0.0 for _ in range(num_nodes)]
    out_up_counts: list[int] = [0 for _ in range(num_nodes)]
    out_total_counts: list[int] = [0 for _ in range(num_nodes)]

    src_indices: list[int] = []
    dst_indices: list[int] = []
    edge_attrs: list[list[float]] = []
    targets: list[float] = []

    for u, v in directed_edges:
        u_idx, v_idx = node_to_idx[u], node_to_idx[v]
        src_indices.append(u_idx)
        dst_indices.append(v_idx)

        base_attrs = topology.get_edge_data(u, v) or topology.get_edge_data(v, u) or {}
        if (u, v) in row_lookup:
            r = row_lookup[(u, v)]
            cap = float(r["capacity_mbps"])
            delay = float(base_attrs.get("delay_ms", 2.0))
            util = float(r["utilization"])
            rate_mbps = float(r["traffic_mbps"])
            status = float(r["link_status"])
            delta_u = float(r.get("util_delta_prev", 0.0))
            if include_targets and "future_utilization" in r:
                targets.append(float(r["future_utilization"]))
        elif link_states is not None and (u, v) in link_states:
            st = link_states[(u, v)]
            cap = float(st.capacity_mbps)
            delay = float(st.delay_ms)
            util = float(st.utilization)
            rate_mbps = util * cap
            status = 1.0 if st.up else 0.0
            delta_u = float(util_deltas.get((u, v), 0.0)) if util_deltas else 0.0
        else:
            cap = float(base_attrs.get("capacity_mbps", 100.0))
            delay = float(base_attrs.get("delay_ms", 2.0))
            util = 0.0
            rate_mbps = 0.0
            status = 1.0
            delta_u = 0.0

        edge_attrs.append([cap, delay, util, rate_mbps, status, delta_u])

        out_utils[u_idx].append(util)
        in_utils[v_idx].append(util)
        out_caps[u_idx] += cap
        out_total_counts[u_idx] += 1
        if status > 0.5:
            out_up_counts[u_idx] += 1

    node_features: list[list[float]] = []
    denom_deg = max(num_nodes - 1, 1)
    for i in range(num_nodes):
        deg = out_total_counts[i]
        mean_out_u = sum(out_utils[i]) / len(out_utils[i]) if out_utils[i] else 0.0
        max_out_u = max(out_utils[i]) if out_utils[i] else 0.0
        mean_in_u = sum(in_utils[i]) / len(in_utils[i]) if in_utils[i] else 0.0
        norm_cap = out_caps[i] / (100.0 * max(deg, 1))
        up_frac = out_up_counts[i] / max(deg, 1)
        node_features.append([deg / denom_deg, mean_out_u, max_out_u, mean_in_u, norm_cap, up_frac])

    data = Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=torch.tensor([src_indices, dst_indices], dtype=torch.long),
        edge_attr=torch.tensor(edge_attrs, dtype=torch.float32),
    )
    if targets:
        data.y = torch.tensor(targets, dtype=torch.float32)

    data.node_ids = node_ids
    data.edge_keys = directed_edges
    data.topology_id = str(topology.graph.get("topology_id", "unknown"))
    if snapshot_rows is not None and not snapshot_rows.empty:
        data.scenario_id = str(snapshot_rows["scenario_id"].iloc[0])
        data.timestamp = float(snapshot_rows["timestamp"].iloc[0])
        data.routing_policy = str(snapshot_rows["routing_policy"].iloc[0])
    return data


def build_pyg_dataset(
    labeled_df: pd.DataFrame,
    topologies: Mapping[str, nx.Graph],
) -> list[Data]:
    """Group a labeled telemetry DataFrame into per-snapshot PyG Data samples."""
    if labeled_df.empty:
        return []

    samples: list[Data] = []
    group_cols = ["topology_id", "scenario_id", "routing_policy", "traffic_seed", "timestamp"]
    for keys, snap_df in labeled_df.groupby(group_cols, sort=True):
        topo_id = str(keys[0])
        if topo_id not in topologies:
            raise KeyError(f"Topology {topo_id!r} missing from topologies mapping.")
        topo = topologies[topo_id]
        data = build_snapshot_graph_data(topo, snapshot_rows=snap_df, include_targets=True)
        if hasattr(data, "y") and data.y is not None and len(data.y) == data.edge_index.size(1):
            samples.append(data)
    return samples


def summarize_dataset(graphs: Sequence[Data]) -> dict[str, object]:
    """Return basic counts and target statistics for a list of PyG Data graphs."""
    if not graphs:
        return {"num_graphs": 0, "num_directed_edges": 0, "topologies": []}
    ys = torch.cat([g.y for g in graphs], dim=0)
    topos = sorted({str(g.topology_id) for g in graphs})
    return {
        "num_graphs": len(graphs),
        "num_directed_edges": int(ys.numel()),
        "num_topologies": len(topos),
        "topologies": topos,
        "target_mean": round(float(ys.mean()), 4),
        "target_std": round(float(ys.std(unbiased=False)), 4),
        "target_max": round(float(ys.max()), 4),
    }
