"""Conventional SDN routing baselines: Dijkstra, capacity-weighted, ECMP, and heuristic."""

from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import networkx as nx

from src.routing.base import (
    DirectedEdge,
    FlowDemand,
    LinkState,
    RouteDecision,
    compute_path_cost,
    path_is_valid,
    to_directed_graph,
)
from src.routing.hysteresis import should_switch


def _build_weighted_graph(
    topology: nx.Graph,
    link_states: Mapping[DirectedEdge, LinkState] | None,
    mode: str,
) -> nx.DiGraph:
    dg = to_directed_graph(topology, link_states)
    for u, v, attrs in dg.edges(data=True):
        cap = max(float(attrs.get("capacity_mbps", 100.0)), 1e-6)
        delay = max(float(attrs.get("delay_ms", 2.0)), 0.1)
        util = max(0.0, float(attrs.get("utilization", 0.0)))
        if mode == "dijkstra":
            attrs["weight"] = 1.0
        elif mode == "capacity_shortest":
            attrs["weight"] = 100.0 / cap
        elif mode == "congestion_heuristic":
            # Penalize heavily loaded links steeply while keeping positive baseline cost.
            attrs["weight"] = (0.05 + util + 2.0 * max(0.0, util - 0.70) ** 2) * (100.0 / cap) + 0.01 * delay
        else:
            raise ValueError(f"Unknown routing mode: {mode}")
    return dg


def _stable_flow_bucket(flow_id: str, num_paths: int) -> int:
    digest = hashlib.sha256(flow_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % num_paths


def route_dijkstra(
    topology: nx.Graph,
    flows: Sequence[FlowDemand],
    link_states: Mapping[DirectedEdge, LinkState] | None = None,
) -> dict[str, RouteDecision]:
    """Hop-count shortest path (every active edge weight = 1)."""
    dg = _build_weighted_graph(topology, link_states, mode="dijkstra")
    decisions: dict[str, RouteDecision] = {}
    for flow in flows:
        path = nx.shortest_path(dg, flow.src, flow.dst, weight="weight")
        cost = compute_path_cost(dg, path, weight="weight")
        decisions[flow.flow_id] = RouteDecision(
            flow_id=flow.flow_id,
            src=flow.src,
            dst=flow.dst,
            path=path,
            cost=cost,
            policy_used="dijkstra",
            reason="hop_count_shortest_path",
        )
    return decisions


def route_capacity_weighted(
    topology: nx.Graph,
    flows: Sequence[FlowDemand],
    link_states: Mapping[DirectedEdge, LinkState] | None = None,
) -> dict[str, RouteDecision]:
    """Capacity-weighted static shortest path (weight = 100 / capacity_mbps)."""
    dg = _build_weighted_graph(topology, link_states, mode="capacity_shortest")
    decisions: dict[str, RouteDecision] = {}
    for flow in flows:
        path = nx.shortest_path(dg, flow.src, flow.dst, weight="weight")
        cost = compute_path_cost(dg, path, weight="weight")
        decisions[flow.flow_id] = RouteDecision(
            flow_id=flow.flow_id,
            src=flow.src,
            dst=flow.dst,
            path=path,
            cost=cost,
            policy_used="capacity_shortest",
            reason="capacity_weighted_shortest_path",
        )
    return decisions


def route_ecmp(
    topology: nx.Graph,
    flows: Sequence[FlowDemand],
    link_states: Mapping[DirectedEdge, LinkState] | None = None,
    max_paths: int = 8,
) -> dict[str, RouteDecision]:
    """Equal-cost multipath routing using deterministic per-flow SHA-256 hashing."""
    dg = _build_weighted_graph(topology, link_states, mode="dijkstra")
    decisions: dict[str, RouteDecision] = {}
    for flow in flows:
        all_paths = list(nx.all_shortest_paths(dg, flow.src, flow.dst, weight="weight"))
        all_paths.sort()
        candidates = all_paths[:max_paths]
        idx = _stable_flow_bucket(flow.flow_id, len(candidates))
        chosen = candidates[idx]
        cost = compute_path_cost(dg, chosen, weight="weight")
        decisions[flow.flow_id] = RouteDecision(
            flow_id=flow.flow_id,
            src=flow.src,
            dst=flow.dst,
            path=chosen,
            cost=cost,
            policy_used="ecmp",
            reason=f"ecmp_hash_bucket_{idx}_of_{len(candidates)}",
        )
    return decisions


def route_congestion_heuristic(
    topology: nx.Graph,
    flows: Sequence[FlowDemand],
    link_states: Mapping[DirectedEdge, LinkState] | None = None,
    previous_paths: Mapping[str, Sequence[str]] | None = None,
    hysteresis_threshold: float = 0.10,
) -> dict[str, RouteDecision]:
    """Reactive utilization-aware routing with sequential demand awareness and hysteresis."""
    dg = _build_weighted_graph(topology, link_states, mode="congestion_heuristic")
    # Track virtual utilization increments across flows in the same batch to prevent herding.
    virtual_util = {(u, v): float(dg[u][v]["utilization"]) for u, v in dg.edges()}
    decisions: dict[str, RouteDecision] = {}

    for flow in flows:
        for u, v in dg.edges():
            cap = max(float(dg[u][v]["capacity_mbps"]), 1e-6)
            delay = max(float(dg[u][v]["delay_ms"]), 0.1)
            util = virtual_util[(u, v)]
            dg[u][v]["weight"] = (0.05 + util + 2.0 * max(0.0, util - 0.70) ** 2) * (100.0 / cap) + 0.01 * delay

        candidate = nx.shortest_path(dg, flow.src, flow.dst, weight="weight")
        cand_cost = compute_path_cost(dg, candidate, weight="weight")

        prev = list(previous_paths[flow.flow_id]) if previous_paths and flow.flow_id in previous_paths else None
        if prev is not None and path_is_valid(dg, prev, flow.src, flow.dst):
            prev_cost = compute_path_cost(dg, prev, weight="weight")
            if prev == candidate:
                chosen, chosen_cost, switched, reason = prev, prev_cost, False, "unchanged"
            elif should_switch(prev_cost, cand_cost, threshold=hysteresis_threshold):
                chosen, chosen_cost, switched, reason = candidate, cand_cost, True, "heuristic_hysteresis_switch"
            else:
                chosen, chosen_cost, switched, reason = prev, prev_cost, False, "hysteresis_hold"
        else:
            chosen, chosen_cost, switched, reason = candidate, cand_cost, prev is not None, "initial_or_recovery"

        for u, v in zip(chosen[:-1], chosen[1:]):
            cap = max(float(dg[u][v]["capacity_mbps"]), 1e-6)
            virtual_util[(u, v)] += flow.demand_mbps / cap

        decisions[flow.flow_id] = RouteDecision(
            flow_id=flow.flow_id,
            src=flow.src,
            dst=flow.dst,
            path=chosen,
            cost=chosen_cost,
            policy_used="congestion_heuristic",
            switched=switched,
            reason=reason,
        )

    return decisions
