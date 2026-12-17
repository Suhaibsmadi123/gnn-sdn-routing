"""Shared data structures, cost validation, and loop-free path helpers for SDN routing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

import networkx as nx


DirectedEdge = tuple[str, str]


@dataclass(frozen=True)
class LinkState:
    """Observable state of a single directed link at decision time."""

    src: str
    dst: str
    capacity_mbps: float
    delay_ms: float
    utilization: float
    up: bool = True
    port_id: int | None = None
    last_updated_s: float = 0.0


@dataclass(frozen=True)
class FlowDemand:
    """Traffic demand between a source switch and destination switch."""

    flow_id: str
    src: str
    dst: str
    demand_mbps: float


@dataclass
class RouteDecision:
    """Output of a routing policy for a single flow."""

    flow_id: str
    src: str
    dst: str
    path: list[str]
    cost: float
    policy_used: str
    switched: bool = False
    fallback_triggered: bool = False
    reason: str = "initial"
    predicted_uncertainty: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)


def to_directed_graph(
    topology: nx.Graph,
    link_states: Mapping[DirectedEdge, LinkState] | None = None,
) -> nx.DiGraph:
    """Convert an undirected/directed topology into a directed graph with active links only."""
    dg = nx.DiGraph()
    for node, attrs in topology.nodes(data=True):
        dg.add_node(str(node), **attrs)

    if topology.is_directed():
        raw_edges = [(str(u), str(v), attrs) for u, v, attrs in topology.edges(data=True)]
    else:
        raw_edges = []
        for u, v, attrs in topology.edges(data=True):
            su, sv = str(u), str(v)
            raw_edges.append((su, sv, attrs))
            raw_edges.append((sv, su, attrs))

    for u, v, attrs in raw_edges:
        state = link_states.get((u, v)) if link_states is not None else None
        if state is not None and not state.up:
            continue
        cap = state.capacity_mbps if state is not None else float(attrs.get("capacity_mbps", 100.0))
        delay = state.delay_ms if state is not None else float(attrs.get("delay_ms", 2.0))
        util = state.utilization if state is not None else 0.0
        dg.add_edge(u, v, capacity_mbps=cap, delay_ms=delay, utilization=util)

    return dg


def path_is_valid(graph: nx.DiGraph, path: Sequence[str], src: str, dst: str) -> bool:
    """Verify a path starts at src, ends at dst, is loop-free, and uses only active edges."""
    if len(path) < 1 or path[0] != src or path[-1] != dst:
        return False
    if len(set(path)) != len(path):
        return False
    return all(graph.has_edge(u, v) for u, v in zip(path[:-1], path[1:]))


def compute_path_cost(graph: nx.DiGraph, path: Sequence[str], weight: str = "weight") -> float:
    """Sum edge weights along a path; raises ValueError if an edge is missing or non-finite."""
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        if not graph.has_edge(u, v):
            raise ValueError(f"Edge ({u}, {v}) not active in graph.")
        w = float(graph[u][v][weight])
        if not math.isfinite(w) or w <= 0:
            raise ValueError(f"Invalid edge weight {w} on ({u}, {v}).")
        total += w
    return total
