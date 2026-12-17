"""Deterministic synthetic link capacity assignment for Topology Zoo graphs."""

from __future__ import annotations

import random
from typing import Sequence

import networkx as nx

CAPACITY_PROFILES: dict[str, list[int]] = {
    "homogeneous": [100],
    "heterogeneous": [20, 50, 100],
    "bottleneck": [10, 15, 20],
}


def _canonical_edge_key(u: object, v: object) -> tuple[str, str]:
    su, sv = str(u), str(v)
    return (su, sv) if su <= sv else (sv, su)


def assign_capacities(
    graph: nx.Graph,
    seed: int = 42,
    profile: str = "heterogeneous",
    choices: Sequence[int] | None = None,
    base_delay_ms: float = 2.0,
    inplace: bool = False,
) -> nx.Graph:
    """Assign deterministic synthetic link capacities (Mbps) and base delays.

    Internet Topology Zoo graphs do not reliably contain uniform link-bandwidth
    measurements across all networks. Every assigned value is explicitly marked with
    ``capacity_source = "synthetic"`` so simulation assumptions remain transparent.
    """
    if choices is None:
        if profile not in CAPACITY_PROFILES:
            valid = ", ".join(sorted(CAPACITY_PROFILES))
            raise ValueError(f"Unknown capacity profile {profile!r}. Expected one of: {valid}")
        capacity_choices = list(CAPACITY_PROFILES[profile])
    else:
        capacity_choices = [int(c) for c in choices]
        if not capacity_choices or any(c <= 0 for c in capacity_choices):
            raise ValueError("Capacity choices must be a non-empty sequence of positive integers.")

    if base_delay_ms <= 0:
        raise ValueError("base_delay_ms must be positive.")

    target = graph if inplace else graph.copy()
    rng = random.Random(seed)

    # Sort undirected edges canonically so capacity assignment is invariant to edge storage order.
    ordered_edges = sorted(target.edges(), key=lambda edge: _canonical_edge_key(edge[0], edge[1]))
    for u, v in ordered_edges:
        target[u][v]["capacity_mbps"] = int(rng.choice(capacity_choices))
        target[u][v]["delay_ms"] = float(base_delay_ms)
        target[u][v]["capacity_source"] = "synthetic"

    target.graph["capacity_source"] = "synthetic"
    target.graph["capacity_profile"] = profile
    target.graph["capacity_seed"] = int(seed)
    return target
