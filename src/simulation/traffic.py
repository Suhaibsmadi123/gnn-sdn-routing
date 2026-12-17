"""Reproducible traffic scenario generation and iperf3 command formatting."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Mapping, Sequence

import networkx as nx

from src.routing.base import FlowDemand


SCENARIO_PARAMS: dict[str, dict[str, float | int | bool]] = {
    "low": {"num_flows": 6, "min_mbps": 4.0, "max_mbps": 12.0, "burst_prob": 0.0, "failure": False},
    "medium": {"num_flows": 10, "min_mbps": 8.0, "max_mbps": 24.0, "burst_prob": 0.05, "failure": False},
    "high": {"num_flows": 14, "min_mbps": 14.0, "max_mbps": 42.0, "burst_prob": 0.15, "failure": False},
    "bursty": {"num_flows": 12, "min_mbps": 8.0, "max_mbps": 55.0, "burst_prob": 0.45, "failure": False},
    "failure": {"num_flows": 10, "min_mbps": 10.0, "max_mbps": 30.0, "burst_prob": 0.15, "failure": True},
}


@dataclass(frozen=True)
class FailureEvent:
    """Scheduled link failure and recovery window inside a scenario."""

    edge: tuple[str, str]
    down_at_s: float
    up_at_s: float | None = None


@dataclass(frozen=True)
class TrafficTrace:
    """Complete deterministic traffic and failure trace for paired routing evaluations."""

    topology_id: str
    scenario: str
    seed: int
    interval_s: float
    timestamps_s: list[float]
    flows_by_step: list[list[FlowDemand]]
    failure_events: list[FailureEvent]


def _select_failure_edge(graph: nx.Graph, rng: random.Random) -> tuple[str, str]:
    """Select an edge whose removal preserves graph connectivity when possible."""
    bridges = set(nx.bridges(graph))
    non_bridges = [(str(u), str(v)) for u, v in graph.edges() if (u, v) not in bridges and (v, u) not in bridges]
    candidates = sorted(non_bridges) if non_bridges else sorted((str(u), str(v)) for u, v in graph.edges())
    if not candidates:
        raise ValueError("Graph has no edges to fail.")
    # Prefer high-betweenness non-bridge edges so failure visibly impacts routing.
    eb = nx.edge_betweenness_centrality(graph)
    ranked = sorted(candidates, key=lambda e: (-eb.get(e, eb.get((e[1], e[0]), 0.0)), e))
    top_k = ranked[: max(1, min(3, len(ranked)))]
    return rng.choice(top_k)


def generate_demand_trace(
    graph: nx.Graph,
    scenario: str = "medium",
    seed: int = 11,
    duration_s: float = 90.0,
    interval_s: float = 5.0,
) -> TrafficTrace:
    """Generate a deterministic time-indexed flow trace and optional link failure event."""
    if scenario not in SCENARIO_PARAMS:
        valid = ", ".join(sorted(SCENARIO_PARAMS))
        raise ValueError(f"Unknown scenario {scenario!r}. Expected one of: {valid}")

    params = SCENARIO_PARAMS[scenario]
    rng = random.Random(seed)
    nodes = sorted(str(n) for n in graph.nodes())
    if len(nodes) < 2:
        raise ValueError("Topology must have at least 2 nodes to generate traffic.")

    # Build persistent SD flow pairs so hysteresis and route churn are meaningful over time.
    num_flows = int(params["num_flows"])
    base_pairs: list[tuple[str, str, float, float]] = []
    for idx in range(num_flows):
        src, dst = rng.sample(nodes, 2)
        base_rate = rng.uniform(float(params["min_mbps"]), float(params["max_mbps"]))
        phase = rng.uniform(0.0, 2.0 * math.pi)
        base_pairs.append((src, dst, base_rate, phase))

    # Add a shared hotspot destination for high/bursty scenarios to induce congestion.
    if scenario in {"high", "bursty"} and len(base_pairs) >= 4:
        hotspot_dst = rng.choice(nodes)
        for i in range(min(3, len(base_pairs))):
            src, _, rate, phase = base_pairs[i]
            if src == hotspot_dst:
                src = next(n for n in nodes if n != hotspot_dst)
            base_pairs[i] = (src, hotspot_dst, rate * 1.15, phase)

    num_steps = max(2, int(round(duration_s / interval_s)) + 1)
    timestamps_s = [round(step * interval_s, 3) for step in range(num_steps)]
    flows_by_step: list[list[FlowDemand]] = []

    burst_prob = float(params["burst_prob"])
    for step_idx, t_s in enumerate(timestamps_s):
        step_flows: list[FlowDemand] = []
        for flow_idx, (src, dst, base_rate, phase) in enumerate(base_pairs):
            modulation = 1.0 + 0.25 * math.sin(0.35 * step_idx + phase)
            burst_mult = 1.65 if rng.random() < burst_prob else 1.0
            demand = max(1.0, round(base_rate * modulation * burst_mult, 2))
            step_flows.append(
                FlowDemand(
                    flow_id=f"f{flow_idx:02d}_{src}_{dst}",
                    src=src,
                    dst=dst,
                    demand_mbps=demand,
                )
            )
        flows_by_step.append(step_flows)

    failure_events: list[FailureEvent] = []
    if bool(params["failure"]):
        failed_edge = _select_failure_edge(graph, rng)
        down_t = round(duration_s * 0.40, 3)
        up_t = round(duration_s * 0.75, 3)
        failure_events.append(FailureEvent(edge=failed_edge, down_at_s=down_t, up_at_s=up_t))

    return TrafficTrace(
        topology_id=str(graph.graph.get("topology_id", "unknown")),
        scenario=scenario,
        seed=seed,
        interval_s=interval_s,
        timestamps_s=timestamps_s,
        flows_by_step=flows_by_step,
        failure_events=failure_events,
    )


def format_iperf3_commands(
    flows: Sequence[FlowDemand],
    host_ip_map: Mapping[str, str],
    duration_s: int = 30,
) -> list[dict[str, str]]:
    """Build Mininet iperf3 client/server command strings for live emulation."""
    cmds: list[dict[str, str]] = []
    for idx, flow in enumerate(flows):
        port = 5201 + idx
        dst_ip = host_ip_map[flow.dst].split("/")[0]
        cmds.append(
            {
                "flow_id": flow.flow_id,
                "src_node": flow.src,
                "dst_node": flow.dst,
                "server_cmd": f"iperf3 -s -p {port} -D",
                "client_cmd": f"iperf3 -c {dst_ip} -p {port} -u -b {flow.demand_mbps:.2f}M -t {duration_s}",
            }
        )
    return cmds
