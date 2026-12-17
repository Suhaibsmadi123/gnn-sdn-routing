"""Discrete-time network flow emulator for cross-platform validation and telemetry generation.

Note: This module implements a deterministic discrete-time queuing/capacity emulator
(backend="discrete_flow_emulator") so the full SDN control loop, telemetry counters,
time-aligned labels, GNN training, and paired evaluations can be verified on platforms
without Linux/Mininet. Live Mininet + Open vSwitch experiments use backend="mininet".
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

import networkx as nx
import pandas as pd

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

from src.controller.sdn_controller import SDNControlPlane
from src.routing.base import DirectedEdge, FlowDemand, LinkState, RouteDecision
from src.routing.fallback import FallbackConfig
from src.simulation.traffic import TrafficTrace


@dataclass
class SimulationRunResult:
    """Outputs of a single paired routing experiment run."""

    summary: dict[str, object]
    telemetry_df: pd.DataFrame
    decisions_history: list[dict[str, RouteDecision]]


def _link_queue_delay_ms(base_delay_ms: float, utilization: float) -> float:
    """Smooth queuing delay model capturing steep latency inflation near saturation."""
    rho = min(max(utilization, 0.0), 0.98)
    queue_ms = 1.5 * (rho / (1.0 - rho))
    if utilization > 1.0:
        queue_ms += 45.0 * min(utilization - 1.0, 2.0)
    return base_delay_ms + queue_ms


def run_discrete_flow_simulation(
    topology: nx.Graph,
    trace: TrafficTrace,
    method: str,
    predictor_fn: Callable[
        [nx.Graph, Mapping[DirectedEdge, LinkState], Sequence[FlowDemand]],
        tuple[Mapping[DirectedEdge, float] | None, Mapping[DirectedEdge, float] | None],
    ]
    | None = None,
    hysteresis_threshold: float = 0.10,
    fallback_config: FallbackConfig = FallbackConfig(),
) -> SimulationRunResult:
    """Run a closed-loop discrete-time SDN simulation using SDNControlPlane."""
    control = SDNControlPlane(
        topology=topology,
        hysteresis_threshold=hysteresis_threshold,
        fallback_config=fallback_config,
    )

    cumulative_tx_bytes: dict[DirectedEdge, int] = {edge: 0 for edge in control.link_states}
    cumulative_rx_bytes: dict[DirectedEdge, int] = {edge: 0 for edge in control.link_states}
    telemetry_rows: list[dict[str, object]] = []
    decisions_history: list[dict[str, RouteDecision]] = []

    flow_delays: list[float] = []
    offered_total_mbps = 0.0
    delivered_total_mbps = 0.0
    max_util_observed = 0.0
    route_changes_total = 0
    fallback_triggers_total = 0
    recovery_times_s: list[float] = []
    pending_failure_t: float | None = None

    prev_paths: dict[str, list[str]] = {}
    down_applied: set[int] = set()
    up_applied: set[int] = set()

    for step_idx, t_s in enumerate(trace.timestamps_s):
        # Trigger scheduled link failure / recovery events.
        for f_idx, fe in enumerate(trace.failure_events):
            if f_idx not in down_applied and t_s >= fe.down_at_s:
                control.set_link_status(fe.edge[0], fe.edge[1], up=False, timestamp_s=t_s)
                down_applied.add(f_idx)
                pending_failure_t = t_s
            if fe.up_at_s is not None and f_idx not in up_applied and t_s >= fe.up_at_s:
                control.set_link_status(fe.edge[0], fe.edge[1], up=True, timestamp_s=t_s)
                up_applied.add(f_idx)

        flows = trace.flows_by_step[step_idx]
        decisions = control.step(
            method=method,
            flows=flows,
            timestamp_s=t_s,
            predictor_fn=predictor_fn,
        )
        decisions_history.append(decisions)

        # Measure route churn and fallback triggers.
        step_switched = False
        for fid, dec in decisions.items():
            if fid in prev_paths and prev_paths[fid] != dec.path:
                route_changes_total += 1
                step_switched = True
            prev_paths[fid] = list(dec.path)
            if dec.fallback_triggered:
                fallback_triggers_total += 1

        if pending_failure_t is not None and (step_switched or step_idx > 0):
            last_decision_s = control.timing_logs[-1].total_decision_ms / 1000.0
            recovery_times_s.append(round((t_s - pending_failure_t) + last_decision_s, 4))
            pending_failure_t = None

        # Aggregate offered traffic on each directed link.
        offered_on_edge: dict[DirectedEdge, float] = {edge: 0.0 for edge in control.link_states}
        for flow in flows:
            dec = decisions[flow.flow_id]
            for u, v in zip(dec.path[:-1], dec.path[1:]):
                if (u, v) in offered_on_edge:
                    offered_on_edge[(u, v)] += flow.demand_mbps

        # Compute per-link utilization, queuing delay, and byte counters over interval_s.
        link_util_map: dict[DirectedEdge, float] = {}
        link_delay_map: dict[DirectedEdge, float] = {}
        for edge, state in sorted(control.link_states.items()):
            cap = max(state.capacity_mbps, 1e-6)
            offered = offered_on_edge[edge] if state.up else 0.0
            carried = min(offered, cap) if state.up else 0.0
            util = offered / cap if state.up else 0.0
            link_util_map[edge] = util
            link_delay_map[edge] = _link_queue_delay_ms(state.delay_ms, util)
            if state.up:
                max_util_observed = max(max_util_observed, util)

            delta_bytes = int(round((carried * 1_000_000.0 / 8.0) * trace.interval_s))
            cumulative_tx_bytes[edge] += delta_bytes
            cumulative_rx_bytes[edge] += delta_bytes

            telemetry_rows.append(
                {
                    "topology_id": trace.topology_id,
                    "scenario_id": f"{trace.scenario}_s{trace.seed}",
                    "scenario": trace.scenario,
                    "timestamp": float(t_s),
                    "src_switch": state.src,
                    "dst_switch": state.dst,
                    "port_id": int(state.port_id or 0),
                    "capacity_mbps": float(state.capacity_mbps),
                    "link_status": 1 if state.up else 0,
                    "tx_bytes": int(cumulative_tx_bytes[edge]),
                    "rx_bytes": int(cumulative_rx_bytes[edge]),
                    "routing_policy": method,
                    "traffic_seed": int(trace.seed),
                    "traffic_mbps": round(carried, 6),
                    "offered_mbps": round(offered, 6),
                    "utilization": round(util, 6),
                }
            )

        # Compute per-flow delivered throughput and end-to-end delay along active path.
        for flow in flows:
            dec = decisions[flow.flow_id]
            offered_total_mbps += flow.demand_mbps
            if len(dec.path) < 2:
                continue
            bottleneck_ratio = 1.0
            e2e_delay = 0.0
            path_up = True
            for u, v in zip(dec.path[:-1], dec.path[1:]):
                state = control.link_states.get((u, v))
                if state is None or not state.up:
                    path_up = False
                    break
                offered = max(offered_on_edge[(u, v)], 1e-9)
                share = min(1.0, state.capacity_mbps / offered)
                bottleneck_ratio = min(bottleneck_ratio, share)
                e2e_delay += link_delay_map[(u, v)]
            if path_up:
                delivered_total_mbps += flow.demand_mbps * bottleneck_ratio
                flow_delays.append(e2e_delay)

        # Update controller's observed utilization for the next interval.
        control.update_utilization(link_util_map, timestamp_s=t_s)

    flow_delays_sorted = sorted(flow_delays)
    mean_delay = sum(flow_delays_sorted) / len(flow_delays_sorted) if flow_delays_sorted else math.nan
    p95_idx = int(math.ceil(0.95 * len(flow_delays_sorted))) - 1 if flow_delays_sorted else 0
    p95_delay = flow_delays_sorted[max(0, p95_idx)] if flow_delays_sorted else math.nan
    loss_rate = max(0.0, 1.0 - (delivered_total_mbps / max(offered_total_mbps, 1e-9)))
    avg_throughput_mbps = delivered_total_mbps / max(len(trace.timestamps_s), 1)
    mean_decision_ms = (
        sum(t.total_decision_ms for t in control.timing_logs) / len(control.timing_logs)
        if control.timing_logs
        else 0.0
    )

    cpu_pct = float(psutil.cpu_percent(interval=None)) if psutil is not None else 0.0
    rss_mb = float(psutil.Process().memory_info().rss / (1024.0 * 1024.0)) if psutil is not None else 0.0

    summary: dict[str, object] = {
        "method": method,
        "topology_id": trace.topology_id,
        "scenario": trace.scenario,
        "seed": int(trace.seed),
        "backend": "discrete_flow_emulator",
        "capacity_profile": str(topology.graph.get("capacity_profile", "unknown")),
        "capacity_seed": int(topology.graph.get("capacity_seed", 42)),
        "mean_delay_ms": round(mean_delay, 4) if math.isfinite(mean_delay) else math.nan,
        "p95_delay_ms": round(p95_delay, 4) if math.isfinite(p95_delay) else math.nan,
        "throughput_mbps": round(avg_throughput_mbps, 4),
        "loss_rate": round(loss_rate, 6),
        "max_link_utilization": round(max_util_observed, 6),
        "route_churn": int(route_changes_total),
        "fallback_count": int(fallback_triggers_total),
        "recovery_time_s": round(sum(recovery_times_s) / len(recovery_times_s), 4) if recovery_times_s else 0.0,
        "decision_latency_ms": round(mean_decision_ms, 4),
        "cpu_percent": round(cpu_pct, 2),
        "rss_mb": round(rss_mb, 2),
    }

    telemetry_df = pd.DataFrame(telemetry_rows)
    return SimulationRunResult(
        summary=summary,
        telemetry_df=telemetry_df,
        decisions_history=decisions_history,
    )
