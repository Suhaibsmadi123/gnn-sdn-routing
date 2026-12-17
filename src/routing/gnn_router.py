"""GNN-guided and reliability-aware adaptive SDN routing (Weeks 5 & 6)."""

from __future__ import annotations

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
from src.routing.baselines import route_capacity_weighted
from src.routing.fallback import FallbackConfig, check_operational_fallback
from src.routing.hysteresis import should_switch


def route_gnn(
    topology: nx.Graph,
    flows: Sequence[FlowDemand],
    predicted_utilization: Mapping[DirectedEdge, float] | None,
    link_states: Mapping[DirectedEdge, LinkState] | None = None,
    predicted_uncertainty: Mapping[DirectedEdge, float] | None = None,
    previous_paths: Mapping[str, Sequence[str]] | None = None,
    current_time_s: float = 0.0,
    reliable: bool = True,
    hysteresis_threshold: float = 0.10,
    uncertainty_weight: float = 0.50,
    fallback_config: FallbackConfig = FallbackConfig(),
    epsilon: float = 0.05,
) -> dict[str, RouteDecision]:
    """Select routes using predicted link utilization, optional risk/hysteresis, and safe fallback.

    Args:
        reliable: If False (B5 ablation `gnn`), disables hysteresis and calibrated uncertainty
            gating while still enforcing basic graph validity if predictions are missing.
            If True (P1 `gnn_reliable`), enables calibrated uncertainty costs, hysteresis,
            sequential demand-concentration protection, and full operational fallback.
    """
    dg = to_directed_graph(topology, link_states)
    policy_name = "gnn_reliable" if reliable else "gnn"

    # Global telemetry/prediction validation before per-flow path selection.
    if reliable:
        global_check = check_operational_fallback(
            graph=dg,
            predicted_utilization=predicted_utilization,
            link_states=link_states,
            current_time_s=current_time_s,
            config=fallback_config,
        )
        if global_check.use_fallback:
            fb_decisions = route_capacity_weighted(topology, flows, link_states)
            for dec in fb_decisions.values():
                dec.policy_used = policy_name
                dec.fallback_triggered = True
                dec.reason = f"fallback:{global_check.reason}"
                if previous_paths and dec.flow_id in previous_paths:
                    dec.switched = list(previous_paths[dec.flow_id]) != dec.path
            return fb_decisions
    elif predicted_utilization is None:
        fb_decisions = route_capacity_weighted(topology, flows, link_states)
        for dec in fb_decisions.values():
            dec.policy_used = policy_name
            dec.fallback_triggered = True
            dec.reason = "fallback:missing_predictions"
        return fb_decisions

    # Build base link utilization predictions and track virtual demand additions in reliable mode.
    assert predicted_utilization is not None
    effective_util = {}
    for u, v in dg.edges():
        pred = max(0.0, float(predicted_utilization.get((u, v), 0.0)))
        effective_util[(u, v)] = pred

    decisions: dict[str, RouteDecision] = {}
    for flow in flows:
        for u, v, attrs in dg.edges(data=True):
            cap = max(float(attrs.get("capacity_mbps", 100.0)), 1e-6)
            delay = max(float(attrs.get("delay_ms", 2.0)), 0.1)
            pred_u = effective_util[(u, v)]
            risk = float(predicted_uncertainty.get((u, v), 0.0)) if (reliable and predicted_uncertainty) else 0.0
            cost_e = epsilon + pred_u + 0.005 * delay + (uncertainty_weight * risk if reliable else 0.0)
            # Penalize predicted near-saturation strongly to steer clear of bottlenecks.
            if pred_u > 0.85:
                cost_e += 2.0 * (pred_u - 0.85) ** 2
            attrs["weight"] = max(0.01, cost_e * (100.0 / cap if reliable else 1.0))

        try:
            candidate = nx.shortest_path(dg, flow.src, flow.dst, weight="weight")
            cand_cost = compute_path_cost(dg, candidate, weight="weight")
        except (nx.NetworkXNoPath, ValueError):
            fb = route_capacity_weighted(topology, [flow], link_states)[flow.flow_id]
            fb.policy_used = policy_name
            fb.fallback_triggered = True
            fb.reason = "fallback:no_feasible_gnn_path"
            decisions[flow.flow_id] = fb
            continue

        if reliable:
            path_check = check_operational_fallback(
                graph=dg,
                predicted_utilization=predicted_utilization,
                link_states=link_states,
                current_time_s=current_time_s,
                config=fallback_config,
                predicted_uncertainty=predicted_uncertainty,
                candidate_path=candidate,
                src=flow.src,
                dst=flow.dst,
            )
            if path_check.use_fallback:
                fb = route_capacity_weighted(topology, [flow], link_states)[flow.flow_id]
                fb.policy_used = policy_name
                fb.fallback_triggered = True
                fb.reason = f"fallback:{path_check.reason}"
                if previous_paths and flow.flow_id in previous_paths:
                    fb.switched = list(previous_paths[flow.flow_id]) != fb.path
                decisions[flow.flow_id] = fb
                continue

        prev = list(previous_paths[flow.flow_id]) if previous_paths and flow.flow_id in previous_paths else None
        if reliable and prev is not None and path_is_valid(dg, prev, flow.src, flow.dst):
            prev_cost = compute_path_cost(dg, prev, weight="weight")
            if prev == candidate:
                chosen, chosen_cost, switched, reason = prev, prev_cost, False, "unchanged"
            elif should_switch(prev_cost, cand_cost, threshold=hysteresis_threshold):
                chosen, chosen_cost, switched, reason = candidate, cand_cost, True, "gnn_hysteresis_switch"
            else:
                chosen, chosen_cost, switched, reason = prev, prev_cost, False, "gnn_hysteresis_hold"
        else:
            chosen = candidate
            chosen_cost = cand_cost
            switched = prev is not None and prev != candidate
            reason = "gnn_direct" if not reliable else "initial_or_recovery"

        # Account for demand concentration across concurrent flows in reliable mode.
        if reliable:
            for u, v in zip(chosen[:-1], chosen[1:]):
                cap = max(float(dg[u][v]["capacity_mbps"]), 1e-6)
                effective_util[(u, v)] += flow.demand_mbps / cap

        path_unc = (
            max(float(predicted_uncertainty.get((u, v), 0.0)) for u, v in zip(chosen[:-1], chosen[1:]))
            if predicted_uncertainty
            else None
        )
        decisions[flow.flow_id] = RouteDecision(
            flow_id=flow.flow_id,
            src=flow.src,
            dst=flow.dst,
            path=chosen,
            cost=chosen_cost,
            policy_used=policy_name,
            switched=switched,
            fallback_triggered=False,
            reason=reason,
            predicted_uncertainty=path_unc,
        )

    return decisions
