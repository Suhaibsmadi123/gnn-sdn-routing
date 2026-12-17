"""Tests for routing baselines, hysteresis, fallback safeguards, and SDN control plane."""

from __future__ import annotations

import math

import networkx as nx
import pytest

from src.controller.sdn_controller import SDNControlPlane
from src.routing.base import FlowDemand, LinkState, path_is_valid, to_directed_graph
from src.routing.baselines import (
    route_capacity_weighted,
    route_congestion_heuristic,
    route_dijkstra,
    route_ecmp,
)
from src.routing.fallback import FallbackConfig
from src.routing.gnn_router import route_gnn
from src.routing.hysteresis import should_switch
from src.simulation.runner import run_experiment
from src.topology.capacity import assign_capacities


def _diamond_topology() -> nx.Graph:
    g = nx.Graph()
    g.graph["topology_id"] = "DiamondTest"
    g.add_edge("0", "1", capacity_mbps=100.0, delay_ms=2.0)
    g.add_edge("1", "3", capacity_mbps=100.0, delay_ms=2.0)
    g.add_edge("0", "2", capacity_mbps=20.0, delay_ms=2.0)
    g.add_edge("2", "3", capacity_mbps=20.0, delay_ms=2.0)
    return g


def test_baselines_dijkstra_capacity_and_ecmp() -> None:
    g = _diamond_topology()
    flows = [FlowDemand("f1", "0", "3", 10.0), FlowDemand("f2", "0", "3", 10.0)]

    d_res = route_dijkstra(g, flows)
    assert len(d_res["f1"].path) == 3

    c_res = route_capacity_weighted(g, flows)
    assert c_res["f1"].path == ["0", "1", "3"]

    e_res1 = route_ecmp(g, flows)
    e_res2 = route_ecmp(g, flows)
    assert e_res1["f1"].path == e_res2["f1"].path


def test_hysteresis_threshold() -> None:
    assert should_switch(current_cost=1.0, candidate_cost=0.85, threshold=0.10) is True
    assert should_switch(current_cost=1.0, candidate_cost=0.95, threshold=0.10) is False
    with pytest.raises(ValueError):
        should_switch(1.0, 0.9, threshold=-0.1)


def test_gnn_fallback_triggers_on_stale_nan_and_high_uncertainty() -> None:
    g = _diamond_topology()
    ctrl = SDNControlPlane(g)
    flows = [FlowDemand("f1", "0", "3", 15.0)]
    preds = {edge: 0.2 for edge in ctrl.link_states}

    # 1. Stale telemetry fallback
    stale_res = route_gnn(
        g,
        flows,
        predicted_utilization=preds,
        link_states=ctrl.link_states,
        current_time_s=30.0,
        reliable=True,
        fallback_config=FallbackConfig(stale_telemetry_threshold_s=15.0),
    )
    assert stale_res["f1"].fallback_triggered is True
    assert "stale_telemetry" in stale_res["f1"].reason

    # 2. NaN prediction fallback
    bad_preds = dict(preds)
    bad_preds[("0", "1")] = math.nan
    nan_res = route_gnn(
        g,
        flows,
        predicted_utilization=bad_preds,
        link_states=ctrl.link_states,
        current_time_s=5.0,
        reliable=True,
    )
    assert nan_res["f1"].fallback_triggered is True
    assert "invalid_prediction_range" in nan_res["f1"].reason

    # 3. High calibrated uncertainty fallback
    high_unc = {edge: 0.90 for edge in ctrl.link_states}
    unc_res = route_gnn(
        g,
        flows,
        predicted_utilization=preds,
        link_states=ctrl.link_states,
        predicted_uncertainty=high_unc,
        current_time_s=5.0,
        reliable=True,
        fallback_config=FallbackConfig(max_calibrated_uncertainty=0.35),
    )
    assert unc_res["f1"].fallback_triggered is True
    assert "high_calibrated_uncertainty" in unc_res["f1"].reason


def test_link_failure_recovery_and_loop_free_paths() -> None:
    g = _diamond_topology()
    res = run_experiment(
        method="congestion_heuristic",
        scenario="failure",
        seed=11,
        topology=assign_capacities(g, seed=42, profile="heterogeneous"),
        duration_s=40.0,
        interval_s=5.0,
    )
    assert res.summary["recovery_time_s"] >= 0.0
    assert res.summary["loss_rate"] < 1.0
    assert (res.telemetry_df["link_status"] == 0).any()

    dg = to_directed_graph(g)
    for step_decisions in res.decisions_history:
        for dec in step_decisions.values():
            assert dec.path[0] == dec.src and dec.path[-1] == dec.dst
            assert len(set(dec.path)) == len(dec.path)
            assert all(dg.has_edge(u, v) for u, v in zip(dec.path[:-1], dec.path[1:]))
