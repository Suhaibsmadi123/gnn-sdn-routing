"""Routing policies, hysteresis, and operational fallback safeguards."""

from src.routing.base import FlowDemand, LinkState, RouteDecision, compute_path_cost, path_is_valid, to_directed_graph
from src.routing.baselines import (
    route_capacity_weighted,
    route_congestion_heuristic,
    route_dijkstra,
    route_ecmp,
)
from src.routing.fallback import FallbackCheckResult, FallbackConfig, check_operational_fallback
from src.routing.gnn_router import route_gnn
from src.routing.hysteresis import should_switch

__all__ = [
    "FallbackCheckResult",
    "FallbackConfig",
    "FlowDemand",
    "LinkState",
    "RouteDecision",
    "check_operational_fallback",
    "compute_path_cost",
    "path_is_valid",
    "route_capacity_weighted",
    "route_congestion_heuristic",
    "route_dijkstra",
    "route_ecmp",
    "route_gnn",
    "should_switch",
    "to_directed_graph",
]
