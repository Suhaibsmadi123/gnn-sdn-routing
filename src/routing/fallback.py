"""Operational fallback checks and calibrated risk gating for GNN-guided routing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import networkx as nx

from src.routing.base import DirectedEdge, LinkState, path_is_valid


@dataclass(frozen=True)
class FallbackConfig:
    """Operational thresholds for falling back to a safe deterministic routing policy."""

    stale_telemetry_threshold_s: float = 15.0
    max_calibrated_uncertainty: float = 0.35
    min_valid_utilization: float = -0.05
    max_valid_utilization: float = 5.0


@dataclass(frozen=True)
class FallbackCheckResult:
    """Result of validating predictions and telemetry before applying GNN routing."""

    use_fallback: bool
    reason: str


def check_operational_fallback(
    graph: nx.DiGraph,
    predicted_utilization: Mapping[DirectedEdge, float] | None,
    link_states: Mapping[DirectedEdge, LinkState] | None,
    current_time_s: float,
    config: FallbackConfig = FallbackConfig(),
    predicted_uncertainty: Mapping[DirectedEdge, float] | None = None,
    candidate_path: Sequence[str] | None = None,
    src: str | None = None,
    dst: str | None = None,
) -> FallbackCheckResult:
    """Determine whether GNN routing must defer to a deterministic fallback policy."""
    if predicted_utilization is None:
        return FallbackCheckResult(True, "missing_predictions")

    # Check telemetry freshness on active links.
    if link_states is not None:
        for u, v in graph.edges():
            state = link_states.get((u, v))
            if state is None:
                return FallbackCheckResult(True, f"missing_link_state:{u}->{v}")
            if not state.up:
                return FallbackCheckResult(True, f"failed_link_in_active_graph:{u}->{v}")
            age = current_time_s - state.last_updated_s
            if age > config.stale_telemetry_threshold_s:
                return FallbackCheckResult(True, f"stale_telemetry:{u}->{v}:age={age:.2f}s")

    # Validate prediction completeness and numerical bounds.
    for u, v in graph.edges():
        if (u, v) not in predicted_utilization:
            return FallbackCheckResult(True, f"missing_edge_prediction:{u}->{v}")
        val = float(predicted_utilization[(u, v)])
        if not math.isfinite(val) or val < config.min_valid_utilization or val > config.max_valid_utilization:
            return FallbackCheckResult(True, f"invalid_prediction_range:{u}->{v}:val={val}")

    # Validate candidate path if supplied.
    if candidate_path is not None and src is not None and dst is not None:
        if not path_is_valid(graph, candidate_path, src, dst):
            return FallbackCheckResult(True, "invalid_or_unreachable_candidate_path")

        # Check calibrated uncertainty along the candidate path when provided.
        if predicted_uncertainty is not None:
            path_risk = max(float(predicted_uncertainty.get((u, v), 0.0)) for u, v in zip(candidate_path[:-1], candidate_path[1:]))
            if not math.isfinite(path_risk) or path_risk > config.max_calibrated_uncertainty:
                return FallbackCheckResult(True, f"high_calibrated_uncertainty:{path_risk:.3f}")

    return FallbackCheckResult(False, "ok")
