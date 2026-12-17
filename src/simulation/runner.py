"""Unified experiment runner supporting live Mininet (Linux) and cross-platform emulation."""

from __future__ import annotations

from pathlib import Path
import platform
from typing import Callable, Mapping, Sequence

import networkx as nx

from src.routing.base import DirectedEdge, FlowDemand, LinkState
from src.routing.fallback import FallbackConfig
from src.simulation.flow_simulator import SimulationRunResult, run_discrete_flow_simulation
from src.simulation.mininet_topo import GraphTopology
from src.simulation.traffic import generate_demand_trace
from src.topology.capacity import assign_capacities
from src.topology.loader import load_topology


def run_experiment(
    method: str,
    scenario: str,
    seed: int,
    topology: nx.Graph | None = None,
    topology_path: str | Path | None = None,
    capacity_profile: str = "heterogeneous",
    capacity_seed: int = 42,
    duration_s: float = 90.0,
    interval_s: float = 5.0,
    backend: str = "emulator",
    predictor_fn: Callable[
        [nx.Graph, Mapping[DirectedEdge, LinkState], Sequence[FlowDemand]],
        tuple[Mapping[DirectedEdge, float] | None, Mapping[DirectedEdge, float] | None],
    ]
    | None = None,
    hysteresis_threshold: float = 0.10,
    fallback_config: FallbackConfig = FallbackConfig(),
) -> SimulationRunResult:
    """Execute one paired routing experiment under a fixed topology, trace, and seed."""
    if topology is None:
        if topology_path is None:
            raise ValueError("Provide either `topology` or `topology_path`.")
        loaded = load_topology(topology_path)
        topology = assign_capacities(loaded, seed=capacity_seed, profile=capacity_profile)

    trace = generate_demand_trace(
        graph=topology,
        scenario=scenario,
        seed=seed,
        duration_s=duration_s,
        interval_s=interval_s,
    )

    if backend == "mininet":
        if platform.system().lower() != "linux":
            raise RuntimeError(
                "backend='mininet' requires Linux with Mininet, Open vSwitch, and os-ken. "
                "Use backend='emulator' on Windows or run inside Ubuntu/WSL2."
            )
        # Validate Mininet Topo instantiation; full OVS/iperf3 execution runs under root in Ubuntu.
        _ = GraphTopology(topology)
        raise RuntimeError(
            "Mininet Topo validated. Launch live Mininet + os-ken controller via scripts/run_mininet_suite.sh."
        )

    if backend != "emulator":
        raise ValueError(f"Unknown simulation backend {backend!r}. Expected 'emulator' or 'mininet'.")

    return run_discrete_flow_simulation(
        topology=topology,
        trace=trace,
        method=method,
        predictor_fn=predictor_fn,
        hysteresis_threshold=hysteresis_threshold,
        fallback_config=fallback_config,
    )
