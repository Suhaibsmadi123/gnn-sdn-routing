"""OpenFlow 1.3 SDN control-plane state machine and optional os-ken controller app."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Mapping, Sequence

import networkx as nx

from src.routing.base import DirectedEdge, FlowDemand, LinkState, RouteDecision
from src.routing.baselines import (
    route_capacity_weighted,
    route_congestion_heuristic,
    route_dijkstra,
    route_ecmp,
)
from src.routing.fallback import FallbackConfig
from src.routing.gnn_router import route_gnn


@dataclass
class RuleChangeLog:
    """Audit record for a forwarding rule installation or withdrawal."""

    timestamp_s: float
    flow_id: str
    action: str
    old_path: list[str] | None
    new_path: list[str]
    reason: str
    fallback_triggered: bool = False


@dataclass
class ControlDecisionTiming:
    """End-to-end control-plane decision overhead breakdown."""

    timestamp_s: float
    telemetry_age_s: float
    inference_ms: float
    route_compute_ms: float
    rule_install_ms: float
    total_decision_ms: float


class SDNControlPlane:
    """Pure-Python OpenFlow-compatible control plane shared by os-ken and the simulator."""

    def __init__(
        self,
        topology: nx.Graph,
        hysteresis_threshold: float = 0.10,
        fallback_config: FallbackConfig = FallbackConfig(),
    ) -> None:
        self.base_topology = topology.copy()
        self.hysteresis_threshold = hysteresis_threshold
        self.fallback_config = fallback_config
        self.link_states: dict[DirectedEdge, LinkState] = {}
        self.port_to_link: dict[tuple[str, int], DirectedEdge] = {}
        self.active_paths: dict[str, list[str]] = {}
        self.rule_logs: list[RuleChangeLog] = []
        self.timing_logs: list[ControlDecisionTiming] = []
        self._init_links()

    def _init_links(self) -> None:
        port_counters: dict[str, int] = {str(n): 1 for n in self.base_topology.nodes()}
        for u, v, attrs in sorted(self.base_topology.edges(data=True)):
            su, sv = str(u), str(v)
            cap = float(attrs.get("capacity_mbps", 100.0))
            delay = float(attrs.get("delay_ms", 2.0))
            for a, b in ((su, sv), (sv, su)):
                pid = port_counters[a]
                port_counters[a] += 1
                self.link_states[(a, b)] = LinkState(
                    src=a,
                    dst=b,
                    capacity_mbps=cap,
                    delay_ms=delay,
                    utilization=0.0,
                    up=True,
                    port_id=pid,
                    last_updated_s=0.0,
                )
                self.port_to_link[(a, pid)] = (a, b)

    def set_link_status(self, u: str, v: str, up: bool, timestamp_s: float) -> None:
        """Update bidirectional link availability on a link-down or link-up event."""
        for a, b in ((str(u), str(v)), (str(v), str(u))):
            if (a, b) in self.link_states:
                prev = self.link_states[(a, b)]
                self.link_states[(a, b)] = LinkState(
                    src=prev.src,
                    dst=prev.dst,
                    capacity_mbps=prev.capacity_mbps,
                    delay_ms=prev.delay_ms,
                    utilization=0.0 if not up else prev.utilization,
                    up=up,
                    port_id=prev.port_id,
                    last_updated_s=timestamp_s,
                )

    def update_utilization(self, utilizations: Mapping[DirectedEdge, float], timestamp_s: float) -> None:
        """Refresh measured link utilization and telemetry timestamp."""
        for edge, util in utilizations.items():
            if edge in self.link_states:
                prev = self.link_states[edge]
                self.link_states[edge] = LinkState(
                    src=prev.src,
                    dst=prev.dst,
                    capacity_mbps=prev.capacity_mbps,
                    delay_ms=prev.delay_ms,
                    utilization=float(util) if prev.up else 0.0,
                    up=prev.up,
                    port_id=prev.port_id,
                    last_updated_s=timestamp_s,
                )

    def install_routes_safely(
        self,
        decisions: Mapping[str, RouteDecision],
        timestamp_s: float,
        install_callback: Callable[[str, list[str]], None] | None = None,
    ) -> int:
        """Apply forwarding updates in reverse-hop order (egress-to-ingress) to avoid blackholes."""
        installed_changes = 0
        for flow_id, dec in decisions.items():
            old_path = self.active_paths.get(flow_id)
            if old_path == dec.path:
                continue
            # Install downstream switch rules before ingress switch rules.
            for switch_id in reversed(dec.path):
                if install_callback is not None:
                    install_callback(switch_id, dec.path)
            self.active_paths[flow_id] = list(dec.path)
            installed_changes += 1
            self.rule_logs.append(
                RuleChangeLog(
                    timestamp_s=timestamp_s,
                    flow_id=flow_id,
                    action="update" if old_path else "install",
                    old_path=old_path,
                    new_path=list(dec.path),
                    reason=dec.reason,
                    fallback_triggered=dec.fallback_triggered,
                )
            )
        return installed_changes

    def step(
        self,
        method: str,
        flows: Sequence[FlowDemand],
        timestamp_s: float,
        predictor_fn: Callable[
            [nx.Graph, Mapping[DirectedEdge, LinkState], Sequence[FlowDemand]],
            tuple[Mapping[DirectedEdge, float] | None, Mapping[DirectedEdge, float] | None],
        ]
        | None = None,
        install_callback: Callable[[str, list[str]], None] | None = None,
    ) -> dict[str, RouteDecision]:
        """Execute one full control-plane decision cycle and log component latencies."""
        t0 = time.perf_counter()
        telemetry_age_s = max(
            (timestamp_s - s.last_updated_s for s in self.link_states.values() if s.up),
            default=0.0,
        )

        pred_util: Mapping[DirectedEdge, float] | None = None
        pred_unc: Mapping[DirectedEdge, float] | None = None
        if method in {"gnn", "gnn_reliable"} and predictor_fn is not None:
            pred_util, pred_unc = predictor_fn(self.base_topology, self.link_states, flows)
        t1 = time.perf_counter()

        if method == "dijkstra":
            decisions = route_dijkstra(self.base_topology, flows, self.link_states)
        elif method == "capacity_shortest":
            decisions = route_capacity_weighted(self.base_topology, flows, self.link_states)
        elif method == "ecmp":
            decisions = route_ecmp(self.base_topology, flows, self.link_states)
        elif method == "congestion_heuristic":
            decisions = route_congestion_heuristic(
                self.base_topology,
                flows,
                self.link_states,
                previous_paths=self.active_paths,
                hysteresis_threshold=self.hysteresis_threshold,
            )
        elif method == "gnn":
            decisions = route_gnn(
                self.base_topology,
                flows,
                predicted_utilization=pred_util,
                link_states=self.link_states,
                predicted_uncertainty=pred_unc,
                previous_paths=self.active_paths,
                current_time_s=timestamp_s,
                reliable=False,
                hysteresis_threshold=0.0,
                fallback_config=self.fallback_config,
            )
        elif method == "gnn_reliable":
            decisions = route_gnn(
                self.base_topology,
                flows,
                predicted_utilization=pred_util,
                link_states=self.link_states,
                predicted_uncertainty=pred_unc,
                previous_paths=self.active_paths,
                current_time_s=timestamp_s,
                reliable=True,
                hysteresis_threshold=self.hysteresis_threshold,
                fallback_config=self.fallback_config,
            )
        else:
            raise ValueError(f"Unknown routing method: {method!r}")
        t2 = time.perf_counter()

        self.install_routes_safely(decisions, timestamp_s=timestamp_s, install_callback=install_callback)
        t3 = time.perf_counter()

        self.timing_logs.append(
            ControlDecisionTiming(
                timestamp_s=timestamp_s,
                telemetry_age_s=telemetry_age_s,
                inference_ms=(t1 - t0) * 1000.0,
                route_compute_ms=(t2 - t1) * 1000.0,
                rule_install_ms=(t3 - t2) * 1000.0,
                total_decision_ms=(t3 - t0) * 1000.0,
            )
        )
        return decisions


# Optional OpenFlow 1.3 os-ken runtime wrapper for Linux / Mininet execution.
try:  # pragma: no cover - requires Linux os-ken installation
    from os_ken.base import app_manager  # pyright: ignore[reportMissingImports]
    from os_ken.controller import ofp_event  # pyright: ignore[reportMissingImports]
    from os_ken.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls  # pyright: ignore[reportMissingImports]
    from os_ken.lib import hub  # pyright: ignore[reportMissingImports]
    from os_ken.ofproto import ofproto_v1_3  # pyright: ignore[reportMissingImports]

    class OpenFlow13Controller(app_manager.OSKenApp):
        """OpenFlow 1.3 SDN controller wrapping SDNControlPlane for live Mininet experiments."""

        OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.datapaths: dict[int, Any] = {}
            self.prev_port_bytes: dict[tuple[int, int], tuple[int, float]] = {}
            self.poll_interval_s = 5.0
            self.monitor_thread = hub.spawn(self._poll_port_stats)

        @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
        def switch_features_handler(self, ev: Any) -> None:
            datapath = ev.msg.datapath
            self.datapaths[datapath.id] = datapath
            ofproto = datapath.ofproto
            parser = datapath.ofproto_parser
            match = parser.OFPMatch()
            actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]
            inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
            mod = parser.OFPFlowMod(datapath=datapath, priority=0, match=match, instructions=inst)
            datapath.send_msg(mod)

        def _poll_port_stats(self) -> None:
            while True:
                for dp in list(self.datapaths.values()):
                    parser = dp.ofproto_parser
                    req = parser.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY)
                    dp.send_msg(req)
                hub.sleep(self.poll_interval_s)

        @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
        def port_stats_reply_handler(self, ev: Any) -> None:
            now = time.time()
            dpid = ev.msg.datapath.id
            for stat in ev.msg.body:
                key = (dpid, stat.port_no)
                self.prev_port_bytes[key] = (int(stat.tx_bytes), now)

except ImportError:
    OpenFlow13Controller = None  # type: ignore[assignment,misc]
