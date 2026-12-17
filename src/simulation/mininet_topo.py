"""Mininet topology builder and node/switch/host mapping specification (Week 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx


@dataclass(frozen=True)
class MininetTopologySpec:
    """Platform-independent Mininet wiring plan derived from a cleaned NetworkX graph."""

    topology_id: str
    switches: list[dict[str, Any]]
    hosts: list[dict[str, Any]]
    links: list[dict[str, Any]]


def build_mininet_spec(graph: nx.Graph) -> MininetTopologySpec:
    """Build deterministic switch, host, and link wiring metadata from a cleaned graph."""
    switches: list[dict[str, Any]] = []
    hosts: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    node_to_switch: dict[str, str] = {}

    for idx, (node_id, attrs) in enumerate(sorted(graph.nodes(data=True), key=lambda x: str(x[0])), start=1):
        s_name = str(attrs.get("switch_id", f"s{idx}"))
        dpid = int(attrs.get("dpid", idx))
        h_name = f"h{dpid}"
        ip_addr = f"10.0.{(dpid // 250)}.{(dpid % 250) + 1}/16"
        node_to_switch[str(node_id)] = s_name
        switches.append({"node_id": str(node_id), "switch_id": s_name, "dpid": dpid})
        hosts.append({"host_id": h_name, "switch_id": s_name, "node_id": str(node_id), "ip": ip_addr})

    for u, v, attrs in sorted(graph.edges(data=True), key=lambda e: (str(e[0]), str(e[1]))):
        links.append(
            {
                "u_node": str(u),
                "v_node": str(v),
                "u_switch": node_to_switch[str(u)],
                "v_switch": node_to_switch[str(v)],
                "capacity_mbps": float(attrs.get("capacity_mbps", 100.0)),
                "delay_ms": float(attrs.get("delay_ms", 2.0)),
            }
        )

    return MininetTopologySpec(
        topology_id=str(graph.graph.get("topology_id", "unknown")),
        switches=switches,
        hosts=hosts,
        links=links,
    )


try:  # pragma: no cover - requires Linux + mininet
    from mininet.topo import Topo  # pyright: ignore[reportMissingImports]

    class GraphTopology(Topo):
        """Mininet Topo subclass built directly from a cleaned NetworkX topology."""

        def build(self, graph: nx.Graph) -> None:
            spec = build_mininet_spec(graph)
            switches: dict[str, str] = {}
            for sw in spec.switches:
                switches[sw["node_id"]] = self.addSwitch(
                    sw["switch_id"],
                    dpid=f"{sw['dpid']:016x}",
                    protocols="OpenFlow13",
                )
            for link in spec.links:
                self.addLink(
                    switches[link["u_node"]],
                    switches[link["v_node"]],
                    bw=link["capacity_mbps"],
                    delay=f"{link['delay_ms']}ms",
                )
            for host in spec.hosts:
                h = self.addHost(host["host_id"], ip=host["ip"])
                self.addLink(h, switches[host["node_id"]], bw=100)

except ImportError:
    class GraphTopology:  # type: ignore[no-redef]
        """Placeholder GraphTopology raising a clear error when Mininet is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "Mininet is not installed in this environment. "
                "Run Mininet topologies on Ubuntu/Linux after running scripts/setup_ubuntu.sh."
            )
