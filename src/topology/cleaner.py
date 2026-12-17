"""Topology validation, structural cleaning, and provenance manifest generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import networkx as nx


@dataclass
class CleaningReport:
    """Audit record documenting every structural modification applied to a topology."""

    topology_id: str
    source_file: str
    raw_nodes: int
    raw_edges: int
    is_multigraph: bool
    is_directed: bool
    parallel_edges_collapsed: int
    self_loops_removed: int
    raw_components: int
    disconnected_nodes_removed: list[str]
    disconnected_edges_removed: int
    cleaned_nodes: int
    cleaned_edges: int
    node_to_switch: dict[str, dict[str, Any]]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the cleaning report to a JSON-compatible dictionary."""
        return asdict(self)


def _node_sort_key(node_id: Any) -> tuple[int, int | str, str]:
    """Sort numeric node IDs numerically before lexicographic IDs."""
    text = str(node_id)
    if text.isdigit():
        return (0, int(text), text)
    return (1, text, text)


def _sanitize_graphml_value(value: Any) -> str | int | float | bool:
    """Ensure attribute values are valid GraphML scalar types."""
    if isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, sort_keys=True)


def clean_topology(
    raw_graph: nx.Graph,
    topology_id: str | None = None,
    source_file: str = "",
) -> tuple[nx.Graph, CleaningReport]:
    """Convert a raw GraphML graph into a validated, connected, simple undirected graph.

    The cleaning policy follows the roadmap:
    1. Reject empty graphs.
    2. Collapse multi-edges / directed edges into a simple undirected graph and record
       how many parallel or reciprocal edges were collapsed.
    3. Remove self-loops and record their count.
    4. Keep only the largest connected component if disconnected, logging dropped nodes/edges.
    5. Assign deterministic emulator switch IDs (``s1..sN``) and DPIDs (``1..N``) while
       preserving the original GraphML node IDs.
    """
    if raw_graph.number_of_nodes() == 0:
        raise ValueError("Empty topology")

    topo_id = topology_id or str(raw_graph.graph.get("topology_id", "unknown"))
    src_file = source_file or str(raw_graph.graph.get("source_file", ""))

    raw_nodes = raw_graph.number_of_nodes()
    raw_edges = raw_graph.number_of_edges()
    is_multigraph = raw_graph.is_multigraph()
    is_directed = raw_graph.is_directed()

    notes: list[str] = []
    if is_multigraph:
        notes.append("Converted multigraph to simple undirected graph.")
    if is_directed:
        notes.append("Converted directed graph to undirected simple graph.")

    # Collapse parallel/reciprocal edges into a simple undirected graph.
    simple_graph = nx.Graph(raw_graph)
    parallel_edges_collapsed = max(0, raw_edges - simple_graph.number_of_edges())
    if parallel_edges_collapsed > 0:
        notes.append(f"Collapsed {parallel_edges_collapsed} parallel or reciprocal edges.")

    # Remove self-loops before component analysis.
    self_loops = list(nx.selfloop_edges(simple_graph))
    self_loops_removed = len(self_loops)
    if self_loops_removed > 0:
        simple_graph.remove_edges_from(self_loops)
        notes.append(f"Removed {self_loops_removed} self-loop edge(s).")

    # Retain the largest connected component deterministically.
    components = list(nx.connected_components(simple_graph))
    raw_components = len(components)
    disconnected_nodes_removed: list[str] = []
    disconnected_edges_removed = 0

    if raw_components > 1:
        largest_component = max(
            components,
            key=lambda comp: (len(comp), [-ord(c) for c in min(str(n) for n in comp)]),
        )
        dropped_nodes = set(simple_graph.nodes()) - set(largest_component)
        disconnected_nodes_removed = sorted((str(n) for n in dropped_nodes), key=_node_sort_key)
        edges_before_comp = simple_graph.number_of_edges()
        simple_graph = simple_graph.subgraph(largest_component).copy()
        disconnected_edges_removed = edges_before_comp - simple_graph.number_of_edges()
        notes.append(
            f"Retained largest component ({len(largest_component)}/{raw_nodes} nodes) "
            f"across {raw_components} raw components."
        )
    else:
        simple_graph = simple_graph.copy()

    # Normalize node identifiers to strings and attach emulator switch mappings.
    ordered_nodes = sorted(simple_graph.nodes(), key=_node_sort_key)
    relabel_map = {node: str(node) for node in ordered_nodes}
    if any(node != str(node) for node in ordered_nodes):
        simple_graph = nx.relabel_nodes(simple_graph, relabel_map, copy=True)

    ordered_str_nodes = [str(node) for node in ordered_nodes]
    node_to_switch: dict[str, dict[str, Any]] = {}
    for dpid, node_id in enumerate(ordered_str_nodes, start=1):
        switch_id = f"s{dpid}"
        attrs = simple_graph.nodes[node_id]
        attrs["original_node_id"] = node_id
        attrs["switch_id"] = switch_id
        attrs["dpid"] = dpid
        label = str(attrs.get("label", node_id))
        node_to_switch[node_id] = {
            "switch_id": switch_id,
            "dpid": dpid,
            "label": label,
        }

    simple_graph.graph["topology_id"] = topo_id
    simple_graph.graph["source_file"] = src_file
    simple_graph.graph["cleaned"] = True

    report = CleaningReport(
        topology_id=topo_id,
        source_file=src_file,
        raw_nodes=raw_nodes,
        raw_edges=raw_edges,
        is_multigraph=is_multigraph,
        is_directed=is_directed,
        parallel_edges_collapsed=parallel_edges_collapsed,
        self_loops_removed=self_loops_removed,
        raw_components=raw_components,
        disconnected_nodes_removed=disconnected_nodes_removed,
        disconnected_edges_removed=disconnected_edges_removed,
        cleaned_nodes=simple_graph.number_of_nodes(),
        cleaned_edges=simple_graph.number_of_edges(),
        node_to_switch=node_to_switch,
        notes=notes,
    )
    return simple_graph, report


def save_cleaned_topology(
    graph: nx.Graph,
    report: CleaningReport,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write a cleaned topology GraphML file and its JSON provenance manifest."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    export_graph = nx.Graph()
    for key, value in graph.graph.items():
        if key in {"node_default", "edge_default"}:
            continue
        export_graph.graph[key] = _sanitize_graphml_value(value)

    for node_id, attrs in graph.nodes(data=True):
        clean_attrs = {k: _sanitize_graphml_value(v) for k, v in attrs.items()}
        export_graph.add_node(str(node_id), **clean_attrs)

    for u, v, attrs in graph.edges(data=True):
        clean_attrs = {k: _sanitize_graphml_value(v) for k, v in attrs.items()}
        export_graph.add_edge(str(u), str(v), **clean_attrs)

    graphml_path = out_path / f"{report.topology_id}.graphml"
    manifest_path = out_path / f"{report.topology_id}.manifest.json"

    nx.write_graphml(export_graph, graphml_path)

    edge_records = []
    for u, v, attrs in sorted(
        export_graph.edges(data=True),
        key=lambda item: (min(item[0], item[1]), max(item[0], item[1])),
    ):
        edge_records.append(
            {
                "u": u,
                "v": v,
                "u_switch": export_graph.nodes[u].get("switch_id"),
                "v_switch": export_graph.nodes[v].get("switch_id"),
                "capacity_mbps": attrs.get("capacity_mbps"),
                "delay_ms": attrs.get("delay_ms"),
                "capacity_source": attrs.get("capacity_source"),
            }
        )

    manifest = {
        "cleaning_report": report.to_dict(),
        "capacity_metadata": {
            "capacity_source": export_graph.graph.get("capacity_source"),
            "capacity_profile": export_graph.graph.get("capacity_profile"),
            "capacity_seed": export_graph.graph.get("capacity_seed"),
        },
        "edges": edge_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return graphml_path, manifest_path
