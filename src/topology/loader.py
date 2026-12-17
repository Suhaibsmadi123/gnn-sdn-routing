"""GraphML topology discovery and loading utilities."""

from __future__ import annotations

from pathlib import Path
import networkx as nx

from src.topology.cleaner import clean_topology


def discover_graphml_files(raw_dir: str | Path) -> list[Path]:
    """Return all GraphML files under ``raw_dir`` sorted deterministically by name."""
    directory = Path(raw_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Topology directory not found: {directory}")
    return sorted(directory.glob("*.graphml"), key=lambda p: p.name.lower())


def load_raw_topology(file_path: str | Path) -> nx.Graph:
    """Load a raw NetworkX graph from a GraphML file without structural cleaning.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the loaded topology has zero nodes.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(path)

    graph = nx.read_graphml(path)
    if graph.number_of_nodes() == 0:
        raise ValueError(f"Empty topology: {path.name}")

    graph.graph["topology_id"] = path.stem
    graph.graph["source_file"] = path.name
    return graph


def load_topology(file_path: str | Path) -> nx.Graph:
    """Load and clean a GraphML topology into a connected simple undirected graph."""
    raw_graph = load_raw_topology(file_path)
    cleaned_graph, _ = clean_topology(
        raw_graph,
        topology_id=raw_graph.graph.get("topology_id"),
        source_file=raw_graph.graph.get("source_file", ""),
    )
    return cleaned_graph
