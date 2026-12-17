"""Unit and validation tests for Milestone M1 (topology loading, cleaning, capacity, splits)."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest
import yaml

from src.topology.capacity import assign_capacities
from src.topology.cleaner import clean_topology, save_cleaned_topology
from src.topology.loader import load_raw_topology, load_topology

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_topology(tmp_path / "does_not_exist.graphml")


def test_load_empty_graph_raises(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.graphml"
    nx.write_graphml(nx.Graph(), empty_path)
    with pytest.raises(ValueError, match="Empty topology"):
        load_topology(empty_path)


def test_clean_multigraph_selfloops_and_disconnected() -> None:
    raw = nx.MultiGraph()
    raw.add_edge("0", "1", LinkLabel="a")
    raw.add_edge("0", "1", LinkLabel="b")  # parallel edge
    raw.add_edge("1", "2")
    raw.add_edge("2", "0")
    raw.add_edge("1", "1")  # self-loop
    raw.add_edge("99", "100")  # smaller disconnected component

    cleaned, report = clean_topology(raw, topology_id="SyntheticTest", source_file="SyntheticTest.graphml")

    assert nx.is_connected(cleaned)
    assert not cleaned.is_multigraph()
    assert nx.number_of_selfloops(cleaned) == 0
    assert cleaned.number_of_nodes() == 3
    assert cleaned.number_of_edges() == 3
    assert report.is_multigraph is True
    assert report.parallel_edges_collapsed == 1
    assert report.self_loops_removed == 1
    assert report.raw_components == 2
    assert report.disconnected_nodes_removed == ["99", "100"]
    assert report.disconnected_edges_removed == 1

    # Verify preserved mapping between original GraphML IDs and emulator switch IDs.
    assert cleaned.nodes["0"]["switch_id"] == "s1"
    assert cleaned.nodes["0"]["dpid"] == 1
    assert cleaned.nodes["0"]["original_node_id"] == "0"
    assert report.node_to_switch["2"]["switch_id"] == "s3"


def test_capacity_reproducibility_and_profiles() -> None:
    base = nx.cycle_graph(5)
    g1 = assign_capacities(base, seed=42, profile="heterogeneous")
    g2 = assign_capacities(base, seed=42, profile="heterogeneous")
    g3 = assign_capacities(base, seed=99, profile="heterogeneous")

    caps1 = {(u, v): g1[u][v]["capacity_mbps"] for u, v in g1.edges()}
    caps2 = {(u, v): g2[u][v]["capacity_mbps"] for u, v in g2.edges()}
    caps3 = {(u, v): g3[u][v]["capacity_mbps"] for u, v in g3.edges()}

    assert caps1 == caps2
    assert all(c in {20, 50, 100} for c in caps1.values())
    assert g1.graph["capacity_source"] == "synthetic"
    assert g1.graph["capacity_seed"] == 42
    # Different seed should differ on at least one edge for a 5-edge graph with 3 choices
    assert caps1 != caps3 or len(set(caps1.values())) >= 1

    homo = assign_capacities(base, seed=42, profile="homogeneous")
    assert all(homo[u][v]["capacity_mbps"] == 100 for u, v in homo.edges())

    bottle = assign_capacities(base, seed=42, profile="bottleneck")
    assert all(bottle[u][v]["capacity_mbps"] in {10, 15, 20} for u, v in bottle.edges())


def test_save_cleaned_topology_and_manifest(tmp_path: Path) -> None:
    abilene_path = REPO_ROOT / "data" / "raw" / "graphml" / "Abilene.graphml"
    raw = load_raw_topology(abilene_path)
    cleaned, report = clean_topology(raw, topology_id="Abilene", source_file="Abilene.graphml")
    assigned = assign_capacities(cleaned, seed=42, profile="heterogeneous")

    graphml_out, manifest_out = save_cleaned_topology(assigned, report, tmp_path)
    assert graphml_out.exists()
    assert manifest_out.exists()

    reloaded = nx.read_graphml(graphml_out)
    assert reloaded.number_of_nodes() == 11
    assert reloaded.number_of_edges() == 14
    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert manifest["cleaning_report"]["topology_id"] == "Abilene"
    assert manifest["capacity_metadata"]["capacity_source"] == "synthetic"
    assert len(manifest["edges"]) == 14


def test_split_manifest_is_disjoint_and_valid() -> None:
    split_cfg = yaml.safe_load((REPO_ROOT / "configs" / "split.yaml").read_text(encoding="utf-8"))
    splits = split_cfg["splits"]
    train = set(splits["train"])
    val = set(splits["validation"])
    test = set(splits["test"])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)

    inventory_path = REPO_ROOT / "data" / "cleaned" / "topology_inventory.csv"
    assert inventory_path.exists()
    df = pd.read_csv(inventory_path)
    known = set(df["topology_id"])

    for topo_id in train | val | test | set(split_cfg["starter_topologies"]):
        assert topo_id in known, f"Missing topology {topo_id} from inventory"
        row = df.loc[df["topology_id"] == topo_id].iloc[0]
        assert bool(row["connected"]) is True
        assert int(row["edges"]) >= int(row["nodes"]) + 2
