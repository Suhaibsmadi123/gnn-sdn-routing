"""Inspect, validate, clean, and inventory Internet Topology Zoo GraphML files.

Usage:
    python scripts/inspect_topologies.py
    python scripts/inspect_topologies.py --profile heterogeneous --seed 42 --export-all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import networkx as nx
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.topology.capacity import assign_capacities  # noqa: E402
from src.topology.cleaner import clean_topology, save_cleaned_topology  # noqa: E402
from src.topology.loader import discover_graphml_files, load_raw_topology  # noqa: E402


def compute_inventory_row(
    file_path: Path,
    profile: str,
    seed: int,
    base_delay_ms: float,
    choices: list[int] | None,
    cleaned_out_dir: Path | None = None,
) -> dict[str, object]:
    """Load, clean, validate, and summarize a single GraphML topology."""
    raw_graph = load_raw_topology(file_path)
    cleaned_graph, report = clean_topology(
        raw_graph,
        topology_id=file_path.stem,
        source_file=file_path.name,
    )
    assigned_graph = assign_capacities(
        cleaned_graph,
        seed=seed,
        profile=profile,
        choices=choices,
        base_delay_ms=base_delay_ms,
    )

    if cleaned_out_dir is not None and assigned_graph.number_of_edges() > 0:
        save_cleaned_topology(assigned_graph, report, cleaned_out_dir)

    degrees = [deg for _, deg in assigned_graph.degree()]
    min_deg = min(degrees) if degrees else 0
    max_deg = max(degrees) if degrees else 0
    mean_deg = sum(degrees) / len(degrees) if degrees else 0.0
    components = nx.number_connected_components(assigned_graph) if assigned_graph.number_of_nodes() > 0 else 0
    is_connected = nx.is_connected(assigned_graph) if assigned_graph.number_of_nodes() > 0 else False

    return {
        "topology_id": report.topology_id,
        "source_file": report.source_file,
        "raw_nodes": report.raw_nodes,
        "raw_edges": report.raw_edges,
        "nodes": report.cleaned_nodes,
        "edges": report.cleaned_edges,
        "raw_components": report.raw_components,
        "components": components,
        "connected": is_connected,
        "density": round(nx.density(assigned_graph), 6),
        "min_degree": min_deg,
        "mean_degree": round(mean_deg, 4),
        "max_degree": max_deg,
        "is_multigraph": report.is_multigraph,
        "parallel_edges_collapsed": report.parallel_edges_collapsed,
        "self_loops_removed": report.self_loops_removed,
        "disconnected_nodes_removed": len(report.disconnected_nodes_removed),
        "disconnected_edges_removed": report.disconnected_edges_removed,
        "capacity_profile": profile,
        "capacity_seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and validate Topology Zoo GraphML corpus.")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "graphml")
    parser.add_argument("--cleaned-dir", type=Path, default=REPO_ROOT / "data" / "cleaned")
    parser.add_argument("--inventory-csv", type=Path, default=REPO_ROOT / "data" / "cleaned" / "topology_inventory.csv")
    parser.add_argument("--summary-json", type=Path, default=REPO_ROOT / "data" / "cleaned" / "corpus_summary.json")
    parser.add_argument("--capacity-config", type=Path, default=REPO_ROOT / "configs" / "capacity.yaml")
    parser.add_argument("--profile", type=str, default=None, help="Override capacity profile from capacity.yaml.")
    parser.add_argument("--seed", type=int, default=None, help="Override capacity seed from capacity.yaml.")
    parser.add_argument(
        "--topologies",
        nargs="*",
        default=None,
        help="Optional list of topology IDs (stems) to export cleaned files for. If omitted, exports all valid graphs.",
    )
    parser.add_argument("--no-export", action="store_true", help="Only build inventory CSV without writing cleaned GraphMLs.")
    args = parser.parse_args()

    cap_cfg = yaml.safe_load(args.capacity_config.read_text(encoding="utf-8"))
    profile = args.profile or cap_cfg.get("default_profile", "heterogeneous")
    seed = args.seed if args.seed is not None else int(cap_cfg.get("default_seed", 42))
    base_delay_ms = float(cap_cfg.get("base_delay_ms", 2.0))
    choices = cap_cfg.get("profiles", {}).get(profile, {}).get("choices_mbps")

    selected_set = set(args.topologies) if args.topologies else None
    files = discover_graphml_files(args.raw_dir)
    if not files:
        raise SystemExit(f"No .graphml files found in {args.raw_dir}")

    rows: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        export_dir = None
        if not args.no_export and (selected_set is None or file_path.stem in selected_set):
            export_dir = args.cleaned_dir / "graphs"
        try:
            row = compute_inventory_row(
                file_path=file_path,
                profile=profile,
                seed=seed,
                base_delay_ms=base_delay_ms,
                choices=choices,
                cleaned_out_dir=export_dir,
            )
            rows.append(row)
        except Exception as exc:  # pragma: no cover - defensive logging for malformed external files
            errors.append({"file": file_path.name, "error": f"{type(exc).__name__}: {exc}"})

    if rows:
        df = pd.DataFrame(rows).sort_values(["nodes", "edges", "topology_id"]).reset_index(drop=True)
    else:
        df = pd.DataFrame()
    args.inventory_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.inventory_csv, index=False)

    summary = {
        "total_graphml_files": len(files),
        "validated_topologies": int(len(df)),
        "failed_topologies": errors,
        "multigraph_count": int(df["is_multigraph"].sum()) if not df.empty else 0,
        "disconnected_raw_count": int((df["raw_components"] > 1).sum()) if not df.empty else 0,
        "self_loop_topology_count": int((df["self_loops_removed"] > 0).sum()) if not df.empty else 0,
        "all_cleaned_connected": bool(df["connected"].all()) if not df.empty else False,
        "size_buckets": {
            "small_le_20_nodes": int((df["nodes"] <= 20).sum()),
            "medium_21_to_45_nodes": int(((df["nodes"] > 20) & (df["nodes"] <= 45)).sum()),
            "large_gt_45_nodes": int((df["nodes"] > 45).sum()),
        },
        "capacity_profile": profile,
        "capacity_seed": seed,
    }
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Processed {len(files)} GraphML files -> {len(df)} validated topologies.")
    print(f"Inventory CSV: {args.inventory_csv}")
    print(f"Corpus summary: {args.summary_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
