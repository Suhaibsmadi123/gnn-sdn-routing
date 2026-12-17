"""Generate all 10 manuscript figures directly from saved artifacts and checkpoints.

Usage:
    python scripts/generate_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.plots import (  # noqa: E402
    plot_ablation_study,
    plot_actual_vs_predicted,
    plot_generalization_unseen_topologies,
    plot_gnn_model_architecture,
    plot_max_link_utilization_comparison,
    plot_proposed_system_architecture,
    plot_routing_latency_comparison,
    plot_routing_stability_and_failure_recovery,
    plot_topology_zoo_examples,
    plot_training_vs_validation_loss,
)
from src.dataset.pyg_dataset import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, build_pyg_dataset  # noqa: E402
from src.dataset.splits import GraphFeatureScaler, load_split_manifest  # noqa: E402
from src.models.baselines import PerEdgeMLPPredictor, SimpleGraphEncoderPredictor  # noqa: E402
from src.models.gnn import EdgeAwareGNN, GNNEnsemble, ResidualUncertaintyCalibrator  # noqa: E402
from src.models.train import train_model  # noqa: E402
from src.topology.capacity import assign_capacities  # noqa: E402
from src.topology.loader import load_topology  # noqa: E402


def _load_topologies(ids: tuple[str, ...], raw_dir: Path) -> dict[str, object]:
    return {
        tid: assign_capacities(load_topology(raw_dir / f"{tid}.graphml"), seed=42, profile="heterogeneous")
        for tid in ids
    }


def main() -> None:
    raw_dir = REPO_ROOT / "data" / "raw" / "graphml"
    telemetry_dir = REPO_ROOT / "data" / "telemetry"
    ckpt_dir = REPO_ROOT / "artifacts" / "checkpoints"
    results_dir = REPO_ROOT / "artifacts" / "results"
    fig_dir = REPO_ROOT / "artifacts" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Remove legacy 01..10 filenames if present so only fig01..fig10 remain.
    for old_png in fig_dir.glob("[0-9][0-9]_*.png"):
        old_png.unlink()

    manifest = load_split_manifest(REPO_ROOT / "configs" / "split.yaml")
    train_topos = _load_topologies(manifest.train, raw_dir)
    val_topos = _load_topologies(manifest.validation, raw_dir)
    test_topos = _load_topologies(manifest.test, raw_dir)

    scaler = GraphFeatureScaler.load(ckpt_dir / "feature_scaler.json")
    calibrator = ResidualUncertaintyCalibrator.load(ckpt_dir / "calibrator.json")

    models = []
    for seed in (11, 22, 33):
        m = EdgeAwareGNN(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=64, num_layers=3)
        m.load_state_dict(torch.load(ckpt_dir / f"gnn_seed_{seed}.pt", map_location="cpu", weights_only=True))
        m.eval()
        models.append(m)
    ensemble = GNNEnsemble(models=models, calibrator=calibrator)

    test_df = pd.read_csv(telemetry_dir / "test_labeled_telemetry.csv")
    test_raw = build_pyg_dataset(test_df, test_topos)
    test_scaled = scaler.transform(test_raw)

    cal_stats = json.loads((results_dir / "calibration_stats.json").read_text(encoding="utf-8"))["test"]
    per_topo_df = pd.read_csv(results_dir / "prediction_per_topology.csv")
    test_topo_df = per_topo_df.loc[per_topo_df["split"] == "test"].copy()
    routing_df = pd.read_csv(results_dir / "routing_experiments_raw.csv")
    sweep_df = pd.read_csv(results_dir / "hysteresis_sweep.csv")

    histories_path = results_dir / "training_histories.json"
    if histories_path.exists():
        histories = json.loads(histories_path.read_text(encoding="utf-8"))
    else:
        print("training_histories.json not found; computing loss curves from cached telemetry CSVs...")
        train_df = pd.read_csv(telemetry_dir / "train_labeled_telemetry.csv")
        val_df = pd.read_csv(telemetry_dir / "val_labeled_telemetry.csv")
        train_sc = scaler.transform(build_pyg_dataset(train_df, train_topos))
        val_sc = scaler.transform(build_pyg_dataset(val_df, val_topos))
        mlp_res = train_model(
            lambda: PerEdgeMLPPredictor(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=64),
            train_sc, val_sc, epochs=35, seed=42,
        )
        simple_res = train_model(
            lambda: SimpleGraphEncoderPredictor(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=64),
            train_sc, val_sc, epochs=35, seed=42,
        )
        gnn_res = train_model(
            lambda: EdgeAwareGNN(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=64, num_layers=3),
            train_sc, val_sc, epochs=35, seed=11,
        )
        histories = {
            "Per-Edge MLP": mlp_res.history,
            "Simple Graph Encoder": simple_res.history,
            "EdgeAwareGNN (seed 11)": gnn_res.history,
        }
        histories_path.write_text(json.dumps(histories, indent=2), encoding="utf-8")

    outputs = [
        plot_proposed_system_architecture(fig_dir / "fig01_proposed_system_architecture.png"),
        plot_gnn_model_architecture(fig_dir / "fig02_gnn_model_architecture.png"),
        plot_topology_zoo_examples(
            [("Train", train_topos["Abilene"]), ("Validation", val_topos["Hibernia"]), ("Held-Out Test", test_topos["Arnes"])],
            fig_dir / "fig03_topology_zoo_examples.png",
        ),
        plot_actual_vs_predicted(test_raw, test_scaled, ensemble, cal_stats, fig_dir / "fig04_actual_vs_predicted_utilization.png"),
        plot_training_vs_validation_loss(histories, fig_dir / "fig05_training_vs_validation_loss.png"),
        plot_routing_latency_comparison(routing_df, fig_dir / "fig06_routing_latency_comparison.png"),
        plot_max_link_utilization_comparison(routing_df, fig_dir / "fig07_max_link_utilization_comparison.png"),
        plot_generalization_unseen_topologies(test_topo_df, routing_df, fig_dir / "fig08_generalization_unseen_topologies.png"),
        plot_routing_stability_and_failure_recovery(sweep_df, routing_df, fig_dir / "fig09_routing_stability_and_failure_recovery.png"),
        plot_ablation_study(routing_df, fig_dir / "fig10_ablation_study.png"),
    ]
    for p in outputs:
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
