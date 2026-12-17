"""End-to-end research pipeline covering Weeks 1-8 of the GNN-SDN coding roadmap.

Runs:
1. Topology loading & capacity assignment on disjoint train/validation/test splits.
2. Telemetry collection + leakage-free time-aligned future utilization labeling.
3. PyG Data conversion with training-only feature normalization.
4. Training & evaluation of Persistence, Per-Edge MLP, Simple Graph Encoder, and 3-seed EdgeAwareGNN ensemble + residual uncertainty calibrator.
5. Paired closed-loop routing experiments across 6 methods x 5 scenarios x 5 seeds on held-out test topologies, plus hysteresis threshold sweep.
6. Statistical summaries, all 10 required manuscript figures, and automated markdown summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.metrics import paired_comparison_table, summarize_routing_results  # noqa: E402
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
from src.dataset.pyg_dataset import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, build_pyg_dataset, summarize_dataset  # noqa: E402
from src.dataset.splits import GraphFeatureScaler, assert_no_topology_leakage, load_split_manifest  # noqa: E402
from src.dataset.telemetry import build_future_utilization_labels, recompute_utilization_from_counters  # noqa: E402
from src.models.baselines import PerEdgeMLPPredictor, SimpleGraphEncoderPredictor  # noqa: E402
from src.models.evaluate import evaluate_predictors  # noqa: E402
from src.models.inference import GNNLinkPredictor  # noqa: E402
from src.models.train import train_gnn_ensemble, train_model  # noqa: E402
from src.routing.fallback import FallbackConfig  # noqa: E402
from src.simulation.runner import run_experiment  # noqa: E402
from src.topology.capacity import assign_capacities  # noqa: E402
from src.topology.loader import load_topology  # noqa: E402


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(empty)_"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _load_split_topologies(topo_ids: tuple[str, ...], raw_dir: Path, profile: str, cap_seed: int) -> dict[str, object]:
    topos = {}
    for tid in topo_ids:
        g = load_topology(raw_dir / f"{tid}.graphml")
        topos[tid] = assign_capacities(g, seed=cap_seed, profile=profile)
    return topos


def _collect_labeled_telemetry(
    topologies: dict[str, object],
    scenarios: list[str],
    seeds: list[int],
    policies: list[str],
    duration_s: float,
    interval_s: float,
    horizon_s: float,
) -> pd.DataFrame:
    frames = []
    for tid, topo in topologies.items():
        for policy in policies:
            for scenario in scenarios:
                for seed in seeds:
                    res = run_experiment(
                        method=policy,
                        scenario=scenario,
                        seed=seed,
                        topology=topo,
                        duration_s=duration_s,
                        interval_s=interval_s,
                        backend="emulator",
                    )
                    frames.append(res.telemetry_df)
    raw_df = pd.concat(frames, ignore_index=True)
    recomputed = recompute_utilization_from_counters(raw_df)
    return build_future_utilization_labels(recomputed, horizon_s=horizon_s, tolerance_s=0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full GNN-SDN research pipeline.")
    parser.add_argument("--epochs", type=int, default=45, help="Max epochs for MLP/GNN training.")
    parser.add_argument("--duration-s", type=float, default=90.0, help="Simulation episode duration (seconds).")
    parser.add_argument("--interval-s", type=float, default=5.0, help="Telemetry polling interval (seconds).")
    parser.add_argument("--horizon-s", type=float, default=10.0, help="Prediction horizon (seconds).")
    parser.add_argument("--profile", type=str, default="heterogeneous", help="Capacity profile.")
    args = parser.parse_args()

    raw_dir = REPO_ROOT / "data" / "raw" / "graphml"
    telemetry_dir = REPO_ROOT / "data" / "telemetry"
    graphs_dir = REPO_ROOT / "data" / "graphs"
    ckpt_dir = REPO_ROOT / "artifacts" / "checkpoints"
    fig_dir = REPO_ROOT / "artifacts" / "figures"
    results_dir = REPO_ROOT / "artifacts" / "results"
    paper_dir = REPO_ROOT / "paper"
    for d in (telemetry_dir, graphs_dir, ckpt_dir, fig_dir, results_dir, paper_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest(REPO_ROOT / "configs" / "split.yaml")
    train_topos = _load_split_topologies(manifest.train, raw_dir, args.profile, cap_seed=42)
    val_topos = _load_split_topologies(manifest.validation, raw_dir, args.profile, cap_seed=42)
    test_topos = _load_split_topologies(manifest.test, raw_dir, args.profile, cap_seed=42)

    print("Stage 1: Collecting telemetry & building leakage-free PyG datasets...")
    train_df = _collect_labeled_telemetry(
        train_topos, ["low", "medium", "high", "bursty"], [101, 102], ["dijkstra", "capacity_shortest"],
        args.duration_s, args.interval_s, args.horizon_s,
    )
    val_df = _collect_labeled_telemetry(
        val_topos, ["low", "medium", "high", "bursty"], [201, 202], ["dijkstra", "capacity_shortest"],
        args.duration_s, args.interval_s, args.horizon_s,
    )
    test_df = _collect_labeled_telemetry(
        test_topos, ["low", "medium", "high", "bursty"], [301, 302], ["dijkstra", "capacity_shortest"],
        args.duration_s, args.interval_s, args.horizon_s,
    )
    assert_no_topology_leakage(train_df, val_df, test_df)

    train_df.to_csv(telemetry_dir / "train_labeled_telemetry.csv", index=False)
    val_df.to_csv(telemetry_dir / "val_labeled_telemetry.csv", index=False)
    test_df.to_csv(telemetry_dir / "test_labeled_telemetry.csv", index=False)

    train_raw = build_pyg_dataset(train_df, train_topos)
    val_raw = build_pyg_dataset(val_df, val_topos)
    test_raw = build_pyg_dataset(test_df, test_topos)

    scaler = GraphFeatureScaler().fit(train_raw)
    scaler.save(ckpt_dir / "feature_scaler.json")
    train_scaled = scaler.transform(train_raw)
    val_scaled = scaler.transform(val_raw)
    test_scaled = scaler.transform(test_raw)

    torch.save(train_scaled[:20], graphs_dir / "train_sample_graphs.pt")
    torch.save(test_scaled[:20], graphs_dir / "test_sample_graphs.pt")
    dataset_summary = {
        "train": summarize_dataset(train_raw),
        "validation": summarize_dataset(val_raw),
        "test": summarize_dataset(test_raw),
    }
    (graphs_dir / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")

    print("Stage 2: Training Persistence, MLP, Simple Graph Encoder, and EdgeAwareGNN Ensemble...")
    mlp_res = train_model(
        model_fn=lambda: PerEdgeMLPPredictor(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=64),
        train_graphs=train_scaled,
        val_graphs=val_scaled,
        epochs=args.epochs,
        seed=42,
        checkpoint_path=ckpt_dir / "mlp.pt",
    )
    simple_res = train_model(
        model_fn=lambda: SimpleGraphEncoderPredictor(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim=64),
        train_graphs=train_scaled,
        val_graphs=val_scaled,
        epochs=args.epochs,
        seed=42,
        checkpoint_path=ckpt_dir / "simple_gnn.pt",
    )
    ensemble, gnn_results = train_gnn_ensemble(
        node_dim=NODE_FEATURE_DIM,
        edge_dim=EDGE_FEATURE_DIM,
        train_graphs=train_scaled,
        val_graphs=val_scaled,
        seeds=(11, 22, 33),
        hidden_dim=64,
        num_layers=3,
        epochs=args.epochs,
        checkpoint_dir=ckpt_dir,
    )

    val_pred_df, val_topo_df, val_cal = evaluate_predictors(
        val_raw, val_scaled, mlp_res.model, simple_res.model, ensemble, split_name="validation"
    )
    test_pred_df, test_topo_df, test_cal = evaluate_predictors(
        test_raw, test_scaled, mlp_res.model, simple_res.model, ensemble, split_name="test"
    )
    pred_summary_df = pd.concat([val_pred_df, test_pred_df], ignore_index=True)
    per_topo_pred_df = pd.concat([val_topo_df, test_topo_df], ignore_index=True)
    pred_summary_df.to_csv(results_dir / "prediction_metrics.csv", index=False)
    per_topo_pred_df.to_csv(results_dir / "prediction_per_topology.csv", index=False)
    (results_dir / "calibration_stats.json").write_text(
        json.dumps({"validation": val_cal, "test": test_cal}, indent=2),
        encoding="utf-8",
    )

    print("Stage 3: Running closed-loop paired routing experiments on held-out test topologies...")
    methods = ["dijkstra", "capacity_shortest", "ecmp", "congestion_heuristic", "gnn", "gnn_reliable"]
    scenarios = ["low", "medium", "high", "bursty", "failure"]
    seeds = [11, 22, 33, 44, 55]

    routing_rows: list[dict[str, object]] = []
    for tid, topo in test_topos.items():
        for scenario in scenarios:
            for seed in seeds:
                for method in methods:
                    predictor = GNNLinkPredictor(ensemble=ensemble, scaler=scaler) if method in {"gnn", "gnn_reliable"} else None
                    res = run_experiment(
                        method=method,
                        scenario=scenario,
                        seed=seed,
                        topology=topo,
                        duration_s=args.duration_s,
                        interval_s=args.interval_s,
                        backend="emulator",
                        predictor_fn=predictor,
                        hysteresis_threshold=0.10,
                        fallback_config=FallbackConfig(max_calibrated_uncertainty=0.50),
                    )
                    routing_rows.append(res.summary)

    routing_df = pd.DataFrame(routing_rows)
    routing_df.to_csv(results_dir / "routing_experiments_raw.csv", index=False)
    routing_summary_df = summarize_routing_results(routing_df, group_cols=("method", "scenario"))
    routing_overall_df = summarize_routing_results(routing_df, group_cols=("method",))
    paired_vs_dijkstra = paired_comparison_table(routing_df, baseline_method="dijkstra", proposed_method="gnn_reliable")
    paired_vs_heuristic = paired_comparison_table(routing_df, baseline_method="congestion_heuristic", proposed_method="gnn_reliable")

    routing_summary_df.to_csv(results_dir / "routing_summary_by_scenario.csv", index=False)
    routing_overall_df.to_csv(results_dir / "routing_summary_overall.csv", index=False)
    paired_vs_dijkstra.to_csv(results_dir / "paired_vs_dijkstra.csv", index=False)
    paired_vs_heuristic.to_csv(results_dir / "paired_vs_heuristic.csv", index=False)

    # Hysteresis threshold sweep for Figure 9.
    sweep_rows: list[dict[str, object]] = []
    for thresh in [0.0, 0.05, 0.10, 0.20, 0.35]:
        for tid, topo in test_topos.items():
            for seed in [11, 22, 33]:
                predictor = GNNLinkPredictor(ensemble=ensemble, scaler=scaler)
                res = run_experiment(
                    method="gnn_reliable",
                    scenario="bursty",
                    seed=seed,
                    topology=topo,
                    duration_s=args.duration_s,
                    interval_s=args.interval_s,
                    backend="emulator",
                    predictor_fn=predictor,
                    hysteresis_threshold=thresh,
                    fallback_config=FallbackConfig(max_calibrated_uncertainty=0.50),
                )
                row = dict(res.summary)
                row["hysteresis_threshold"] = thresh
                sweep_rows.append(row)
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(results_dir / "hysteresis_sweep.csv", index=False)

    print("Stage 4: Generating all 10 required manuscript figures and results summary...")
    histories = {
        "Per-Edge MLP": mlp_res.history,
        "Simple Graph Encoder": simple_res.history,
        "EdgeAwareGNN (seed 11)": gnn_results[0].history,
    }
    (results_dir / "training_histories.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")

    plot_proposed_system_architecture(fig_dir / "fig01_proposed_system_architecture.png")
    plot_gnn_model_architecture(fig_dir / "fig02_gnn_model_architecture.png")
    plot_topology_zoo_examples(
        [("Train", train_topos["Abilene"]), ("Validation", val_topos["Hibernia"]), ("Held-Out Test", test_topos["Arnes"])],
        fig_dir / "fig03_topology_zoo_examples.png",
    )
    plot_actual_vs_predicted(test_raw, test_scaled, ensemble, test_cal, fig_dir / "fig04_actual_vs_predicted_utilization.png")
    plot_training_vs_validation_loss(histories, fig_dir / "fig05_training_vs_validation_loss.png")
    plot_routing_latency_comparison(routing_df, fig_dir / "fig06_routing_latency_comparison.png")
    plot_max_link_utilization_comparison(routing_df, fig_dir / "fig07_max_link_utilization_comparison.png")
    plot_generalization_unseen_topologies(test_topo_df, routing_df, fig_dir / "fig08_generalization_unseen_topologies.png")
    plot_routing_stability_and_failure_recovery(sweep_df, routing_df, fig_dir / "fig09_routing_stability_and_failure_recovery.png")
    plot_ablation_study(routing_df, fig_dir / "fig10_ablation_study.png")

    summary_md = "\n".join(
        [
            "# GNN-SDN Experimental Results Summary",
            "",
            "> **Execution Backend Note:** Closed-loop evaluations below were executed using the cross-platform `discrete_flow_emulator` backend on Windows. Live Linux/Mininet + Open vSwitch + `os-ken` execution scripts are provided in `scripts/setup_ubuntu.sh` and `src/simulation/mininet_topo.py`.",
            "",
            "## 1. Topology-Disjoint Dataset Summary",
            f"- Train topologies ({len(manifest.train)}): {', '.join(manifest.train)}",
            f"- Validation topologies ({len(manifest.validation)}): {', '.join(manifest.validation)}",
            f"- Held-out test topologies ({len(manifest.test)}): {', '.join(manifest.test)}",
            f"- Train/Val/Test graph snapshots: {dataset_summary['train']['num_graphs']} / {dataset_summary['validation']['num_graphs']} / {dataset_summary['test']['num_graphs']}",
            "",
            "## 2. Offline Future-Utilization Prediction (10s Horizon)",
            _df_to_markdown(test_pred_df),
            "",
            "### Uncertainty Calibration (Test Split)",
            f"```json\n{json.dumps(test_cal, indent=2)}\n```",
            "",
            "## 3. Closed-Loop Routing Outcomes Across Held-Out Topologies (All Scenarios & Seeds)",
            _df_to_markdown(routing_overall_df),
            "",
            "## 4. Paired Differences (`gnn_reliable` vs `dijkstra`)",
            _df_to_markdown(paired_vs_dijkstra),
            "",
            "## 5. Generated Figures (`artifacts/figures/`)",
            "1. `fig01_proposed_system_architecture.png`",
            "2. `fig02_gnn_model_architecture.png`",
            "3. `fig03_topology_zoo_examples.png`",
            "4. `fig04_actual_vs_predicted_utilization.png`",
            "5. `fig05_training_vs_validation_loss.png`",
            "6. `fig06_routing_latency_comparison.png`",
            "7. `fig07_max_link_utilization_comparison.png`",
            "8. `fig08_generalization_unseen_topologies.png`",
            "9. `fig09_routing_stability_and_failure_recovery.png`",
            "10. `fig10_ablation_study.png`",
        ]
    )
    (paper_dir / "results_summary.md").write_text(summary_md, encoding="utf-8")
    print("Pipeline complete. Results saved to artifacts/results and paper/results_summary.md")


if __name__ == "__main__":
    main()
