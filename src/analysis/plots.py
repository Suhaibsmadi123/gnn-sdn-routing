"""Generate the 10 manuscript-ready figures matching the paper's figure plan."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from torch_geometric.data import Data

from src.models.gnn import GNNEnsemble


METHOD_ORDER = [
    "dijkstra",
    "capacity_shortest",
    "ecmp",
    "congestion_heuristic",
    "gnn",
    "gnn_reliable",
]

METHOD_LABELS = {
    "dijkstra": "Dijkstra",
    "capacity_shortest": "Cap-Shortest",
    "ecmp": "ECMP",
    "congestion_heuristic": "Heuristic",
    "gnn": "GNN (Raw)",
    "gnn_reliable": "GNN-Reliable",
}


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int = 300) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#263238",
    fontsize: float = 8.5,
) -> None:
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.08,rounding_size=0.10",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#102027")


def plot_proposed_system_architecture(out_path: Path) -> Path:
    """Figure 1: Proposed System Architecture (closed-loop SDN + GNN + reliability gate)."""
    fig, ax = plt.subplots(figsize=(12.2, 4.2))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    _draw_box(ax, 0.25, 1.55, 2.05, 1.45, "1. Topology & Telemetry\n\nTopology Zoo GraphML\n+ OF1.3 Port Counters\n(tx_bytes, link_status)", "#E3F2FD", "#1565C0")
    _draw_box(ax, 2.70, 1.55, 2.05, 1.45, "2. Graph Tensorizer\n\nDirected Graph Data\nx: [N, 6], edge_attr: [E, 6]\nTrain-Only Scaler", "#E8F5E9", "#2E7D32")
    _draw_box(ax, 5.15, 1.55, 2.15, 1.45, "3. Edge-Aware GNN\n\nK=3 Ensemble\nMean Utilization u_hat\n+ Calibrated Risk r_hat", "#FFF3E0", "#EF6C00")
    _draw_box(ax, 7.70, 1.55, 2.20, 1.45, "4. Reliability Gate\n\nStale / NaN / Risk Gate\nDemand Concentration\nHysteresis (10%)", "#FCE4EC", "#C2185B")
    _draw_box(ax, 10.30, 1.55, 2.05, 1.45, "5. Safe SDN Control\n\nReverse-Hop Rules\nLink-Down Recovery\nDeterministic Fallback", "#EDE7F6", "#4527A0")

    xs = [(2.38, 2.62), (4.83, 5.07), (7.38, 7.62), (9.98, 10.22)]
    for x0, x1 in xs:
        ax.annotate("", xy=(x1, 2.28), xytext=(x0, 2.28), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#263238"))

    ax.annotate(
        "",
        xy=(11.32, 3.08),
        xytext=(8.80, 3.08),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, linestyle="--", color="#B71C1C", connectionstyle="arc3,rad=-0.22"),
    )
    ax.text(10.06, 3.60, "Fallback to Capacity-Weighted Shortest Path on High Risk / Stale Telemetry", ha="center", fontsize=8.0, color="#B71C1C", fontweight="bold")

    ax.annotate(
        "",
        xy=(1.27, 1.47),
        xytext=(11.32, 1.47),
        arrowprops=dict(arrowstyle="-|>", lw=1.6, linestyle="--", color="#37474F", connectionstyle="arc3,rad=0.14"),
    )
    ax.text(6.30, 0.42, "Closed-Loop Network Data Plane: Updated Forwarding Paths -> Measured Port Counters & Queuing Delay (t + 5s)", ha="center", fontsize=8.5, color="#37474F")
    ax.set_title("Figure 1: Proposed Reliability-Aware GNN-SDN Adaptive Routing Framework", fontsize=11.5, fontweight="bold", pad=8)
    return _save_fig(fig, out_path)


def plot_gnn_model_architecture(out_path: Path) -> Path:
    """Figure 2: GNN Model Architecture (EdgeAwareGNN + Ensemble Uncertainty Calibration)."""
    fig, ax = plt.subplots(figsize=(12.2, 4.6))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    _draw_box(ax, 0.25, 2.40, 2.15, 1.35, "Node Features x [N, 6]\nDegree, Out/In Util,\nNorm Cap, Active Frac", "#E3F2FD", "#1565C0")
    _draw_box(ax, 0.25, 0.55, 2.15, 1.35, "Directed Edge e [E, 6]\nCapacity, Delay, Util,\nRate, Status, Delta Util", "#E0F2F1", "#00695C")

    _draw_box(ax, 2.85, 2.40, 1.90, 1.35, "Node Encoder\nLinear(6 -> 64)\nLayerNorm + GELU", "#E8F5E9", "#2E7D32")
    _draw_box(ax, 2.85, 0.55, 1.90, 1.35, "Edge Encoder\nLinear(6 -> 64)\nLayerNorm + GELU", "#E8F5E9", "#2E7D32")

    _draw_box(
        ax,
        5.25,
        0.95,
        2.95,
        2.45,
        "L = 3 Edge-Aware MPNN Layers\n\n"
        "1. Message: MLP([h_i, h_j, e_ij])\n"
        "2. Aggr: Mean Neighbor Messages\n"
        "3. Node Residual: h + MLP([h, agg])\n"
        "4. Edge Residual: e + MLP([h_u, h_v, e])",
        "#FFF3E0",
        "#E65100",
        fontsize=8.2,
    )

    _draw_box(ax, 8.65, 1.40, 1.85, 1.55, "Edge Decoder\nConcat [h_u, h_v, e_uv]\n192 -> 64 -> 1\nPredicted u_hat(t+10s)", "#F3E5F5", "#6A1B9A")
    _draw_box(ax, 10.85, 1.40, 1.55, 1.55, "K=3 Ensemble\nMean mu_e\nStd sigma_e\nCalibrated alpha*sigma", "#FCE4EC", "#AD1457")

    ax.annotate("", xy=(2.78, 3.07), xytext=(2.46, 3.07), arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#263238"))
    ax.annotate("", xy=(2.78, 1.22), xytext=(2.46, 1.22), arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#263238"))
    ax.annotate("", xy=(5.18, 2.75), xytext=(4.81, 3.07), arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#263238"))
    ax.annotate("", xy=(5.18, 1.60), xytext=(4.81, 1.22), arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#263238"))
    ax.annotate("", xy=(8.58, 2.18), xytext=(8.26, 2.18), arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#263238"))
    ax.annotate("", xy=(10.78, 2.18), xytext=(10.56, 2.18), arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#263238"))

    ax.text(6.30, 0.25, "Trained with AdamW (lr=1e-3), Huber Loss (delta=0.15), Validation Early Stopping, and Residual Calibration on Disjoint Validation Topologies", ha="center", fontsize=8.3, color="#37474F")
    ax.set_title("Figure 2: Edge-Aware Message-Passing GNN & Ensemble Uncertainty Architecture", fontsize=11.5, fontweight="bold", pad=8)
    return _save_fig(fig, out_path)


def plot_topology_zoo_examples(topologies: Sequence[tuple[str, nx.Graph]], out_path: Path) -> Path:
    """Figure 3: Internet Topology Zoo Network Examples across train/validation/test splits."""
    n = len(topologies)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.3))
    if n == 1:
        axes = [axes]

    cap_colors = {10: "#D32F2F", 15: "#F57C00", 20: "#FBC02D", 50: "#1976D2", 100: "#388E3C"}
    for ax, (split_label, graph) in zip(axes, topologies):
        pos = nx.spring_layout(graph, seed=42)
        edges = list(graph.edges())
        colors = [cap_colors.get(int(graph[u][v].get("capacity_mbps", 100)), "#546E7A") for u, v in edges]
        widths = [1.0 + graph[u][v].get("capacity_mbps", 100) / 45.0 for u, v in edges]

        nx.draw_networkx_nodes(graph, pos, node_color="#263238", node_size=180, ax=ax)
        nx.draw_networkx_edges(graph, pos, edgelist=edges, edge_color=colors, width=widths, alpha=0.88, ax=ax)
        if graph.number_of_nodes() <= 20:
            labels = {nid: graph.nodes[nid].get("switch_id", str(nid)) for nid in graph.nodes()}
            nx.draw_networkx_labels(graph, pos, labels=labels, font_color="white", font_size=6.5, ax=ax)

        topo_id = graph.graph.get("topology_id", "Topology")
        ax.set_title(f"{split_label}: {topo_id}\n({graph.number_of_nodes()} switches, {graph.number_of_edges()} links)", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    legend_handles = [
        patches.Patch(color="#FBC02D", label="20 Mbps"),
        patches.Patch(color="#1976D2", label="50 Mbps"),
        patches.Patch(color="#388E3C", label="100 Mbps"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Figure 3: Cleaned Internet Topology Zoo Graph Examples (Disjoint Splits)", fontsize=11.5, fontweight="bold", y=1.02)
    return _save_fig(fig, out_path)


def plot_actual_vs_predicted(
    raw_graphs: Sequence[Data],
    scaled_graphs: Sequence[Data],
    ensemble: GNNEnsemble,
    calibration_stats: Mapping[str, float] | None,
    out_path: Path,
) -> Path:
    """Figure 4: Actual vs. Predicted Link Utilization on held-out unseen topologies."""
    preds, obs, risks = [], [], []
    for raw_g, sc_g in zip(raw_graphs, scaled_graphs):
        mean_p, _, cal_risk = ensemble.predict(sc_g)
        preds.append(mean_p.cpu().numpy())
        obs.append(raw_g.y.cpu().numpy())
        risks.append(cal_risk.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(obs)
    y_risk = np.concatenate(risks)

    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_true), size=min(6000, len(y_true)), replace=False)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    sc = ax.scatter(y_true[idx], y_pred[idx], c=y_risk[idx], cmap="viridis", alpha=0.45, s=12, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Calibrated Uncertainty Bound", fontsize=8.5)

    lim = max(1.1, float(np.quantile(y_true, 0.995)) * 1.15)
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.6, label="Ideal Prediction (y = x)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Actual Future Link Utilization (t + 10s)")
    ax.set_ylabel("Predicted Future Link Utilization")

    cov_txt = f"\nCoverage={calibration_stats['empirical_coverage']*100:.1f}%" if calibration_stats else ""
    ax.text(
        0.04,
        0.95,
        f"N = {len(y_true):,} held-out edges\nMAE = {mae:.4f}\nRMSE = {rmse:.4f}\nPearson r = {pearson_r:.3f}{cov_txt}",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#B0BEC5"),
    )
    ax.set_title("Figure 4: Actual vs. Predicted Link Utilization (Held-Out Test Topologies)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    return _save_fig(fig, out_path)


def plot_training_vs_validation_loss(histories: Mapping[str, list[dict[str, float]]], out_path: Path) -> Path:
    """Figure 5: Training vs. Validation Loss convergence across models."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    palette = ["#1E88E5", "#43A047", "#E53935", "#8E24AA"]
    for idx, (name, hist) in enumerate(histories.items()):
        if not hist:
            continue
        df = pd.DataFrame(hist)
        c = palette[idx % len(palette)]
        ax.plot(df["epoch"], df["train_loss"], linestyle="--", color=c, alpha=0.65, label=f"{name} — Train")
        ax.plot(df["epoch"], df["val_loss"], linewidth=2.2, color=c, label=f"{name} — Validation")

    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Huber Loss")
    ax.set_title("Figure 5: Training vs. Validation Loss Convergence", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.2, ncol=2)
    return _save_fig(fig, out_path)


def plot_routing_latency_comparison(df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 6: Routing Latency Comparison (Mean and p95 delay with 95% CI)."""
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    labels = [METHOD_LABELS[m] for m in methods]
    grouped = df.groupby("method")
    mean_vals = [grouped.get_group(m)["mean_delay_ms"].mean() for m in methods]
    mean_ci = [1.96 * grouped.get_group(m)["mean_delay_ms"].std(ddof=1) / np.sqrt(len(grouped.get_group(m))) for m in methods]
    p95_vals = [grouped.get_group(m)["p95_delay_ms"].mean() for m in methods]
    p95_ci = [1.96 * grouped.get_group(m)["p95_delay_ms"].std(ddof=1) / np.sqrt(len(grouped.get_group(m))) for m in methods]

    x = np.arange(len(methods))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    ax.bar(x - width / 2, mean_vals, width, yerr=mean_ci, capsize=3, label="Mean Delay (ms)", color="#42A5F5", edgecolor="#1E88E5")
    ax.bar(x + width / 2, p95_vals, width, yerr=p95_ci, capsize=3, label="Tail p95 Delay (ms)", color="#EF5350", edgecolor="#C62828")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("End-to-End Delay (ms)")
    ax.set_title("Figure 6: Routing Latency Comparison Across Algorithms (Mean ± 95% CI)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    return _save_fig(fig, out_path)


def plot_max_link_utilization_comparison(df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 7: Maximum Link Utilization Comparison across traffic scenarios."""
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    scenario_order = [s for s in ["low", "medium", "high", "bursty", "failure"] if s in set(df["scenario"])]
    pivot = df.pivot_table(index="scenario", columns="method", values="max_link_utilization", aggfunc="mean")
    pivot = pivot.reindex(index=scenario_order, columns=methods)
    pivot.columns = [METHOD_LABELS[m] for m in methods]

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    pivot.plot(kind="bar", ax=ax, width=0.80, colormap="tab10")
    ax.axhline(1.0, color="#B71C1C", linestyle="--", linewidth=1.4, label="Link Capacity Limit (U = 1.0)")
    ax.set_ylabel("Maximum Link Utilization (MLU)")
    ax.set_xlabel("Traffic Scenario")
    ax.set_xticklabels([s.capitalize() for s in scenario_order], rotation=0)
    ax.set_title("Figure 7: Maximum Link Utilization Comparison by Scenario", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    return _save_fig(fig, out_path)


def plot_generalization_unseen_topologies(
    per_topo_pred_df: pd.DataFrame,
    routing_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Figure 8: Generalization Across Unseen Held-Out Topologies."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))

    pred_models = [m for m in ["persistence", "mlp", "simple_gnn", "edge_gnn", "gnn_ensemble"] if m in set(per_topo_pred_df["model"])]
    pred_pivot = per_topo_pred_df.pivot(index="topology_id", columns="model", values="mae")[pred_models]
    pred_pivot.plot(kind="bar", ax=axes[0], width=0.78)
    axes[0].set_title("(a) Prediction MAE on Unseen Topologies", fontweight="bold")
    axes[0].set_ylabel("Mean Absolute Error (MAE)")
    axes[0].set_xlabel("Held-Out Topology")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.8, title="Model")

    rt_methods = [m for m in ["dijkstra", "capacity_shortest", "congestion_heuristic", "gnn", "gnn_reliable"] if m in set(routing_df["method"])]
    rt_pivot = routing_df.pivot_table(index="topology_id", columns="method", values="throughput_mbps", aggfunc="mean")[rt_methods]
    rt_pivot.columns = [METHOD_LABELS[m] for m in rt_methods]
    rt_pivot.plot(kind="bar", ax=axes[1], width=0.78)
    axes[1].set_title("(b) Closed-Loop Throughput on Unseen Topologies", fontweight="bold")
    axes[1].set_ylabel("Mean Delivered Throughput (Mbps)")
    axes[1].set_xlabel("Held-Out Topology")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.8, title="Routing Method")

    fig.suptitle("Figure 8: Zero-Retraining Generalization Across Unseen Topologies", fontsize=11.5, fontweight="bold", y=1.02)
    return _save_fig(fig, out_path)


def plot_routing_stability_and_failure_recovery(
    sweep_df: pd.DataFrame,
    routing_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Figure 9: Routing Stability (hysteresis sweep) and Failure Recovery."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    agg_sw = sweep_df.groupby("hysteresis_threshold")[["route_churn", "mean_delay_ms"]].mean().reset_index()
    ax1 = axes[0]
    ax1.plot(agg_sw["hysteresis_threshold"], agg_sw["route_churn"], marker="o", color="#1565C0", linewidth=2.2, label="Route Churn")
    ax1.set_xlabel("Hysteresis Threshold")
    ax1.set_ylabel("Mean Route Changes", color="#1565C0")
    ax1.tick_params(axis="y", labelcolor="#1565C0")
    ax1.grid(alpha=0.3)
    ax1.set_title("(a) Route Churn vs. Stability Threshold", fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.plot(agg_sw["hysteresis_threshold"], agg_sw["mean_delay_ms"], marker="s", linestyle="--", color="#C62828", linewidth=2.0, label="Mean Delay")
    ax1_r.set_ylabel("Mean Delay (ms)", color="#C62828")
    ax1_r.tick_params(axis="y", labelcolor="#C62828")

    fail_df = routing_df.loc[routing_df["scenario"] == "failure"]
    if fail_df.empty:
        fail_df = routing_df
    methods = [m for m in METHOD_ORDER if m in set(fail_df["method"])]
    agg_f = fail_df.groupby("method")[["loss_rate", "recovery_time_s"]].mean().reindex(methods)
    x = np.arange(len(methods))
    axes[1].bar(x, agg_f["loss_rate"] * 100.0, color="#FB8C00", edgecolor="#E65100", width=0.58)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=18, ha="right")
    axes[1].set_ylabel("Packet Loss Rate (%)")
    axes[1].set_title("(b) Link-Failure Packet Loss & Recovery", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for i, m in enumerate(methods):
        rec_ms = agg_f.loc[m, "recovery_time_s"] * 1000.0
        axes[1].text(i, agg_f.loc[m, "loss_rate"] * 100.0 + 0.8, f"{rec_ms:.1f}ms", ha="center", fontsize=7.5, color="#37474F")

    fig.suptitle("Figure 9: Routing Stability and Link-Failure Recovery Evaluation", fontsize=11.5, fontweight="bold", y=1.02)
    return _save_fig(fig, out_path)


def plot_ablation_study(df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 10: Ablation Study isolating reliability safeguards (GNN vs GNN-Reliable)."""
    ablation_methods = [m for m in ["dijkstra", "congestion_heuristic", "gnn", "gnn_reliable"] if m in set(df["method"])]
    labels = [METHOD_LABELS[m] for m in ablation_methods]
    agg = df.groupby("method")[["mean_delay_ms", "max_link_utilization", "loss_rate", "route_churn"]].mean().reindex(ablation_methods)

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8))
    specs = [
        ("mean_delay_ms", "Mean Delay (ms)", "#42A5F5"),
        ("max_link_utilization", "Max Link Utilization", "#7E57C2"),
        ("loss_rate", "Loss Rate", "#EF5350"),
        ("route_churn", "Route Churn", "#66BB6A"),
    ]
    for ax, (col, title, color) in zip(axes, specs):
        vals = agg[col] * (100.0 if col == "loss_rate" else 1.0)
        ylabel = "Loss Rate (%)" if col == "loss_rate" else title
        ax.bar(labels, vals, color=color, edgecolor="#263238", width=0.62)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.tick_params(axis="x", rotation=22, labelsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Figure 10: Ablation Study — Contribution of Hysteresis, Demand Protection & Fallback", fontsize=11.5, fontweight="bold", y=1.04)
    return _save_fig(fig, out_path)
