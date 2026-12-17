"""Evaluation metrics and manuscript figure generation."""

from src.analysis.metrics import paired_comparison_table, summarize_routing_results
from src.analysis.plots import (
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

__all__ = [
    "paired_comparison_table",
    "plot_ablation_study",
    "plot_actual_vs_predicted",
    "plot_generalization_unseen_topologies",
    "plot_gnn_model_architecture",
    "plot_max_link_utilization_comparison",
    "plot_proposed_system_architecture",
    "plot_routing_latency_comparison",
    "plot_routing_stability_and_failure_recovery",
    "plot_topology_zoo_examples",
    "plot_training_vs_validation_loss",
    "summarize_routing_results",
]
