# GNN-SDN Experimental Results Summary

> **Execution Backend Note:** Closed-loop evaluations below were executed using the cross-platform `discrete_flow_emulator` backend on Windows. Live Linux/Mininet + Open vSwitch + `os-ken` execution scripts are provided in `scripts/setup_ubuntu.sh` and `src/simulation/mininet_topo.py`.

## 1. Topology-Disjoint Dataset Summary
- Train topologies (14): Abilene, Nsfnet, Navigata, Compuserve, Claranet, Peer1, Fatman, Ibm, Ans, Aarnet, Rediris, Janetbackbone, Bics, Geant2012
- Validation topologies (3): Sprint, Hibernia, Canerie
- Held-out test topologies (3): Gridnet, Oxford, Arnes
- Train/Val/Test graph snapshots: 3808 / 816 / 816

## 2. Offline Future-Utilization Prediction (10s Horizon)
| split | model | mae | rmse | high_load_mae | high_load_rmse | num_edges |
| --- | --- | --- | --- | --- | --- | --- |
| test | persistence | 0.06913 | 0.2567 | 0.39008 | 0.65226 | 50048 |
| test | mlp | 0.06175 | 0.24135 | 0.33979 | 0.61493 | 50048 |
| test | simple_gnn | 0.0672 | 0.23861 | 0.35803 | 0.6069 | 50048 |
| test | edge_gnn | 0.07331 | 0.259 | 0.34757 | 0.6591 | 50048 |
| test | gnn_ensemble | 0.06583 | 0.25678 | 0.34126 | 0.65484 | 50048 |

### Uncertainty Calibration (Test Split)
```json
{
  "split": "test",
  "uncertainty_error_pearson_r": 0.5868,
  "empirical_coverage": 0.9269,
  "mean_raw_std": 0.01574,
  "mean_calibrated_bound": 0.12327,
  "calibrator_scale_factor": 7.8316
}
```

## 3. Closed-Loop Routing Outcomes Across Held-Out Topologies (All Scenarios & Seeds)
| method | num_runs | mean_delay_ms_mean | mean_delay_ms_std | mean_delay_ms_ci95 | p95_delay_ms_mean | p95_delay_ms_std | p95_delay_ms_ci95 | throughput_mbps_mean | throughput_mbps_std | throughput_mbps_ci95 | loss_rate_mean | loss_rate_std | loss_rate_ci95 | max_link_utilization_mean | max_link_utilization_std | max_link_utilization_ci95 | route_churn_mean | route_churn_std | route_churn_ci95 | fallback_count_mean | fallback_count_std | fallback_count_ci95 | recovery_time_s_mean | recovery_time_s_std | recovery_time_s_ci95 | decision_latency_ms_mean | decision_latency_ms_std | decision_latency_ms_ci95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| capacity_shortest | 75 | 166.4004 | 156.9891 | 35.53 | 330.7288 | 277.0625 | 62.7052 | 152.9512 | 78.6762 | 17.8061 | 0.3069 | 0.2659 | 0.0602 | 4.0877 | 3.7344 | 0.8452 | 1.36 | 3.307 | 0.7484 | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0002 | 0.0 | 0.4701 | 0.1785 | 0.0404 |
| congestion_heuristic | 75 | 190.9196 | 180.87 | 40.9347 | 432.8 | 356.0027 | 80.571 | 152.0864 | 73.7432 | 16.6897 | 0.3076 | 0.2589 | 0.0586 | 4.1943 | 3.2685 | 0.7397 | 135.5067 | 37.9361 | 8.5857 | 0.0 | 0.0 | 0.0 | 0.0003 | 0.0007 | 0.0002 | 1.6781 | 0.7623 | 0.1725 |
| dijkstra | 75 | 165.3454 | 135.3086 | 30.6232 | 355.2621 | 237.1248 | 53.6664 | 139.5107 | 73.6941 | 16.6785 | 0.3563 | 0.2609 | 0.0591 | 4.9498 | 3.8831 | 0.8788 | 1.0133 | 2.3336 | 0.5281 | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0002 | 0.0 | 0.4458 | 0.1679 | 0.038 |
| ecmp | 75 | 165.2706 | 134.9722 | 30.5471 | 354.2299 | 229.387 | 51.9152 | 140.9426 | 75.1046 | 16.9978 | 0.3562 | 0.2559 | 0.0579 | 4.9056 | 3.7676 | 0.8527 | 0.9867 | 2.3336 | 0.5281 | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0002 | 0.0001 | 0.6358 | 0.2999 | 0.0679 |
| gnn | 75 | 310.933 | 234.1546 | 52.9942 | 682.6277 | 452.0158 | 102.3008 | 94.6828 | 33.5941 | 7.6031 | 0.4942 | 0.2852 | 0.0645 | 8.6062 | 6.6768 | 1.5111 | 179.68 | 50.3201 | 11.3885 | 0.0 | 0.0 | 0.0 | 0.0014 | 0.0028 | 0.0006 | 7.7342 | 2.5427 | 0.5755 |
| gnn_reliable | 75 | 168.1814 | 153.0737 | 34.6438 | 356.6699 | 268.6257 | 60.7957 | 156.5545 | 80.8444 | 18.2968 | 0.3015 | 0.2523 | 0.0571 | 4.4109 | 3.6257 | 0.8206 | 102.56 | 31.2407 | 7.0704 | 69.6133 | 63.0906 | 14.2788 | 0.0017 | 0.0035 | 0.0008 | 9.0177 | 2.093 | 0.4737 |

## 4. Paired Differences (`gnn_reliable` vs `dijkstra`)
| baseline | proposed | metric | num_pairs | mean_diff | ci95_diff | baseline_mean | proposed_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dijkstra | gnn_reliable | mean_delay_ms | 75 | 2.836 | 8.1076 | 165.3454 | 168.1814 |
| dijkstra | gnn_reliable | p95_delay_ms | 75 | 1.4078 | 19.6455 | 355.2621 | 356.6699 |
| dijkstra | gnn_reliable | max_link_utilization | 75 | -0.5389 | 0.399 | 4.9498 | 4.4109 |
| dijkstra | gnn_reliable | loss_rate | 75 | -0.0548 | 0.0199 | 0.3563 | 0.3015 |
| dijkstra | gnn_reliable | throughput_mbps | 75 | 17.0438 | 7.5235 | 139.5107 | 156.5545 |
| dijkstra | gnn_reliable | route_churn | 75 | 101.5467 | 7.0828 | 1.0133 | 102.56 |

## 5. Generated Figures (`artifacts/figures/`)
1. `fig01_proposed_system_architecture.png`
2. `fig02_gnn_model_architecture.png`
3. `fig03_topology_zoo_examples.png`
4. `fig04_actual_vs_predicted_utilization.png`
5. `fig05_training_vs_validation_loss.png`
6. `fig06_routing_latency_comparison.png`
7. `fig07_max_link_utilization_comparison.png`
8. `fig08_generalization_unseen_topologies.png`
9. `fig09_routing_stability_and_failure_recovery.png`
10. `fig10_ablation_study.png`