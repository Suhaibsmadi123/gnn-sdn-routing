"""Offline prediction evaluation: MAE, RMSE, high-load error, per-topology error, calibration."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data

from src.models.baselines import PersistencePredictor
from src.models.gnn import GNNEnsemble


def compute_regression_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    high_load_threshold: float = 0.70,
) -> dict[str, float]:
    """Compute overall and high-load MAE and RMSE."""
    err = preds - targets
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))

    hi_mask = targets >= high_load_threshold
    if np.any(hi_mask):
        hi_err = preds[hi_mask] - targets[hi_mask]
        hi_mae = float(np.mean(np.abs(hi_err)))
        hi_rmse = float(np.sqrt(np.mean(hi_err**2)))
    else:
        hi_mae = math.nan
        hi_rmse = math.nan

    return {
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "high_load_mae": round(hi_mae, 5) if math.isfinite(hi_mae) else math.nan,
        "high_load_rmse": round(hi_rmse, 5) if math.isfinite(hi_rmse) else math.nan,
        "num_edges": int(targets.size),
    }


def evaluate_predictors(
    raw_graphs: Sequence[Data],
    scaled_graphs: Sequence[Data],
    mlp_model: nn.Module,
    simple_gnn_model: nn.Module,
    gnn_ensemble: GNNEnsemble,
    split_name: str = "test",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Evaluate persistence, MLP, simple graph encoder, single GNN, and GNN ensemble.

    Returns:
        summary_df: overall metrics per predictor
        per_topology_df: per-topology MAE/RMSE breakdown
        calibration_stats: uncertainty correlation and empirical coverage for GNN ensemble
    """
    persistence = PersistencePredictor()
    single_gnn = gnn_ensemble.models[0]

    records: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {
        "persistence": [],
        "mlp": [],
        "simple_gnn": [],
        "edge_gnn": [],
        "gnn_ensemble": [],
    }
    raw_unc_list: list[np.ndarray] = []
    cal_unc_list: list[np.ndarray] = []
    ens_err_list: list[np.ndarray] = []
    ens_pred_all: list[np.ndarray] = []
    ens_target_all: list[np.ndarray] = []

    mlp_model.eval()
    simple_gnn_model.eval()
    single_gnn.eval()

    with torch.no_grad():
        for raw_g, sc_g in zip(raw_graphs, scaled_graphs):
            topo_id = str(getattr(raw_g, "topology_id", "unknown"))
            y = raw_g.y.cpu().numpy()

            p_pers = persistence.predict_raw(raw_g).cpu().numpy()
            p_mlp = mlp_model(sc_g).cpu().numpy()
            p_sgnn = simple_gnn_model(sc_g).cpu().numpy()
            p_gnn = single_gnn(sc_g).cpu().numpy()
            p_ens, raw_std, cal_risk = gnn_ensemble.predict(sc_g)
            p_ens_np = p_ens.cpu().numpy()
            raw_std_np = raw_std.cpu().numpy()
            cal_risk_np = cal_risk.cpu().numpy()

            records["persistence"].append((topo_id, p_pers, y))
            records["mlp"].append((topo_id, p_mlp, y))
            records["simple_gnn"].append((topo_id, p_sgnn, y))
            records["edge_gnn"].append((topo_id, p_gnn, y))
            records["gnn_ensemble"].append((topo_id, p_ens_np, y))

            raw_unc_list.append(raw_std_np)
            cal_unc_list.append(cal_risk_np)
            ens_err_list.append(np.abs(p_ens_np - y))
            ens_pred_all.append(p_ens_np)
            ens_target_all.append(y)

    summary_rows = []
    per_topo_rows = []
    for model_name, items in records.items():
        all_p = np.concatenate([x[1] for x in items])
        all_y = np.concatenate([x[2] for x in items])
        metrics = compute_regression_metrics(all_p, all_y)
        summary_rows.append({"split": split_name, "model": model_name, **metrics})

        by_topo: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for tid, p, y in items:
            by_topo.setdefault(tid, []).append((p, y))
        for tid, pairs in sorted(by_topo.items()):
            tp = np.concatenate([x[0] for x in pairs])
            ty = np.concatenate([x[1] for x in pairs])
            tm = compute_regression_metrics(tp, ty)
            per_topo_rows.append({"split": split_name, "model": model_name, "topology_id": tid, **tm})

    # Uncertainty calibration verification.
    unc_all = np.concatenate(raw_unc_list)
    cal_all = np.concatenate(cal_unc_list)
    err_all = np.concatenate(ens_err_list)
    if np.std(unc_all) > 1e-12 and np.std(err_all) > 1e-12:
        corr = float(np.corrcoef(unc_all, err_all)[0, 1])
    else:
        corr = 0.0
    coverage = float(np.mean(err_all <= cal_all))
    calibration_stats = {
        "split": split_name,
        "uncertainty_error_pearson_r": round(corr, 4),
        "empirical_coverage": round(coverage, 4),
        "mean_raw_std": round(float(np.mean(unc_all)), 5),
        "mean_calibrated_bound": round(float(np.mean(cal_all)), 5),
        "calibrator_scale_factor": round(float(gnn_ensemble.calibrator.scale_factor), 4),
    }

    return pd.DataFrame(summary_rows), pd.DataFrame(per_topo_rows), calibration_stats
