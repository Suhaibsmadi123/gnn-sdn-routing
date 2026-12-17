"""Statistical aggregation and paired comparison tables for Week 7-8 evaluation."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "mean_delay_ms",
    "p95_delay_ms",
    "throughput_mbps",
    "loss_rate",
    "max_link_utilization",
    "route_churn",
    "fallback_count",
    "recovery_time_s",
    "decision_latency_ms",
]


def _ci95(values: pd.Series) -> float:
    arr = values.dropna().to_numpy(dtype=float)
    if arr.size <= 1:
        return 0.0
    return float(1.96 * np.std(arr, ddof=1) / math.sqrt(arr.size))


def summarize_routing_results(
    df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("method", "scenario"),
) -> pd.DataFrame:
    """Compute mean, std, and 95% confidence intervals across paired seeds."""
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for keys, grp in df.groupby(list(group_cols), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, object] = {col: val for col, val in zip(group_cols, keys)}
        row["num_runs"] = int(len(grp))
        for metric in METRIC_COLUMNS:
            if metric not in grp.columns:
                continue
            vals = grp[metric].dropna()
            row[f"{metric}_mean"] = round(float(vals.mean()), 4) if not vals.empty else math.nan
            row[f"{metric}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
            row[f"{metric}_ci95"] = round(_ci95(vals), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison_table(
    df: pd.DataFrame,
    baseline_method: str = "dijkstra",
    proposed_method: str = "gnn_reliable",
) -> pd.DataFrame:
    """Compute paired differences (proposed - baseline) matched by (topology_id, scenario, seed)."""
    if df.empty:
        return pd.DataFrame()

    key_cols = ["topology_id", "scenario", "seed"]
    base = df.loc[df["method"] == baseline_method].set_index(key_cols)
    prop = df.loc[df["method"] == proposed_method].set_index(key_cols)
    common = base.index.intersection(prop.index)
    if common.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for metric in ["mean_delay_ms", "p95_delay_ms", "max_link_utilization", "loss_rate", "throughput_mbps", "route_churn"]:
        diff = prop.loc[common, metric] - base.loc[common, metric]
        mean_d = float(diff.mean())
        ci = _ci95(diff)
        rows.append(
            {
                "baseline": baseline_method,
                "proposed": proposed_method,
                "metric": metric,
                "num_pairs": int(len(common)),
                "mean_diff": round(mean_d, 4),
                "ci95_diff": round(ci, 4),
                "baseline_mean": round(float(base.loc[common, metric].mean()), 4),
                "proposed_mean": round(float(prop.loc[common, metric].mean()), 4),
            }
        )
    return pd.DataFrame(rows)
