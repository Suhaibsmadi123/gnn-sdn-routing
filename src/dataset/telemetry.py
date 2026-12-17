"""Port telemetry parsing, counter-to-utilization math, and leakage-free future labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd


GROUP_COLS = [
    "topology_id",
    "scenario_id",
    "routing_policy",
    "traffic_seed",
    "src_switch",
    "dst_switch",
]


def utilization_from_counters(
    prev_bytes: int,
    cur_bytes: int,
    dt_seconds: float,
    capacity_mbps: float,
) -> tuple[float, float]:
    """Compute link throughput (Mbps) and utilization from cumulative OpenFlow byte counters."""
    if dt_seconds <= 0 or capacity_mbps <= 0:
        raise ValueError("Bad interval or capacity")
    delta = cur_bytes - prev_bytes
    if delta < 0:
        raise ValueError("Counter reset or invalid sample")
    rate_mbps = 8.0 * delta / dt_seconds / 1_000_000.0
    return rate_mbps, rate_mbps / capacity_mbps


def recompute_utilization_from_counters(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute rate_mbps and counter_utilization from cumulative tx_bytes without fixed row-shift assumptions."""
    if df.empty:
        return df.copy()

    out = df.sort_values(GROUP_COLS + ["timestamp"]).copy()
    rates = np.full(len(out), np.nan, dtype=float)
    utils = np.full(len(out), np.nan, dtype=float)
    deltas = np.full(len(out), np.nan, dtype=float)
    counter_resets = np.zeros(len(out), dtype=bool)

    for _, idx in out.groupby(GROUP_COLS, sort=False).groups.items():
        positions = out.index.get_indexer(idx)
        ts = out["timestamp"].to_numpy()[positions]
        tx = out["tx_bytes"].to_numpy()[positions]
        cap = out["capacity_mbps"].to_numpy()[positions]
        for k in range(1, len(positions)):
            pos = positions[k]
            dt = float(ts[k] - ts[k - 1])
            deltas[pos] = dt
            if dt <= 0 or cap[k] <= 0:
                continue
            if tx[k] < tx[k - 1]:
                counter_resets[pos] = True
                continue
            rate, util = utilization_from_counters(int(tx[k - 1]), int(tx[k]), dt, float(cap[k]))
            rates[pos] = rate
            utils[pos] = util

    out["dt_seconds"] = deltas
    out["counter_rate_mbps"] = rates
    out["counter_utilization"] = utils
    out["counter_reset"] = counter_resets
    return out


def build_future_utilization_labels(
    df: pd.DataFrame,
    horizon_s: float = 10.0,
    tolerance_s: float = 0.5,
    exclude_failed_links: bool = True,
) -> pd.DataFrame:
    """Attach leakage-free future link utilization y(t) = U(t + horizon_s) using exact timestamp matching.

    Never uses a fixed row shift when timestamps have gaps: each sample at timestamp t
    is paired only with a timestamp t_future in [t + horizon_s - tolerance_s, t + horizon_s + tolerance_s]
    within the exact same (topology_id, scenario_id, routing_policy, traffic_seed, src_switch, dst_switch) series.
    """
    if horizon_s <= 0:
        raise ValueError("horizon_s must be positive.")
    if df.empty:
        return df.copy()

    work = df.sort_values(GROUP_COLS + ["timestamp"]).copy()
    labeled_frames: list[pd.DataFrame] = []

    for _, group in work.groupby(GROUP_COLS, sort=False):
        g = group.sort_values("timestamp").reset_index(drop=True)
        ts = g["timestamp"].to_numpy(dtype=float)
        utils = g["utilization"].to_numpy(dtype=float)
        statuses = g["link_status"].to_numpy(dtype=int)

        # Compute purely historical delta_util(t) = U(t) - U(t_prev) if contiguous.
        util_delta = np.zeros(len(g), dtype=float)
        for i in range(1, len(g)):
            util_delta[i] = utils[i] - utils[i - 1]
        g["util_delta_prev"] = util_delta

        future_utils = np.full(len(g), np.nan, dtype=float)
        future_ts = np.full(len(g), np.nan, dtype=float)
        future_status = np.full(len(g), -1, dtype=int)

        # Two-pointer exact timestamp alignment inside the same experiment & link.
        j = 0
        for i in range(len(g)):
            target_t = ts[i] + horizon_s
            while j < len(g) and ts[j] < target_t - tolerance_s:
                j += 1
            if j < len(g) and abs(ts[j] - target_t) <= tolerance_s:
                future_utils[i] = utils[j]
                future_ts[i] = ts[j]
                future_status[i] = statuses[j]

        g["future_utilization"] = future_utils
        g["label_timestamp"] = future_ts
        g["future_link_status"] = future_status
        g["prediction_horizon_s"] = float(horizon_s)
        labeled_frames.append(g)

    labeled = pd.concat(labeled_frames, ignore_index=True)
    valid_mask = labeled["future_utilization"].notna()
    if exclude_failed_links:
        valid_mask &= (labeled["link_status"] == 1) & (labeled["future_link_status"] == 1)
    return labeled.loc[valid_mask].reset_index(drop=True)
