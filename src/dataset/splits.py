"""Topology-disjoint train/validation/test splitting and training-only feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch
from torch_geometric.data import Data
import yaml


@dataclass(frozen=True)
class TopologySplitManifest:
    """Disjoint sets of topology IDs for train, validation, and final test."""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    starter: tuple[str, ...] = ()

    def validate(self) -> None:
        s_train, s_val, s_test = set(self.train), set(self.validation), set(self.test)
        if not s_train.isdisjoint(s_val) or not s_train.isdisjoint(s_test) or not s_val.isdisjoint(s_test):
            raise ValueError("Topology split leakage detected: train/validation/test must be disjoint.")


def load_split_manifest(split_yaml_path: str | Path) -> TopologySplitManifest:
    """Load and validate topology-disjoint splits from YAML."""
    raw = yaml.safe_load(Path(split_yaml_path).read_text(encoding="utf-8"))
    splits = raw["splits"]
    manifest = TopologySplitManifest(
        train=tuple(splits["train"]),
        validation=tuple(splits["validation"]),
        test=tuple(splits["test"]),
        starter=tuple(raw.get("starter_topologies", ())),
    )
    manifest.validate()
    return manifest


def assert_no_topology_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Raise ValueError if any topology_id overlaps across dataset partitions."""
    t_train = set(train_df["topology_id"].unique()) if not train_df.empty else set()
    t_val = set(val_df["topology_id"].unique()) if not val_df.empty else set()
    t_test = set(test_df["topology_id"].unique()) if not test_df.empty else set()

    if not t_train.isdisjoint(t_val):
        raise ValueError(f"Train/val topology overlap: {sorted(t_train & t_val)}")
    if not t_train.isdisjoint(t_test):
        raise ValueError(f"Train/test topology overlap: {sorted(t_train & t_test)}")
    if not t_val.isdisjoint(t_test):
        raise ValueError(f"Val/test topology overlap: {sorted(t_val & t_test)}")


class GraphFeatureScaler:
    """Standardize node and edge features using training-split statistics only."""

    def __init__(
        self,
        node_mean: list[float] | None = None,
        node_std: list[float] | None = None,
        edge_mean: list[float] | None = None,
        edge_std: list[float] | None = None,
    ) -> None:
        self.node_mean = torch.tensor(node_mean, dtype=torch.float32) if node_mean is not None else None
        self.node_std = torch.tensor(node_std, dtype=torch.float32) if node_std is not None else None
        self.edge_mean = torch.tensor(edge_mean, dtype=torch.float32) if edge_mean is not None else None
        self.edge_std = torch.tensor(edge_std, dtype=torch.float32) if edge_std is not None else None

    def fit(self, train_graphs: Sequence[Data]) -> "GraphFeatureScaler":
        """Compute per-feature mean and std strictly from training PyG Data objects."""
        if not train_graphs:
            raise ValueError("Cannot fit GraphFeatureScaler on an empty training set.")
        xs = torch.cat([g.x for g in train_graphs], dim=0)
        es = torch.cat([g.edge_attr for g in train_graphs], dim=0)
        self.node_mean = xs.mean(dim=0)
        self.node_std = xs.std(dim=0, unbiased=False).clamp(min=1e-6)
        self.edge_mean = es.mean(dim=0)
        self.edge_std = es.std(dim=0, unbiased=False).clamp(min=1e-6)
        return self

    def transform_graph(self, data: Data) -> Data:
        """Return a normalized clone of a single PyG Data object."""
        if self.node_mean is None or self.node_std is None or self.edge_mean is None or self.edge_std is None:
            raise RuntimeError("GraphFeatureScaler must be fitted before calling transform_graph.")
        cloned = data.clone()
        cloned.x = (cloned.x - self.node_mean) / self.node_std
        cloned.edge_attr = (cloned.edge_attr - self.edge_mean) / self.edge_std
        return cloned

    def transform(self, graphs: Sequence[Data]) -> list[Data]:
        """Normalize a sequence of PyG Data objects without modifying the inputs."""
        return [self.transform_graph(g) for g in graphs]

    def save(self, path: str | Path) -> None:
        if self.node_mean is None or self.node_std is None or self.edge_mean is None or self.edge_std is None:
            raise RuntimeError("Cannot save unfitted GraphFeatureScaler.")
        payload = {
            "node_mean": self.node_mean.tolist(),
            "node_std": self.node_std.tolist(),
            "edge_mean": self.edge_mean.tolist(),
            "edge_std": self.edge_std.tolist(),
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "GraphFeatureScaler":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)
