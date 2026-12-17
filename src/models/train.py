"""Training routines with early stopping, checkpointing, and ensemble calibration (Week 4)."""

from __future__ import annotations

from dataclasses import dataclass
import random
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.models.gnn import EdgeAwareGNN, GNNEnsemble, ResidualUncertaintyCalibrator


@dataclass
class TrainingResult:
    """Trained model, best validation loss, and per-epoch training curves."""

    model: nn.Module
    best_val_loss: float
    best_epoch: int
    history: list[dict[str, float]]
    checkpoint_path: Path | None = None


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate_loss_and_mae(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_abs = 0.0
    total_edges = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            loss = criterion(pred, batch.y)
            n = int(batch.y.numel())
            total_loss += float(loss.item()) * n
            total_abs += float(torch.abs(pred - batch.y).sum().item())
            total_edges += n
    denom = max(total_edges, 1)
    return total_loss / denom, total_abs / denom


def train_model(
    model_fn: Callable[[], nn.Module],
    train_graphs: Sequence[Data],
    val_graphs: Sequence[Data],
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    seed: int = 42,
    loss_type: str = "huber",
    checkpoint_path: str | Path | None = None,
    device: str = "cpu",
) -> TrainingResult:
    """Train a PyG edge regression model with AdamW and validation early stopping."""
    if not train_graphs or not val_graphs:
        raise ValueError("Both train_graphs and val_graphs must be non-empty.")

    set_torch_seed(seed)
    torch_device = torch.device(device)
    model = model_fn().to(torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion: nn.Module = nn.HuberLoss(delta=0.15) if loss_type == "huber" else nn.MSELoss()

    train_loader = DataLoader(list(train_graphs), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(list(val_graphs), batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_edges = 0
        for batch in train_loader:
            batch = batch.to(torch_device)
            optimizer.zero_grad()
            pred = model(batch)
            loss = criterion(pred, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            n = int(batch.y.numel())
            train_loss_sum += float(loss.item()) * n
            train_edges += n

        train_loss = train_loss_sum / max(train_edges, 1)
        val_loss, val_mae = _evaluate_loss_and_mae(model, val_loader, criterion, torch_device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae": val_mae,
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    saved_path: Path | None = None
    if checkpoint_path is not None:
        saved_path = Path(checkpoint_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, saved_path)

    return TrainingResult(
        model=model,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        history=history,
        checkpoint_path=saved_path,
    )


def train_gnn_ensemble(
    node_dim: int,
    edge_dim: int,
    train_graphs: Sequence[Data],
    val_graphs: Sequence[Data],
    seeds: Sequence[int] = (11, 22, 33),
    hidden_dim: int = 64,
    num_layers: int = 3,
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    patience: int = 12,
    checkpoint_dir: str | Path | None = None,
) -> tuple[GNNEnsemble, list[TrainingResult]]:
    """Train a multi-seed EdgeAwareGNN ensemble and calibrate uncertainty on validation graphs."""
    results: list[TrainingResult] = []
    models: list[EdgeAwareGNN] = []

    for idx, seed in enumerate(seeds):
        ckpt = Path(checkpoint_dir) / f"gnn_seed_{seed}.pt" if checkpoint_dir else None
        res = train_model(
            model_fn=lambda: EdgeAwareGNN(
                node_dim=node_dim,
                edge_dim=edge_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
            ),
            train_graphs=train_graphs,
            val_graphs=val_graphs,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            patience=patience,
            seed=seed,
            checkpoint_path=ckpt,
        )
        results.append(res)
        assert isinstance(res.model, EdgeAwareGNN)
        models.append(res.model)

    ensemble = GNNEnsemble(models=models)

    # Fit validation residual calibrator.
    val_preds, val_stds, val_targets = [], [], []
    for g in val_graphs:
        mean_p, raw_std, _ = ensemble.predict(g)
        val_preds.append(mean_p.cpu().numpy())
        val_stds.append(raw_std.cpu().numpy())
        val_targets.append(g.y.cpu().numpy())

    calibrator = ResidualUncertaintyCalibrator()
    calibrator.fit(
        predictions=np.concatenate(val_preds),
        uncertainties=np.concatenate(val_stds),
        targets=np.concatenate(val_targets),
    )
    ensemble.calibrator = calibrator
    if checkpoint_dir is not None:
        calibrator.save(Path(checkpoint_dir) / "calibrator.json")

    return ensemble, results
