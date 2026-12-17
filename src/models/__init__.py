"""Prediction models, training, evaluation, and inference wrappers."""

from src.models.baselines import PerEdgeMLPPredictor, PersistencePredictor, SimpleGraphEncoderPredictor
from src.models.evaluate import compute_regression_metrics, evaluate_predictors
from src.models.gnn import EdgeAwareGNN, EdgeAwareMPLayer, GNNEnsemble, ResidualUncertaintyCalibrator
from src.models.inference import GNNLinkPredictor, predict_link_utilization
from src.models.train import TrainingResult, train_gnn_ensemble, train_model

__all__ = [
    "EdgeAwareGNN",
    "EdgeAwareMPLayer",
    "GNNEnsemble",
    "GNNLinkPredictor",
    "PerEdgeMLPPredictor",
    "PersistencePredictor",
    "ResidualUncertaintyCalibrator",
    "SimpleGraphEncoderPredictor",
    "TrainingResult",
    "compute_regression_metrics",
    "evaluate_predictors",
    "predict_link_utilization",
    "train_gnn_ensemble",
    "train_model",
]
