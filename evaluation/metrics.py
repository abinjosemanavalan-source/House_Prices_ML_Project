"""
metrics.py
Metric calculation utilities for the AI Model Arena.
Primary ranking metric: RMSE on log-transformed SalePrice (log1p(SalePrice)).
"""

from __future__ import annotations
import numpy as np


def compute_log_rmse(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """Compute Root Mean Squared Error on log1p-transformed target values."""
    y_true = np.asarray(y_true_log, dtype=float).ravel()
    y_pred = np.asarray(y_pred_log, dtype=float).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Prediction shape {y_pred.shape} does not match target shape {y_true.shape}."
        )
    if not np.all(np.isfinite(y_pred)):
        raise ValueError("Model produced non-finite (NaN or Inf) predictions.")

    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

