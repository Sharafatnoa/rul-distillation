"""
Shared evaluation metrics for the RUL distillation project.

All group members must use these functions to ensure results are directly
comparable. Do NOT modify without full group agreement.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------


def compute_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Root Mean Squared Error between predictions and ground-truth RUL.

    Args:
        predictions: 1-D float array of model RUL predictions.
        targets:     1-D float array of ground-truth RUL values, same length.

    Returns:
        Scalar RMSE value (lower is better).
    """
    squared_errors = (predictions - targets) ** 2
    return float(np.sqrt(np.mean(squared_errors)))


def compute_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Mean Absolute Error between predictions and ground-truth RUL.

    Args:
        predictions: 1-D float array of model RUL predictions.
        targets:     1-D float array of ground-truth RUL values, same length.

    Returns:
        Scalar MAE value (lower is better).
    """
    return float(np.mean(np.abs(predictions - targets)))


def compute_r2(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute the R-squared (coefficient of determination) for RUL predictions.

    R² = 1 - SS_residual / SS_total, where SS_total is variance of the targets
    scaled by sample count. A score of 1.0 is perfect; 0.0 means the model is
    no better than predicting the mean; negative values mean it is worse.

    Args:
        predictions: 1-D float array of model RUL predictions.
        targets:     1-D float array of ground-truth RUL values, same length.

    Returns:
        Scalar R² value (higher is better; maximum is 1.0).
    """
    ss_residual = np.sum((targets - predictions) ** 2)
    ss_total = np.sum((targets - np.mean(targets)) ** 2)

    # Guard against degenerate case where all target values are identical
    if ss_total == 0.0:
        return 1.0 if ss_residual == 0.0 else 0.0

    return float(1.0 - ss_residual / ss_total)


def compute_nasa_score(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute the NASA asymmetric scoring function for RUL prediction.

    error = prediction - target  (positive = predicted late, negative = predicted early)

    Penalty per sample:
      - error < 0  (predicted failure earlier than actual): exp(-error / 13) - 1
      - error >= 0 (predicted failure later than actual):   exp( error / 10) - 1

    The score is the sum of all per-sample penalties (lower is better).

    WHY late predictions are penalised harder (divisor 10 vs 13):
    This is a safety-critical domain. Predicting failure *later* than it occurs
    means maintenance is scheduled too late — the engine may actually fail in
    service, risking catastrophic loss. Predicting failure *early* is
    conservative: maintenance happens sooner than strictly necessary, which wastes
    cost but keeps the aircraft safe. The asymmetric divisors encode that
    operational risk, penalising optimistic (late) errors more steeply than
    cautious (early) ones.

    Args:
        predictions: 1-D float array of model RUL predictions.
        targets:     1-D float array of ground-truth RUL values, same length.

    Returns:
        Scalar NASA score — sum of asymmetric penalties (lower is better).
    """
    errors = predictions - targets

    # Vectorised asymmetric penalty: element-wise branch on sign of error
    early_mask = errors < 0
    penalties = np.where(
        early_mask,
        np.exp(-errors / 13.0) - 1.0,   # early prediction — gentler slope
        np.exp(errors / 10.0) - 1.0,    # late prediction  — steeper slope
    )
    return float(np.sum(penalties))


# ---------------------------------------------------------------------------
# Full-dataset evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: Union[torch.device, str],
) -> dict[str, float]:
    """Evaluate a model on an entire DataLoader and return all four metrics.

    Handles two model output conventions:
      - Single tensor:          output = model(windows)
      - Tuple (pred, embedding): output = model(windows)  →  prediction = output[0]

    The model is placed in eval mode inside this function and restored to its
    original training state on exit, so calling evaluate_model during a training
    loop does not accidentally leave the model in eval mode.

    Args:
        model:       PyTorch model whose forward pass accepts windows of shape
                     (batch, window_size, n_features) and returns either a
                     prediction tensor of shape (batch,) or (batch, 1), or a
                     tuple where the first element is that prediction tensor.
        data_loader: DataLoader yielding (window, rul_label) batches.
        device:      Torch device string or object (e.g. 'cpu', 'cuda', torch.device('cuda:0')).

    Returns:
        Dictionary with keys 'RMSE', 'MAE', 'R2', 'NASA', each mapping to a
        scalar float. All metrics computed over the full dataset in one pass.
    """
    was_training = model.training
    model.eval()

    all_predictions: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for windows, labels in data_loader:
            windows = windows.to(device)
            raw_output = model(windows)

            # Support models that return (prediction, embedding) tuples
            if isinstance(raw_output, tuple):
                prediction_tensor = raw_output[0]
            else:
                prediction_tensor = raw_output

            # Flatten (batch, 1) → (batch,) if the model outputs a 2-D tensor
            batch_predictions = prediction_tensor.squeeze(dim=-1).cpu().numpy()
            batch_targets = labels.numpy()

            all_predictions.append(batch_predictions)
            all_targets.append(batch_targets)

    if was_training:
        model.train()

    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    return {
        "RMSE":  compute_rmse(predictions, targets),
        "MAE":   compute_mae(predictions, targets),
        "R2":    compute_r2(predictions, targets),
        "NASA":  compute_nasa_score(predictions, targets),
    }
