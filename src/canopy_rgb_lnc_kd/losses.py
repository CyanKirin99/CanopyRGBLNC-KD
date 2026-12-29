"""Student objective with independently selectable prediction and distance teachers."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _prediction_mse(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.ndim != 1 or prediction.shape != target.shape or not prediction.numel():
        raise ValueError("Expected two nonempty vectors of the same length.")
    return F.mse_loss(prediction, target.detach())


def pair_distances(features: Tensor) -> Tensor:
    """Euclidean distances for unordered pairs of unit-normalized feature rows."""
    if features.ndim != 2 or features.size(0) < 2 or not features.size(1):
        raise ValueError("Distance supervision requires at least two feature vectors.")
    return torch.pdist(F.normalize(features, dim=1), p=2)


def _distance_mse(student: Tensor, teacher: Tensor) -> Tensor:
    if student.shape[0] != teacher.shape[0]:
        raise ValueError("Student and teacher must describe the same unlabeled samples.")
    return F.mse_loss(pair_distances(student), pair_distances(teacher.detach()))


@torch.no_grad()
def calibrate_weight(
    labeled_prediction: Tensor,
    labels: Tensor,
    unlabeled_features: Tensor,
    teacher_features: Tensor,
) -> float:
    """Calibrate once using the initialized student and the entire fitting pool."""
    supervised = _prediction_mse(labeled_prediction, labels).item()
    distance = _distance_mse(unlabeled_features, teacher_features).item()
    if min(supervised, distance) <= 0 or not math.isfinite(supervised + distance):
        raise ValueError("Calibration needs positive, finite losses.")
    return 0.1 * supervised / distance


def student_loss(
    prediction: Tensor,
    features: Tensor,
    labels: Tensor,
    *,
    teacher_prediction: Tensor | None = None,
    teacher_features: Tensor | None = None,
    distance_weight: float | None = None,
) -> Tensor:
    """Student rows are labeled first. Teacher rows cover only the unlabeled suffix."""
    if labels.ndim != 1 or prediction.ndim != 1 or features.ndim != 2:
        raise ValueError("Expected labels [L], predictions [B] and features [B, D].")
    if features.size(0) != prediction.size(0):
        raise ValueError("Prediction and feature batch lengths differ.")
    n = labels.size(0)
    loss = _prediction_mse(prediction[:n], labels)
    if teacher_prediction is not None:
        loss = loss + 0.5 * _prediction_mse(prediction[n:], teacher_prediction)
    if teacher_features is not None:
        if distance_weight is None or not math.isfinite(distance_weight) or distance_weight <= 0:
            raise ValueError("Supply the positive, calibrated distance weight.")
        loss = loss + distance_weight * _distance_mse(features[n:], teacher_features)
    elif distance_weight is not None:
        raise ValueError("A distance weight requires teacher features.")
    return loss
