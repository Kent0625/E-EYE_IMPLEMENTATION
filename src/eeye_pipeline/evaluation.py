"""Evaluation metrics for E-Eye sphere/cylinder predictions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _as_prediction_arrays(
    actual: Sequence[Sequence[float]],
    predicted: Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    actual_array = np.asarray(actual, dtype=np.float64)
    predicted_array = np.asarray(predicted, dtype=np.float64)

    if actual_array.size == 0 or predicted_array.size == 0:
        raise ValueError("actual and predicted inputs must not be empty")

    if actual_array.ndim != 2 or predicted_array.ndim != 2:
        raise ValueError("actual and predicted must have shape (n, 2)")

    if actual_array.shape[1] != 2 or predicted_array.shape[1] != 2:
        raise ValueError("actual and predicted must have shape (n, 2)")

    if actual_array.shape[0] != predicted_array.shape[0]:
        raise ValueError("actual and predicted must contain the same number of samples")

    return actual_array, predicted_array


def compute_regression_metrics(
    actual: Sequence[Sequence[float]],
    predicted: Sequence[Sequence[float]],
) -> dict[str, float]:
    actual_array, predicted_array = _as_prediction_arrays(actual, predicted)
    errors = np.abs(predicted_array - actual_array)

    return {
        "sphere_mae": float(errors[:, 0].mean()),
        "cylinder_mae": float(errors[:, 1].mean()),
        "overall_mae": float(errors.mean()),
    }


def compute_pm_050_accuracy(
    actual: Sequence[Sequence[float]],
    predicted: Sequence[Sequence[float]],
) -> dict[str, float]:
    actual_array, predicted_array = _as_prediction_arrays(actual, predicted)
    within_threshold = np.abs(predicted_array - actual_array) <= 0.50

    return {
        "sphere_pm_0_50_accuracy": float(within_threshold[:, 0].mean()),
        "cylinder_pm_0_50_accuracy": float(within_threshold[:, 1].mean()),
        "both_pm_0_50_accuracy": float(
            (within_threshold[:, 0] & within_threshold[:, 1]).mean()
        ),
    }


def compute_pearson_r(
    actual_values: Sequence[float],
    predicted_values: Sequence[float],
) -> float | None:
    actual_array = np.asarray(actual_values, dtype=np.float64)
    predicted_array = np.asarray(predicted_values, dtype=np.float64)

    if actual_array.size != predicted_array.size:
        raise ValueError("actual and predicted series must contain the same number of samples")

    if actual_array.size < 2:
        return None

    if float(np.std(actual_array)) == 0.0 or float(np.std(predicted_array)) == 0.0:
        return None

    return float(np.corrcoef(actual_array, predicted_array)[0, 1])


def compute_bland_altman(
    actual_values: Sequence[float],
    predicted_values: Sequence[float],
) -> dict[str, float]:
    actual_array = np.asarray(actual_values, dtype=np.float64)
    predicted_array = np.asarray(predicted_values, dtype=np.float64)

    if actual_array.size == 0 or predicted_array.size == 0:
        raise ValueError("actual and predicted inputs must not be empty")

    if actual_array.shape != predicted_array.shape:
        raise ValueError("actual and predicted series must have the same shape")

    differences = predicted_array - actual_array
    bias = float(differences.mean())
    std = float(differences.std(ddof=0))

    return {
        "bias": bias,
        "lower_loa": bias - 1.96 * std,
        "upper_loa": bias + 1.96 * std,
    }


def summarize_predictions(
    actual: Sequence[Sequence[float]],
    predicted: Sequence[Sequence[float]],
) -> dict[str, Any]:
    actual_array, predicted_array = _as_prediction_arrays(actual, predicted)
    metrics: dict[str, Any] = {}
    metrics.update(compute_regression_metrics(actual_array, predicted_array))
    metrics.update(compute_pm_050_accuracy(actual_array, predicted_array))
    metrics["sphere_pearson_r"] = compute_pearson_r(
        actual_array[:, 0],
        predicted_array[:, 0],
    )
    metrics["cylinder_pearson_r"] = compute_pearson_r(
        actual_array[:, 1],
        predicted_array[:, 1],
    )

    sphere_bland_altman = compute_bland_altman(actual_array[:, 0], predicted_array[:, 0])
    cylinder_bland_altman = compute_bland_altman(actual_array[:, 1], predicted_array[:, 1])

    metrics.update(
        {
            "sphere_bland_altman_bias": sphere_bland_altman["bias"],
            "sphere_bland_altman_lower_loa": sphere_bland_altman["lower_loa"],
            "sphere_bland_altman_upper_loa": sphere_bland_altman["upper_loa"],
            "cylinder_bland_altman_bias": cylinder_bland_altman["bias"],
            "cylinder_bland_altman_lower_loa": cylinder_bland_altman["lower_loa"],
            "cylinder_bland_altman_upper_loa": cylinder_bland_altman["upper_loa"],
            "n_samples": int(actual_array.shape[0]),
        }
    )

    return metrics
