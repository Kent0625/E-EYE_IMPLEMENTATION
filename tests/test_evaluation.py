import math

import numpy as np
import pytest

from eeye_pipeline.evaluation import (
    compute_bland_altman,
    compute_pearson_r,
    compute_pm_050_accuracy,
    compute_regression_metrics,
    summarize_predictions,
)


def test_perfect_prediction_has_zero_error_and_full_accuracy():
    actual = [[-1.0, 0.5], [0.0, 0.0], [1.0, 1.25]]
    predicted = [[-1.0, 0.5], [0.0, 0.0], [1.0, 1.25]]

    metrics = summarize_predictions(actual, predicted)

    assert metrics["sphere_mae"] == 0.0
    assert metrics["cylinder_mae"] == 0.0
    assert metrics["overall_mae"] == 0.0
    assert metrics["sphere_pm_0_50_accuracy"] == 1.0
    assert metrics["cylinder_pm_0_50_accuracy"] == 1.0
    assert metrics["both_pm_0_50_accuracy"] == 1.0
    assert metrics["n_samples"] == 3


def test_pm_050_accuracy_counts_threshold_as_correct_and_large_errors_as_wrong():
    actual = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    predicted = [[0.50, 0.20], [0.51, 0.75], [-0.49, -0.60]]

    accuracy = compute_pm_050_accuracy(actual, predicted)

    assert accuracy["sphere_pm_0_50_accuracy"] == pytest.approx(2 / 3)
    assert accuracy["cylinder_pm_0_50_accuracy"] == pytest.approx(1 / 3)
    assert accuracy["both_pm_0_50_accuracy"] == pytest.approx(1 / 3)


def test_regression_metrics_reports_mae_values():
    actual = [[-1.0, 0.5], [1.0, 1.5]]
    predicted = [[-0.5, 0.0], [0.0, 2.0]]

    metrics = compute_regression_metrics(actual, predicted)

    assert metrics["sphere_mae"] == pytest.approx(0.75)
    assert metrics["cylinder_mae"] == pytest.approx(0.5)
    assert metrics["overall_mae"] == pytest.approx(0.625)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError, match="empty"):
        summarize_predictions([], [])

    with pytest.raises(ValueError, match="same number"):
        summarize_predictions([[0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]])

    with pytest.raises(ValueError, match="shape"):
        summarize_predictions([[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])


def test_pearson_returns_none_for_too_few_or_constant_values():
    assert compute_pearson_r([1.0], [1.0]) is None
    assert compute_pearson_r([1.0, 1.0, 1.0], [0.5, 0.75, 1.0]) is None
    assert compute_pearson_r([0.5, 0.75, 1.0], [1.0, 1.0, 1.0]) is None


def test_pearson_reports_linear_tracking_when_defined():
    assert compute_pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)


def test_bland_altman_bias_and_limits_match_prediction_minus_actual():
    actual = [1.0, 2.0, 3.0]
    predicted = [2.0, 2.0, 4.0]
    differences = np.array([1.0, 0.0, 1.0])
    expected_bias = float(differences.mean())
    expected_std = float(differences.std(ddof=0))

    bland_altman = compute_bland_altman(actual, predicted)

    assert bland_altman["bias"] == pytest.approx(expected_bias)
    assert bland_altman["lower_loa"] == pytest.approx(expected_bias - 1.96 * expected_std)
    assert bland_altman["upper_loa"] == pytest.approx(expected_bias + 1.96 * expected_std)


def test_summary_includes_pearson_and_bland_altman_keys():
    actual = [[-1.0, 0.5], [0.0, 1.0], [1.0, 1.5]]
    predicted = [[-0.5, 0.25], [0.0, 1.25], [1.5, 1.75]]

    metrics = summarize_predictions(actual, predicted)

    expected_keys = {
        "sphere_mae",
        "cylinder_mae",
        "overall_mae",
        "sphere_pm_0_50_accuracy",
        "cylinder_pm_0_50_accuracy",
        "both_pm_0_50_accuracy",
        "sphere_pearson_r",
        "cylinder_pearson_r",
        "sphere_bland_altman_bias",
        "sphere_bland_altman_lower_loa",
        "sphere_bland_altman_upper_loa",
        "cylinder_bland_altman_bias",
        "cylinder_bland_altman_lower_loa",
        "cylinder_bland_altman_upper_loa",
        "n_samples",
    }

    assert set(metrics) == expected_keys
    assert not math.isnan(metrics["sphere_bland_altman_bias"])
