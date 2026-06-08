"""Prediction contract for the future E-Eye CNN-MLP model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


EXPECTED_FRAME_SHAPE = (10, 224, 224, 1)
FEATURE_NAMES = (
    "mean_pupil_diameter",
    "variance_pupil_diameter",
    "mean_brightness",
    "variance_brightness",
    "working_distance",
)
DEMO_WARNING_MESSAGE = "Presentation Demo Only - Not Clinical Output"


@dataclass(frozen=True)
class PredictionResult:
    sphere: float
    cylinder_magnitude: float
    spherical_equivalent: float
    condition_label: str
    referral_recommendation: str
    is_demo_prediction: bool
    warning_message: str


def compute_spherical_equivalent(sphere: float, cylinder_magnitude: float) -> float:
    """Return spherical equivalent using positive cylinder magnitude."""

    return float(sphere) - (float(cylinder_magnitude) / 2.0)


def classify_condition(spherical_equivalent: float) -> str:
    value = float(spherical_equivalent)

    if value < -0.50:
        return "Possible myopia screening flag"
    if value > 0.50:
        return "Possible hyperopia screening flag"
    return "Within emmetropia screening range"


def make_referral_recommendation(
    spherical_equivalent: float,
    cylinder_magnitude: float,
) -> str:
    if abs(float(spherical_equivalent)) > 0.50 or float(cylinder_magnitude) >= 0.75:
        return "Refer to a licensed optometrist for confirmation."

    return "No referral flag in demo output; continue routine screening guidance."


def validate_frames(frames: np.ndarray) -> np.ndarray:
    array = np.asarray(frames)

    if array.shape != EXPECTED_FRAME_SHAPE:
        raise ValueError(
            f"frames must have shape {EXPECTED_FRAME_SHAPE}; got {array.shape}"
        )

    return array.astype(np.float32, copy=False)


def validate_features(features: Mapping[str, float]) -> dict[str, float]:
    missing = [name for name in FEATURE_NAMES if name not in features]
    extra = [name for name in features if name not in FEATURE_NAMES]

    if missing or extra:
        raise ValueError(
            "features must include exactly "
            f"{list(FEATURE_NAMES)}; missing={missing}; extra={extra}"
        )

    return {name: float(features[name]) for name in FEATURE_NAMES}


class DemoPredictor:
    """Deterministic placeholder predictor that exercises the model contract."""

    def predict(
        self,
        frames: np.ndarray,
        features: Mapping[str, float],
    ) -> PredictionResult:
        frame_array = validate_frames(frames)
        feature_values = validate_features(features)

        mean_intensity = float(np.mean(frame_array))
        brightness = feature_values["mean_brightness"]
        distance = feature_values["working_distance"]
        pupil_variance = feature_values["variance_pupil_diameter"]
        brightness_variance = feature_values["variance_brightness"]

        sphere = -1.25 + ((brightness - 118.0) / 400.0) - ((distance - 12.0) / 30.0)
        sphere += (mean_intensity - 0.5) * 0.08
        cylinder_magnitude = max(
            0.0,
            min(3.0, 0.75 + (pupil_variance - 2.4) / 40.0 + brightness_variance / 500.0),
        )
        spherical_equivalent = compute_spherical_equivalent(
            sphere,
            cylinder_magnitude,
        )

        return PredictionResult(
            sphere=sphere,
            cylinder_magnitude=cylinder_magnitude,
            spherical_equivalent=spherical_equivalent,
            condition_label=classify_condition(spherical_equivalent),
            referral_recommendation=make_referral_recommendation(
                spherical_equivalent,
                cylinder_magnitude,
            ),
            is_demo_prediction=True,
            warning_message=DEMO_WARNING_MESSAGE,
        )


class TrainedCNNMLPPredictor:
    """Future adapter for trained CNN-MLP model weights."""

    def __init__(self, model_path: str):
        self.model_path = model_path

    def predict(
        self,
        frames: np.ndarray,
        features: Mapping[str, float],
    ) -> PredictionResult:
        validate_frames(frames)
        validate_features(features)
        raise NotImplementedError(
            "TrainedCNNMLPPredictor requires trained E-Eye model weights."
        )
