from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eeye_pipeline.detection import PupilDetection, to_grayscale


@dataclass(frozen=True)
class FrameFeature:
    frame_path: Path
    detection: PupilDetection
    brightness: float

    @property
    def pupil_diameter_px(self) -> int:
        return self.detection.diameter_px


@dataclass(frozen=True)
class StructuredFeatures:
    mean_pupil: float
    var_pupil: float
    mean_brightness: float
    var_brightness: float
    distance: float

    def as_vector(self) -> list[float]:
        return [
            self.mean_pupil,
            self.var_pupil,
            self.mean_brightness,
            self.var_brightness,
            self.distance,
        ]

    def as_metadata_row(self) -> dict[str, float]:
        return {
            "distance_cm": self.distance,
            "mean_pupil": self.mean_pupil,
            "var_pupil": self.var_pupil,
            "mean_brightness": self.mean_brightness,
            "var_brightness": self.var_brightness,
        }


def brightness_inside_pupil(frame: np.ndarray, detection: PupilDetection) -> float:
    gray = to_grayscale(frame)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.circle(
        mask,
        (int(detection.center_x), int(detection.center_y)),
        int(detection.radius),
        255,
        -1,
    )
    return float(cv2.mean(gray, mask)[0])


def frame_feature_from_path(
    frame_path: Path | str,
    detection: PupilDetection,
) -> FrameFeature:
    path = Path(frame_path)
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not read frame: {path}")
    return FrameFeature(
        frame_path=path,
        detection=detection,
        brightness=brightness_inside_pupil(frame, detection),
    )


def aggregate_features(
    frame_features: list[FrameFeature],
    *,
    distance_cm: float,
) -> StructuredFeatures:
    if not frame_features:
        raise ValueError("At least one frame feature is required")

    diameters = np.array(
        [feature.pupil_diameter_px for feature in frame_features],
        dtype=np.float64,
    )
    brightnesses = np.array(
        [feature.brightness for feature in frame_features],
        dtype=np.float64,
    )
    return StructuredFeatures(
        mean_pupil=float(np.mean(diameters)),
        var_pupil=float(np.var(diameters)),
        mean_brightness=float(np.mean(brightnesses)),
        var_brightness=float(np.var(brightnesses)),
        distance=float(distance_cm),
    )


def load_mean_distance(distance_csv: Path | str) -> float:
    path = Path(distance_csv)
    distances = pd.read_csv(path)
    if "distance_cm" not in distances.columns:
        raise ValueError(f"distance.csv is missing distance_cm column: {path}")
    return float(distances["distance_cm"].mean())
