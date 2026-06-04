from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class PupilDetection:
    center_x: int
    center_y: int
    radius: int

    @property
    def diameter_px(self) -> int:
        return self.radius * 2

    def as_dict(self) -> dict[str, int]:
        return {
            "center_x": self.center_x,
            "center_y": self.center_y,
            "radius": self.radius,
        }


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def detect_pupil(
    frame: np.ndarray,
    *,
    dp: float = 1.0,
    min_dist: float = 50.0,
    param1: float = 80.0,
    param2: float = 18.0,
    min_radius: int = 5,
    max_radius: int = 0,
    blur_kernel: tuple[int, int] = (9, 9),
    blur_sigma: float = 2.0,
) -> PupilDetection | None:
    """Detect the largest dark pupil-like circle in a frame."""
    gray = to_grayscale(frame)
    blur = cv2.GaussianBlur(gray, blur_kernel, blur_sigma)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return None

    candidates = np.round(circles[0, :]).astype(int)
    scored: list[tuple[float, PupilDetection]] = []
    for center_x, center_y, radius in candidates:
        if radius <= 0:
            continue
        if center_x < 0 or center_y < 0:
            continue
        if center_x >= gray.shape[1] or center_y >= gray.shape[0]:
            continue

        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (int(center_x), int(center_y)), int(radius), 255, -1)
        mean_intensity = cv2.mean(gray, mask)[0]
        darkness = 255.0 - mean_intensity
        score = darkness * float(radius)
        scored.append(
            (
                score,
                PupilDetection(
                    center_x=int(center_x),
                    center_y=int(center_y),
                    radius=int(radius),
                ),
            )
        )

    if not scored:
        return None

    return max(scored, key=lambda item: item[0])[1]


def detection_to_jsonable(detection: PupilDetection | None) -> dict[str, Any] | None:
    if detection is None:
        return None
    return detection.as_dict()
