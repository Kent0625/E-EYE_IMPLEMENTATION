from __future__ import annotations

import cv2
import numpy as np

from eeye_pipeline.detection import PupilDetection, detect_pupil, to_grayscale


def laplacian_variance(frame: np.ndarray) -> float:
    gray = to_grayscale(frame)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess_frame(
    frame: np.ndarray,
    *,
    blur_threshold: float = 100.0,
    detection: PupilDetection | None = None,
) -> tuple[bool, str, float, PupilDetection | None]:
    pupil = detection if detection is not None else detect_pupil(frame)
    blur_score = laplacian_variance(frame)

    if pupil is None:
        return False, "pupil_detection_failed", blur_score, None
    if blur_score < blur_threshold:
        return False, "blur_below_threshold", blur_score, pupil
    return True, "", blur_score, pupil
