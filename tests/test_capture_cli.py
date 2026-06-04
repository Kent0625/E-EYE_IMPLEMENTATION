import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import pandas as pd

from tests.test_dataset_pipeline import synthetic_pupil_frame


def test_mock_capture_session_creates_video_and_distance_csv(tmp_path):
    from eeye_pipeline.capture import CaptureConfig, capture_mock_session
    from eeye_pipeline.frames import extract_frames

    result = capture_mock_session(
        output_root=tmp_path,
        config=CaptureConfig(
            session_id="session_001",
            duration_seconds=0.5,
            fps=10,
            distance_cm=12.3,
            resolution=(160, 120),
        ),
    )

    assert result.session_dir == tmp_path / "session_001"
    assert result.video_path.exists()
    assert result.distance_path.exists()

    distance = pd.read_csv(result.distance_path)
    frame_paths = extract_frames(result.video_path, tmp_path / "frames")
    assert list(distance.columns) == ["timestamp", "distance_cm"]
    assert len(distance) == 5
    assert distance["distance_cm"].mean() == 12.3
    assert len(frame_paths) == 5


def test_detect_pupil_cli_prints_detection_json(tmp_path):
    frame_path = tmp_path / "frame.png"
    cv2.imwrite(str(frame_path), synthetic_pupil_frame(center=(90, 70), radius=28))

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "eeye_pipeline.cli",
            "detect-pupil",
            "--frame",
            str(frame_path),
            "--min-radius",
            "15",
            "--max-radius",
            "45",
        ],
        cwd=Path.cwd(),
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    detection = json.loads(completed.stdout)
    assert abs(detection["center_x"] - 90) <= 4
    assert abs(detection["center_y"] - 70) <= 4
    assert abs(detection["radius"] - 28) <= 5
