import csv
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from tests.test_dataset_pipeline import synthetic_pupil_frame


def get_attr(module_name, attr_name):
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def test_create_detection_preview_draws_overlay_frames_and_video(tmp_path):
    create_detection_preview = get_attr(
        "eeye_pipeline.visualization", "create_detection_preview"
    )
    frame_dir = tmp_path / "valid_frames"
    frame_dir.mkdir()
    selected_manifest = tmp_path / "selected_frames.csv"

    frame_path = frame_dir / "frame_0001.png"
    cv2.imwrite(
        str(frame_path),
        synthetic_pupil_frame(width=240, height=180, center=(120, 90), radius=32),
    )
    with selected_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_position",
                "valid_index",
                "source_frame_path",
                "selected_frame_path",
                "center_x",
                "center_y",
                "radius",
                "pupil_diameter_px",
                "brightness",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_position": 1,
                "valid_index": 0,
                "source_frame_path": str(frame_path),
                "selected_frame_path": str(frame_path),
                "center_x": 120,
                "center_y": 90,
                "radius": 32,
                "pupil_diameter_px": 64,
                "brightness": 45.2,
            }
        )

    result = create_detection_preview(
        selected_manifest_path=selected_manifest,
        output_dir=tmp_path / "preview_frames",
        video_path=tmp_path / "detection_preview.mp4",
        fps=5,
    )

    preview_path = tmp_path / "preview_frames" / "preview_0001.png"
    preview = cv2.imread(str(preview_path), cv2.IMREAD_COLOR)

    assert result.frame_count == 1
    assert result.preview_frame_paths == [preview_path]
    assert result.video_path == tmp_path / "detection_preview.mp4"
    assert preview_path.exists()
    assert result.video_path.exists()
    assert result.video_path.stat().st_size > 0
    assert preview is not None

    green_pixels = np.count_nonzero(
        (preview[:, :, 1] > 180)
        & (preview[:, :, 0] < 120)
        & (preview[:, :, 2] < 120)
    )
    assert green_pixels > 50


def test_preview_session_cli_creates_detection_preview(tmp_path):
    frame_dir = tmp_path / "session_001" / "valid_frames"
    frame_dir.mkdir(parents=True)
    frame_path = frame_dir / "frame_0001.png"
    cv2.imwrite(
        str(frame_path),
        synthetic_pupil_frame(width=240, height=180, center=(120, 90), radius=32),
    )
    selected_manifest = tmp_path / "session_001" / "selected_frames.csv"
    with selected_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_position",
                "valid_index",
                "source_frame_path",
                "selected_frame_path",
                "center_x",
                "center_y",
                "radius",
                "pupil_diameter_px",
                "brightness",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_position": 1,
                "valid_index": 0,
                "source_frame_path": str(frame_path),
                "selected_frame_path": str(frame_path),
                "center_x": 120,
                "center_y": 90,
                "radius": 32,
                "pupil_diameter_px": 64,
                "brightness": 45.2,
            }
        )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "eeye_pipeline.cli",
            "preview-session",
            "--session-dir",
            str(tmp_path / "session_001"),
        ],
        cwd=Path.cwd(),
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    payload = json.loads(completed.stdout)

    assert payload["preview_frame_count"] == 1
    assert (tmp_path / "session_001" / "preview_frames" / "preview_0001.png").exists()
    assert (tmp_path / "session_001" / "detection_preview.mp4").exists()
