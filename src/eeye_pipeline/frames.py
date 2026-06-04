from __future__ import annotations

from pathlib import Path

import cv2


def extract_frames(
    video_path: Path | str,
    output_dir: Path | str,
    *,
    prefix: str = "frame",
) -> list[Path]:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frame_paths: list[Path] = []
    count = 0
    while True:
        ret, frame = video.read()
        if not ret:
            break

        frame_path = output_dir / f"{prefix}_{count:04d}.png"
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(frame_path)
        count += 1

    video.release()
    if not frame_paths:
        raise ValueError(f"No frames extracted from video: {video_path}")
    return frame_paths
