from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DetectionPreviewResult:
    output_dir: Path
    video_path: Path
    preview_frame_paths: list[Path]

    @property
    def frame_count(self) -> int:
        return len(self.preview_frame_paths)


def create_detection_preview(
    *,
    selected_manifest_path: Path | str,
    output_dir: Path | str,
    video_path: Path | str,
    fps: int = 5,
) -> DetectionPreviewResult:
    selected_manifest_path = Path(selected_manifest_path)
    output_dir = Path(output_dir)
    video_path = Path(video_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    selected = pd.read_csv(selected_manifest_path)
    if selected.empty:
        raise ValueError(f"No selected frames found: {selected_manifest_path}")

    preview_frame_paths: list[Path] = []
    video_writer: cv2.VideoWriter | None = None
    try:
        for row_index, row in selected.iterrows():
            frame_path = Path(str(row["selected_frame_path"]))
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not read selected frame: {frame_path}")

            annotated = draw_detection_overlay(
                frame=frame,
                sample_position=int(row["sample_position"]),
                total_samples=len(selected),
                center_x=int(row["center_x"]),
                center_y=int(row["center_y"]),
                radius=int(row["radius"]),
                pupil_diameter_px=float(row["pupil_diameter_px"]),
                brightness=float(row["brightness"]),
            )

            output_path = output_dir / f"preview_{row_index + 1:04d}.png"
            cv2.imwrite(str(output_path), annotated)
            preview_frame_paths.append(output_path)

            if video_writer is None:
                height, width = annotated.shape[:2]
                video_writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (width, height),
                )
                if not video_writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {video_path}")
            video_writer.write(annotated)
    finally:
        if video_writer is not None:
            video_writer.release()

    return DetectionPreviewResult(
        output_dir=output_dir,
        video_path=video_path,
        preview_frame_paths=preview_frame_paths,
    )


def create_session_preview(
    *,
    session_dir: Path | str,
    output_dir: Path | str | None = None,
    video_path: Path | str | None = None,
    fps: int = 5,
) -> DetectionPreviewResult:
    session_dir = Path(session_dir)
    output_dir = Path(output_dir) if output_dir else session_dir / "preview_frames"
    video_path = Path(video_path) if video_path else session_dir / "detection_preview.mp4"
    return create_detection_preview(
        selected_manifest_path=session_dir / "selected_frames.csv",
        output_dir=output_dir,
        video_path=video_path,
        fps=fps,
    )


def draw_detection_overlay(
    *,
    frame: np.ndarray,
    sample_position: int,
    total_samples: int,
    center_x: int,
    center_y: int,
    radius: int,
    pupil_diameter_px: float,
    brightness: float,
) -> np.ndarray:
    annotated = frame.copy()
    green = (50, 230, 70)
    dark_green = (20, 90, 30)
    white = (255, 255, 255)

    cv2.circle(annotated, (center_x, center_y), radius, green, 3, lineType=cv2.LINE_AA)
    cv2.circle(annotated, (center_x, center_y), 3, green, -1, lineType=cv2.LINE_AA)

    labels = [
        f"Pupil Detected | Frame {sample_position}/{total_samples}",
        f"Diameter: {pupil_diameter_px:.0f}px | Brightness: {brightness:.1f}",
    ]
    text_sizes = [
        cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        for label in labels
    ]
    text_width = max(size[0] for size in text_sizes)
    text_height = max(size[1] for size in text_sizes)
    frame_height, frame_width = annotated.shape[:2]
    box_width = min(text_width + 18, frame_width - 12)
    line_height = text_height + 8
    box_height = 12 + (line_height * len(labels))
    x = max(6, min(center_x - radius, frame_width - box_width - 6))
    y = max(6, center_y - radius - box_height - 8)
    cv2.rectangle(
        annotated,
        (x, y),
        (x + box_width, y + box_height),
        dark_green,
        -1,
    )
    cv2.rectangle(
        annotated,
        (x, y),
        (x + box_width, y + box_height),
        green,
        2,
    )
    for index, label in enumerate(labels):
        cv2.putText(
            annotated,
            label,
            (x + 8, y + 18 + (index * line_height)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            white,
            1,
            cv2.LINE_AA,
        )
    return annotated
