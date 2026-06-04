from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class DistanceSensor(Protocol):
    def read_distance_cm(self) -> float:
        ...


@dataclass(frozen=True)
class CaptureConfig:
    session_id: str
    duration_seconds: float = 3.0
    fps: int = 30
    distance_cm: float = 12.0
    resolution: tuple[int, int] = (640, 480)


@dataclass(frozen=True)
class CaptureResult:
    session_dir: Path
    video_path: Path
    distance_path: Path


@dataclass(frozen=True)
class StaticDistanceSensor:
    distance_cm: float

    def read_distance_cm(self) -> float:
        return float(self.distance_cm)


def capture_mock_session(
    *,
    output_root: Path | str,
    config: CaptureConfig,
) -> CaptureResult:
    session_dir = Path(output_root) / config.session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    video_path = session_dir / "video.mp4"
    distance_path = session_dir / "distance.csv"

    frame_count = max(1, int(round(config.duration_seconds * config.fps)))
    width, height = config.resolution
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(config.fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {video_path}")

    for index in range(frame_count):
        writer.write(_synthetic_epr_frame(width, height, index))
    writer.release()

    _write_distance_csv(
        distance_path=distance_path,
        frame_count=frame_count,
        fps=config.fps,
        sensor=StaticDistanceSensor(config.distance_cm),
    )
    return CaptureResult(
        session_dir=session_dir,
        video_path=video_path,
        distance_path=distance_path,
    )


def capture_picamera2_session(
    *,
    output_root: Path | str,
    config: CaptureConfig,
    distance_sensor: DistanceSensor | None = None,
) -> CaptureResult:
    try:
        from picamera2 import Picamera2
    except ImportError as exc:
        raise RuntimeError(
            "picamera2 capture requires Raspberry Pi OS with picamera2 installed"
        ) from exc

    session_dir = Path(output_root) / config.session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    video_path = session_dir / "video.mp4"
    distance_path = session_dir / "distance.csv"
    sensor = distance_sensor or StaticDistanceSensor(config.distance_cm)

    stop_event = threading.Event()
    logger = threading.Thread(
        target=_log_distance_until_stopped,
        kwargs={
            "distance_path": distance_path,
            "fps": config.fps,
            "sensor": sensor,
            "stop_event": stop_event,
        },
        daemon=True,
    )

    camera = Picamera2()
    video_config = camera.create_video_configuration(main={"size": config.resolution})
    camera.configure(video_config)
    logger.start()
    try:
        camera.start_and_record_video(str(video_path), duration=config.duration_seconds)
    finally:
        stop_event.set()
        logger.join(timeout=2.0)
        camera.close()

    return CaptureResult(
        session_dir=session_dir,
        video_path=video_path,
        distance_path=distance_path,
    )


def _synthetic_epr_frame(width: int, height: int, index: int) -> np.ndarray:
    frame = np.full((height, width, 3), 185, dtype=np.uint8)
    center_x = width // 2 + int(4 * np.sin(index / 3.0))
    center_y = height // 2 + int(3 * np.cos(index / 4.0))
    radius = max(12, min(width, height) // 7)
    cv2.circle(frame, (center_x, center_y), radius, (35, 35, 35), -1, lineType=cv2.LINE_AA)

    crescent_center = (center_x + radius // 3, center_y)
    cv2.ellipse(
        frame,
        crescent_center,
        (max(3, radius // 3), max(4, radius - 4)),
        0,
        -70,
        70,
        (120, 120, 120),
        -1,
        lineType=cv2.LINE_AA,
    )
    cv2.circle(frame, (center_x, center_y), radius, (225, 225, 225), 2, lineType=cv2.LINE_AA)
    return frame


def _write_distance_csv(
    *,
    distance_path: Path,
    frame_count: int,
    fps: int,
    sensor: DistanceSensor,
) -> None:
    with distance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "distance_cm"])
        for index in range(frame_count):
            writer.writerow([round(index / fps, 6), sensor.read_distance_cm()])


def _log_distance_until_stopped(
    *,
    distance_path: Path,
    fps: int,
    sensor: DistanceSensor,
    stop_event: threading.Event,
) -> None:
    interval = 1.0 / fps
    start = time.monotonic()
    with distance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "distance_cm"])
        while not stop_event.is_set():
            timestamp = time.monotonic() - start
            writer.writerow([round(timestamp, 6), sensor.read_distance_cm()])
            handle.flush()
            stop_event.wait(interval)
