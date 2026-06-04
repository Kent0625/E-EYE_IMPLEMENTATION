from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eeye_pipeline.detection import PupilDetection, detect_pupil, to_grayscale
from eeye_pipeline.features import brightness_inside_pupil
from eeye_pipeline.quality import laplacian_variance
from eeye_pipeline.sampling import uniform_sample_indices
from eeye_pipeline.visualization import draw_detection_overlay


@dataclass(frozen=True)
class LpwAnnotation:
    frame_index: int
    x: float
    y: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "frame_index": self.frame_index,
            "x": self.x,
            "y": self.y,
        }


@dataclass(frozen=True)
class LpwFrameRecord:
    frame_index: int
    detection: PupilDetection
    annotation: LpwAnnotation
    blur_score: float
    annotation_error_px: float
    brightness: float


@dataclass(frozen=True)
class LpwTransferResult:
    instance_id: str
    instance_dir: Path
    frame_dir: Path
    tensor_path: Path
    metadata_path: Path
    selected_frame_indices: list[int]
    metadata: dict[str, Any]


def read_lpw_annotations(annotation_path: Path | str) -> list[LpwAnnotation]:
    path = Path(annotation_path)
    annotations: list[LpwAnnotation] = []
    with path.open("r", encoding="utf-8") as handle:
        for frame_index, line in enumerate(handle):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid LPW annotation at {path}:{frame_index + 1}: {stripped}"
                )
            annotations.append(
                LpwAnnotation(
                    frame_index=frame_index,
                    x=float(parts[0]),
                    y=float(parts[1]),
                )
            )
    if not annotations:
        raise ValueError(f"No LPW annotations found: {path}")
    return annotations


def prepare_lpw_instance(
    *,
    video_path: Path | str,
    annotation_path: Path | str,
    output_root: Path | str,
    participant_id: str,
    video_id: str,
    sample_count: int = 10,
    blur_threshold: float = 100.0,
    annotation_tolerance_px: float = 80.0,
    image_size: tuple[int, int] = (224, 224),
    min_radius: int = 5,
    max_radius: int = 80,
) -> LpwTransferResult:
    video_path = Path(video_path)
    annotation_path = Path(annotation_path)
    output_root = Path(output_root)
    participant_id = str(participant_id)
    video_id = str(video_id)
    instance_id = f"instance_lpw_{participant_id}_{video_id}"
    instance_dir = output_root / instance_id
    frame_dir = instance_dir / "frames"
    tensor_path = instance_dir / "tensor.npy"
    metadata_path = instance_dir / "metadata.json"

    annotations = read_lpw_annotations(annotation_path)
    valid_records, reject_reasons, raw_frame_count = _collect_valid_lpw_records(
        video_path=video_path,
        annotations=annotations,
        blur_threshold=blur_threshold,
        annotation_tolerance_px=annotation_tolerance_px,
        min_radius=min_radius,
        max_radius=max_radius,
    )
    if not valid_records:
        raise ValueError(f"No valid LPW frames survived quality filtering: {video_path}")

    selected_positions = uniform_sample_indices(
        total_count=len(valid_records),
        sample_count=sample_count,
    )
    selected_records = [valid_records[position] for position in selected_positions]
    selected_frame_indices = [record.frame_index for record in selected_records]

    instance_dir.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)
    tensor = _write_selected_frames_tensor(
        video_path=video_path,
        selected_frame_indices=selected_frame_indices,
        frame_dir=frame_dir,
        image_size=image_size,
    )
    np.save(tensor_path, tensor)
    preview_dir = instance_dir / "preview_frames"
    preview_video_path = instance_dir / "detection_preview.mp4"
    _write_lpw_detection_preview(
        video_path=video_path,
        selected_records=selected_records,
        output_dir=preview_dir,
        video_path_out=preview_video_path,
    )

    diameters = np.array(
        [record.detection.diameter_px for record in selected_records],
        dtype=np.float64,
    )
    brightnesses = np.array(
        [record.brightness for record in selected_records],
        dtype=np.float64,
    )
    status = "ok"
    if len(valid_records) < sample_count:
        status = "ok_repeated_valid_frames"

    metadata: dict[str, Any] = {
        "participant_id": participant_id,
        "video_id": video_id,
        "frame_dir": str(frame_dir),
        "num_frames": int(len(selected_records)),
        "selected_frame_indices": selected_frame_indices,
        "mean_pupil": float(np.mean(diameters)),
        "var_pupil": float(np.var(diameters)),
        "mean_brightness": float(np.mean(brightnesses)),
        "var_brightness": float(np.var(brightnesses)),
        "lpw_annotation_fields": {
            "source_file": str(annotation_path),
            "format": "x y pupil center per frame",
            "annotation_count": len(annotations),
            "selected_annotations": [
                record.annotation.as_dict() for record in selected_records
            ],
        },
        "tensor_shape": list(tensor.shape),
        "quality_status": {
            "status": status,
            "raw_frame_count": raw_frame_count,
            "annotation_count": len(annotations),
            "valid_frame_count": len(valid_records),
            "rejected_frame_count": raw_frame_count - len(valid_records),
            "reject_reasons": dict(reject_reasons),
            "blur_threshold": float(blur_threshold),
            "annotation_tolerance_px": float(annotation_tolerance_px),
            "mean_selected_annotation_error_px": float(
                np.mean([record.annotation_error_px for record in selected_records])
            ),
        },
    }

    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return LpwTransferResult(
        instance_id=instance_id,
        instance_dir=instance_dir,
        frame_dir=frame_dir,
        tensor_path=tensor_path,
        metadata_path=metadata_path,
        selected_frame_indices=selected_frame_indices,
        metadata=metadata,
    )


def prepare_lpw_participant(
    *,
    participant_dir: Path | str,
    output_root: Path | str,
    sample_count: int = 10,
    blur_threshold: float = 100.0,
    annotation_tolerance_px: float = 80.0,
    image_size: tuple[int, int] = (224, 224),
) -> list[LpwTransferResult]:
    participant_dir = Path(participant_dir)
    output_root = Path(output_root)
    participant_id = participant_dir.name
    video_paths = sorted(participant_dir.glob("*.avi"), key=lambda path: path.stem)
    if not video_paths:
        raise ValueError(f"No LPW .avi videos found: {participant_dir}")

    results: list[LpwTransferResult] = []
    for video_path in video_paths:
        annotation_path = video_path.with_suffix(".txt")
        if not annotation_path.exists():
            raise FileNotFoundError(
                f"Missing LPW annotation for video {video_path}: {annotation_path}"
            )
        results.append(
            prepare_lpw_instance(
                video_path=video_path,
                annotation_path=annotation_path,
                output_root=output_root,
                participant_id=participant_id,
                video_id=video_path.stem,
                sample_count=sample_count,
                blur_threshold=blur_threshold,
                annotation_tolerance_px=annotation_tolerance_px,
                image_size=image_size,
            )
        )

    _write_lpw_index(output_root / "lpw_transfer_index.csv", results)
    return results


def _collect_valid_lpw_records(
    *,
    video_path: Path,
    annotations: list[LpwAnnotation],
    blur_threshold: float,
    annotation_tolerance_px: float,
    min_radius: int,
    max_radius: int,
) -> tuple[list[LpwFrameRecord], Counter[str], int]:
    annotation_by_frame = {
        annotation.frame_index: annotation for annotation in annotations
    }
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise ValueError(f"Could not open LPW video: {video_path}")

    valid_records: list[LpwFrameRecord] = []
    reject_reasons: Counter[str] = Counter()
    frame_index = 0
    while True:
        ret, frame = video.read()
        if not ret:
            break

        annotation = annotation_by_frame.get(frame_index)
        if annotation is None:
            reject_reasons["missing_lpw_annotation"] += 1
            frame_index += 1
            continue

        detection = detect_pupil(
            frame,
            min_radius=min_radius,
            max_radius=max_radius,
        )
        blur_score = laplacian_variance(frame)
        if detection is None:
            reject_reasons["pupil_detection_failed"] += 1
            frame_index += 1
            continue
        if blur_score < blur_threshold:
            reject_reasons["blur_below_threshold"] += 1
            frame_index += 1
            continue

        annotation_error_px = math.hypot(
            detection.center_x - annotation.x,
            detection.center_y - annotation.y,
        )
        if annotation_error_px > annotation_tolerance_px:
            reject_reasons["annotation_tolerance_exceeded"] += 1
            frame_index += 1
            continue

        valid_records.append(
            LpwFrameRecord(
                frame_index=frame_index,
                detection=detection,
                annotation=annotation,
                blur_score=blur_score,
                annotation_error_px=annotation_error_px,
                brightness=brightness_inside_pupil(frame, detection),
            )
        )
        frame_index += 1

    video.release()
    return valid_records, reject_reasons, frame_index


def _write_selected_frames_tensor(
    *,
    video_path: Path,
    selected_frame_indices: list[int],
    frame_dir: Path,
    image_size: tuple[int, int],
) -> np.ndarray:
    tensors: list[np.ndarray] = []
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise ValueError(f"Could not open LPW video: {video_path}")

    try:
        for output_index, frame_index in enumerate(selected_frame_indices, start=1):
            video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = video.read()
            if not ret:
                raise ValueError(
                    f"Could not read selected LPW frame {frame_index}: {video_path}"
                )
            gray = to_grayscale(frame)
            resized = cv2.resize(gray, image_size, interpolation=cv2.INTER_AREA)
            output_path = frame_dir / f"frame{output_index}.png"
            cv2.imwrite(str(output_path), resized)
            tensors.append((resized.astype(np.float32) / 255.0)[..., np.newaxis])
    finally:
        video.release()

    return np.stack(tensors, axis=0)


def _write_lpw_detection_preview(
    *,
    video_path: Path,
    selected_records: list[LpwFrameRecord],
    output_dir: Path,
    video_path_out: Path,
    fps: int = 5,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path_out.parent.mkdir(parents=True, exist_ok=True)
    preview_paths: list[Path] = []
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise ValueError(f"Could not open LPW video: {video_path}")

    writer: cv2.VideoWriter | None = None
    try:
        for output_index, record in enumerate(selected_records, start=1):
            video.set(cv2.CAP_PROP_POS_FRAMES, record.frame_index)
            ret, frame = video.read()
            if not ret:
                raise ValueError(
                    f"Could not read selected LPW frame {record.frame_index}: {video_path}"
                )
            annotated = draw_detection_overlay(
                frame=frame,
                sample_position=output_index,
                total_samples=len(selected_records),
                center_x=record.detection.center_x,
                center_y=record.detection.center_y,
                radius=record.detection.radius,
                pupil_diameter_px=record.detection.diameter_px,
                brightness=record.brightness,
            )
            output_path = output_dir / f"preview_{output_index:04d}.png"
            cv2.imwrite(str(output_path), annotated)
            preview_paths.append(output_path)

            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(video_path_out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {video_path_out}")
            writer.write(annotated)
    finally:
        video.release()
        if writer is not None:
            writer.release()
    return preview_paths


def _write_lpw_index(path: Path, results: list[LpwTransferResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "instance_id",
        "participant_id",
        "video_id",
        "frame_dir",
        "num_frames",
        "selected_frame_indices",
        "mean_pupil",
        "var_pupil",
        "mean_brightness",
        "var_brightness",
        "lpw_annotation_fields",
        "tensor_shape",
        "quality_status",
        "tensor_path",
        "metadata_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            metadata = result.metadata
            writer.writerow(
                {
                    "instance_id": result.instance_id,
                    "participant_id": metadata["participant_id"],
                    "video_id": metadata["video_id"],
                    "frame_dir": metadata["frame_dir"],
                    "num_frames": metadata["num_frames"],
                    "selected_frame_indices": json.dumps(
                        metadata["selected_frame_indices"]
                    ),
                    "mean_pupil": metadata["mean_pupil"],
                    "var_pupil": metadata["var_pupil"],
                    "mean_brightness": metadata["mean_brightness"],
                    "var_brightness": metadata["var_brightness"],
                    "lpw_annotation_fields": json.dumps(
                        metadata["lpw_annotation_fields"]
                    ),
                    "tensor_shape": json.dumps(metadata["tensor_shape"]),
                    "quality_status": json.dumps(metadata["quality_status"]),
                    "tensor_path": str(result.tensor_path),
                    "metadata_path": str(result.metadata_path),
                }
            )
