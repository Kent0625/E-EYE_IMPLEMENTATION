from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2

from eeye_pipeline.dataset import create_cnn_instance
from eeye_pipeline.detection import PupilDetection, detect_pupil
from eeye_pipeline.features import (
    FrameFeature,
    StructuredFeatures,
    aggregate_features,
    brightness_inside_pupil,
    load_mean_distance,
)
from eeye_pipeline.frames import extract_frames
from eeye_pipeline.metadata import append_metadata_row
from eeye_pipeline.quality import laplacian_variance
from eeye_pipeline.sampling import uniform_sample_indices


@dataclass(frozen=True)
class ProcessSessionResult:
    selected_frame_paths: list[Path]
    features: StructuredFeatures
    metadata_path: Path
    instance_dir: Path
    quality_manifest_path: Path
    selected_manifest_path: Path


def instance_dir_name(instance_id: str) -> str:
    instance_id = str(instance_id)
    if instance_id.startswith("instance_"):
        return instance_id
    return f"instance_{instance_id}"


def filter_frames(
    frame_paths: list[Path],
    *,
    output_dir: Path | str,
    manifest_path: Path | str,
    blur_threshold: float = 100.0,
) -> list[dict[str, object]]:
    output_dir = Path(output_dir)
    manifest_path = Path(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    for frame_index, frame_path in enumerate(frame_paths):
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            records.append(
                {
                    "frame_index": frame_index,
                    "frame_path": str(frame_path),
                    "valid_frame_path": "",
                    "valid": False,
                    "reject_reason": "frame_read_failed",
                    "blur_score": 0.0,
                    "center_x": "",
                    "center_y": "",
                    "radius": "",
                    "pupil_diameter_px": "",
                }
            )
            continue

        detection = detect_pupil(frame)
        blur_score = laplacian_variance(frame)
        reject_reason = ""
        valid = True
        if detection is None:
            reject_reason = "pupil_detection_failed"
            valid = False
        elif blur_score < blur_threshold:
            reject_reason = "blur_below_threshold"
            valid = False

        valid_frame_path = ""
        if valid and detection is not None:
            valid_path = output_dir / frame_path.name
            cv2.imwrite(str(valid_path), frame)
            valid_frame_path = str(valid_path)

        records.append(
            {
                "frame_index": frame_index,
                "frame_path": str(frame_path),
                "valid_frame_path": valid_frame_path,
                "valid": valid,
                "reject_reason": reject_reason,
                "blur_score": blur_score,
                "center_x": detection.center_x if detection else "",
                "center_y": detection.center_y if detection else "",
                "radius": detection.radius if detection else "",
                "pupil_diameter_px": detection.diameter_px if detection else "",
            }
        )

    _write_records(manifest_path, records)
    return records


def process_session(
    *,
    session_dir: Path | str,
    output_root: Path | str,
    instance_id: str,
    subject_id: str,
    eye_side: str,
    sphere: float,
    cylinder: float,
    sample_count: int = 10,
    blur_threshold: float = 100.0,
    image_size: tuple[int, int] = (224, 224),
) -> ProcessSessionResult:
    session_dir = Path(session_dir)
    output_root = Path(output_root)
    video_path = session_dir / "video.mp4"
    distance_path = session_dir / "distance.csv"

    frame_paths = extract_frames(video_path, session_dir / "frames")
    quality_manifest_path = session_dir / "quality_manifest.csv"
    quality_records = filter_frames(
        frame_paths,
        output_dir=session_dir / "valid_frames",
        manifest_path=quality_manifest_path,
        blur_threshold=blur_threshold,
    )
    valid_records = [record for record in quality_records if record["valid"]]
    if not valid_records:
        raise ValueError("No valid frames survived quality filtering")

    selected_indices = uniform_sample_indices(
        total_count=len(valid_records),
        sample_count=sample_count,
    )
    selected_records = [valid_records[index] for index in selected_indices]
    selected_frame_paths = [
        Path(str(record["valid_frame_path"])) for record in selected_records
    ]

    frame_features: list[FrameFeature] = []
    selected_manifest_records: list[dict[str, object]] = []
    for sample_position, (valid_index, record) in enumerate(
        zip(selected_indices, selected_records),
        start=1,
    ):
        detection = PupilDetection(
            center_x=int(record["center_x"]),
            center_y=int(record["center_y"]),
            radius=int(record["radius"]),
        )
        frame_path = Path(str(record["valid_frame_path"]))
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read selected frame: {frame_path}")

        brightness = brightness_inside_pupil(frame, detection)
        frame_features.append(
            FrameFeature(
                frame_path=frame_path,
                detection=detection,
                brightness=brightness,
            )
        )
        selected_manifest_records.append(
            {
                "sample_position": sample_position,
                "valid_index": valid_index,
                "source_frame_path": record["frame_path"],
                "selected_frame_path": str(frame_path),
                "center_x": detection.center_x,
                "center_y": detection.center_y,
                "radius": detection.radius,
                "pupil_diameter_px": detection.diameter_px,
                "brightness": brightness,
            }
        )

    selected_manifest_path = session_dir / "selected_frames.csv"
    _write_records(selected_manifest_path, selected_manifest_records)

    distance_cm = load_mean_distance(distance_path)
    features = aggregate_features(frame_features, distance_cm=distance_cm)
    instance_dir = create_cnn_instance(
        frame_paths=selected_frame_paths,
        instance_dir=output_root / instance_dir_name(instance_id),
        image_size=image_size,
    )
    metadata_path = append_metadata_row(
        output_root / "metadata.csv",
        instance_id=instance_id,
        subject_id=subject_id,
        eye_side=eye_side,
        sphere=sphere,
        cylinder=cylinder,
        features=features,
    )

    return ProcessSessionResult(
        selected_frame_paths=selected_frame_paths,
        features=features,
        metadata_path=metadata_path,
        instance_dir=instance_dir,
        quality_manifest_path=quality_manifest_path,
        selected_manifest_path=selected_manifest_path,
    )


def _write_records(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys()) if records else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not fieldnames:
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
