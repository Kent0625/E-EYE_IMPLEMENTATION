import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tests.test_dataset_pipeline import synthetic_pupil_frame, write_test_video


PROHIBITED_METADATA_FIELDS = {
    "sphere",
    "cylinder",
    "axis",
    "distance_cm",
    "autorefractor_label",
}


def write_lpw_fixture(participant_dir: Path, video_id: str, frame_count: int = 12):
    participant_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = []
    frames = []
    annotation_lines = []
    for index in range(frame_count):
        center = (150 + (index % 3), 112 + (index % 2))
        frame = synthetic_pupil_frame(center=center, radius=35)
        frames.append(frame)
        frame_paths.append(center)
        annotation_lines.append(f"{center[0]:.2f} {center[1]:.2f}")

    video_path = participant_dir / f"{video_id}.avi"
    write_test_video(video_path, frames)
    annotation_path = participant_dir / f"{video_id}.txt"
    annotation_path.write_text("\n".join(annotation_lines), encoding="utf-8")
    return video_path, annotation_path, frame_paths


def test_read_lpw_annotations_parses_frame_centers(tmp_path):
    from eeye_pipeline.lpw_transfer import read_lpw_annotations

    annotation_path = tmp_path / "1.txt"
    annotation_path.write_text("334.00 305.00\n333.80 304.60\n", encoding="utf-8")

    annotations = read_lpw_annotations(annotation_path)

    assert len(annotations) == 2
    assert annotations[0].frame_index == 0
    assert annotations[0].x == 334.0
    assert annotations[0].y == 305.0
    assert annotations[1].frame_index == 1


def test_prepare_lpw_instance_creates_unlabeled_transfer_outputs(tmp_path):
    from eeye_pipeline.lpw_transfer import prepare_lpw_instance

    video_path, annotation_path, _ = write_lpw_fixture(tmp_path / "1", "1")

    result = prepare_lpw_instance(
        video_path=video_path,
        annotation_path=annotation_path,
        output_root=tmp_path / "processed",
        participant_id="1",
        video_id="1",
        sample_count=10,
        blur_threshold=1.0,
        annotation_tolerance_px=20.0,
    )

    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    tensor = np.load(result.tensor_path)
    frame_files = sorted((result.instance_dir / "frames").glob("frame*.png"))
    preview_files = sorted((result.instance_dir / "preview_frames").glob("preview*.png"))

    assert result.instance_dir.name == "instance_lpw_1_1"
    assert result.tensor_path.name == "tensor.npy"
    assert tensor.shape == (10, 224, 224, 1)
    assert metadata["tensor_shape"] == [10, 224, 224, 1]
    assert metadata["participant_id"] == "1"
    assert metadata["video_id"] == "1"
    assert metadata["num_frames"] == 10
    assert len(metadata["selected_frame_indices"]) == 10
    assert len(frame_files) == 10
    assert cv2.imread(str(frame_files[0]), cv2.IMREAD_GRAYSCALE).shape == (224, 224)
    assert metadata["quality_status"]["status"] == "ok"
    assert metadata["quality_status"]["valid_frame_count"] >= 10
    assert "selected_annotations" in metadata["lpw_annotation_fields"]
    assert not (PROHIBITED_METADATA_FIELDS & metadata.keys())
    assert len(preview_files) == 10
    assert (result.instance_dir / "detection_preview.mp4").exists()
    assert (result.instance_dir / "detection_preview.mp4").stat().st_size > 0


def test_prepare_lpw_participant_writes_index_without_refraction_fields(tmp_path):
    from eeye_pipeline.lpw_transfer import prepare_lpw_participant

    participant_dir = tmp_path / "LPW" / "1"
    write_lpw_fixture(participant_dir, "1")
    write_lpw_fixture(participant_dir, "2")

    results = prepare_lpw_participant(
        participant_dir=participant_dir,
        output_root=tmp_path / "processed",
        sample_count=10,
        blur_threshold=1.0,
        annotation_tolerance_px=20.0,
    )

    index = pd.read_csv(tmp_path / "processed" / "lpw_transfer_index.csv")

    assert [result.instance_dir.name for result in results] == [
        "instance_lpw_1_1",
        "instance_lpw_1_2",
    ]
    assert list(index["instance_id"]) == ["instance_lpw_1_1", "instance_lpw_1_2"]
    assert set(index.columns).isdisjoint(PROHIBITED_METADATA_FIELDS)
    assert (tmp_path / "processed" / "instance_lpw_1_1" / "metadata.json").exists()
    assert (tmp_path / "processed" / "instance_lpw_1_2" / "tensor.npy").exists()
    assert (
        tmp_path / "processed" / "instance_lpw_1_1" / "detection_preview.mp4"
    ).exists()


def test_prepare_lpw_transfer_cli_processes_participant_folder(tmp_path):
    participant_dir = tmp_path / "LPW" / "1"
    write_lpw_fixture(participant_dir, "1")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "eeye_pipeline.cli",
            "prepare-lpw-transfer",
            "--participant-dir",
            str(participant_dir),
            "--output-root",
            str(tmp_path / "processed"),
            "--blur-threshold",
            "1.0",
            "--annotation-tolerance-px",
            "20.0",
        ],
        cwd=Path.cwd(),
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    payload = json.loads(completed.stdout)

    assert payload["instance_count"] == 1
    assert payload["index_path"].endswith("lpw_transfer_index.csv")
    assert (tmp_path / "processed" / "instance_lpw_1_1" / "tensor.npy").exists()
