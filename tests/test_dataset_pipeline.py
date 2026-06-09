import csv
import importlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest


def get_attr(module_name, attr_name):
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def synthetic_pupil_frame(
    width=320,
    height=240,
    center=(160, 120),
    radius=38,
    background=185,
    pupil=35,
    outline=True,
):
    frame = np.full((height, width, 3), background, dtype=np.uint8)
    cv2.circle(frame, center, radius, (pupil, pupil, pupil), -1, lineType=cv2.LINE_AA)
    if outline:
        cv2.circle(frame, center, radius, (225, 225, 225), 2, lineType=cv2.LINE_AA)
    return frame


def write_test_video(path: Path, frames):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_uniform_sample_indices_returns_ten_evenly_spaced_indices():
    uniform_sample_indices = get_attr(
        "eeye_pipeline.sampling", "uniform_sample_indices"
    )

    indices = uniform_sample_indices(total_count=120, sample_count=10)

    assert indices == [0, 13, 26, 39, 52, 66, 79, 92, 105, 119]


def test_uniform_sample_indices_repeats_when_valid_frames_are_fewer_than_t():
    uniform_sample_indices = get_attr(
        "eeye_pipeline.sampling", "uniform_sample_indices"
    )

    indices = uniform_sample_indices(total_count=3, sample_count=10)

    assert len(indices) == 10
    assert indices[0] == 0
    assert indices[-1] == 2
    assert set(indices) == {0, 1, 2}


def test_detect_pupil_finds_synthetic_dark_circle():
    detect_pupil = get_attr("eeye_pipeline.detection", "detect_pupil")
    frame = synthetic_pupil_frame(center=(150, 112), radius=36)

    detection = detect_pupil(frame, min_radius=20, max_radius=55)

    assert detection is not None
    assert abs(detection.center_x - 150) <= 4
    assert abs(detection.center_y - 112) <= 4
    assert abs(detection.radius - 36) <= 5
    assert detection.diameter_px == detection.radius * 2


def test_laplacian_variance_separates_sharp_and_blurred_frames():
    laplacian_variance = get_attr("eeye_pipeline.quality", "laplacian_variance")
    sharp = synthetic_pupil_frame()
    blurred = cv2.GaussianBlur(sharp, (31, 31), 0)

    assert laplacian_variance(sharp) > laplacian_variance(blurred)


def test_brightness_inside_pupil_uses_circle_mask():
    PupilDetection = get_attr("eeye_pipeline.detection", "PupilDetection")
    brightness_inside_pupil = get_attr(
        "eeye_pipeline.features", "brightness_inside_pupil"
    )
    frame = synthetic_pupil_frame(center=(120, 90), radius=30, pupil=42, outline=False)
    detection = PupilDetection(center_x=120, center_y=90, radius=30)

    brightness = brightness_inside_pupil(frame, detection)

    assert 40 <= brightness <= 48


def test_aggregate_features_uses_pupil_diameter_brightness_and_distance():
    PupilDetection = get_attr("eeye_pipeline.detection", "PupilDetection")
    FrameFeature = get_attr("eeye_pipeline.features", "FrameFeature")
    aggregate_features = get_attr("eeye_pipeline.features", "aggregate_features")
    first = FrameFeature(
        frame_path=Path("frame1.png"),
        detection=PupilDetection(center_x=10, center_y=10, radius=10),
        brightness=100.0,
    )
    second = FrameFeature(
        frame_path=Path("frame2.png"),
        detection=PupilDetection(center_x=10, center_y=10, radius=12),
        brightness=110.0,
    )

    features = aggregate_features([first, second], distance_cm=12.3)

    assert features.mean_pupil == 22.0
    assert features.var_pupil == 4.0
    assert features.mean_brightness == 105.0
    assert features.var_brightness == 25.0
    assert features.distance == 12.3
    assert features.as_vector() == [22.0, 4.0, 105.0, 25.0, 12.3]


def test_create_cnn_instance_outputs_resized_frames_and_normalized_tensor(tmp_path):
    create_cnn_instance = get_attr("eeye_pipeline.dataset", "create_cnn_instance")
    frame_paths = []
    for index in range(10):
        frame = synthetic_pupil_frame(center=(150 + index, 112), radius=35)
        frame_path = tmp_path / f"source_{index}.png"
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(frame_path)

    instance_dir = create_cnn_instance(
        frame_paths=frame_paths,
        instance_dir=tmp_path / "instance_001",
        image_size=(224, 224),
    )

    exported = [instance_dir / f"frame{i}.png" for i in range(1, 11)]
    tensor = np.load(instance_dir / "frames.npy")
    assert [path.name for path in exported] == [f"frame{i}.png" for i in range(1, 11)]
    assert cv2.imread(str(exported[0]), cv2.IMREAD_GRAYSCALE).shape == (224, 224)
    assert tensor.shape == (10, 224, 224, 1)
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0


def test_process_session_creates_phase_2_to_8_outputs(tmp_path):
    process_session = get_attr("eeye_pipeline.pipeline", "process_session")
    session_dir = tmp_path / "session_001"
    session_dir.mkdir()
    frames = [
        synthetic_pupil_frame(center=(150 + (i % 4), 112), radius=34 + (i % 3))
        for i in range(14)
    ]
    write_test_video(session_dir / "video.mp4", frames)
    with (session_dir / "distance.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "distance_cm"])
        for index in range(14):
            writer.writerow([index / 10, 12.0 + (index % 2) * 0.2])

    result = process_session(
        session_dir=session_dir,
        output_root=tmp_path / "dataset",
        instance_id="001",
        subject_id="S001",
        eye_side="right",
        sphere=-2.50,
        cylinder=-0.75,
        sample_count=10,
        blur_threshold=1.0,
    )

    metadata = pd.read_csv(
        tmp_path / "dataset" / "metadata.csv",
        dtype={"instance_id": str},
    )
    assert len(result.selected_frame_paths) == 10
    assert (session_dir / "frames" / "frame_0000.png").exists()
    assert (session_dir / "valid_frames").exists()
    assert (session_dir / "quality_manifest.csv").exists()
    assert (session_dir / "selected_frames.csv").exists()
    assert (tmp_path / "dataset" / "instance_001" / "frames.npy").exists()
    assert metadata.loc[0, "instance_id"] == "001"
    assert metadata.loc[0, "subject_id"] == "S001"
    assert metadata.loc[0, "eye_side"] == "right"
    assert metadata.loc[0, "sphere"] == -2.50
    assert metadata.loc[0, "cylinder"] == -0.75
    assert metadata.loc[0, "distance_cm"] == pytest.approx(12.1)
    assert "distance" not in metadata.columns
    assert metadata.loc[0, "mean_pupil"] > 0
    assert metadata.loc[0, "mean_brightness"] > 0
