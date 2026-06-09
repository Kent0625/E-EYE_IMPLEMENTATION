import pandas as pd
import pytest


def test_supervised_eeye_metadata_accepts_required_columns():
    from eeye_pipeline.schema import validate_supervised_eeye_metadata

    metadata = pd.DataFrame(
        [
            {
                "instance_id": "001",
                "subject_id": "S001",
                "eye_side": "right",
                "sphere": -2.50,
                "cylinder": -0.75,
                "distance_cm": 12.1,
                "mean_pupil": 68.0,
                "var_pupil": 3.0,
                "mean_brightness": 82.5,
                "var_brightness": 7.2,
            }
        ]
    )

    validate_supervised_eeye_metadata(metadata)


def test_lpw_transfer_metadata_rejects_refractive_labels():
    from eeye_pipeline.schema import validate_lpw_transfer_metadata

    metadata = pd.DataFrame(
        [
            {
                "participant_id": "1",
                "video_id": "1",
                "instance_id": "lpw_1_1",
                "frame_dir": "frames",
                "num_frames": 10,
                "selected_frame_indices": "[0, 1]",
                "mean_pupil": 66.0,
                "var_pupil": 2.0,
                "mean_brightness": 90.0,
                "var_brightness": 4.0,
                "lpw_annotation_fields": "{}",
                "tensor_shape": "(10, 224, 224, 1)",
                "quality_status": "ok",
                "sphere": -1.00,
                "cylinder": -0.50,
            }
        ]
    )

    with pytest.raises(ValueError, match="must not include"):
        validate_lpw_transfer_metadata(metadata)


def test_low_shot_metadata_requires_subject_id():
    from eeye_pipeline.schema import validate_low_shot_metadata

    metadata = pd.DataFrame(
        [
            {
                "instance_id": "001",
                "sphere": -1.00,
                "cylinder": -0.50,
            }
        ]
    )

    with pytest.raises(ValueError, match="subject_id"):
        validate_low_shot_metadata(metadata)


def test_model_training_metadata_requires_tensor_path_and_mlp_features():
    from eeye_pipeline.schema import validate_model_training_metadata

    metadata = pd.DataFrame(
        [
            {
                "instance_id": "001",
                "subject_id": "S001",
                "eye_side": "left",
                "sphere": -1.00,
                "cylinder": -0.50,
                "tensor_path": "instance_001/frames.npy",
                "mean_pupil": 68.0,
                "var_pupil": 3.0,
                "mean_brightness": 82.5,
                "var_brightness": 7.2,
                "distance_cm": 12.1,
            }
        ]
    )

    validate_model_training_metadata(metadata)

    missing_tensor = metadata.drop(columns=["tensor_path"])
    with pytest.raises(ValueError, match="tensor_path"):
        validate_model_training_metadata(missing_tensor)
