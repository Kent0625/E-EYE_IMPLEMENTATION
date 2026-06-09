"""Metadata schema contracts for E-Eye data stages."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd


LPW_TRANSFER_REQUIRED_COLUMNS = (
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
)
LPW_TRANSFER_FORBIDDEN_COLUMNS = (
    "sphere",
    "cylinder",
    "axis",
    "distance_cm",
    "autorefractor_label",
)
SUPERVISED_EEYE_REQUIRED_COLUMNS = (
    "instance_id",
    "subject_id",
    "eye_side",
    "sphere",
    "cylinder",
    "distance_cm",
    "mean_pupil",
    "var_pupil",
    "mean_brightness",
    "var_brightness",
)
LOW_SHOT_REQUIRED_COLUMNS = (
    "instance_id",
    "subject_id",
    "sphere",
    "cylinder",
)
MODEL_TRAINING_REQUIRED_COLUMNS = (
    "instance_id",
    "subject_id",
    "eye_side",
    "sphere",
    "cylinder",
    "tensor_path",
    "mean_pupil",
    "var_pupil",
    "mean_brightness",
    "var_brightness",
    "distance_cm",
)
VALID_EYE_SIDES = ("left", "right")


def validate_lpw_transfer_metadata(metadata: Any) -> None:
    columns = _columns(metadata)
    _require_columns(columns, LPW_TRANSFER_REQUIRED_COLUMNS, "LPW transfer metadata")
    forbidden = sorted(set(columns) & set(LPW_TRANSFER_FORBIDDEN_COLUMNS))
    if forbidden:
        raise ValueError(
            "LPW transfer metadata must not include refractive-error columns: "
            f"{forbidden}"
        )


def validate_supervised_eeye_metadata(metadata: Any) -> None:
    columns = _columns(metadata)
    _require_columns(
        columns,
        SUPERVISED_EEYE_REQUIRED_COLUMNS,
        "supervised E-Eye metadata",
    )
    _validate_eye_side_values(metadata)


def validate_low_shot_metadata(metadata: Any) -> None:
    columns = _columns(metadata)
    _require_columns(columns, LOW_SHOT_REQUIRED_COLUMNS, "low-shot metadata")


def validate_model_training_metadata(metadata: Any) -> None:
    columns = _columns(metadata)
    _require_columns(
        columns,
        MODEL_TRAINING_REQUIRED_COLUMNS,
        "model-training metadata",
    )
    _validate_eye_side_values(metadata)


def _columns(metadata: Any) -> set[str]:
    if hasattr(metadata, "columns"):
        return {str(column) for column in metadata.columns}
    if isinstance(metadata, Mapping):
        return {str(column) for column in metadata.keys()}
    if isinstance(metadata, Iterable) and not isinstance(metadata, (str, bytes)):
        rows = list(metadata)
        if not rows:
            return set()
        if not isinstance(rows[0], Mapping):
            raise TypeError("metadata iterable must contain mapping rows")
        return {str(column) for column in rows[0].keys()}
    raise TypeError("metadata must be a mapping, iterable of mappings, or DataFrame")


def _require_columns(
    columns: set[str],
    required_columns: tuple[str, ...],
    schema_name: str,
) -> None:
    missing = sorted(set(required_columns) - columns)
    if missing:
        raise ValueError(f"{schema_name} is missing required columns: {missing}")


def _validate_eye_side_values(metadata: Any) -> None:
    rows = _rows(metadata)
    for row in rows:
        value = str(row.get("eye_side", "")).lower()
        if value not in VALID_EYE_SIDES:
            raise ValueError(
                "eye_side must be one of "
                f"{list(VALID_EYE_SIDES)}; got {row.get('eye_side')!r}"
            )


def _rows(metadata: Any) -> list[Mapping[str, Any]]:
    if isinstance(metadata, pd.DataFrame):
        return metadata.to_dict(orient="records")
    if isinstance(metadata, Mapping):
        return [metadata]
    if isinstance(metadata, Iterable) and not isinstance(metadata, (str, bytes)):
        rows = list(metadata)
        if not rows:
            return []
        if not all(isinstance(row, Mapping) for row in rows):
            raise TypeError("metadata iterable must contain mapping rows")
        return rows
    raise TypeError("metadata must be a mapping, iterable of mappings, or DataFrame")
