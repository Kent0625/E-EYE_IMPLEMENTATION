from __future__ import annotations

import csv
from pathlib import Path

from eeye_pipeline.features import StructuredFeatures
from eeye_pipeline.schema import validate_supervised_eeye_metadata


METADATA_COLUMNS = [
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
]


def append_metadata_row(
    metadata_path: Path | str,
    *,
    instance_id: str,
    subject_id: str,
    eye_side: str,
    sphere: float,
    cylinder: float,
    features: StructuredFeatures,
) -> Path:
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = metadata_path.exists()

    row = {
        "instance_id": str(instance_id),
        "subject_id": str(subject_id),
        "eye_side": str(eye_side).lower(),
        "sphere": float(sphere),
        "cylinder": float(cylinder),
        **features.as_metadata_row(),
    }
    validate_supervised_eeye_metadata(row)

    with metadata_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return metadata_path
