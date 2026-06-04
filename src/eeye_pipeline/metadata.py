from __future__ import annotations

import csv
from pathlib import Path

from eeye_pipeline.features import StructuredFeatures


METADATA_COLUMNS = [
    "instance_id",
    "sphere",
    "cylinder",
    "distance",
    "mean_pupil",
    "var_pupil",
    "mean_brightness",
    "var_brightness",
]


def append_metadata_row(
    metadata_path: Path | str,
    *,
    instance_id: str,
    sphere: float,
    cylinder: float,
    features: StructuredFeatures,
) -> Path:
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = metadata_path.exists()

    row = {
        "instance_id": str(instance_id),
        "sphere": float(sphere),
        "cylinder": float(cylinder),
        **features.as_metadata_row(),
    }

    with metadata_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return metadata_path
