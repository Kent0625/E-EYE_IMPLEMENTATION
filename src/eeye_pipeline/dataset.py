from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def create_cnn_instance(
    *,
    frame_paths: list[Path],
    instance_dir: Path | str,
    image_size: tuple[int, int] = (224, 224),
) -> Path:
    if not frame_paths:
        raise ValueError("At least one frame path is required")

    instance_dir = Path(instance_dir)
    instance_dir.mkdir(parents=True, exist_ok=True)

    tensors: list[np.ndarray] = []
    for index, frame_path in enumerate(frame_paths, start=1):
        gray = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read frame: {frame_path}")

        resized = cv2.resize(gray, image_size, interpolation=cv2.INTER_AREA)
        output_path = instance_dir / f"frame{index}.png"
        cv2.imwrite(str(output_path), resized)
        tensors.append((resized.astype(np.float32) / 255.0)[..., np.newaxis])

    np.save(instance_dir / "frames.npy", np.stack(tensors, axis=0))
    return instance_dir
