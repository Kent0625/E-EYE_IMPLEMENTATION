from __future__ import annotations

import numpy as np


def uniform_sample_indices(total_count: int, sample_count: int = 10) -> list[int]:
    if total_count <= 0:
        raise ValueError("total_count must be greater than zero")
    if sample_count <= 0:
        raise ValueError("sample_count must be greater than zero")
    return [
        int(index)
        for index in np.linspace(0, total_count - 1, sample_count, dtype=int)
    ]
