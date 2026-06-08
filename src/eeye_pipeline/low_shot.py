from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REFRACTIVE_GROUPS = ("myopia", "emmetropia", "hyperopia")
STRUCTURED_FEATURE_COLUMNS = (
    "distance",
    "mean_pupil",
    "var_pupil",
    "mean_brightness",
    "var_brightness",
)


@dataclass(frozen=True)
class LowShotInstance:
    instance_id: str
    subject_id: str
    group: str
    features: np.ndarray
    target: np.ndarray


@dataclass(frozen=True)
class LowShotSplit:
    support: list[LowShotInstance]
    query: list[LowShotInstance]


@dataclass(frozen=True)
class LowShotReport:
    summary_rows: list[dict[str, Any]]
    trial_rows: list[dict[str, Any]]


def refractive_group(sphere: float) -> str:
    sphere = float(sphere)
    if sphere < -0.50:
        return "myopia"
    if sphere > 0.50:
        return "hyperopia"
    return "emmetropia"


def create_feature_vector(tensor: np.ndarray, row: dict[str, Any] | pd.Series) -> np.ndarray:
    tensor = np.asarray(tensor, dtype=np.float32)
    if tensor.ndim < 2:
        raise ValueError("Tensor must contain at least one image frame")

    frame_axis = tensor.reshape((tensor.shape[0], -1))
    frame_means = frame_axis.mean(axis=1)
    if tensor.shape[0] > 1:
        temporal_diff = float(np.mean(np.abs(np.diff(tensor, axis=0))))
    else:
        temporal_diff = 0.0

    image_features = [
        float(tensor.mean()),
        float(tensor.std()),
        float(frame_means.mean()),
        float(frame_means.var()),
        temporal_diff,
    ]
    structured_features = [
        _row_float(row, column, default=0.0) for column in STRUCTURED_FEATURE_COLUMNS
    ]
    return np.array(image_features + structured_features, dtype=np.float64)


def load_low_shot_instances(
    *,
    dataset_root: Path | str,
    metadata_path: Path | str,
) -> list[LowShotInstance]:
    dataset_root = Path(dataset_root)
    metadata_path = Path(metadata_path)
    metadata = pd.read_csv(metadata_path, dtype={"instance_id": str, "subject_id": str})
    required = {"instance_id", "sphere", "cylinder"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing required columns: {sorted(missing)}")

    instances: list[LowShotInstance] = []
    for _, row in metadata.iterrows():
        instance_id = str(row["instance_id"])
        tensor_path = _find_instance_tensor(dataset_root, instance_id)
        tensor = np.load(tensor_path)
        sphere = float(row["sphere"])
        cylinder = float(row["cylinder"])
        subject_id = (
            str(row["subject_id"])
            if "subject_id" in metadata.columns and not pd.isna(row["subject_id"])
            else instance_id
        )
        instances.append(
            LowShotInstance(
                instance_id=instance_id,
                subject_id=subject_id,
                group=refractive_group(sphere),
                features=create_feature_vector(tensor, row),
                target=np.array([sphere, cylinder], dtype=np.float64),
            )
        )
    return instances


def sample_low_shot_split(
    instances: list[LowShotInstance],
    *,
    k: int,
    seed: int = 0,
    groups: tuple[str, ...] = REFRACTIVE_GROUPS,
) -> LowShotSplit:
    if k < 1:
        raise ValueError("k must be at least 1")
    rng = np.random.default_rng(seed)
    support: list[LowShotInstance] = []

    for group in groups:
        group_instances = [instance for instance in instances if instance.group == group]
        if len(group_instances) < k:
            raise ValueError(
                f"Group {group!r} has {len(group_instances)} instances, fewer than k={k}"
            )
        support.extend(_sample_group_support(group_instances, k=k, rng=rng))

    support_keys = {instance.instance_id for instance in support}
    support_subjects = {instance.subject_id for instance in support}
    query = [
        instance
        for instance in instances
        if instance.instance_id not in support_keys
        and instance.subject_id not in support_subjects
    ]
    if not query:
        raise ValueError("No query instances remain after subject-aware support sampling")
    return LowShotSplit(support=support, query=query)


def run_low_shot_benchmark(
    instances: list[LowShotInstance],
    *,
    k_values: list[int],
    repeats: int = 20,
    seed: int = 0,
    ridge_alpha: float = 1.0,
) -> LowShotReport:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    trial_rows: list[dict[str, Any]] = []
    for k in k_values:
        for repeat in range(repeats):
            split = sample_low_shot_split(
                instances,
                k=int(k),
                seed=seed + repeat + int(k) * 10_000,
            )
            support_x, support_y = _matrix(split.support)
            query_x, query_y = _matrix(split.query)
            scaled_support_x, scaled_query_x = _standardize_pair(support_x, query_x)

            predictions = {
                "ridge": _predict_ridge(
                    scaled_support_x,
                    support_y,
                    scaled_query_x,
                    alpha=ridge_alpha,
                ),
                "nearest_prototype": _predict_nearest_prototype(
                    scaled_support_x,
                    support_y,
                    [instance.group for instance in split.support],
                    scaled_query_x,
                ),
            }
            for method, predicted in predictions.items():
                row = {
                    "k": int(k),
                    "repeat": repeat + 1,
                    "method": method,
                    "support_count": len(split.support),
                    "query_count": len(split.query),
                }
                row.update(_metrics(query_y, predicted))
                trial_rows.append(row)

    return LowShotReport(
        summary_rows=_summarize_trials(trial_rows),
        trial_rows=trial_rows,
    )


def write_low_shot_report(
    report: LowShotReport,
    *,
    output_dir: Path | str,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "low_shot_summary.csv"
    trial_path = output_dir / "low_shot_trials.csv"
    report_path = output_dir / "low_shot_report.json"

    pd.DataFrame(report.summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(report.trial_rows).to_csv(trial_path, index=False)
    payload = {
        "summary": report.summary_rows,
        "trials": report.trial_rows,
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "summary_path": str(summary_path),
        "trial_path": str(trial_path),
        "report_path": str(report_path),
    }


def _row_float(
    row: dict[str, Any] | pd.Series,
    key: str,
    *,
    default: float,
) -> float:
    value = row.get(key, default)
    if pd.isna(value):
        return float(default)
    return float(value)


def _find_instance_tensor(dataset_root: Path, instance_id: str) -> Path:
    candidates = []
    for dirname in (instance_id, f"instance_{instance_id}"):
        instance_dir = dataset_root / dirname
        candidates.extend([instance_dir / "frames.npy", instance_dir / "tensor.npy"])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find frames.npy or tensor.npy for instance {instance_id!r}"
    )


def _sample_group_support(
    instances: list[LowShotInstance],
    *,
    k: int,
    rng: np.random.Generator,
) -> list[LowShotInstance]:
    shuffled = list(instances)
    rng.shuffle(shuffled)
    selected: list[LowShotInstance] = []
    selected_subjects: set[str] = set()
    for instance in shuffled:
        if instance.subject_id in selected_subjects:
            continue
        selected.append(instance)
        selected_subjects.add(instance.subject_id)
        if len(selected) == k:
            return selected

    for instance in shuffled:
        if instance in selected:
            continue
        selected.append(instance)
        if len(selected) == k:
            return selected
    return selected


def _matrix(instances: list[LowShotInstance]) -> tuple[np.ndarray, np.ndarray]:
    features = np.stack([instance.features for instance in instances], axis=0)
    targets = np.stack([instance.target for instance in instances], axis=0)
    return features, targets


def _standardize_pair(
    support_x: np.ndarray,
    query_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = support_x.mean(axis=0)
    std = support_x.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (support_x - mean) / std, (query_x - mean) / std


def _predict_ridge(
    support_x: np.ndarray,
    support_y: np.ndarray,
    query_x: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    x_aug = np.column_stack([np.ones(support_x.shape[0]), support_x])
    query_aug = np.column_stack([np.ones(query_x.shape[0]), query_x])
    penalty = np.eye(x_aug.shape[1], dtype=np.float64) * float(alpha)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.pinv(x_aug.T @ x_aug + penalty) @ x_aug.T @ support_y
    return query_aug @ coefficients


def _predict_nearest_prototype(
    support_x: np.ndarray,
    support_y: np.ndarray,
    support_groups: list[str],
    query_x: np.ndarray,
) -> np.ndarray:
    prototypes: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for group in REFRACTIVE_GROUPS:
        indices = [index for index, item in enumerate(support_groups) if item == group]
        if not indices:
            continue
        prototypes.append(support_x[indices].mean(axis=0))
        targets.append(support_y[indices].mean(axis=0))

    prototype_x = np.stack(prototypes, axis=0)
    prototype_y = np.stack(targets, axis=0)
    distances = np.linalg.norm(query_x[:, np.newaxis, :] - prototype_x[np.newaxis, :, :], axis=2)
    nearest = np.argmin(distances, axis=1)
    return prototype_y[nearest]


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    errors = np.abs(predicted - actual)
    sphere_error = errors[:, 0]
    cylinder_error = errors[:, 1]
    within_sphere = sphere_error <= 0.50
    within_cylinder = cylinder_error <= 0.50
    return {
        "sphere_mae": float(sphere_error.mean()),
        "cylinder_mae": float(cylinder_error.mean()),
        "overall_mae": float(errors.mean()),
        "sphere_pm_0_50_accuracy": float(within_sphere.mean()),
        "cylinder_pm_0_50_accuracy": float(within_cylinder.mean()),
        "both_pm_0_50_accuracy": float((within_sphere & within_cylinder).mean()),
        "sphere_pearson_r": _pearson_or_none(actual[:, 0], predicted[:, 0]),
        "cylinder_pearson_r": _pearson_or_none(actual[:, 1], predicted[:, 1]),
    }


def _pearson_or_none(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    if actual.shape[0] < 2:
        return None
    if float(np.std(actual)) == 0.0 or float(np.std(predicted)) == 0.0:
        return None
    return float(np.corrcoef(actual, predicted)[0, 1])


def _summarize_trials(trial_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not trial_rows:
        return []
    frame = pd.DataFrame(trial_rows)
    metric_columns = [
        "support_count",
        "query_count",
        "sphere_mae",
        "cylinder_mae",
        "overall_mae",
        "sphere_pm_0_50_accuracy",
        "cylinder_pm_0_50_accuracy",
        "both_pm_0_50_accuracy",
        "sphere_pearson_r",
        "cylinder_pearson_r",
    ]
    rows: list[dict[str, Any]] = []
    for (k, method), group in frame.groupby(["k", "method"], sort=True):
        summary: dict[str, Any] = {
            "k": int(k),
            "method": str(method),
            "repeat_count": int(len(group)),
        }
        for column in metric_columns:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            summary[f"{column}_mean"] = (
                None if values.empty else float(values.mean())
            )
            summary[f"{column}_std"] = (
                None if len(values) < 2 else float(values.std(ddof=0))
            )
        rows.append(summary)
    return rows
