import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def make_tensor(value: float) -> np.ndarray:
    first = np.full((4, 8, 8, 1), value, dtype=np.float32)
    ramp = np.linspace(0.0, 0.03, num=4, dtype=np.float32).reshape(4, 1, 1, 1)
    return first + ramp


def write_low_shot_fixture(root: Path) -> Path:
    rows = []
    cases = [
        ("m_a_l", "m_a", -2.00, -0.50, 0.15),
        ("m_a_r", "m_a", -1.80, -0.40, 0.17),
        ("m_b_l", "m_b", -1.70, -0.25, 0.19),
        ("e_a_l", "e_a", 0.00, 0.00, 0.45),
        ("e_a_r", "e_a", 0.10, -0.10, 0.47),
        ("e_b_l", "e_b", 0.20, -0.05, 0.49),
        ("h_a_l", "h_a", 1.25, -0.25, 0.75),
        ("h_a_r", "h_a", 1.40, -0.30, 0.77),
        ("h_b_l", "h_b", 1.60, -0.20, 0.79),
    ]
    for instance_id, subject_id, sphere, cylinder, tensor_value in cases:
        instance_dir = root / f"instance_{instance_id}"
        instance_dir.mkdir(parents=True, exist_ok=True)
        np.save(instance_dir / "frames.npy", make_tensor(tensor_value))
        rows.append(
            {
                "instance_id": instance_id,
                "subject_id": subject_id,
                "sphere": sphere,
                "cylinder": cylinder,
                "distance_cm": 12.0,
                "mean_pupil": 70.0 + tensor_value,
                "var_pupil": 3.0,
                "mean_brightness": 100.0 * tensor_value,
                "var_brightness": 2.0,
            }
        )
    metadata_path = root / "metadata.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    return metadata_path


def test_refractive_group_uses_screening_thresholds():
    from eeye_pipeline.low_shot import refractive_group

    assert refractive_group(-0.75) == "myopia"
    assert refractive_group(-0.50) == "emmetropia"
    assert refractive_group(0.50) == "emmetropia"
    assert refractive_group(0.75) == "hyperopia"


def test_create_feature_vector_combines_sequence_and_structured_values():
    from eeye_pipeline.low_shot import create_feature_vector

    tensor = np.array(
        [
            [[[0.10]], [[0.20]]],
            [[[0.30]], [[0.50]]],
        ],
        dtype=np.float32,
    )
    row = {
        "distance_cm": 12.5,
        "distance": 99.0,
        "mean_pupil": 70.0,
        "var_pupil": 4.0,
        "mean_brightness": 33.0,
        "var_brightness": 2.0,
    }

    features = create_feature_vector(tensor, row)

    assert features.shape == (10,)
    assert features[0] == pytest.approx(float(tensor.mean()))
    assert features[1] == pytest.approx(float(tensor.std()))
    assert features[2] == pytest.approx(float(np.mean([0.15, 0.40])))
    assert features[3] == pytest.approx(float(np.var([0.15, 0.40])))
    assert features[4] == pytest.approx(float(np.mean(np.abs(tensor[1] - tensor[0]))))
    assert features[5:].tolist() == [12.5, 70.0, 4.0, 33.0, 2.0]


def test_create_feature_vector_keeps_legacy_distance_fallback():
    from eeye_pipeline.low_shot import create_feature_vector

    tensor = make_tensor(0.2)
    row = {
        "distance": 11.5,
        "mean_pupil": 70.0,
        "var_pupil": 4.0,
        "mean_brightness": 33.0,
        "var_brightness": 2.0,
    }

    features = create_feature_vector(tensor, row)

    assert features[5] == 11.5


def test_load_low_shot_instances_reads_metadata_and_tensors(tmp_path):
    from eeye_pipeline.low_shot import load_low_shot_instances

    metadata_path = write_low_shot_fixture(tmp_path)

    instances = load_low_shot_instances(
        dataset_root=tmp_path,
        metadata_path=metadata_path,
    )

    assert len(instances) == 9
    assert instances[0].instance_id == "m_a_l"
    assert instances[0].subject_id == "m_a"
    assert instances[0].target.tolist() == [-2.0, -0.5]
    assert instances[0].features.shape == (10,)


def test_load_low_shot_instances_requires_subject_id(tmp_path):
    from eeye_pipeline.low_shot import load_low_shot_instances

    metadata_path = write_low_shot_fixture(tmp_path)
    metadata = pd.read_csv(metadata_path)
    metadata = metadata.drop(columns=["subject_id"])
    metadata.to_csv(metadata_path, index=False)

    with pytest.raises(ValueError, match="subject_id"):
        load_low_shot_instances(
            dataset_root=tmp_path,
            metadata_path=metadata_path,
        )


def test_sample_low_shot_split_is_balanced_and_subject_aware(tmp_path):
    from eeye_pipeline.low_shot import load_low_shot_instances, sample_low_shot_split

    instances = load_low_shot_instances(
        dataset_root=tmp_path,
        metadata_path=write_low_shot_fixture(tmp_path),
    )

    split = sample_low_shot_split(instances, k=1, seed=4)

    assert len(split.support) == 3
    assert {instance.group for instance in split.support} == {
        "myopia",
        "emmetropia",
        "hyperopia",
    }
    support_subjects = {instance.subject_id for instance in split.support}
    query_subjects = {instance.subject_id for instance in split.query}
    assert support_subjects.isdisjoint(query_subjects)
    assert len(split.query) > 0


def test_run_low_shot_benchmark_reports_ridge_and_prototype_metrics(tmp_path):
    from eeye_pipeline.low_shot import load_low_shot_instances, run_low_shot_benchmark

    instances = load_low_shot_instances(
        dataset_root=tmp_path,
        metadata_path=write_low_shot_fixture(tmp_path),
    )

    report = run_low_shot_benchmark(
        instances,
        k_values=[1],
        repeats=3,
        seed=3,
        ridge_alpha=0.1,
    )

    methods = {(row["k"], row["method"]) for row in report.summary_rows}
    assert methods == {(1, "ridge"), (1, "nearest_prototype")}
    assert len(report.trial_rows) == 6
    for row in report.summary_rows:
        assert row["query_count_mean"] > 0
        assert row["sphere_mae_mean"] >= 0
        assert row["cylinder_mae_mean"] >= 0
        assert 0.0 <= row["both_pm_0_50_accuracy_mean"] <= 1.0


def test_low_shot_benchmark_cli_writes_report_files(tmp_path):
    metadata_path = write_low_shot_fixture(tmp_path / "dataset")
    output_dir = tmp_path / "report"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd() / "src")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "eeye_pipeline.cli",
            "low-shot-benchmark",
            "--dataset-root",
            str(tmp_path / "dataset"),
            "--metadata-path",
            str(metadata_path),
            "--output-dir",
            str(output_dir),
            "--k-values",
            "1",
            "--repeats",
            "2",
            "--seed",
            "11",
        ],
        cwd=Path.cwd(),
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    payload = json.loads(completed.stdout)

    assert payload["summary_path"].endswith("low_shot_summary.csv")
    assert payload["trial_path"].endswith("low_shot_trials.csv")
    assert payload["report_path"].endswith("low_shot_report.json")
    assert (output_dir / "low_shot_summary.csv").exists()
    assert (output_dir / "low_shot_trials.csv").exists()
    assert (output_dir / "low_shot_report.json").exists()
