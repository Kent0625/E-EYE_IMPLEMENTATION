from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT / "hardware_simulator"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_hardware_simulator_files_exist():
    expected_files = [
        "index.html",
        "style.css",
        "main.js",
        "README.md",
        "assets/.gitkeep",
    ]

    for relative_path in expected_files:
        assert (SIMULATOR / relative_path).exists(), relative_path


def test_index_exposes_required_dashboard_and_controls():
    html = read_text(SIMULATOR / "index.html")

    required_text = [
        "Presentation Simulator Only - Not Clinical Output",
        "Working distance",
        "Capture state",
        "Frame count",
        "Pupil brightness",
        "Predicted sphere",
        "Predicted cylinder",
        "Spherical equivalent",
        "Referral status",
        "Start Capture",
        "IR Beam",
        "Labels",
        "Reset View",
    ]

    for text in required_text:
        assert text in html


def test_main_scene_contains_required_hardware_concepts():
    script = read_text(SIMULATOR / "main.js")

    required_terms = [
        "Raspberry Pi enclosure",
        "NoIR camera lens",
        "850 nm IR LED",
        "VL53L0X ToF sensor",
        "Bandpass filter",
        "Fixed housing",
        "Eye target",
        "cameraCone",
        "irBeam",
        "workingDistanceCm",
        "sphericalEquivalent",
    ]

    for term in required_terms:
        assert term in script


def test_readme_states_simulator_is_not_clinical_output():
    readme = read_text(SIMULATOR / "README.md")

    assert "Presentation Simulator Only - Not Clinical Output" in readme
    assert "not a trained medical model" in readme
