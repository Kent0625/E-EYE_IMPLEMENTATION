import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INTERFACE = ROOT / "interface"


def load_interface_app():
    spec = importlib.util.spec_from_file_location(
        "eeye_interface_app",
        INTERFACE / "app.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.create_app({"TESTING": True})


def test_interface_demo_files_exist():
    expected_files = [
        "app.py",
        "templates/index.html",
        "templates/result.html",
        "static/css/style.css",
        "static/uploads/.gitkeep",
        "README.md",
    ]

    for relative_path in expected_files:
        assert (INTERFACE / relative_path).exists(), relative_path


def test_interface_demo_routes_render():
    app = load_interface_app()
    client = app.test_client()

    for route in ["/", "/start-demo", "/result"]:
        response = client.get(route)
        assert response.status_code == 200, route


def test_interface_demo_result_contains_required_screening_content():
    app = load_interface_app()
    client = app.test_client()

    home = client.get("/").get_data(as_text=True)
    processing = client.get("/start-demo").get_data(as_text=True)
    result = client.get("/result").get_data(as_text=True)

    assert "Presentation Demo Only - Not Clinical Output" in home
    assert "Presentation Demo Only - Not Clinical Output" in processing
    assert "Presentation Demo Only - Not Clinical Output" in result

    required_result_text = [
        "Patient / Eye ID",
        "Sphere prediction",
        "Cylinder magnitude",
        "Spherical equivalent",
        "Condition label",
        "Referral recommendation",
        "Pupil thumbnail placeholder",
        "Capture status",
        "Frame count",
        "Working distance",
        "Demo prediction flag",
        "placeholder",
        "This result is for screening only",
        "Para sa screening lamang",
        "Presentation Demo Only - Not Clinical Output",
    ]

    for text in required_result_text:
        assert text in result
