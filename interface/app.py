from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from flask import Flask, redirect, render_template, request, url_for


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eeye_pipeline.modeling import DemoPredictor, PredictionResult


@dataclass(frozen=True)
class DemoResult:
    patient_eye_id: str
    prediction: PredictionResult
    capture_status: str
    frame_count: str
    working_distance_cm: float


def format_diopter(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f} D"


def build_demo_inputs(working_distance_cm: float) -> tuple[np.ndarray, dict[str, float]]:
    frames = np.zeros((10, 224, 224, 1), dtype=np.float32)
    frames[:, 82:142, 82:142, 0] = 0.42
    frames[:, 102:122, 102:122, 0] = 0.08

    features = {
        "mean_pupil_diameter": 36.0,
        "variance_pupil_diameter": 2.4,
        "mean_brightness": 118.0,
        "variance_brightness": 14.0,
        "working_distance": working_distance_cm,
    }

    return frames, features


def build_demo_result(
    patient_id: str,
    eye_side: str,
    working_distance_cm: float,
    predictor: DemoPredictor | None = None,
) -> DemoResult:
    patient_eye_id = f"{patient_id.strip() or 'P001'} / {eye_side.strip() or 'Right'}"
    frames, features = build_demo_inputs(working_distance_cm)
    prediction = (predictor or DemoPredictor()).predict(frames, features)

    return DemoResult(
        patient_eye_id=patient_eye_id,
        prediction=prediction,
        capture_status="Demo capture complete",
        frame_count="10 / 10 selected frames",
        working_distance_cm=working_distance_cm,
    )


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)

    if config:
        app.config.update(config)

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            mode="ready",
            patient_id=request.args.get("patient_id", "P001"),
            eye_side=request.args.get("eye_side", "Right"),
            working_distance=request.args.get("working_distance", "12.0"),
        )

    @app.get("/start-demo")
    def start_demo():
        patient_id = request.args.get("patient_id", "P001")
        eye_side = request.args.get("eye_side", "Right")
        working_distance = request.args.get("working_distance", "12.0")
        result_url = url_for(
            "result",
            patient_id=patient_id,
            eye_side=eye_side,
            working_distance=working_distance,
        )

        return render_template(
            "index.html",
            mode="processing",
            patient_id=patient_id,
            eye_side=eye_side,
            working_distance=working_distance,
            result_url=result_url,
        )

    @app.get("/result")
    def result():
        patient_id = request.args.get("patient_id", "P001")
        eye_side = request.args.get("eye_side", "Right")

        try:
            working_distance = float(request.args.get("working_distance", "12.0"))
        except ValueError:
            working_distance = 12.0

        demo_result = build_demo_result(patient_id, eye_side, working_distance)

        return render_template(
            "result.html",
            result=demo_result,
            sphere_text=format_diopter(demo_result.prediction.sphere),
            cylinder_text=f"{demo_result.prediction.cylinder_magnitude:.2f} D",
            se_text=format_diopter(demo_result.prediction.spherical_equivalent),
        )

    @app.get("/reset")
    def reset():
        return redirect(url_for("index"))

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000, debug=True)
