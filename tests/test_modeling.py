import numpy as np
import pytest

from eeye_pipeline.modeling import (
    DEMO_WARNING_MESSAGE,
    DemoPredictor,
    PredictionResult,
    classify_condition,
    compute_spherical_equivalent,
    make_referral_recommendation,
    validate_features,
    validate_frames,
)


def valid_frames():
    return np.zeros((10, 224, 224, 1), dtype=np.float32)


def valid_features():
    return {
        "mean_pupil_diameter": 36.0,
        "variance_pupil_diameter": 2.4,
        "mean_brightness": 118.0,
        "variance_brightness": 14.0,
        "working_distance": 12.0,
    }


def test_compute_spherical_equivalent_uses_cylinder_magnitude():
    assert compute_spherical_equivalent(-1.25, 0.75) == pytest.approx(-1.625)


def test_classify_condition_uses_spherical_equivalent_thresholds():
    assert classify_condition(-0.75) == "Possible myopia screening flag"
    assert classify_condition(0.0) == "Within emmetropia screening range"
    assert classify_condition(0.75) == "Possible hyperopia screening flag"


def test_make_referral_recommendation_uses_screening_thresholds():
    assert make_referral_recommendation(-0.75, 0.25) == (
        "Refer to a licensed optometrist for confirmation."
    )
    assert make_referral_recommendation(0.0, 0.75) == (
        "Refer to a licensed optometrist for confirmation."
    )
    assert make_referral_recommendation(0.0, 0.25) == (
        "No referral flag in demo output; continue routine screening guidance."
    )


def test_validate_frames_rejects_wrong_shape():
    validate_frames(valid_frames())

    with pytest.raises(ValueError, match="frames must have shape"):
        validate_frames(np.zeros((9, 224, 224, 1), dtype=np.float32))


def test_validate_features_rejects_missing_features():
    normalized = validate_features(valid_features())

    assert normalized["working_distance"] == 12.0

    incomplete = valid_features()
    incomplete.pop("working_distance")

    with pytest.raises(ValueError, match="features must include"):
        validate_features(incomplete)


def test_demo_predictor_returns_contract_result():
    predictor = DemoPredictor()

    result = predictor.predict(valid_frames(), valid_features())

    assert isinstance(result, PredictionResult)
    assert result.is_demo_prediction is True
    assert result.warning_message == DEMO_WARNING_MESSAGE
    assert result.warning_message == "Presentation Demo Only - Not Clinical Output"
    assert result.spherical_equivalent == pytest.approx(
        compute_spherical_equivalent(result.sphere, result.cylinder_magnitude)
    )
    assert result.condition_label
    assert result.referral_recommendation
