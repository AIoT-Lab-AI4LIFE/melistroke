import base64
import copy
import json

import pytest
from pydantic import ValidationError

from stroke_inference.publication import build_publication
from stroke_inference.review import ClinicianReview, normalize_review, review_intent


def assessment():
    return {"assessment_id": "test-assessment", "created_at": "2026-01-01T09:00:00+07:00",
            "index_time": "2026-01-01T08:00:00+07:00", "model": {"checkpoint_sha256": "test-model"},
            "prediction": {"threshold": 0.5, "horizons": [{"label": "stroke_30d", "horizon_days": 30,
                "end_time": "2026-01-31T08:00:00+07:00", "probability": 0.1, "predicted": False}]}}


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf"), True, "0.5"])
def test_review_rejects_invalid_scores(score):
    with pytest.raises(ValidationError):
        ClinicianReview.model_validate({"horizons": [{"label": "stroke_30d", "score": score}]})


def test_review_cannot_change_horizons_and_requires_reason_for_changed_score():
    for horizons in [[{"label": "unknown", "score": 0.1}], [{"label": "stroke_30d", "score": 0.1}] * 2]:
        with pytest.raises(ValueError, match="horizon"):
            normalize_review(assessment(), ClinicianReview(horizons=horizons), "doctor-1")
    with pytest.raises(ValueError, match="lý do"):
        normalize_review(assessment(), ClinicianReview(horizons=[{"label": "stroke_30d", "score": 0.8}]), "doctor-1")


def test_publication_retains_model_score_and_attributes_edited_score_to_clinician_review():
    original = assessment()
    before = copy.deepcopy(original)
    review = normalize_review(original, ClinicianReview(horizons=[{"label": "stroke_30d", "score": 0.8}], note="Nhận định giả lập của bác sĩ."), "doctor-1")
    payload = build_publication(original, {"input_visits": []}, None, "Patient/test", review=review)
    resources = [e["resource"] for e in payload["bundle"]["entry"]]
    model = next(r for r in resources if r.get("code", {}).get("coding", [{}])[0].get("code") == "stroke_30d-model-score")
    approved = next(r for r in resources if r.get("code", {}).get("coding", [{}])[0].get("code") == "stroke_30d-reviewed-score")
    assert model["valueQuantity"]["value"] == 0.1
    assert approved["valueQuantity"]["value"] == 0.8
    assert "device" not in approved
    risk = next(r for r in resources if r["resourceType"] == "RiskAssessment")
    assert "performer" not in risk
    assert "0.8" in risk["prediction"][0]["rationale"]
    assert "probabilityDecimal" not in risk["prediction"][0]
    doc = next(r for r in resources if r.get("type", {}).get("coding", [{}])[0].get("code") == "ai-clinician-review")
    stored = json.loads(base64.b64decode(doc["content"][0]["attachment"]["data"]))
    assert stored["review"]["reviewed_by"] == "doctor-1"
    assert stored["review"]["horizons"][0]["ai_score"] == 0.1
    assert original == before
    assert review_intent(review) == review_intent({**review, "reviewed_at": "a later retry"})


def test_keeping_model_values_is_valid_and_legacy_publication_stays_supported():
    data = assessment()
    review = normalize_review(data, ClinicianReview(horizons=[{"label": "stroke_30d", "score": 0.1}]), "doctor-1")
    assert review["modified"] is False
    assert normalize_review(data, None, "doctor-1") is None
    resources = [e["resource"] for e in build_publication(data, {}, None, "Patient/test")["bundle"]["entry"]]
    assert "performer" in next(r for r in resources if r["resourceType"] == "RiskAssessment")
