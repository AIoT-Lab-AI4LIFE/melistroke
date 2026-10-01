from __future__ import annotations

from stroke_inference.insights import clinical_comparators, data_summary, lab_trends
from stroke_inference.schemas import PredictionRequest
from stroke_inference.explain_utils import top_note_words


def request_with_history() -> PredictionRequest:
    return PredictionRequest.model_validate({
        "patient_id": "patient-string-id",
        "index_time": "2180-07-01T12:00:00",
        "input_visits": [
            {
                "visit_id": "first",
                "admit_time": "2180-01-01T08:00:00",
                "discharge_time": "2180-01-03T10:00:00",
                "demographics": {"age": 67, "sex": "M", "race": "WHITE"},
                "diagnoses_icd": ["10:I10", "10:I48"],
                "labs": [{"name": "glucose", "value": 140, "unit": "mg/dL"}],
            },
            {
                "visit_id": "second",
                "admit_time": "2180-06-15T08:00:00",
                "discharge_time": "2180-06-16T10:00:00",
                "demographics": {"age": 67, "sex": "M", "race": "WHITE"},
                "diagnoses_icd": ["10:I10", "10:I48"],
                "labs": [{"name": "glucose", "value": 122, "unit": "mg/dL", "reference_low": 70,
                          "reference_high": 110, "reference_source": "Phiếu xét nghiệm"}],
                "clinical_context": {
                    "systolic_bp": 142, "diastolic_bp": 86, "bmi": 27,
                    "atrial_fibrillation": True, "prior_stroke": False, "prior_tia": False,
                    "smoking_status": "former_or_never", "hypertension_treatment": True,
                },
            },
        ],
    })


def test_comparators_keep_their_own_units_and_string_ids():
    results = {item["id"]: item for item in clinical_comparators(request_with_history())}
    assert results["framingham_10y"]["status"] == "scored"
    assert results["framingham_10y"]["unit"] == "probability_10y"
    assert results["cha2ds2_vasc"]["status"] == "scored"
    assert results["cha2ds2_vasc"]["unit"] == "points"
    assert results["brain_care_proxy"]["unit"] == "observed_ratio"
    assert "not_a_stroke_probability" in results["brain_care_proxy"]["assumptions"]


def test_trend_contains_only_real_visits_and_source_ranges():
    catalogs = [{"lab_name": "glucose", "unit": "mg/dL", "sex": None,
                 "age_min": None, "age_max": None, "low": 70, "high": 100,
                 "source": "MIMIC source"}]
    trends = lab_trends(request_with_history(), catalogs)
    assert len(trends) == 1
    assert [point["value"] for point in trends[0]["points"]] == [140, 122]
    assert trends[0]["points"][0]["reference_range"]["basis"] == "catalog"
    assert trends[0]["points"][1]["reference_range"]["source"] == "Phiếu xét nghiệm"
    assert trends[0]["latest_change"] == -18


def test_summary_reports_actual_data_coverage():
    summary = data_summary(request_with_history(), visits_used=2)
    assert summary["visits_received"] == 2
    assert summary["lab_observations"] == 2
    assert summary["days_since_latest_visit"] > 0


def test_note_attention_joins_subwords_and_ignores_punctuation():
    class Tokenizer:
        all_special_ids = {0}
        tokens = {1: "Ġcardio", 2: "pulmonary", 3: ".", 4: "Ġstroke"}

        def convert_ids_to_tokens(self, token_id):
            return self.tokens[token_id]

    words = top_note_words(Tokenizer(), [[1, 2, 3, 4, 0]], [[1, 1, 1, 1, 0]],
                           [[0.2, 0.8, 0.1, 0.4, 0]], [0.5])
    assert [item["token"] for item in words] == ["cardiopulmonary", "stroke"]
    assert words[0]["attention_weight"] == 0.4


def test_unknown_af_is_not_reported_as_confirmed_absent():
    data = request_with_history().model_dump(mode="json")
    data["input_visits"][0]["diagnoses_icd"] = [{"code": "10:I10"}]
    data["input_visits"][1]["diagnoses_icd"] = [{"code": "10:I10"}]
    data["input_visits"][1]["clinical_context"].pop("atrial_fibrillation")
    result = {item["id"]: item for item in clinical_comparators(PredictionRequest.model_validate(data))}
    assert result["cha2ds2_vasc"]["status"] == "missing_data"
    assert result["cha2ds2_vasc"]["eligible"] is None


def test_reference_catalog_respects_measurement_date_and_unit():
    catalogs = [
        {"lab_name": "glucose", "unit": "mg/dL", "sex": None,
         "age_min": None, "age_max": None, "low": 70, "high": 100,
         "source": "Future", "effective_from": "2181-01-01", "effective_to": None},
        {"lab_name": "glucose", "unit": "mmol/L", "sex": None,
         "age_min": None, "age_max": None, "low": 3.9, "high": 5.6,
         "source": "Other unit", "effective_from": None, "effective_to": None},
    ]
    points = lab_trends(request_with_history(), catalogs)[0]["points"]
    assert points[0]["reference_range"] is None
    assert points[1]["reference_range"]["source"] == "Phiếu xét nghiệm"
