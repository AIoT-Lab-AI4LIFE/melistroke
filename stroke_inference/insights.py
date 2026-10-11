"""Descriptive visit trends and clinical comparators for one assessment."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Any

from src.risk_calculators.brain_care import BrainCareScoreCalculator
from src.risk_calculators.cha2ds2_vasc import CHA2DS2VAScCalculator
from src.risk_calculators.feature_extractor import extract_history_only_features
from src.risk_calculators.framingham import FraminghamStrokeCalculator

from .metadata import LAB_LABELS_VI
from .schemas import PredictionRequest


CALCULATORS = (
    ("framingham_10y", "Framingham Stroke Risk", "probability_10y", FraminghamStrokeCalculator),
    ("cha2ds2_vasc", "CHA₂DS₂-VASc", "points", CHA2DS2VAScCalculator),
    ("brain_care_proxy", "Brain Care — thành phần quan sát", "observed_ratio", BrainCareScoreCalculator),
)

CONTEXT_FIELDS_FOR_COMPARATORS = {
    "framingham_10y": {"prior_stroke", "diabetes", "atrial_fibrillation", "cardiovascular_disease",
                       "hypertension_treatment", "smoking_status", "lvh"},
    "cha2ds2_vasc": {"atrial_fibrillation", "heart_failure", "hypertension", "diabetes",
                       "prior_stroke", "prior_tia", "vascular_disease"},
}


def _ordered_visits(request: PredictionRequest):
    return sorted(request.input_visits, key=lambda visit: (visit.admit_time, visit.discharge_time))


def clinical_comparators(request: PredictionRequest) -> list[dict[str, Any]]:
    """Use the repository calculators with string-safe IDs and explicit context overrides."""
    visits = _ordered_visits(request)
    record = request.model_dump(mode="json")
    record["patient_id"] = 0  # extractor uses IDs for metadata only and casts to int
    record["input_visits"] = [
        {**visit.model_dump(mode="json"), "visit_id": position}
        for position, visit in enumerate(visits, start=1)
    ]
    features = extract_history_only_features(record)
    documented: set[str] = set()
    for visit in visits:
        if visit.clinical_context is None:
            continue
        for key, value in visit.clinical_context.model_dump(exclude_none=True).items():
            if key == "recorded_at":
                continue
            features[key] = value
            documented.add(key)

    if "smoking_status" in documented:
        status = features["smoking_status"]
        features["current_smoker"] = True if status == "current" else False if status == "former_or_never" else None
    if "prior_stroke" in documented or "prior_tia" in documented:
        features["prior_stroke_tia"] = bool(features.get("prior_stroke") or features.get("prior_tia"))
    if "hypertension_treatment" in documented:
        features["hypertension_treatment_documented"] = True
    if "lvh" not in documented and not features.get("lvh"):
        features["lvh"] = None

    outputs = []
    for key, label, unit, calculator_type in CALCULATORS:
        result = calculator_type().calculate_result(features)
        payload = asdict(result)
        status = "scored" if result.scorable else "not_applicable" if not result.eligible else "missing_data"
        eligible: bool | None = result.eligible
        assumptions = list(result.assumptions)
        if key in CONTEXT_FIELDS_FOR_COMPARATORS and not CONTEXT_FIELDS_FOR_COMPARATORS[key].issubset(documented):
            assumptions.append("derived_from_icd_and_history; absence_of_code_is_not_confirmed_absence")
        if key == "cha2ds2_vasc" and not features.get("atrial_fibrillation") and "atrial_fibrillation" not in documented:
            status = "missing_data"
            eligible = None
            payload["missing_fields"] = ["atrial_fibrillation"]
            assumptions.append("af_not_documented")
        if key == "brain_care_proxy":
            assumptions.append("not_a_stroke_probability")
        outputs.append({
            "id": key,
            "label_vi": label,
            "unit": unit,
            "status": status,
            "value": result.score if result.scorable else None,
            "missing_fields": payload["missing_fields"],
            "assumptions": assumptions,
            "components": payload["components"],
            "eligible": eligible,
            "visits_considered": len(visits),
        })
    return outputs


def _range_for(lab, sex: str, age: float, measured_at: datetime, catalogs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if lab.reference_low is not None or lab.reference_high is not None:
        return {
            "low": lab.reference_low,
            "high": lab.reference_high,
            "source": lab.reference_source or "Nguồn nhập liệu",
            "basis": "provided",
        }
    eligible = []
    for row in catalogs:
        if row["lab_name"] != lab.name or row["unit"] != (lab.unit or ""):
            continue
        if row.get("sex") and row["sex"] != sex:
            continue
        if row.get("age_min") is not None and age < float(row["age_min"]):
            continue
        if row.get("age_max") is not None and age > float(row["age_max"]):
            continue
        measured_date = measured_at.date().isoformat()
        if row.get("effective_from") and measured_date < row["effective_from"]:
            continue
        if row.get("effective_to") and measured_date > row["effective_to"]:
            continue
        eligible.append(row)
    if not eligible:
        return None
    row = max(eligible, key=lambda item: (
        int(item.get("sex") is not None) + int(item.get("age_min") is not None) + int(item.get("age_max") is not None),
        item.get("effective_from") or "",
    ))
    return {"low": row.get("low"), "high": row.get("high"), "source": row["source"], "basis": "catalog"}


def lab_trends(request: PredictionRequest, catalogs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for position, visit in enumerate(_ordered_visits(request), start=1):
        for lab in visit.labs:
            unit = lab.unit or ""
            measured_at = lab.last_charttime or visit.discharge_time
            point = {
                "visit_id": str(visit.visit_id) if visit.visit_id is not None else f"visit-{position}",
                "measured_at": measured_at.isoformat(),
                "value": lab.value,
                "reference_range": _range_for(lab, visit.demographics.sex, visit.demographics.age, measured_at, catalogs),
            }
            grouped.setdefault((lab.name, unit), []).append(point)
    trends = []
    for (name, unit), points in sorted(grouped.items()):
        points.sort(key=lambda point: point["measured_at"])
        change = None
        if len(points) >= 2:
            change = round(points[-1]["value"] - points[-2]["value"], 6)
        trends.append({
            "lab_name": name,
            "label_vi": LAB_LABELS_VI.get(name, name),
            "unit": unit,
            "points": points,
            "latest_change": change,
        })
    return trends


def data_summary(request: PredictionRequest, visits_used: int) -> dict[str, Any]:
    visits = _ordered_visits(request)
    latest = visits[-1]
    gap_days = (request.index_time - latest.discharge_time).total_seconds() / 86400
    missing_units = sum(not lab.unit for visit in visits for lab in visit.labs)
    warnings = []
    if len(visits) > visits_used:
        warnings.append(f"Model chỉ dùng {visits_used} visit gần nhất trong {len(visits)} visit đã nhập.")
    if missing_units:
        warnings.append(f"Có {missing_units} kết quả lab thiếu đơn vị; không thể ghép khoảng tham chiếu từ catalog cho các kết quả này.")
    return {
        "visits_received": len(visits),
        "visits_used_by_model": visits_used,
        "first_visit_time": visits[0].admit_time.isoformat(),
        "latest_visit_time": latest.discharge_time.isoformat(),
        "days_since_latest_visit": round(gap_days, 2),
        "lab_observations": sum(len(visit.labs) for visit in visits),
        "visits_with_notes": sum(bool(visit.notes_vi.get("discharge") or visit.notes_vi.get("radiology")) for visit in visits),
        "warnings": warnings,
        "time_note": "Checkpoint mã hóa khoảng cách giữa các visit, không mã hóa trực tiếp khoảng cách đến index_time.",
    }
