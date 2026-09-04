from __future__ import annotations

from .base_calculator import CalculatorResult, StrokeRiskCalculator


OBSERVED_COMPONENT_MAX = {
    "blood_pressure": 3.0,
    "hba1c": 2.0,
    "cholesterol": 1.0,
    "bmi": 2.0,
    "smoking": 3.0,
}
TOTAL_OFFICIAL_SCORE = 21.0
LDL_SECONDARY_PREVENTION_TARGET = 70.0


class BrainCareScoreCalculator(StrokeRiskCalculator):
    def __init__(self):
        super().__init__("Brain_Care_Score")

    def calculate_result(self, patient_data: dict) -> CalculatorResult:
        component_scores = {}
        assumptions = [
            "adapted_observed_items_only",
            "unobserved_lifestyle_and_social_domains_excluded",
        ]

        bp_score = _score_blood_pressure(
            patient_data.get("systolic_bp"),
            patient_data.get("diastolic_bp"),
        )
        if bp_score is not None:
            component_scores["blood_pressure"] = bp_score

        hba1c_score = _score_hba1c(patient_data.get("hba1c"))
        if hba1c_score is not None:
            component_scores["hba1c"] = hba1c_score

        cholesterol_score, used_ldl_fallback = _score_cholesterol(
            total_cholesterol=patient_data.get("total_cholesterol"),
            cardiovascular_disease=patient_data.get("cardiovascular_disease", False),
            ldl_c=patient_data.get("ldl_c"),
        )
        if cholesterol_score is not None:
            component_scores["cholesterol"] = cholesterol_score
        if used_ldl_fallback:
            assumptions.append("cholesterol_component_used_ldl_secondary_prevention_proxy")

        bmi_score = _score_bmi(patient_data.get("bmi"))
        if bmi_score is not None:
            component_scores["bmi"] = bmi_score

        smoking_score = _score_smoking(patient_data.get("smoking_status"))
        if smoking_score is not None:
            component_scores["smoking"] = smoking_score

        observed_max = sum(OBSERVED_COMPONENT_MAX[name] for name in component_scores)
        observed_points = sum(component_scores.values())
        if observed_max <= 0:
            return self._result(
                score=None,
                risk_score=None,
                default_pred=None,
                eligible=True,
                scorable=False,
                missing_fields=["blood_pressure_or_hba1c_or_cholesterol_or_bmi_or_smoking"],
                assumptions=assumptions,
            )

        normalized = observed_points / observed_max
        equivalent_score = normalized * TOTAL_OFFICIAL_SCORE
        risk_score = 1.0 - normalized
        components = {
            **component_scores,
            "observed_points": float(observed_points),
            "observed_max_points": float(observed_max),
            "normalized_score": float(normalized),
            "equivalent_21_point_score": float(equivalent_score),
        }
        return self._result(
            score=float(equivalent_score),
            risk_score=float(risk_score),
            default_pred=int(risk_score >= 0.5),
            eligible=True,
            scorable=True,
            assumptions=assumptions,
            components=components,
        )


def _score_blood_pressure(systolic_bp: float | None, diastolic_bp: float | None) -> float | None:
    if systolic_bp is None or diastolic_bp is None:
        return None
    if systolic_bp < 120.0 and diastolic_bp < 80.0:
        return 3.0
    if systolic_bp >= 140.0 or diastolic_bp >= 90.0:
        return 0.0
    return 2.0


def _score_hba1c(hba1c: float | None) -> float | None:
    if hba1c is None:
        return None
    if hba1c < 5.7:
        return 2.0
    if hba1c <= 6.4:
        return 1.0
    return 0.0


def _score_cholesterol(
    total_cholesterol: float | None,
    cardiovascular_disease: bool,
    ldl_c: float | None,
) -> tuple[float | None, bool]:
    if total_cholesterol is not None:
        return (1.0 if total_cholesterol < 190.0 else 0.0), False
    if cardiovascular_disease and ldl_c is not None:
        return (1.0 if ldl_c < LDL_SECONDARY_PREVENTION_TARGET else 0.0), True
    return None, False


def _score_bmi(bmi: float | None) -> float | None:
    if bmi is None:
        return None
    if bmi < 18.5:
        return 1.0
    if bmi < 25.0:
        return 2.0
    if bmi < 30.0:
        return 1.0
    return 0.0


def _score_smoking(smoking_status: str | None) -> float | None:
    if smoking_status == "current":
        return 0.0
    if smoking_status == "former_or_never":
        return 3.0
    return None
