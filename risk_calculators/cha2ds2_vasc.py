from __future__ import annotations

from .base_calculator import CalculatorResult, StrokeRiskCalculator


class CHA2DS2VAScCalculator(StrokeRiskCalculator):
    def __init__(self):
        super().__init__("CHA2DS2-VASc")

    def calculate_result(self, patient_data: dict) -> CalculatorResult:
        if not patient_data.get("atrial_fibrillation", False):
            return self._result(
                score=None,
                risk_score=None,
                default_pred=None,
                eligible=False,
                scorable=False,
                assumptions=["restricted_to_af_subgroup"],
            )

        age = patient_data.get("age")
        sex = patient_data.get("sex")
        if age is None or sex not in {"male", "female"}:
            missing = []
            if age is None:
                missing.append("age")
            if sex not in {"male", "female"}:
                missing.append("sex")
            return self._result(
                score=None,
                risk_score=None,
                default_pred=None,
                eligible=True,
                scorable=False,
                missing_fields=missing,
                assumptions=["restricted_to_af_subgroup"],
            )

        score = 0
        components = {
            "heart_failure": bool(patient_data.get("heart_failure", False)),
            "hypertension": bool(patient_data.get("hypertension", False)),
            "diabetes": bool(patient_data.get("diabetes", False)),
            "prior_stroke_tia": bool(patient_data.get("prior_stroke_tia", False)),
            "vascular_disease": bool(patient_data.get("vascular_disease", False)),
            "sex_female": sex == "female",
        }

        if components["heart_failure"]:
            score += 1
        if components["hypertension"]:
            score += 1
        if age >= 75:
            score += 2
        elif age >= 65:
            score += 1
        if components["diabetes"]:
            score += 1
        if components["prior_stroke_tia"]:
            score += 2
        if components["vascular_disease"]:
            score += 1
        if components["sex_female"]:
            score += 1

        components["total_points"] = int(score)
        default_pred = int(score >= 3 if sex == "female" else score >= 2)
        return self._result(
            score=float(score),
            risk_score=float(score),
            default_pred=default_pred,
            eligible=True,
            scorable=True,
            assumptions=["restricted_to_af_subgroup"],
            components=components,
        )
