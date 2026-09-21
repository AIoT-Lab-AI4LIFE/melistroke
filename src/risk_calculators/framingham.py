from __future__ import annotations

from .base_calculator import CalculatorResult, StrokeRiskCalculator


MALE_AGE_POINTS = (
    (None, 56, 0),
    (57, 59, 1),
    (60, 62, 2),
    (63, 65, 3),
    (66, 68, 4),
    (69, 72, 5),
    (73, 75, 6),
    (76, 78, 7),
    (79, 81, 8),
    (82, 84, 9),
    (85, None, 10),
)
FEMALE_AGE_POINTS = (
    (None, 56, 0),
    (57, 59, 1),
    (60, 62, 2),
    (63, 64, 3),
    (65, 67, 4),
    (68, 70, 5),
    (71, 73, 6),
    (74, 76, 7),
    (77, 78, 8),
    (79, 81, 9),
    (82, None, 10),
)

MALE_SBP_UNTREATED = (
    (None, 105, 0),
    (106, 115, 1),
    (116, 125, 2),
    (126, 135, 3),
    (136, 145, 4),
    (146, 155, 5),
    (156, 165, 6),
    (166, 175, 7),
    (176, 185, 8),
    (186, 195, 9),
    (196, None, 10),
)
FEMALE_SBP_UNTREATED = (
    (None, 94, 0),
    (95, 106, 1),
    (107, 118, 2),
    (119, 130, 3),
    (131, 143, 4),
    (144, 155, 5),
    (156, 167, 6),
    (168, 180, 7),
    (181, 192, 8),
    (193, 204, 9),
    (205, None, 10),
)
MALE_SBP_TREATED = (
    (None, 105, 0),
    (106, 112, 1),
    (113, 117, 2),
    (118, 123, 3),
    (124, 129, 4),
    (130, 135, 5),
    (136, 142, 6),
    (143, 150, 7),
    (151, 161, 8),
    (162, 176, 9),
    (177, None, 10),
)
FEMALE_SBP_TREATED = (
    (None, 94, 0),
    (95, 106, 1),
    (107, 113, 2),
    (114, 119, 3),
    (120, 125, 4),
    (126, 131, 5),
    (132, 139, 6),
    (140, 148, 7),
    (149, 160, 8),
    (161, 204, 9),
    (205, None, 10),
)

MALE_RISK_TABLE = {
    1: 0.03,
    2: 0.03,
    3: 0.04,
    4: 0.04,
    5: 0.05,
    6: 0.05,
    7: 0.06,
    8: 0.07,
    9: 0.08,
    10: 0.10,
    11: 0.11,
    12: 0.13,
    13: 0.15,
    14: 0.17,
    15: 0.20,
    16: 0.22,
    17: 0.26,
    18: 0.29,
    19: 0.33,
    20: 0.37,
    21: 0.42,
    22: 0.47,
    23: 0.52,
    24: 0.57,
    25: 0.63,
    26: 0.68,
    27: 0.74,
    28: 0.79,
    29: 0.84,
    30: 0.88,
}
FEMALE_RISK_TABLE = {
    1: 0.01,
    2: 0.01,
    3: 0.02,
    4: 0.02,
    5: 0.02,
    6: 0.03,
    7: 0.04,
    8: 0.04,
    9: 0.05,
    10: 0.06,
    11: 0.08,
    12: 0.09,
    13: 0.11,
    14: 0.13,
    15: 0.16,
    16: 0.19,
    17: 0.23,
    18: 0.27,
    19: 0.32,
    20: 0.37,
    21: 0.43,
    22: 0.50,
    23: 0.57,
    24: 0.64,
    25: 0.71,
    26: 0.78,
    27: 0.84,
}


class FraminghamStrokeCalculator(StrokeRiskCalculator):
    def __init__(self):
        super().__init__("Framingham_10y_Risk")

    def calculate_result(self, patient_data: dict) -> CalculatorResult:
        age = patient_data.get("age")
        sex = patient_data.get("sex")
        systolic_bp = patient_data.get("systolic_bp")

        # Age and sex establish whether the patient belongs to the published
        # population; SBP is then a required scoring field within that group.
        missing = []
        if age is None:
            missing.append("age")
        if sex not in {"male", "female"}:
            missing.append("sex")
        if missing:
            return self._result(
                score=None,
                risk_score=None,
                default_pred=None,
                eligible=False,
                scorable=False,
                missing_fields=missing,
                assumptions=["official_population_eligibility_unknown"],
            )

        # The published Framingham stroke profile is a primary-prevention,
        # 10-year score for people aged 55--84 who are stroke-free at baseline.
        # Applying the point table outside that population (or inventing an
        # extra prior-stroke term) is not the published formula.
        if not 55 <= float(age) <= 84:
            return self._result(
                score=None,
                risk_score=None,
                default_pred=None,
                eligible=False,
                scorable=False,
                assumptions=["official_population_age_55_to_84"],
            )
        if patient_data.get("prior_stroke", patient_data.get("prior_stroke_tia", False)):
            return self._result(
                score=None,
                risk_score=None,
                default_pred=None,
                eligible=False,
                scorable=False,
                assumptions=["official_population_stroke_free_at_baseline"],
            )
        if systolic_bp is None:
            return self._result(
                score=None,
                risk_score=None,
                default_pred=None,
                eligible=True,
                scorable=False,
                missing_fields=["systolic_bp"],
            )

        treated = bool(patient_data.get("hypertension_treatment", False))
        current_smoker = patient_data.get("current_smoker")
        lvh_known = patient_data.get("lvh")
        assumptions = []

        if not patient_data.get("hypertension_treatment_documented", False):
            assumptions.append("antihypertensive_treatment_undocumented_assumed_untreated")
        elif patient_data.get("hypertension_treatment_inferred_from_note", False):
            assumptions.append("antihypertensive_name_in_latest_note_assumed_current_treatment")

        if current_smoker is None:
            current_smoker = False
            assumptions.append("smoking_undocumented_assumed_noncurrent")
        if lvh_known is None:
            lvh_known = False
            assumptions.append("lvh_unobserved_assumed_absent")
        elif not lvh_known:
            assumptions.append("ecg_lvh_unobserved_assumed_absent")

        age_points = _lookup_points(age, MALE_AGE_POINTS if sex == "male" else FEMALE_AGE_POINTS)
        sbp_table = _resolve_sbp_table(sex=sex, treated=treated)
        sbp_points = _lookup_points(systolic_bp, sbp_table)

        points = age_points + sbp_points
        if patient_data.get("diabetes", False):
            points += 2 if sex == "male" else 3
        if current_smoker:
            points += 3
        if patient_data.get("cardiovascular_disease", False):
            points += 4 if sex == "male" else 2
        if patient_data.get("atrial_fibrillation", False):
            points += 4 if sex == "male" else 6
        if lvh_known:
            points += 5

        risk = _lookup_risk(points, MALE_RISK_TABLE if sex == "male" else FEMALE_RISK_TABLE)
        components = {
            "age_points": age_points,
            "systolic_bp_points": sbp_points,
            "treated_hypertension": treated,
            "diabetes": bool(patient_data.get("diabetes", False)),
            "current_smoker": current_smoker,
            "cardiovascular_disease": bool(patient_data.get("cardiovascular_disease", False)),
            "atrial_fibrillation": bool(patient_data.get("atrial_fibrillation", False)),
            "lvh": bool(lvh_known),
            "total_points": points,
        }
        return self._result(
            score=risk,
            risk_score=risk,
            default_pred=int(risk >= 0.5),
            eligible=True,
            scorable=True,
            assumptions=assumptions,
            components=components,
        )


def _resolve_sbp_table(sex: str, treated: bool):
    if sex == "male":
        return MALE_SBP_TREATED if treated else MALE_SBP_UNTREATED
    return FEMALE_SBP_TREATED if treated else FEMALE_SBP_UNTREATED


def _lookup_points(value: float, table) -> int:
    for low, high, points in table:
        if low is not None and value < low:
            continue
        if high is not None and value > high:
            continue
        return int(points)
    return int(table[-1][2])


def _lookup_risk(points: int, risk_table: dict[int, float]) -> float:
    min_point = min(risk_table)
    max_point = max(risk_table)
    clipped = max(min_point, min(int(points), max_point))
    return float(risk_table[clipped])
