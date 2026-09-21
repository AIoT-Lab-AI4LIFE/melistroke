from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


DEFAULT_OMR_NAMES = {"blood_pressure", "bmi", "weight", "height", "egfr"}

CHRONO_CONCEPT_NAMES = (
    "hypertension_burden",
    "diabetes_glycemic_burden",
    "cardioembolic_risk",
    "atherosclerotic_burden",
    "renal_dysfunction",
    "prior_cerebrovascular_disease",
    "acute_neurological_evidence",
    "hospitalization_severity",
)

ANTIHYPERTENSIVE_KEYWORDS = (
    "lisinopril",
    "enalapril",
    "captopril",
    "ramipril",
    "benazepril",
    "quinapril",
    "fosinopril",
    "perindopril",
    "trandolapril",
    "moexipril",
    "losartan",
    "valsartan",
    "irbesartan",
    "candesartan",
    "olmesartan",
    "telmisartan",
    "eprosartan",
    "metoprolol",
    "atenolol",
    "carvedilol",
    "bisoprolol",
    "labetalol",
    "propranolol",
    "nebivolol",
    "nadolol",
    "pindolol",
    "timolol",
    "acebutolol",
    "betaxolol",
    "esmolol",
    "sotalol",
    "amlodipine",
    "nifedipine",
    "diltiazem",
    "verapamil",
    "felodipine",
    "nicardipine",
    "clevidipine",
    "isradipine",
    "hydrochlorothiazide",
    "chlorthalidone",
    "indapamide",
    "furosemide",
    "bumetanide",
    "torsemide",
    "spironolactone",
    "eplerenone",
    "amiloride",
    "triamterene",
    "metolazone",
    "hydralazine",
    "clonidine",
    "methyldopa",
    "minoxidil",
    "doxazosin",
    "prazosin",
    "terazosin",
    "aliskiren",
)

CURRENT_SMOKING_CODE_PATTERNS = {
    ("9", "3051"),
    ("9", "6490"),
    ("10", "F17"),
    ("10", "Z720"),
    ("10", "O9933"),
}
FORMER_SMOKING_CODE_PATTERNS = {
    ("9", "V1582"),
    ("10", "Z87891"),
}

CURRENT_SMOKING_PATTERNS = (
    r"\bcurrent smoker\b",
    r"\bactive smoker\b",
    r"\bsmokes?\b",
    r"\bsmoker\b",
    r"\bcontinues to smoke\b",
    r"\blong history of smoking\b",
    r"\btobacco abuse\b",
    r"\bcurrent tobacco use\b",
    r"\bnicotine dependence\b",
    r"\b\d+\s*(pack|ppd)\b",
)
NONCURRENT_SMOKING_PATTERNS = (
    r"\bnever smoked\b",
    r"\bnever smoker\b",
    r"\bnon smoker\b",
    r"\bnonsmoker\b",
    r"\bnon-smoker\b",
    r"\bformer smoker\b",
    r"\bquit smoking\b",
    r"\bstopped smoking\b",
    r"\bdenies smoking\b",
    r"\bdenies tobacco\b",
    r"\bno tobacco use\b",
)

ACUTE_NEURO_KEYWORDS = (
    "hemiparesis",
    "hemiplegia",
    "left sided weakness",
    "right sided weakness",
    "facial droop",
    "slurred speech",
    "dysarthria",
    "aphasia",
    "garbled speech",
    "word finding difficulty",
    "gaze deviation",
    "numbness",
    "focal deficit",
    "neurologic deficit",
)

SEVERITY_NOTE_KEYWORDS = (
    "sepsis",
    "septic",
    "intubated",
    "mechanical ventilation",
    "vasopressor",
    "shock",
    "encephalopathy",
)


def load_patient_records(patients_jsonl: str | Path) -> list[dict]:
    path = Path(patients_jsonl)
    if not path.exists():
        raise FileNotFoundError(f"patients_jsonl not found: {path}")

    records: list[dict] = []
    with path.open() as handle:
        for line_no, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def extract_formula_features(record: dict) -> dict:
    history_visits = list(record.get("input_visits", []))
    current_visit = dict(record.get("label_visit", {}) or {})
    if not history_visits and not current_visit:
        raise ValueError(f"Patient {record.get('patient_id')} has no visits.")

    demo = current_visit.get("demographics") or (
        history_visits[-1].get("demographics", {}) if history_visits else {}
    )
    age = _parse_float(demo.get("age"))
    sex = _normalize_sex(demo.get("sex") or demo.get("gender"))

    sbp, dbp = _resolve_bp(current_visit, history_visits)
    bmi = _resolve_omr_value("bmi", current_visit, history_visits)
    hba1c = _resolve_lab_value("hba1c", current_visit, history_visits)
    total_cholesterol = _resolve_lab_value("total_cholesterol", current_visit, history_visits)
    ldl_c = _resolve_lab_value("ldl_c", current_visit, history_visits)

    history_htn = _has_condition(history_visits, _is_hypertension_dx)
    heart_failure = _has_condition(history_visits, _is_heart_failure_dx)
    diabetes = _has_condition(history_visits, _is_diabetes_dx)
    afib = _has_condition(history_visits, _is_afib_dx)
    prior_stroke = _has_condition(history_visits, _is_prior_stroke_dx)
    prior_tia = _has_condition(history_visits, _is_tia_dx)
    prior_stroke_tia = prior_stroke or prior_tia
    myocardial_infarction = _has_condition(history_visits, _is_myocardial_infarction_dx)
    coronary_disease = _has_condition(history_visits, _is_coronary_disease_dx)
    peripheral_vascular = _has_condition(history_visits, _is_peripheral_vascular_dx)
    vascular_disease = myocardial_infarction or peripheral_vascular
    # Framingham's prior cardiovascular-disease term includes coronary heart
    # disease, cardiac failure, and intermittent claudication.  The latter is
    # represented by the peripheral-vascular ICD family in this extractor.
    cardiovascular_disease = (
        heart_failure or myocardial_infarction or coronary_disease or peripheral_vascular
    )
    lvh = _has_condition(history_visits, _is_lvh_dx)

    hypertension_treatment = _has_antihypertensive_medication(current_visit)
    current_bp_high = (
        (sbp is not None and sbp >= 140.0) or (dbp is not None and dbp >= 90.0)
    )
    hypertension = bool(history_htn or hypertension_treatment or current_bp_high)

    smoking_status = _infer_smoking_status(history_visits, current_visit)

    return {
        "patient_id": int(record["patient_id"]),
        "y_true": int(record.get("labels", {}).get("stroke", 0)),
        "age": age,
        "sex": sex,
        "systolic_bp": sbp,
        "diastolic_bp": dbp,
        "bmi": bmi,
        "hba1c": hba1c,
        "total_cholesterol": total_cholesterol,
        "ldl_c": ldl_c,
        "hypertension_treatment": hypertension_treatment,
        "hypertension": hypertension,
        "history_hypertension": history_htn,
        "heart_failure": heart_failure,
        "diabetes": diabetes,
        "atrial_fibrillation": afib,
        "prior_stroke_tia": prior_stroke_tia,
        "prior_stroke": prior_stroke,
        "prior_tia": prior_tia,
        "vascular_disease": vascular_disease,
        "cardiovascular_disease": cardiovascular_disease,
        "lvh": lvh,
        "myocardial_infarction": myocardial_infarction,
        "coronary_disease": coronary_disease,
        "peripheral_vascular_disease": peripheral_vascular,
        "smoking_status": smoking_status,
        "current_smoker": True if smoking_status == "current" else False if smoking_status == "former_or_never" else None,
        "history_length": len(history_visits),
        "label_visit_id": int(current_visit.get("visit_id", -1) or -1),
    }


def extract_history_only_features(record: dict) -> dict:
    """
    Build clinical features using only input history visits.

    This is the leakage-safe variant used by ChronoConcept-CARER auxiliary
    supervision. The current snapshot is the last input visit `v(n-1)`, not the
    label visit `vn`.
    """
    history_visits = list(record.get("input_visits", []))
    if not history_visits:
        raise ValueError(f"Patient {record.get('patient_id')} has no input_visits.")

    current_visit = dict(history_visits[-1] or {})
    previous_visits = history_visits[:-1]
    all_history = history_visits

    demo = current_visit.get("demographics") or {}
    age = _parse_float(demo.get("age"))
    sex = _normalize_sex(demo.get("sex") or demo.get("gender"))

    sbp, dbp = _resolve_bp(current_visit, previous_visits)
    bmi = _resolve_omr_value("bmi", current_visit, previous_visits)
    egfr = _resolve_omr_value("egfr", current_visit, previous_visits)

    hba1c = _resolve_lab_value("hba1c", current_visit, previous_visits)
    glucose = _resolve_lab_value("glucose", current_visit, previous_visits)
    total_cholesterol = _resolve_lab_value("total_cholesterol", current_visit, previous_visits)
    ldl_c = _resolve_lab_value("ldl_c", current_visit, previous_visits)
    triglycerides = _resolve_lab_value("triglycerides", current_visit, previous_visits)
    creatinine = _resolve_lab_value("creatinine", current_visit, previous_visits)
    blood_urea_nitrogen = _resolve_lab_value(
        "blood_urea_nitrogen",
        current_visit,
        previous_visits,
    )
    c_reactive_protein = _resolve_lab_value("c_reactive_protein", current_visit, previous_visits)
    white_blood_cells = _resolve_lab_value("white_blood_cells", current_visit, previous_visits)
    hemoglobin = _resolve_lab_value("hemoglobin", current_visit, previous_visits)
    inr = _resolve_lab_value("inr", current_visit, previous_visits)
    aptt = _resolve_lab_value("aptt", current_visit, previous_visits)
    pt = _resolve_lab_value("pt", current_visit, previous_visits)

    history_htn = _has_condition(all_history, _is_hypertension_dx)
    heart_failure = _has_condition(all_history, _is_heart_failure_dx)
    diabetes = _has_condition(all_history, _is_diabetes_dx)
    afib = _has_condition(all_history, _is_afib_dx)
    prior_stroke = _has_condition(all_history, _is_prior_stroke_dx)
    prior_tia = _has_condition(all_history, _is_tia_dx)
    prior_stroke_tia = prior_stroke or prior_tia
    myocardial_infarction = _has_condition(all_history, _is_myocardial_infarction_dx)
    coronary_disease = _has_condition(all_history, _is_coronary_disease_dx)
    peripheral_vascular = _has_condition(all_history, _is_peripheral_vascular_dx)
    hyperlipidemia = _has_condition(all_history, _is_hyperlipidemia_dx)
    chronic_kidney_disease = _has_condition(all_history, _is_ckd_dx)
    acute_kidney_injury = _has_condition(all_history, _is_aki_dx)
    urinary_tract_infection = _has_condition(all_history, _is_uti_dx)
    pneumonia = _has_condition(all_history, _is_pneumonia_dx)
    anemia = _has_condition(all_history, _is_anemia_dx)
    sepsis = _has_condition(all_history, _is_sepsis_dx)

    vascular_disease = myocardial_infarction or peripheral_vascular
    cardiovascular_disease = (
        heart_failure or myocardial_infarction or coronary_disease or peripheral_vascular
    )
    lvh = _has_condition(all_history, _is_lvh_dx)

    hypertension_treatment = _has_antihypertensive_medication(current_visit)
    current_bp_high = (
        (sbp is not None and sbp >= 140.0) or (dbp is not None and dbp >= 90.0)
    )
    hypertension = bool(history_htn or hypertension_treatment or current_bp_high)

    smoking_status = _infer_smoking_status(previous_visits, current_visit)
    acute_neurological_evidence = _has_neurological_evidence(all_history)
    hospitalization_severity = bool(
        acute_kidney_injury
        or urinary_tract_infection
        or pneumonia
        or anemia
        or sepsis
        or (c_reactive_protein is not None and c_reactive_protein >= 10.0)
        or (white_blood_cells is not None and white_blood_cells >= 12.0)
        or (hemoglobin is not None and hemoglobin < 10.0)
        or (inr is not None and inr >= 1.5)
        or (aptt is not None and aptt >= 40.0)
        or _history_note_contains(all_history, SEVERITY_NOTE_KEYWORDS)
    )

    return {
        "patient_id": int(record["patient_id"]),
        "history_length": len(all_history),
        "snapshot_visit_id": int(current_visit.get("visit_id", -1) or -1),
        "age": age,
        "sex": sex,
        "systolic_bp": sbp,
        "diastolic_bp": dbp,
        "bmi": bmi,
        "egfr": egfr,
        "hba1c": hba1c,
        "glucose": glucose,
        "total_cholesterol": total_cholesterol,
        "ldl_c": ldl_c,
        "triglycerides": triglycerides,
        "creatinine": creatinine,
        "blood_urea_nitrogen": blood_urea_nitrogen,
        "c_reactive_protein": c_reactive_protein,
        "white_blood_cells": white_blood_cells,
        "hemoglobin": hemoglobin,
        "inr": inr,
        "aptt": aptt,
        "pt": pt,
        "hypertension_treatment": hypertension_treatment,
        "hypertension": hypertension,
        "history_hypertension": history_htn,
        "heart_failure": heart_failure,
        "diabetes": diabetes,
        "atrial_fibrillation": afib,
        "prior_stroke_tia": prior_stroke_tia,
        "prior_stroke": prior_stroke,
        "prior_tia": prior_tia,
        "vascular_disease": vascular_disease,
        "cardiovascular_disease": cardiovascular_disease,
        "myocardial_infarction": myocardial_infarction,
        "coronary_disease": coronary_disease,
        "peripheral_vascular_disease": peripheral_vascular,
        "hyperlipidemia": hyperlipidemia,
        "lvh": lvh,
        "current_smoker": True if smoking_status == "current" else False if smoking_status == "former_or_never" else None,
        "smoking_status": smoking_status,
        "chronic_kidney_disease": chronic_kidney_disease,
        "acute_kidney_injury": acute_kidney_injury,
        "urinary_tract_infection": urinary_tract_infection,
        "pneumonia": pneumonia,
        "anemia": anemia,
        "sepsis": sepsis,
        "acute_neurological_evidence": acute_neurological_evidence,
        "hospitalization_severity": hospitalization_severity,
    }


def derive_history_clinical_concepts(record: dict) -> dict[str, float]:
    features = extract_history_only_features(record)

    hypertension_burden = bool(
        features["hypertension"]
        or (features["systolic_bp"] is not None and features["systolic_bp"] >= 140.0)
        or (features["diastolic_bp"] is not None and features["diastolic_bp"] >= 90.0)
    )
    diabetes_glycemic_burden = bool(
        features["diabetes"]
        or (features["hba1c"] is not None and features["hba1c"] >= 6.5)
        or (features["glucose"] is not None and features["glucose"] >= 126.0)
    )
    cardioembolic_risk = bool(features["atrial_fibrillation"] or features["heart_failure"])
    atherosclerotic_burden = bool(
        features["vascular_disease"]
        or features["coronary_disease"]
        or features["hyperlipidemia"]
        or (features["total_cholesterol"] is not None and features["total_cholesterol"] >= 200.0)
        or (features["ldl_c"] is not None and features["ldl_c"] >= 130.0)
        or (features["triglycerides"] is not None and features["triglycerides"] >= 150.0)
    )
    renal_dysfunction = bool(
        features["chronic_kidney_disease"]
        or features["acute_kidney_injury"]
        or (features["creatinine"] is not None and features["creatinine"] >= 1.3)
        or (features["blood_urea_nitrogen"] is not None and features["blood_urea_nitrogen"] >= 20.0)
        or (features["egfr"] is not None and features["egfr"] < 60.0)
    )
    prior_cerebrovascular_disease = bool(features["prior_stroke_tia"])
    acute_neurological_evidence = bool(features["acute_neurological_evidence"])
    hospitalization_severity = bool(features["hospitalization_severity"])

    return {
        "hypertension_burden": float(hypertension_burden),
        "diabetes_glycemic_burden": float(diabetes_glycemic_burden),
        "cardioembolic_risk": float(cardioembolic_risk),
        "atherosclerotic_burden": float(atherosclerotic_burden),
        "renal_dysfunction": float(renal_dysfunction),
        "prior_cerebrovascular_disease": float(prior_cerebrovascular_disease),
        "acute_neurological_evidence": float(acute_neurological_evidence),
        "hospitalization_severity": float(hospitalization_severity),
    }


def _normalize_sex(value) -> str | None:
    text = str(value or "").strip().upper()
    if text == "M":
        return "male"
    if text == "F":
        return "female"
    return None


def _resolve_bp(current_visit: dict, history_visits: list[dict]) -> tuple[float | None, float | None]:
    current_map = _build_omr_map(current_visit)
    sbp = current_map.get("systolic_bp")
    dbp = current_map.get("diastolic_bp")
    if sbp is not None and dbp is not None:
        return sbp, dbp
    for visit in reversed(history_visits):
        omr_map = _build_omr_map(visit)
        prev_sbp = omr_map.get("systolic_bp")
        prev_dbp = omr_map.get("diastolic_bp")
        if sbp is None and prev_sbp is not None:
            sbp = prev_sbp
        if dbp is None and prev_dbp is not None:
            dbp = prev_dbp
        if sbp is not None and dbp is not None:
            break
    return sbp, dbp


def _resolve_omr_value(name: str, current_visit: dict, history_visits: list[dict]) -> float | None:
    value = _build_omr_map(current_visit).get(name)
    if value is not None:
        return value
    for visit in reversed(history_visits):
        value = _build_omr_map(visit).get(name)
        if value is not None:
            return value
    return None


def _resolve_lab_value(name: str, current_visit: dict, history_visits: list[dict]) -> float | None:
    current_map = _build_lab_map(current_visit)
    value = current_map.get(name)
    if value is not None:
        return value
    for visit in reversed(history_visits):
        value = _build_lab_map(visit).get(name)
        if value is not None:
            return value
    return None


def _build_lab_map(visit: dict) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for item in visit.get("labs", []) or []:
        name = str(item.get("name", "")).strip().lower()
        if not name:
            continue
        out[name] = _parse_float(item.get("value"))
    return out


def _build_omr_map(visit: dict) -> dict[str, float | None]:
    out = {
        "systolic_bp": None,
        "diastolic_bp": None,
        "bmi": None,
        "weight": None,
        "height": None,
        "egfr": None,
    }
    for item in visit.get("omr", []) or []:
        name = str(item.get("name", "")).strip().lower()
        if name not in DEFAULT_OMR_NAMES:
            continue
        raw_value = item.get("value")
        if name == "blood_pressure":
            sbp, dbp = _parse_bp(raw_value)
            out["systolic_bp"] = sbp
            out["diastolic_bp"] = dbp
            continue
        out[name] = _parse_float(raw_value)
    return out


def _parse_bp(value) -> tuple[float | None, float | None]:
    if value in (None, ""):
        return None, None
    text = str(value).strip()
    if "/" not in text:
        return None, None
    left, right = text.split("/", 1)
    return _parse_float(left), _parse_float(right)


def _parse_float(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        text = str(value).strip().replace(",", "")
        if not text:
            return None
        try:
            parsed = float(text)
        except (TypeError, ValueError):
            return None
    if parsed != parsed:
        return None
    return float(parsed)


def _has_condition(visits: Iterable[dict], matcher) -> bool:
    for visit in visits:
        for dx in visit.get("diagnoses_icd", []) or []:
            if matcher(dx):
                return True
    return False


def _has_antihypertensive_medication(visit: dict) -> bool:
    for med in visit.get("medications", []) or []:
        drug = _normalize_text(med.get("drug"))
        if any(keyword in drug for keyword in ANTIHYPERTENSIVE_KEYWORDS):
            return True
    return False


def _infer_smoking_status(history_visits: list[dict], current_visit: dict) -> str:
    all_visits = list(history_visits) + [current_visit]

    has_current_code = False
    has_former_code = False
    for visit in all_visits:
        for dx in visit.get("diagnoses_icd", []) or []:
            code_version, code_body = _split_code(dx.get("code"))
            if (code_version, code_body) in CURRENT_SMOKING_CODE_PATTERNS:
                has_current_code = True
            if (code_version, code_body) in FORMER_SMOKING_CODE_PATTERNS:
                has_former_code = True
            name = _normalize_text(dx.get("name") or dx.get("long_title"))
            if "nicotine dependence" in name or "tobacco use disorder" in name:
                has_current_code = True
            if "personal history of tobacco use" in name:
                has_former_code = True

    if has_current_code:
        return "current"
    if has_former_code:
        return "former_or_never"

    combined_text = "\n".join(_iter_note_texts(all_visits))
    if not combined_text:
        return "unknown"

    has_noncurrent = any(re.search(pattern, combined_text) for pattern in NONCURRENT_SMOKING_PATTERNS)
    has_current = any(re.search(pattern, combined_text) for pattern in CURRENT_SMOKING_PATTERNS)

    if has_current and not has_noncurrent:
        return "current"
    if has_noncurrent:
        return "former_or_never"
    return "unknown"


def _iter_note_texts(visits: Iterable[dict]) -> Iterable[str]:
    for visit in visits:
        notes = visit.get("notes", {}) or {}
        if isinstance(notes, dict):
            for value in notes.values():
                text = _normalize_text(value)
                if text:
                    yield text
        elif isinstance(notes, list):
            for item in notes:
                text = _normalize_text(item)
                if text:
                    yield text
        else:
            text = _normalize_text(notes)
            if text:
                yield text


def _split_code(value) -> tuple[str, str]:
    raw = str(value or "").strip().upper()
    if ":" in raw:
        version, code = raw.split(":", 1)
    else:
        version, code = "", raw
    return version, code.replace(".", "")


def _normalize_text(value) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def _is_hypertension_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("401", "402", "403", "404", "405")):
        return True
    if version == "10" and code.startswith(("I10", "I11", "I12", "I13", "I15", "O10", "O11", "O13", "O14", "O15", "O16")):
        return True
    return "hypertension" in name or "hypertensive" in name


def _is_diabetes_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("249", "250")):
        return True
    if version == "10" and code.startswith(("E08", "E09", "E10", "E11", "E13", "O24")):
        return True
    return "diabetes" in name


def _is_heart_failure_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("428", "40201", "40211", "40291", "40401", "40403", "40411", "40413", "40491", "40493")):
        return True
    if version == "10" and code.startswith(("I50", "I110", "I130", "I132")):
        return True
    return "heart failure" in name or "congestive heart failure" in name


def _is_afib_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("42731", "42732")):
        return True
    if version == "10" and code.startswith("I48"):
        return True
    return "atrial fibrillation" in name or "atrial flutter" in name


def _is_prior_stroke_tia_dx(dx: dict) -> bool:
    return _is_prior_stroke_dx(dx) or _is_tia_dx(dx)


def _is_tia_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith("435"):
        return True
    if version == "10" and code.startswith("G45"):
        return True
    return "transient ischemic attack" in name or " tia" in f" {name}"


def _is_prior_stroke_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("430", "431", "432", "433", "434", "436", "4371", "438")):
        return True
    if version == "10" and code.startswith(("I60", "I61", "I62", "I63", "I64", "I69")):
        return True
    if "cerebral infarction" in name:
        return True
    return (
        "subarachnoid hemorrhage" in name
        or "intracerebral hemorrhage" in name
        or "stroke" in name
        or "cerebrovascular accident" in name
    )


def _is_myocardial_infarction_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("410", "412")):
        return True
    if version == "10" and code.startswith(("I21", "I22", "I252")):
        return True
    return "myocardial infarction" in name or "old myocardial infarction" in name


def _is_coronary_disease_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("411", "413", "414")):
        return True
    if version == "10" and code.startswith(("I20", "I24", "I25")):
        return True
    return (
        "coronary artery disease" in name
        or "coronary atherosclerosis" in name
        or "ischemic heart disease" in name
        or "angina pectoris" in name
    )


def _is_peripheral_vascular_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("440", "441", "4439", "444", "4471")):
        return True
    if version == "10" and code.startswith(("I70", "I71", "I73", "I74")):
        return True
    return (
        "peripheral vascular" in name
        or "peripheral artery disease" in name
        or "aortic atherosclerosis" in name
        or "atherosclerosis of aorta" in name
        or "aortic plaque" in name
    )


def _is_lvh_dx(dx: dict) -> bool:
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    return "left ventricular hypertrophy" in name or "ventricular hypertrophy" in name


def _is_hyperlipidemia_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("2720", "2721", "2722", "2724")):
        return True
    if version == "10" and code.startswith(("E780", "E781", "E782", "E783", "E785")):
        return True
    return (
        "hyperlipidemia" in name
        or "hypercholesterolemia" in name
        or "dyslipidemia" in name
    )


def _is_ckd_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("585", "586")):
        return True
    if version == "10" and code.startswith(("N18", "N19")):
        return True
    return (
        "chronic kidney disease" in name
        or "end stage renal disease" in name
        or "renal failure" in name
    )


def _is_aki_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith("584"):
        return True
    if version == "10" and code.startswith("N17"):
        return True
    return "acute kidney injury" in name or "acute kidney failure" in name


def _is_uti_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("5990", "590", "595")):
        return True
    if version == "10" and code.startswith(("N39", "N10", "N12", "N30")):
        return True
    return "urinary tract infection" in name or "uti" in name


def _is_pneumonia_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("480", "481", "482", "483", "484", "485", "486", "507")):
        return True
    if version == "10" and code.startswith(("J12", "J13", "J14", "J15", "J16", "J17", "J18", "J69")):
        return True
    return "pneumonia" in name or "aspiration pneumonitis" in name


def _is_anemia_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("280", "281", "282", "283", "284", "285")):
        return True
    if version == "10" and code.startswith(("D50", "D51", "D52", "D53", "D55", "D56", "D57", "D58", "D59", "D60", "D61", "D62", "D63", "D64")):
        return True
    return "anemia" in name or "posthemorrhagic anemia" in name


def _is_sepsis_dx(dx: dict) -> bool:
    version, code = _split_code(dx.get("code"))
    name = _normalize_text(dx.get("name") or dx.get("long_title"))
    if version == "9" and code.startswith(("038", "78552", "99591", "99592")):
        return True
    if version == "10" and code.startswith(("A40", "A41", "R652", "R572")):
        return True
    return "sepsis" in name or "septic shock" in name


def _has_neurological_evidence(visits: Iterable[dict]) -> bool:
    for visit in visits:
        for dx in visit.get("diagnoses_icd", []) or []:
            name = _normalize_text(dx.get("name") or dx.get("long_title"))
            if any(keyword in name for keyword in ACUTE_NEURO_KEYWORDS):
                return True
        if _history_note_contains([visit], ACUTE_NEURO_KEYWORDS):
            return True
    return False


def _history_note_contains(visits: Iterable[dict], keywords: Iterable[str]) -> bool:
    keyword_list = tuple(str(keyword).strip().lower() for keyword in keywords if str(keyword).strip())
    if not keyword_list:
        return False
    for text in _iter_note_texts(visits):
        if any(keyword in text for keyword in keyword_list):
            return True
    return False
