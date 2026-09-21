"""Leakage-safe adapter from the internal cohorts to the formula extractor.

The shared formula extractor expects vital signs in an ``omr`` list and
canonical US laboratory units. Admission-v3 instead stores vitals in
``visit['vitals']`` and already writes lipids in mg/dL. Older internal cohorts
stored vitals as ``vital_*`` lab rows and sometimes retained mmol/L lipids.
This adapter supports both schemas without reading the index/label visit.
"""

from __future__ import annotations

import copy
import re
from typing import Any


LEGACY_VITAL_TO_OMR = {
    "vital_sbp": "systolic_bp",
    "vital_dbp": "diastolic_bp",
    "vital_bmi": "bmi",
    "vital_weight": "weight",
    "vital_height": "height",
}
ADMISSION_VITAL_TO_OMR = {
    "bloodPressureMax": "systolic_bp",
    "bloodPressureMin": "diastolic_bp",
    "virBmi": "bmi",
    "weight": "weight",
    "height": "height",
}
LAB_UNIT_TO_US = {"total_cholesterol": 38.67, "ldl_c": 38.67}

# Positive exact-name evidence is safe to use; absence remains undocumented and
# is never interpreted as proof that the patient was untreated.
ANTIHYPERTENSIVE_NAMES = (
    "amlodipine", "nifedipine", "diltiazem", "verapamil",
    "lisinopril", "enalapril", "captopril", "perindopril", "ramipril",
    "losartan", "valsartan", "irbesartan", "candesartan", "telmisartan",
    "metoprolol", "atenolol", "bisoprolol", "carvedilol", "nebivolol",
    "hydrochlorothiazide", "chlorthalidone", "indapamide", "furosemide",
    "spironolactone", "hydralazine", "clonidine", "methyldopa",
)

VN_NONCURRENT_SMOKING = (
    r"kh[ôo]ng\s+h[úu]t\s+thu[ốo]c",
    r"kh[ôo]ng\s+h[úu]t",
    r"[đd][ãa]\s+b[ỏo]\s+thu[ốo]c",
    r"b[ỏo]\s+thu[ốo]c\s+l[áa]",
    r"ng[uư]ng\s+h[úu]t\s+thu[ốo]c",
)
VN_CURRENT_SMOKING = (
    r"h[úu]t\s+thu[ốo]c\s+l[áa]",
    r"[đd]ang\s+h[úu]t\s+thu[ốo]c",
    r"nghi[ệe]n\s+thu[ốo]c\s+l[áa]",
    r"h[úu]t\s+thu[ốo]c",
    r"nghi[ệe]n\s+thu[ốo]c\s+l[àa]o",
)


def desegment(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("_", " "))


def adapt_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy shaped for ``extract_history_only_features``."""
    out = copy.deepcopy(record)
    if "__input_visits_truncated__" in out:
        # Use exactly the temporal window selected by load_haced_bundle.
        out["input_visits"] = copy.deepcopy(out["__input_visits_truncated__"])
    for visit in out.get("input_visits", []) or []:
        _add_omr_from_vitals(visit)
        _convert_lab_units(visit)
        _add_documented_antihypertensives(visit)
        for field in ("notes", "notes_vi"):
            notes = visit.get(field)
            if isinstance(notes, dict):
                visit[field] = {key: desegment(value) for key, value in notes.items()}
    return out


def _numeric(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed == parsed else None


def _add_omr_from_vitals(visit: dict[str, Any]) -> None:
    values: dict[str, float] = {}
    for key, raw in (visit.get("vitals") or {}).items():
        target = ADMISSION_VITAL_TO_OMR.get(str(key))
        value = _numeric(raw)
        if target is not None and value is not None:
            values[target] = value
    for item in visit.get("labs", []) or []:
        target = LEGACY_VITAL_TO_OMR.get(str(item.get("name", "")).strip())
        value = _numeric(item.get("value"))
        if target is not None and value is not None and target not in values:
            values[target] = value

    existing = list(visit.get("omr", []) or [])
    existing_names = {str(item.get("name", "")).strip().lower() for item in existing}
    sbp, dbp = values.get("systolic_bp"), values.get("diastolic_bp")
    if sbp is not None and dbp is not None and "blood_pressure" not in existing_names:
        existing.append({"name": "blood_pressure", "value": f"{sbp:g}/{dbp:g}"})
    for name in ("bmi", "weight", "height"):
        if values.get(name) is not None and name not in existing_names:
            existing.append({"name": name, "value": values[name]})
    if existing:
        visit["omr"] = existing


def _convert_lab_units(visit: dict[str, Any]) -> None:
    """Convert only lipids demonstrably expressed in mmol/L."""
    for item in visit.get("labs", []) or []:
        name = str(item.get("name", "")).strip()
        factor = LAB_UNIT_TO_US.get(name)
        if factor is None:
            continue
        value = _numeric(item.get("value"))
        if value is None:
            continue
        unit = str(item.get("unit") or item.get("raw_unit") or "").strip().lower()
        explicit_mmol = "mmol" in unit
        # Legacy unitless internal rows used mmol/L-scale values. Values already
        # in mg/dL are well above these conservative cutoffs.
        unitless_mmol = not unit and value <= (20.0 if name == "total_cholesterol" else 15.0)
        if explicit_mmol or unitless_mmol:
            item["value"] = value * factor
            item["unit"] = "mg/dL"


def _iter_note_text(visit: dict[str, Any]):
    for field in ("notes", "notes_vi"):
        notes = visit.get(field) or {}
        if isinstance(notes, dict):
            yield from (str(value) for value in notes.values())
        elif isinstance(notes, list):
            yield from (str(value) for value in notes)
        else:
            yield str(notes)


def _add_documented_antihypertensives(visit: dict[str, Any]) -> None:
    existing = list(visit.get("medications", []) or [])
    known = {str(item.get("drug", "")).strip().lower() for item in existing}
    text = " ".join(_iter_note_text(visit)).lower()
    for drug in ANTIHYPERTENSIVE_NAMES:
        if drug in text and drug not in known:
            existing.append({"drug": drug, "source": "history_note_exact_name"})
    if existing:
        visit["medications"] = existing


def resolve_vietnamese_smoking(record: dict[str, Any], extractor_status: str | None) -> str | None:
    """Use retained Vietnamese text only when English/code rules found nothing."""
    if extractor_status not in (None, "unknown"):
        return extractor_status
    blob = " ".join(
        desegment(text).lower()
        for visit in record.get("input_visits", []) or []
        for text in _iter_note_text(visit)
    )
    if not blob:
        return extractor_status
    if any(re.search(pattern, blob) for pattern in VN_NONCURRENT_SMOKING):
        return "former_or_never"
    if any(re.search(pattern, blob) for pattern in VN_CURRENT_SMOKING):
        return "current"
    return extractor_status


def has_documented_antihypertensive_treatment(record: dict[str, Any]) -> bool:
    """Whether the latest history visit positively documents an antihypertensive.

    Framingham needs treatment status at the prediction snapshot.  An arbitrary
    medication, or an antihypertensive mentioned only in an older encounter,
    is not sufficient evidence.  Absence remains *unknown* and is reported as
    an assumption by the calculator rather than silently treated as observed.
    """

    adapted = adapt_record(record)
    visits = list(adapted.get("input_visits", []) or [])
    if not visits:
        return False
    for medication in visits[-1].get("medications", []) or []:
        drug = str(medication.get("drug", "")).strip().lower()
        if any(name in drug for name in ANTIHYPERTENSIVE_NAMES):
            return True
    return False
