"""Reshape an internal-cohort record into the schema feature_extractor expects.

feature_extractor.py was written against MIMIC-IV and is copied here byte for
byte, formulas and all. Rather than edit it, this module rewrites the record so
the untouched extractor sees what it was written for. Four differences have to
be bridged, and each one is a property of how the internal cohort was built, not
a choice about the formulas:

1. No OMR channel. tools/build_internal_dataset.py writes vital signs into the
   same `labs` list as laboratory values, under `vital_sbp`, `vital_dbp` and
   `vital_bmi`. _build_omr_map only reads `visit["omr"]` and expects blood
   pressure as one "SBP/DBP" string, so the adapter synthesises that list.
   Without it Framingham has no systolic_bp and is unscorable for every patient,
   and Brain Care loses both its blood-pressure and BMI components.

2. Laboratory units. The cohort was built with --lab-units native, so
   cholesterol and LDL are in mmol/L. Brain Care compares them against 190 and
   70 mg/dL, and a mmol/L value clears both thresholds unconditionally, which
   would silently hand every patient a full cholesterol point. The conversion
   factor is the one tools/build_internal_dataset.py uses for --lab-units mimic.
   Framingham and CHA2DS2-VASc read no laboratory values, so neither is touched.

3. Word-segmented Vietnamese notes. The dataset is built with --word-segment for
   the PhoBERT-family encoder, so "hut thuoc" is stored as "hut_thuoc". Notes are
   de-segmented before the extractor's keyword passes run.

4. Smoking status. The extractor's patterns and ICD codes are English and
   ICD-9/10 smoking codes that this cohort does not carry, so it always returns
   "unknown". Vietnamese phrases are checked afterwards and only override that
   "unknown"; a status the extractor already resolved is never overwritten.

Two gaps are left as they are, because filling them would invent data:

* No medication channel exists, so `hypertension_treatment` stays False and
  Framingham always reads the untreated systolic-blood-pressure table. For a
  treated hypertensive this understates the score.
* eGFR is absent. None of the three calculators use it.
"""

from __future__ import annotations

import copy
import re
from typing import Any

# tools/build_internal_dataset.py::VITAL_CHANNEL_NAMES, inverted.
VITAL_TO_OMR = {"vital_sbp": "systolic_bp", "vital_dbp": "diastolic_bp", "vital_bmi": "bmi"}

# mmol/L -> mg/dL, same factors as build_internal_dataset.py::LAB_UNIT_TO_MIMIC.
# Only the concepts a calculator actually reads in US units are listed.
LAB_UNIT_TO_US = {"total_cholesterol": 38.67, "ldl_c": 38.67}

# Checked only when the extractor returns "unknown". Non-current is tested
# first: "khong hut thuoc" contains "hut thuoc".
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
    """Undo underthesea word segmentation so phrase patterns can match."""
    return re.sub(r"\s+", " ", str(text or "").replace("_", " "))


def adapt_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `record` shaped like a MIMIC-IV record."""
    out = copy.deepcopy(record)
    for visit in out.get("input_visits", []) or []:
        _add_omr_from_vitals(visit)
        _convert_lab_units(visit)
        notes = visit.get("notes")
        if isinstance(notes, dict):
            visit["notes"] = {k: desegment(v) for k, v in notes.items()}
    return out


def _add_omr_from_vitals(visit: dict[str, Any]) -> None:
    values: dict[str, float] = {}
    for item in visit.get("labs", []) or []:
        target = VITAL_TO_OMR.get(str(item.get("name", "")).strip())
        if target is None:
            continue
        try:
            values[target] = float(item["value"])
        except (TypeError, ValueError, KeyError):
            continue
    omr: list[dict[str, Any]] = []
    sbp, dbp = values.get("systolic_bp"), values.get("diastolic_bp")
    if sbp is not None and dbp is not None:
        # _build_omr_map only reads blood pressure through _parse_bp, which needs
        # a single "SBP/DBP" string, and drops the pair if either side is absent.
        omr.append({"name": "blood_pressure", "value": f"{sbp:g}/{dbp:g}"})
    if values.get("bmi") is not None:
        omr.append({"name": "bmi", "value": values["bmi"]})
    if omr:
        visit["omr"] = omr


def _convert_lab_units(visit: dict[str, Any]) -> None:
    for item in visit.get("labs", []) or []:
        factor = LAB_UNIT_TO_US.get(str(item.get("name", "")).strip())
        if factor is None:
            continue
        try:
            item["value"] = float(item["value"]) * factor
        except (TypeError, ValueError, KeyError):
            continue


def resolve_vietnamese_smoking(record: dict[str, Any], extractor_status: str | None) -> str | None:
    """Fill in smoking status only when the English extractor found nothing."""
    if extractor_status not in (None, "unknown"):
        return extractor_status
    blob = " ".join(
        desegment(text).lower()
        for visit in record.get("input_visits", []) or []
        for text in (visit.get("notes") or {}).values()
    )
    if not blob:
        return extractor_status
    if any(re.search(p, blob) for p in VN_NONCURRENT_SMOKING):
        return "former_or_never"
    if any(re.search(p, blob) for p in VN_CURRENT_SMOKING):
        return "current"
    return extractor_status
