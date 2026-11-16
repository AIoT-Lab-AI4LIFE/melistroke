"""Project encounter-local source facts into modality blocks and input views.

Label-derived states and selective-LLM conclusions never enter model inputs.
Existing exports have no item availability timestamps: proxy views say so.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy

from src.bachmai_analysis.cleaning import (
    birth_year,
    clean_text,
    code_list,
    folded,
    normalize_sex,
)
from src.bachmai_analysis.v2.rules import FIRST, RECURRENT, assertion, old_context
from src.bachmai_analysis.v2.sources import CLINICAL_FIELDS, sha

from . import VERSION
from .clinical import LATE, mask_dates
from .io import instant, time_value

MODALITIES = (
    "demographics",
    "diagnoses",
    "clinical_history",
    "vital_signs_and_anthropometrics",
    "laboratory_results",
    "medications",
    "procedures_and_interventions",
    "imaging",
    "electrocardiography",
    "neurological_assessments",
    "lifestyle_and_function",
    "clinical_notes",
)
ASSESSMENT_FIELDS = frozenset(
    {
        "ptPathologicalHistory",
        "ptPathologicalHistoryFamily",
        "hospitalizationReason",
        "hospitalizeReasonName",
        "pathologicalProcess",
        "clinicalSigns",
        "fullExam",
        "partExam",
    }
)
NOTE_STAGE = {
    **{k: "assessment_field_proxy" for k in ASSESSMENT_FIELDS},
    "clinicalNote": "whole_encounter_summary",
    "icdName": "final_diagnosis",
    "icdText": "final_diagnosis",
    "inIcdName": "admission_diagnosis",
    "inIcdText": "admission_diagnosis",
    "transferInIcdName": "referral",
    "treatmentDirection": "treatment_plan_or_summary",
    "subclinicalResult": "investigation_summary",
}
VITALS = {
    "bloodPressureMax": ("systolic_bp", "mmHg"),
    "bloodPressureMin": ("diastolic_bp", "mmHg"),
    "pulse": ("pulse", "beats/min"),
    "temperature": ("temperature", "degC"),
    "weight": ("weight_kg", "kg"),
    "height": ("height_cm", "cm"),
    "spo2": ("spo2", "%"),
    "virBmi": ("bmi_recorded", "kg/m2"),
}


def finite(value):
    return (
        value is not None and isinstance(value, (int, float)) and math.isfinite(value)
    )


def _unique_values(items, field):
    values = [
        x["record"].get(field) for x in items if clean_text(x["record"].get(field))
    ]
    return {clean_text(v): v for v in values}


def _local_demographics(items, admit):
    years = {birth_year(x["record"].get("patientDob")) for x in items} - {None}
    sexes = {normalize_sex(x["record"].get("patientGenderName")) for x in items} - {
        "Unknown"
    }
    age = None
    if len(years) == 1 and admit:
        n = int(admit[:4]) - next(iter(years))
        if 0 <= n <= 110:
            age = n
    result = {
        "age_at_encounter_years": age,
        "age_precision": "year_only" if age is not None else "unknown",
        "recorded_sex": next(iter(sexes)).lower() if len(sexes) == 1 else "unknown",
        "available_time": None,
        "as_of_time": admit,
        "availability_basis": "encounter_local_export; no item timestamp",
        "conflicts": [
            k for k, v in (("birth_year", years), ("sex", sexes)) if len(v) > 1
        ],
    }
    # No cross-encounter repair using information obtained in a later visit.
    for source, target in (
        ("ethnicName", "ethnicity_name"),
        ("provinceCode", "residence_province_code"),
        ("careerName", "occupation_name"),
    ):
        values = _unique_values(items, source)
        result[target] = next(iter(values)) if len(values) == 1 else None
    result["capture_status"] = (
        "partial" if age is not None or len(sexes) == 1 else "unknown"
    )
    return result


def project(record, row, segments, evidence):
    """Return canonical source data plus a clinical-only candidate feature view."""
    items = record["_source_records"]
    start = time_value(record.get("inTime"))
    end = time_value(record.get("outTime"))
    if (
        instant(start["value"])
        and instant(end["value"])
        and instant(end["value"]) < instant(start["value"])
    ):
        end = {
            "value": None,
            "precision": "unknown",
            "timezone_basis": "invalid_negative_stay",
        }
    blocks = {
        name: {"capture_status": "not_exported", "records": []} for name in MODALITIES
    }
    blocks["demographics"] = _local_demographics(items, start["value"])
    eid = row["encounter_id"]
    seen = {k: set() for k in MODALITIES}

    def add(modality, payload, fields=(), origin="source_export"):
        key = sha([modality, payload, sorted(fields)])
        if key in seen[modality]:
            return
        seen[modality].add(key)
        blocks[modality]["capture_status"] = "partial"
        blocks[modality]["records"].append(
            {
                "record_id": "r_" + sha([eid, key])[:20],
                **payload,
                "source_fields": sorted(fields),
                "record_origin": origin,
                "available_time": None,
                "measurement_time": None,
                "availability_basis": "unknown_item_time",
            }
        )

    # Preserve distinct field versions; none is assigned the date of an earlier export.
    for item in items:
        source = item["record"]
        for field in CLINICAL_FIELDS:
            text = clean_text(source.get(field))
            if not text:
                continue
            stage = NOTE_STAGE.get(field, "unknown")
            payload = {"text": text, "document_stage": stage}
            add("clinical_notes", payload, [field])
            if field in ("ptPathologicalHistory", "ptPathologicalHistoryFamily"):
                add(
                    "clinical_history",
                    {
                        "text": text,
                        "subject": "family" if field.endswith("Family") else "patient",
                    },
                    [field],
                )
            if field == "subclinicalResult":
                # A mixed summary is not a timestamped result series. Attach
                # its text to relevant modalities without inventing measurements.
                folded_text = folded(text)
                for modality, pattern in (
                    (
                        "imaging",
                        r"\bmri\b|\bct\b|\bclvt\b|cong huong tu|cat lop|chup|sieu am",
                    ),
                    (
                        "laboratory_results",
                        r"glucose|creatinin|hba1c|cholesterol|triglycerid|\bldl\b|\bhdl\b|\bwbc\b|\bhgb\b|hemoglobin|tieu cau|bach cau|hong cau|xet nghiem",
                    ),
                    ("electrocardiography", r"\becg\b|dien tam do|dien tim"),
                ):
                    if re.search(pattern, folded_text):
                        add(
                            modality,
                            {
                                "report_text": text,
                                "report_scope": "mixed_investigation_summary",
                                "numeric_series_available": False,
                            },
                            [field],
                        )
        for code_field, text_field, stage in (
            ("icdCode", "icdName", "discharge"),
            ("icdSubCode", "icdText", "discharge_secondary"),
            ("inIcdCode", "inIcdName", "admission"),
            ("inIcdSubCode", "inIcdText", "admission_secondary"),
            ("hospitalizeReasonCode", "hospitalizeReasonName", "admission_reason"),
        ):
            codes = code_list(source.get(code_field))
            if codes or clean_text(source.get(text_field)):
                add(
                    "diagnoses",
                    {
                        "codes": codes,
                        "code_system": "ICD-10",
                        "display_text": clean_text(source.get(text_field)) or None,
                        "diagnosis_stage": stage,
                    },
                    [code_field, text_field],
                )
    for field, (variable, unit) in VITALS.items():
        if finite(row.get(variable)):
            add(
                "vital_signs_and_anthropometrics",
                {
                    "name": variable,
                    "value": row[variable],
                    "unit": unit,
                    "unit_basis": "source_field_convention",
                    "original_values": list(_unique_values(items, field)),
                    "clinical_timing": "unspecified_encounter_measurement",
                },
                [field],
                "rule_normalization",
            )
    # Never use accepted LLM additions as predictor features. Structured scores
    # below must have literal rule evidence, with its actual source fields.
    for variable in (
        "nihss_admission",
        "gcs_admission",
        "mrs_premorbid",
        "mrs_discharge",
    ):
        ev = [
            x for x in evidence if x["variable"] == variable and x["method"] == "rule"
        ]
        if finite(row.get(variable)) and ev:
            add(
                "neurological_assessments",
                {
                    "name": variable,
                    "value": row[variable],
                    "evidence_ids": sorted({x["evidence_id"] for x in ev}),
                },
                [x["field"] for x in ev],
                "rule_extraction",
            )
    # Lab text remains available in the notes. The analysis summary is not a
    # measurement series: do not export its single representative lab_* values.
    for variable, modality in (
        ("ivt", "procedures_and_interventions"),
        ("evt", "procedures_and_interventions"),
        ("rehabilitation", "procedures_and_interventions"),
        ("antiplatelet", "medications"),
        ("anticoagulant", "medications"),
        ("statin", "medications"),
        ("smoking", "lifestyle_and_function"),
        ("alcohol", "lifestyle_and_function"),
    ):
        ev = [
            x for x in evidence if x["variable"] == variable and x["method"] == "rule"
        ]
        if ev and row.get(variable) not in (None, "Unknown", "Conflicting"):
            add(
                modality,
                {
                    "name": variable,
                    "status": row[variable],
                    "evidence_ids": sorted({x["evidence_id"] for x in ev}),
                },
                [x["field"] for x in ev],
                "rule_extraction",
            )
    full = {
        "encounter_id": eid,
        "patient_id": row["patient_id"],
        "modalities": blocks,
        "missingness_policy": "not_exported_is_not_clinically_absent",
    }
    canonical = {
        "schema_version": "bachmai-recurrence-" + VERSION,
        "encounter_id": eid,
        "patient_id": row["patient_id"],
        "encounter": {
            "start_time": start["value"],
            "start_time_precision": start["precision"],
            "end_time": end["value"],
            "end_time_precision": end["precision"],
            "timezone_basis": start["timezone_basis"],
            "encounter_kind": row["encounter_kind"],
        },
        "modalities": deepcopy(blocks),
        "data_quality": {
            "quarantined": row["quarantined"],
            "conflict_fields": row["conflict_fields"],
            "item_availability_unknown": True,
            "deidentification_timeline_consistency": "not_verified",
        },
    }
    return canonical, full


def assessment_view(full):
    """A source-field proxy, explicitly not a certified admission-time snapshot."""
    view = deepcopy(full)
    summaries = {
        folded(mask_dates(r.get("text", "")))
        for r in full["modalities"]["clinical_notes"]["records"]
        if "clinicalNote" in r["source_fields"]
    }
    for modality, block in view["modalities"].items():
        if modality == "demographics":
            continue
        # Untimed vitals, mixed investigations, diagnosis and summary-derived
        # scores are intentionally not admitted by their clinical plausibility.
        records = [
            r
            for r in block["records"]
            if r["source_fields"]
            and set(r["source_fields"]).issubset(ASSESSMENT_FIELDS)
            and not discloses_current_label(r)
        ]
        cleaned = []
        for r in records:
            if modality == "neurological_assessments" and r.get("name") not in (
                "nihss_admission",
                "gcs_admission",
                "mrs_premorbid",
            ):
                continue
            if modality in ("medications", "procedures_and_interventions") and not set(
                r["source_fields"]
            ).issubset({"ptPathologicalHistory"}):
                continue
            if (
                "clinicalSigns" in r["source_fields"]
                and folded(mask_dates(r.get("text", ""))) in summaries
            ):
                continue
            r = deepcopy(r)
            for key in ("text", "report_text"):
                if key in r:
                    text = r[key]
                    late = LATE.search(folded(text))
                    if late:
                        text = text[: late.start()].strip()
                    r[key] = mask_dates(text)
            if "text" in r and not r["text"]:
                continue
            cleaned.append(r)
        records = cleaned
        block["records"] = records
        block["capture_status"] = "partial" if records else "not_exported"
    view["feature_policy"] = "assessment_content_filtered_proxy_v2"
    view["temporal_certification"] = (
        "source_field_proxy_only; item timestamps unavailable"
    )
    return view


def history_view(full):
    """Preserve past clinical facts, redact unverified narrative calendar dates."""
    view = deepcopy(full)
    for block in view["modalities"].values():
        seen, records = set(), []
        for r in block.get("records", []):
            for key in ("text", "report_text", "display_text"):
                if isinstance(r.get(key), str):
                    r[key] = mask_dates(r[key])
            signature = sha(
                {k: v for k, v in r.items() if k not in ("record_id", "evidence_ids")}
            )
            if signature not in seen:
                records.append(r)
                seen.add(signature)
        if "records" in block:
            block["records"] = records
    view["feature_policy"] = "completed_encounter_redacted_dates_proxy_v2"
    return view


def discloses_current_label(record):
    """Exclude overt current first/recurrent conclusions, retain old history."""
    if set(record["source_fields"]).issubset(
        {"ptPathologicalHistory", "ptPathologicalHistoryFamily"}
    ):
        return False
    text = folded(record.get("text", ""))
    for pattern in (RECURRENT, FIRST):
        for match in pattern.finditer(text):
            if assertion(text, match) == "Present" and not old_context(
                text, match, {"section": "current"}
            ):
                return True
    return False


def informative(view):
    # Demographics alone are not a usable current clinical assessment/history.
    return any(
        block.get("records")
        for name, block in view["modalities"].items()
        if name != "demographics"
    )
