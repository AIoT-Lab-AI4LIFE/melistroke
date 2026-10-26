"""Versioned, conservative mapping from clinical events to HACED visit inputs."""
from __future__ import annotations

import base64
import binascii
import re
from collections import defaultdict
from datetime import date, datetime, timezone
from math import isfinite
from statistics import median

from .metadata import LAB_CANONICAL_UNITS
from .schemas import ClinicalContext, PredictionRequest

CONCEPT_SYSTEM = "https://fhir.meliq.ai/CodeSystem/clinical-concept"
ADAPTER_VERSION = "fhir-stroke-1"


def parse_time(value):
    if not isinstance(value, str) or "T" not in value:
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result.astimezone(timezone.utc) if result.tzinfo else None
    except ValueError:
        return None


def ref(value):
    return value.get("reference") if isinstance(value, dict) else None


def coding(concept):
    return concept.get("coding", []) if isinstance(concept, dict) else []


def canonical_unit(name, unit):
    if not isinstance(unit, str):
        return None
    aliases = {"s": "sec", "seconds": "sec", "K/uL": "10^9/L", "10*9/L": "10^9/L", "10^3/uL": "10^9/L"}
    if name == "inr" and unit == "1":
        return "ratio"
    return aliases.get(unit, unit)


def context_to_request(context: dict, catalog: dict, *, max_visits=50):
    if not context.get("query_complete"):
        raise ValueError("Hồ sơ chưa được lấy đầy đủ")
    entries = context.get("entries", [])
    patient = next((e["resource"] for e in entries if e["resource"].get("resourceType") == "Patient"), None)
    if patient is None or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", patient.get("birthDate", "")):
        raise ValueError("Cần ngày sinh đầy đủ để tính tuổi tại mỗi lần khám")
    birth = date.fromisoformat(patient["birthDate"])
    sex = {"male": "M", "female": "F"}.get(patient.get("gender"), "UNKNOWN")
    index = parse_time(context.get("index_time"))
    if index is None:
        raise ValueError("index_time cần timezone")
    warnings = list(context.get("warnings", []))
    entries = sorted(entries, key=lambda e: (parse_time(e["resource"].get("effectiveDateTime")) or parse_time(e.get("available_at_origin")) or datetime.min.replace(tzinfo=timezone.utc), e["version_ref"]))
    concepts = {(CONCEPT_SYSTEM, key): key for key in LAB_CANONICAL_UNITS}
    for key in ClinicalContext.model_fields:
        concepts[(CONCEPT_SYSTEM, key)] = key
    concepts.update({(m["system"], m["code"]): m["concept"] for m in catalog.get("mappings", [])})
    used = {e["version_ref"] for e in entries if e["resource"].get("resourceType") == "Patient"}
    visits = []
    for entry in entries:
        encounter = entry["resource"]
        if encounter.get("resourceType") != "Encounter" or encounter.get("status") != "finished":
            continue
        start = parse_time(encounter.get("period", {}).get("start"))
        end = parse_time(encounter.get("period", {}).get("end"))
        if start is None or end is None or not start <= end < index:
            warnings.append({"code": "encounter-ineligible", "reference": entry["version_ref"]})
            continue
        age = start.year - birth.year - ((start.month, start.day) < (birth.month, birth.day))
        if not 0 <= age <= 120:
            raise ValueError("Tuổi không hợp lệ tại thời điểm khám")
        visits.append({"visit_id": encounter["id"], "admit_time": start.isoformat(), "discharge_time": end.isoformat(), "demographics": {"age": age, "sex": sex, "race": "OTHER"}, "diagnoses_icd": [], "labs": [], "notes_vi": {}, "note_meta": {}, "clinical_context": {}, "medications": [], "visit_context": {"source": "melidata", "version_ref": entry["version_ref"]}})
    visits.sort(key=lambda v: (v["admit_time"], v["discharge_time"]))
    if len(visits) > max_visits:
        warnings.append({"code": "older-visits-excluded", "count": len(visits) - max_visits})
        visits = visits[-max_visits:]
    if not visits:
        raise ValueError("Chưa có lượt khám đã kết thúc hợp lệ trước thời điểm dự đoán")
    by_id = {v["visit_id"]: v for v in visits}
    used.update(v["visit_context"]["version_ref"] for v in visits)
    labs = defaultdict(list)
    notes = defaultdict(list)
    for entry in entries:
        resource = entry["resource"]
        encounter_ref = ref(resource.get("encounter"))
        if resource.get("resourceType") == "DocumentReference":
            encounter_refs = resource.get("context", {}).get("encounter", [])
            encounter_ref = ref(encounter_refs[0]) if encounter_refs else None
        visit = by_id.get(encounter_ref.split("/")[1] if encounter_ref and encounter_ref.startswith("Encounter/") else "")
        if visit is None:
            continue
        kind = resource.get("resourceType")
        version_ref = entry["version_ref"]
        if kind == "Condition":
            if any(c.get("code") in {"refuted", "entered-in-error"} for c in coding(resource.get("verificationStatus"))):
                continue
            for c in coding(resource.get("code")):
                system = c.get("system", "")
                version = "10" if system in {"http://hl7.org/fhir/sid/icd-10", "http://hl7.org/fhir/sid/icd-10-cm"} else "9" if system == "http://hl7.org/fhir/sid/icd-9-cm" else None
                if version and c.get("code"):
                    visit["diagnoses_icd"].append({"code": f'{version}:{c["code"]}'})
                    used.add(version_ref)
        elif kind == "Observation":
            measured = parse_time(resource.get("effectiveDateTime") or resource.get("effectiveInstant"))
            if measured is None or not parse_time(visit["admit_time"]) <= measured <= parse_time(visit["discharge_time"]):
                warnings.append({"code": "observation-time-ineligible", "reference": version_ref})
                continue
            values = [resource] + resource.get("component", [])
            for value in values:
                name = next((concepts[(c.get("system"), c.get("code"))] for c in coding(value.get("code")) if (c.get("system"), c.get("code")) in concepts), None)
                quantity = value.get("valueQuantity", {})
                if name in LAB_CANONICAL_UNITS:
                    number, unit = quantity.get("value"), quantity.get("code") or quantity.get("unit")
                    if not isinstance(number, (int, float)) or isinstance(number, bool) or not isfinite(number) or canonical_unit(name, unit) != LAB_CANONICAL_UNITS[name]:
                        warnings.append({"code": "lab-unit-or-value-unsupported", "reference": version_ref, "lab": name})
                        continue
                    ranges = value.get("referenceRange") or resource.get("referenceRange") or []
                    interval = ranges[0] if ranges else {}
                    labs[(visit["visit_id"], name)].append((measured, float(number), interval, entry.get("source_key")))
                    used.add(version_ref)
                elif name in ClinicalContext.model_fields and name != "recorded_at":
                    number = value.get("valueBoolean", value.get("valueString", quantity.get("value")))
                    if number is None and value.get("valueCodeableConcept"):
                        number = next((c.get("code") for c in coding(value["valueCodeableConcept"])), None)
                    if number is not None:
                        visit["clinical_context"][name] = number
                        visit["clinical_context"]["recorded_at"] = measured.isoformat()
                        used.add(version_ref)
        elif kind == "DocumentReference":
            note_kind = next((c.get("code") for c in coding(resource.get("type")) if c.get("code") in {"discharge", "radiology"}), None)
            available = parse_time(entry.get("available_at_origin"))
            if not note_kind or available is None or available >= index:
                continue
            for item in resource.get("content", []):
                attachment = item.get("attachment", {})
                if attachment.get("contentType") != "text/plain" or attachment.get("language", "").split("-")[0] != "vi":
                    continue
                try:
                    raw = attachment.get("data", "")
                    text = base64.b64decode(raw, validate=True).decode("utf-8") if len(raw) <= 262144 else ""
                except (ValueError, UnicodeDecodeError, binascii.Error):
                    text = ""
                if text.strip():
                    notes[(visit["visit_id"], note_kind)].append((available, text.strip()))
                    used.add(version_ref)
        elif kind == "MedicationRequest":
            visit["medications"].append(resource)
            used.add(version_ref)
    for visit in visits:
        for (visit_id, name), measurements in labs.items():
            if visit_id != visit["visit_id"]:
                continue
            measurements.sort(key=lambda x: x[0])
            interval, source = measurements[-1][2:]
            lab = {"name": name, "value": median(m[1] for m in measurements), "unit": LAB_CANONICAL_UNITS[name], "first_charttime": measurements[0][0].isoformat(), "last_charttime": measurements[-1][0].isoformat()}
            # Range belongs to the selected last measurement; do not blend bounds across sources.
            for bound in ("low", "high"):
                quantity = interval.get(bound, {})
                unit = quantity.get("code") or quantity.get("unit")
                if isinstance(quantity.get("value"), (int, float)) and (not unit or canonical_unit(name, unit) == LAB_CANONICAL_UNITS[name]):
                    lab["reference_" + bound] = quantity["value"]
            if "reference_low" in lab or "reference_high" in lab:
                lab["reference_source"] = source or "Melidata"
            visit["labs"].append(lab)
        for (visit_id, note_kind), items in notes.items():
            if visit_id == visit["visit_id"]:
                items.sort()
                visit["notes_vi"][note_kind] = "\n\n".join(text for _, text in items)
                visit["note_meta"][note_kind] = {"last_available_time": items[-1][0].isoformat()}
        if not visit["labs"]:
            warnings.append({"code": "visit-has-no-supported-labs", "visit_id": visit["visit_id"]})
    return PredictionRequest.model_validate({"patient_id": patient["id"], "index_time": index.isoformat(), "input_visits": visits}), warnings, sorted(used)
