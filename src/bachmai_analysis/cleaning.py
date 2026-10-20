"""JSON discovery, deterministic encounter reconciliation, and provenance."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd

TEXT_FIELDS = (
    "ptPathologicalHistory", "ptPathologicalHistoryFamily", "pathologicalProcess",
    "fullExam", "partExam", "subclinicalResult", "clinicalNote", "treatmentDirection",
    "hospitalizationReason", "icdText", "inIcdText",
)
CORE_FIELDS = (
    "patientCode", "inTime", "outTime", "icdCode", "inIcdCode", "treatmentTypeName",
)
DERIVATION_FIELDS = (
    *CORE_FIELDS, *TEXT_FIELDS, "patientDob", "patientGenderName", "provinceName",
    "careerName", "icdName", "icdSubCode", "inIcdName", "inIcdSubCode",
    "inDepartmentName", "outDepartmentName", "transferInMediOrgName",
    "treatmentEndTypeName", "treatmentResultName", "bloodPressureMax",
    "bloodPressureMin", "pulse", "temperature", "height", "weight", "virBmi", "spo2",
)
# Clinical fields are identical in the paired BN3 copies in the current delivery;
# the original supplies birth-year provenance and is never counted twice.
SOURCE_SPEC = (
    ("BN1", "raw-by-code-deid", False),
    ("BN2", "benh-an-dot-2-by-code-deid", False),
    ("BN3", "benh-an-dot-3-by-code", True),
    ("BN4", "mimic-by-code-deid", False),
)
SOURCE_PRIORITY = {"BN3": 0, "BN1": 1, "BN2": 2, "BN4": 3}


def clean_text(value) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFC", str(value)).strip()
    if text.lower() in {"none", "null", "nan", "n/a", "na", "-", ".", "..."}:
        return ""
    return re.sub(r"[ \t]+", " ", text)


def folded(value) -> str:
    text = unicodedata.normalize("NFD", clean_text(value).lower().replace("đ", "d"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def pseudonym(kind: str, value: str) -> str:
    return hashlib.sha256(f"bachmai-descriptive-v1:{kind}:{value}".encode()).hexdigest()[:20]


def parse_date(value) -> datetime | None:
    text = clean_text(value)
    for fmt in (
        "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
        "%d/%m/%Y %H:%M:%S", "%d/%m/%Y", "%Y-%m-%d", "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def birth_year(value) -> int | None:
    text = clean_text(value)
    if re.fullmatch(r"(?:18|19|20)\d{2}", text):
        return int(text)
    dt = parse_date(text)
    return dt.year if dt else None


def normalize_sex(value) -> str:
    return {"nam": "Male", "m": "Male", "nu": "Female", "f": "Female"}.get(
        folded(value), "Unknown"
    )


def code_list(value) -> list[str]:
    # ICD boundaries matter: I63 must not match a substring of another token.
    return sorted(set(re.findall(r"(?<![A-Z0-9])[A-Z]\d{2}(?:\.\d+[A-Z]?)?(?![A-Z0-9])",
                                 clean_text(value).upper())))


def _normalized(field, value):
    if field == "patientGenderName":
        return normalize_sex(value)
    if field == "patientDob":
        return birth_year(value)
    if field in {"inTime", "outTime"}:
        dt = parse_date(value)
        return dt.isoformat() if dt else clean_text(value)
    if field.endswith("Code") and field != "patientCode":
        return clean_text(value).upper()
    return clean_text(value)


def _nonempty(value) -> bool:
    return value is not None and value != ""


def _records(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list) and all(isinstance(x, dict) for x in payload):
        return payload
    raise ValueError("Expected an object or a flat list of objects")


def load_sources(root: Path):
    """Read the four disjoint source selections; return records and audit data.

    Malformed JSON is collected and subsequently fails the run, rather than
    disappearing from a successful analysis. Missing identifiers are quarantined.
    """
    records, inventory, manifest, errors = [], [], [], []
    for batch, folder, original in SOURCE_SPEC:
        directory = root / batch / folder
        if not directory.is_dir():
            if batch == "BN3" and (root / batch / (folder + "-deid")).is_dir():
                directory = root / batch / (folder + "-deid")
                original = False
            else:
                raise FileNotFoundError(directory)
        paths = sorted(directory.glob("*.json"))
        if not paths:
            raise ValueError(f"No JSON records found in {directory}")
        batch_records = []
        content_hash = hashlib.sha256()
        for path in paths:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            rel = str(path.relative_to(root))
            content_hash.update(f"{rel}:{digest}\n".encode())
            manifest.append({"batch": batch, "relative_path": rel, "sha256": digest,
                             "bytes": len(raw), "original": original})
            try:
                rows = _records(path)
            except (ValueError, UnicodeError) as exc:
                errors.append({"batch": batch, "source_file": rel, "error": str(exc)})
                continue
            for position, row in enumerate(rows):
                source = {
                    "batch": batch, "path": rel, "position": position, "original": original,
                    "raw_hash": hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                }
                batch_records.append({"record": row, "source": source})
        records.extend(batch_records)
        inventory.append({
            "batch": batch, "selected_folder": directory.name, "json_files": len(paths),
            "record_objects": len(batch_records),
            "distinct_treatment_codes": len({clean_text(x["record"].get("treatmentCode")) for x in batch_records}),
            "distinct_patient_codes": len({clean_text(x["record"].get("patientCode")) for x in batch_records}),
            "exact_duplicate_objects": len(batch_records) - len({x["source"]["raw_hash"] for x in batch_records}),
            "original_birth_dates_available": original, "content_sha256": content_hash.hexdigest(),
        })
    return records, pd.DataFrame(inventory), manifest, errors


def audit_shadow_copy(root: Path) -> dict:
    """Compare the BN3 original/deidentified pair without including both."""
    original = root / "BN3/benh-an-dot-3-by-code"
    shadow = root / "BN3/benh-an-dot-3-by-code-deid"
    result = {"available": original.is_dir() and shadow.is_dir(), "paired_records": 0,
              "unpaired_files": 0, "pairing_mismatches": 0, "changed_field_counts": {}}
    if not result["available"]:
        return result
    changed = Counter()
    paths = sorted(original.glob("*.json"))
    result["unpaired_files"] = len({p.name for p in paths} ^ {p.name for p in shadow.glob("*.json")})
    for path in paths:
        other = shadow / path.name
        if not other.exists():
            continue
        a, b = _records(path), _records(other)
        if len(a) != len(b):
            result["pairing_mismatches"] += 1
            continue
        # Positional pairing is accepted only after the encounter and patient
        # identifiers agree; an export reordering is not a demographic change.
        for x, y in zip(a, b):
            if any(clean_text(x.get(k)) != clean_text(y.get(k)) for k in ("patientCode", "treatmentCode")):
                result["pairing_mismatches"] += 1
                continue
            result["paired_records"] += 1
            for field in set(x) | set(y):
                if x.get(field) != y.get(field):
                    changed[field] += 1
            if birth_year(x.get("patientDob")) != birth_year(y.get("patientDob")):
                changed["birth_year"] += 1
    result["changed_field_counts"] = dict(sorted(changed.items()))
    return result


def reconcile(records):
    """One canonical row per treatment code; no fuzzy patient linkage.

    Nonempty values are coalesced field by field. For narrative fields the most
    informative version is selected without concatenating copied text. Material
    structured conflicts are retained as flags and quarantined from the cohort.
    Birth years are reconciled across all encounters for the same patient, with
    consistent original BN3 birth years preferred. Disagreements remain audited.
    """
    groups = defaultdict(list)
    invalid, conflicts, lineage = [], [], []
    patient_years, original_years = defaultdict(set), defaultdict(set)
    patient_sexes = defaultdict(set)
    for item in records:
        r, s = item["record"], item["source"]
        pid, tid = clean_text(r.get("patientCode")), clean_text(r.get("treatmentCode"))
        if not pid or not tid:
            invalid.append({"source_file": s["path"], "position": s["position"],
                            "reason": "missing_patient_or_treatment_identifier"})
            continue
        groups[tid].append(item)
        year = birth_year(r.get("patientDob"))
        if year:
            patient_years[pid].add(year)
            if s["original"]:
                original_years[pid].add(year)
        sex = normalize_sex(r.get("patientGenderName"))
        if sex != "Unknown":
            patient_sexes[pid].add(sex)
    canonical = []
    for tid, items in sorted(groups.items()):
        items = sorted(items, key=lambda x: (SOURCE_PRIORITY[x["source"]["batch"]],
                                             x["source"]["path"], x["source"]["position"]))
        pids = {clean_text(x["record"].get("patientCode")) for x in items}
        pid = sorted(pids)[0]
        row = {"treatmentCode": tid, "patientCode": pid}
        material, any_conflicts, field_sources = [], [], {}
        for field in DERIVATION_FIELDS:
            candidates = [(x, x["record"].get(field)) for x in items
                          if clean_text(x["record"].get(field))]
            values = {_normalized(field, v) for _, v in candidates}
            values = {v for v in values if _nonempty(v)}
            if len(values) > 1:
                any_conflicts.append(field)
                conflicts.append({"encounter_id": pseudonym("encounter", tid),
                                  "patient_id": pseudonym("patient", pid), "field": field,
                                  "distinct_values": len(values),
                                  "batches": ";".join(sorted({x["source"]["batch"] for x, _ in candidates}))})
                if field in CORE_FIELDS:
                    material.append(field)
            if field in TEXT_FIELDS and candidates:
                chosen, value = max(candidates, key=lambda pair: (
                    len(clean_text(pair[1])), -SOURCE_PRIORITY[pair[0]["source"]["batch"]],
                    pair[0]["source"]["raw_hash"],
                ))
            elif candidates:
                chosen, value = candidates[0]
            else:
                chosen, value = None, None
            row[field] = value
            if chosen:
                field_sources[field] = chosen["source"]["batch"]
        orig, all_years = original_years[pid], patient_years[pid]
        if len(orig) == 1:
            year, status = next(iter(orig)), "Original JSON supported"
        elif len(orig) > 1:
            year, status = None, "Conflicting original JSON"
        elif len(all_years) == 1:
            year, status = next(iter(all_years)), "Deidentified JSON only; unverified"
        elif len(all_years) > 1:
            year, status = None, "Conflicting deidentified JSON"
        else:
            year, status = None, "Missing or invalid birth year"
        row.update({
            "patient_id": pseudonym("patient", pid), "encounter_id": pseudonym("encounter", tid),
            "birth_year_resolved": year, "birth_year_status": status,
            "birth_year_conflict": len(all_years) > 1,
            "sex": next(iter(patient_sexes[pid])) if len(patient_sexes[pid]) == 1 else "Unknown",
            "sex_conflict": len(patient_sexes[pid]) > 1,
            "batches": ";".join(sorted({x["source"]["batch"] for x in items})),
            "primary_source": items[0]["source"]["batch"],
            "source_record_count": len(items),
            "exact_record_versions": len({x["source"]["raw_hash"] for x in items}),
            "conflict_fields": ";".join(any_conflicts),
            "material_conflict_fields": ";".join(material),
            "quarantined": bool(material) or len(pids) != 1,
            "_field_sources": field_sources,
        })
        canonical.append(row)
        for item in items:
            s = item["source"]
            lineage.append({"patient_id": row["patient_id"], "encounter_id": row["encounter_id"],
                            "batch": s["batch"], "relative_path": s["path"],
                            "position": s["position"], "raw_sha256": s["raw_hash"]})
    return canonical, pd.DataFrame(conflicts), pd.DataFrame(lineage), invalid
