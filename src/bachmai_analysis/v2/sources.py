"""Read deidentified JSON only; retain distinct narrative versions and provenance."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd

from ..cleaning import clean_text, folded, reconcile

SOURCES = (
    ("BN1", "raw-by-code-deid"),
    ("BN2", "benh-an-dot-2-by-code-deid"),
    ("BN3", "benh-an-dot-3-by-code-deid"),
    ("BN4", "mimic-by-code-deid"),
)
CLINICAL_FIELDS = (
    "ptPathologicalHistory", "ptPathologicalHistoryFamily", "hospitalizationReason",
    "hospitalizeReasonName", "pathologicalProcess", "clinicalSigns", "fullExam",
    "partExam", "inIcdName", "inIcdText", "icdName", "icdText",
    "subclinicalResult", "clinicalNote", "treatmentDirection", "transferInIcdName", "note",
)
VALUE_FIELDS = (
    "bloodPressureMax", "bloodPressureMin", "pulse", "temperature", "height",
    "weight", "virBmi", "spo2", "treatmentEndTypeName", "treatmentResultName",
)


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load(root: Path, *, max_files_per_source: int | None = None, retain_source_records: bool = False):
    if max_files_per_source is not None and max_files_per_source < 1:
        raise ValueError("max_files_per_source must be positive")
    records, inventory, manifest = [], [], []
    for batch, folder in SOURCES:
        paths = sorted((root / batch / folder).glob("*.json"))
        if not paths:
            raise FileNotFoundError(f"No deidentified JSON: {root / batch / folder}")
        if max_files_per_source is not None:
            paths = paths[:max_files_per_source]
        count = 0
        for path in paths:
            raw = path.read_bytes()
            checksum = hashlib.sha256(raw).hexdigest()
            rel = str(path.relative_to(root))
            manifest.append({"relative_path": rel, "sha256": checksum, "bytes": len(raw), "batch": batch})
            obj = json.loads(raw.decode("utf-8-sig"))
            objects = [obj] if isinstance(obj, dict) else obj
            if not isinstance(objects, list) or any(not isinstance(x, dict) for x in objects):
                raise ValueError(f"Expected object/list of objects: {rel}")
            for position, row in enumerate(objects):
                records.append({"record": row, "source": {"batch": batch, "path": rel,
                                "position": position, "original": False, "raw_hash": sha(row)}})
                count += 1
        inventory.append({"batch": batch, "folder": folder, "files": len(paths), "objects": count})
    canonical, conflicts, lineage, invalid = reconcile(records)
    by_code = defaultdict(list)
    for item in records:
        by_code[clean_text(item["record"].get("treatmentCode"))].append(item)
    for row in canonical:
        items = by_code[row["treatmentCode"]]
        if retain_source_records:
            # Opt-in for encounter-local modelling snapshots; never export these
            # dictionaries directly (they contain source identifiers).
            row["_source_records"] = items
        row["_versions"] = []
        seen = set()
        for item in items:
            r, source = item["record"], item["source"]
            version = {k: r[k] for k in CLINICAL_FIELDS if clean_text(r.get(k))}
            key = sha(version)
            if key not in seen:
                row["_versions"].append({"fields": version, "source": source})
                seen.add(key)
        # No source delivery is an arbiter of conflicting nonempty measurements.
        for field in VALUE_FIELDS:
            vals = {clean_text(x["record"].get(field)) for x in items if clean_text(x["record"].get(field))}
            if field not in ("treatmentEndTypeName","treatmentResultName"):
                normalized=set()
                for value in vals:
                    try:
                        number=float(value.replace(",","."));normalized.add(number if math.isfinite(number) else value)
                    except ValueError:normalized.add(value)
                vals=normalized
            if len(vals) > 1:
                row[field] = None
        for field in ("icdSubCode", "inIcdSubCode"):
            row[field] = ";".join(sorted({clean_text(x["record"].get(field)) for x in items if clean_text(x["record"].get(field))}))
    return canonical, pd.DataFrame(inventory), manifest, conflicts, lineage, invalid


SPLIT = re.compile(r"[\r\n;]+|(?<=[.!?])\s+(?=[A-ZÀ-Ỹ])|(?=(?:Tiền sử|Bệnh sử|Tình trạng lúc vào|Tình trạng ra viện)\s*:)", re.I)


def segments(record):
    """Immutable text fragments. IDs resolve to exact normalized source text.

    Field versions are not concatenated into fictitious clinical narratives.
    Section context is inherited within a version, never across patients/visits.
    """
    result, seen = [], {}
    versions = record.get("_versions") or [{"fields": {k: record[k] for k in CLINICAL_FIELDS if clean_text(record.get(k))}, "source": {}}]
    for version in versions:
        for field, value in version["fields"].items():
            text = clean_text(value)
            default = ("family" if field == "ptPathologicalHistoryFamily" else
                       "history_field" if field == "ptPathologicalHistory" else
                       "imaging" if field == "subclinicalResult" else
                       "final_diagnosis" if field in ("icdName", "icdText") else
                       "admission_diagnosis" if field in ("inIcdName", "inIcdText") else
                       "referral" if field == "transferInIcdName" else "current")
            section = default
            for part in SPLIT.split(text):
                quote = part.strip()
                if not quote:
                    continue
                t = folded(quote)
                if field == "clinicalNote":
                    if re.match(r"tien su\s*:", t): section = "history"
                    elif re.match(r"benh su\s*:|tinh trang luc vao|luc vao vien|khi vao vien", t): section = "admission"
                    elif re.match(r"tinh trang ra vien|luc ra vien|khi ra vien", t): section = "discharge"
                    elif re.match(r"hien tai|sau \d+ ngay|qua trinh dieu tri|theo loi", t): section = "current"
                    elif re.match(r"(?:sang|hom) nay|dot nay|lan nay|khoang\s+\d|luc\s+\d|ngay\s*\d{1,2}/|cach.{0,25}(?:vao|nhap) vien",t): section="current"
                key = (field, section, quote)
                if key in seen:
                    seen[key]["source_files"] = sorted(set(seen[key]["source_files"] + [version["source"].get("path", "")]))
                    continue
                entry = {"evidence_id": "s_" + sha(key)[:16], "field": field, "section": section,
                         "text": quote, "source_files": [version["source"].get("path", "")]}
                seen[key] = entry
                result.append(entry)
    return result
