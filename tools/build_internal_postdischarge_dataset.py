#!/usr/bin/env python3
"""Build the Bach Mai BN3 post-discharge HACED benchmark.

This is the standalone builder for the BN3 post-discharge HACED benchmark.
The retired admission-indexed builder treated an ICD code as an event.  In BN3
that makes most follow-up I63 records false recurrent strokes.  This file
implements the study definition used for the internal transfer experiment:

* one sample per completed encounter, with ``index_time = outTime``;
* the index encounter is included in ``input_visits`` (the model sees the
  record available at discharge);
* an outcome is a *new* acute stroke after discharge, not a transfer,
  rehabilitation/follow-up encounter, old infarct, TIA, or rule-out;
* uncertain semantic cases are conservatively ``acute_new_stroke=false``;
* every horizon is observed only while the patient has follow-up; the last
  observed encounter therefore has all horizon masks zero;
* Vietnamese text is retained in ``notes_vi`` and a faithful English version is
  written to ``notes`` for the frozen MIMIC Clinical-Longformer checkpoint.

The local Qwen vLLM endpoint is used only for semantic adjudication and
translation.  Every request is cached and the JSONL remains reproducible when
the endpoint is unavailable: deterministic evidence is used and unresolved
cases fall back to false.  No treatment outcome or future scheduling field is
put in model input.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import requests

HORIZONS = (7, 30, 90, 180, 365)
TARGET_PREFIXES = ("I60", "I61", "I62", "I63", "I64")
TIA_PREFIXES = ("G45",)
SEQUELAE_PREFIXES = ("I69", "Z86")
TRAUMA_PREFIXES = ("S06",)
SCHEMA_VERSION = "internal_postdischarge_haced_v2"

# These are predictor text fields.  treatmentDirection is deliberately not
# included: it frequently states a future visit/treatment and would leak the
# outcome.  It is also never copied to a visit object.
CLINICAL_TEXT_FIELDS = (
    "pathologicalProcess", "clinicalSigns", "fullExam", "partExam",
    "clinicalNote", "ptPathologicalHistory", "ptPathologicalHistoryFamily",
    # subclinicalResult is a semi-structured laboratory dump (up to 12k chars)
    # and is parsed numerically by the builder; sending it to an LLM wastes
    # context and risks corrupting values.  Keep it out of translation.
)
TRANSLATION_FIELDS = CLINICAL_TEXT_FIELDS

# Self-contained source extraction.  The retired admission-indexed builder
# used to provide these helpers; keeping them here prevents this final
# post-discharge builder from depending on an unrelated legacy CLI.
SOURCE_TEXT_FIELDS = (
    "pathologicalProcess", "fullExam", "partExam", "clinicalSigns", "clinicalNote",
    "ptPathologicalHistory", "subclinicalResult", "treatmentDirection",
    "ptPathologicalHistoryFamily",
)
SOURCE_VITAL_FIELDS = (
    "temperature", "breathRate", "weight", "height", "bloodPressureMax",
    "bloodPressureMin", "pulse", "virBmi", "virBodySurfaceArea", "spo2",
)
LAB_NAMES = (
    "glucose", "hba1c", "creatinine", "blood_urea_nitrogen", "total_cholesterol",
    "ldl_c", "hdl_c", "triglycerides", "pt", "inr", "aptt", "hemoglobin",
    "platelet_count", "white_blood_cells", "c_reactive_protein",
)
LAB_PATTERNS = {
    "glucose":             (r"Glucose[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (1.0, 60.0)),
    "hba1c":               (r"HbA1c[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (3.0, 20.0)),
    "creatinine":          (r"Creatinin[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (10.0, 2000.0)),
    "blood_urea_nitrogen": (r"Ur[êe][^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (0.5, 100.0)),
    "total_cholesterol":   (r"Cholesterol(?:\s*to[aà]n\s*ph[aầ]n)?[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (1.0, 20.0)),
    "ldl_c":               (r"LDL[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (0.2, 15.0)),
    "hdl_c":               (r"HDL[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (0.1, 5.0)),
    "triglycerides":       (r"Triglycerid[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (0.1, 40.0)),
    "pt":                  (r"\bPT\b[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (5.0, 150.0)),
    "inr":                 (r"\bINR\b[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (0.5, 15.0)),
    "aptt":                (r"APTT[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (10.0, 200.0)),
    "hemoglobin":          (r"(?:\bHGB\b|Hemoglobin)[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (20.0, 250.0)),
    "platelet_count":      (r"\bPLT\b[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (5.0, 1500.0)),
    "white_blood_cells":   (r"\bWBC\b[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (0.5, 100.0)),
    "c_reactive_protein":  (r"(?:\bCRP\b|protein\s+C\s+ph[aả]n\s+[uứ]ng)[^:\n]{0,40}:\s*([\d]+(?:[.,]\d+)?)", (0.0, 500.0)),
}
LAB_RE = {name: re.compile(pattern, re.IGNORECASE) for name, (pattern, _) in LAB_PATTERNS.items()}
LAB_UNIT_TO_MIMIC = {
    "glucose": 18.016, "creatinine": 1.0 / 88.4, "blood_urea_nitrogen": 2.8,
    "total_cholesterol": 38.67, "ldl_c": 38.67, "hdl_c": 38.67,
    "triglycerides": 88.57, "hemoglobin": 0.1,
}
VITAL_RANGES = {
    "temperature": (30.0, 43.0), "breathRate": (5.0, 60.0), "weight": (20.0, 250.0),
    "height": (50.0, 220.0), "bloodPressureMax": (50.0, 300.0),
    "bloodPressureMin": (20.0, 200.0), "pulse": (20.0, 250.0), "virBmi": (10.0, 70.0),
    "virBodySurfaceArea": (0.5, 3.0), "spo2": (50.0, 100.0),
}
VITAL_CHANNEL_NAMES = {
    "bloodPressureMax": "vital_sbp", "bloodPressureMin": "vital_dbp", "pulse": "vital_pulse",
    "temperature": "vital_temperature", "breathRate": "vital_resp_rate",
    "spo2": "vital_spo2", "virBmi": "vital_bmi",
}
NOTE_SOURCES = {
    "summary": ("ptPathologicalHistory", "ptPathologicalHistoryFamily", "pathologicalProcess", "clinicalNote"),
    "exam": ("clinicalSigns", "fullExam", "partExam"),
}
SCHEDULING_RE = re.compile(
    r"(h[eẹ]n[\s_]+kh[aá]m|t[aá]i[\s_]+kh[aá]m|kh[aá]m[\s_]+l[aạ]i|h[eẹ]n[\s_]+t[aá]i|"
    r"chuy[eể]n[\s_]+vi[eệ]n|chuy[eể]n[\s_]+tuy[eế]n|[đd]i[eề]u[\s_]+tr[iị][\s_]+ti[eế]p|"
    r"nh[aậ]p[\s_]+vi[eệ]n[\s_]+l[aạ]i|h[eẹ]n[\s_]+sau|ra[\s_]+vi[eệ]n[\s_]+h[eẹ]n)", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;\n\r])")
_WS_RE = re.compile(r"\s+")


def merge_source_blocks(blocks: list[dict]) -> dict:
    """Merge repeated JSON blocks for one treatment encounter."""
    if len(blocks) == 1:
        return dict(blocks[0])
    merged = dict(blocks[-1])
    for field in SOURCE_TEXT_FIELDS:
        values = [b.get(field) for b in blocks if isinstance(b.get(field), str) and b.get(field).strip()]
        merged[field] = max(values, key=len) if values else None
    for field in SOURCE_VITAL_FIELDS:
        values = []
        for block in blocks:
            try:
                if block.get(field) is not None:
                    values.append(float(block.get(field)))
            except (TypeError, ValueError):
                pass
        merged[field] = float(statistics.median(values)) if values else None
    return merged


def load_source_encounters(source_dir: Path, stats: Counter) -> list[dict]:
    encounters: dict[str, dict] = {}
    for path in sorted(glob.glob(str(source_dir / "*.json"))):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        blocks = payload if isinstance(payload, list) else [payload]
        stats["files_read"] += 1
        if len(blocks) > 1:
            stats["files_multi_block"] += 1
            stats["blocks_merged_away"] += len(blocks) - 1
        record = merge_source_blocks(blocks)
        for field in SOURCE_TEXT_FIELDS:
            value = record.get(field)
            if isinstance(value, str) and not unicodedata.is_normalized("NFC", value):
                record[field] = unicodedata.normalize("NFC", value)
                stats["text_fields_nfc_normalised"] += 1
        code = str(record.get("treatmentCode") or "").strip()
        if not code:
            stats["dropped_no_treatment_code"] += 1
            continue
        if code in encounters:
            stats["dropped_duplicate_treatment_code"] += 1
            continue
        encounters[code] = record
    return list(encounters.values())


def icd_codes_of(record: dict) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(raw: Any) -> None:
        if not isinstance(raw, str):
            return
        raw = raw.strip().upper()
        norm = raw.replace(".", "").replace(" ", "")
        if norm and norm not in seen:
            seen.add(norm)
            out.append((norm, raw))

    for key in ("icdCode", "inIcdCode", "inIcdSubCode"):
        add(record.get(key))
    raw_sub = record.get("icdSubCode")
    if isinstance(raw_sub, str):
        for part in raw_sub.split(";"):
            add(part)
    return out


def parse_source_labs(text: str | None, units: str, stats: Counter) -> list[dict]:
    if not text:
        return []
    labs = []
    for name in LAB_NAMES:
        matches = LAB_RE[name].findall(text)
        if not matches:
            continue
        low, high = LAB_PATTERNS[name][1]
        values = []
        for raw in matches:
            try:
                value = float(str(raw).replace(",", "."))
            except ValueError:
                continue
            if low <= value <= high:
                values.append(value)
            else:
                stats["lab_values_out_of_range"] += 1
        if not values:
            continue
        value = float(statistics.median(values))
        if units == "mimic":
            value *= LAB_UNIT_TO_MIMIC.get(name, 1.0)
        labs.append({"name": name, "value": round(value, 4)})
        stats[f"lab_hit_{name}"] += 1
    return labs


def clean_source_vitals(record: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for field, (low, high) in VITAL_RANGES.items():
        try:
            value = float(record.get(field))
        except (TypeError, ValueError):
            continue
        if field == "spo2":
            value = value * 100.0 if value <= 1.0 else value
        if math.isnan(value) or not (low <= value <= high):
            continue
        out[field] = value
    return out


def strip_scheduling(text: str, stats: Counter) -> str:
    if not text:
        return ""
    kept = []
    for sentence in SENTENCE_SPLIT_RE.split(text):
        if sentence.strip() and SCHEDULING_RE.search(sentence):
            stats["note_sentences_stripped"] += 1
            continue
        kept.append(sentence)
    text = "".join(kept)
    text, count = SCHEDULING_RE.subn(" ", text)
    stats["note_spans_stripped_across_boundary"] += count
    return text.strip()


def build_source_notes(record: dict, stats: Counter) -> tuple[dict[str, str], str]:
    notes: dict[str, str] = {}
    raw_parts = []
    for source, fields in NOTE_SOURCES.items():
        parts = [nfc(record.get(field)) for field in fields if nfc(record.get(field))]
        flat = [_WS_RE.sub(" ", part).lower() for part in parts]
        order = sorted(range(len(parts)), key=lambda i: -len(flat[i]))
        keep: list[int] = []
        for i in order:
            if any(flat[i] in flat[j] for j in keep):
                stats["note_sections_deduplicated"] += 1
            else:
                keep.append(i)
        parts = [parts[i] for i in sorted(keep)]
        raw = strip_scheduling("\n".join(parts), stats)
        notes[source] = raw
        raw_parts.append(raw)
    return notes, " ".join(raw_parts)


def age_at(dob: datetime | None, moment: datetime | None) -> float | None:
    if dob is None or moment is None:
        return None
    years = (moment - dob).days / 365.25
    return round(years, 2) if 0 <= years <= 120 else None


def normalize_sex(value: Any) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).strip().lower()
    if text.startswith("nam") or text == "m":
        return "M"
    if text.startswith("n") or text == "f":
        return "F"
    return ""


def build_source_visit(record: dict, units: str, stats: Counter) -> dict:
    admit = parse_iso(str(record.get("inTime") or ""))
    discharge = parse_iso(str(record.get("outTime") or ""))
    dob = parse_iso(str(record.get("patientDob") or ""))
    codes = icd_codes_of(record)
    notes, note_blob = build_source_notes(record, stats)
    diagnoses = [{
        "code": f"10:{norm}", "raw_code": raw,
        "is_target_stroke": norm.startswith(TARGET_PREFIXES),
        "is_tia": norm.startswith(TIA_PREFIXES),
        "is_prior_or_sequelae": norm.startswith(SEQUELAE_PREFIXES),
        "is_traumatic_intracranial_hemorrhage": norm.startswith(TRAUMA_PREFIXES),
    } for norm, raw in codes]
    target_like = {
        "target_icd_family": float(has_code(codes, TARGET_PREFIXES)),
        "prior_or_sequelae_icd": float(has_code(codes, TIA_PREFIXES + SEQUELAE_PREFIXES)),
        "traumatic_intracranial_hemorrhage": float(has_code(codes, TRAUMA_PREFIXES)),
        "note_target_mention": float(bool(TARGET_WORDS.search(note_blob) or TARGET_WORDS.search(folded(note_blob)))),
        "note_ruleout_language": float(bool(NEGATED_WORDS.search(note_blob) or CHRONIC_WORDS.search(note_blob))),
        "focal_neuro_symptom": float(bool(FOCAL_WORDS.search(note_blob) or FOCAL_WORDS.search(folded(note_blob)))),
    }
    labs = parse_source_labs(record.get("subclinicalResult"), units, stats)
    for field, value in clean_source_vitals(record).items():
        channel = VITAL_CHANNEL_NAMES.get(field)
        if channel:
            labs.append({"name": channel, "value": round(value, 4)})
            stats[f"lab_hit_{channel}"] += 1
    return {
        "visit_id": int(record["treatmentCode"]),
        "admit_time": iso(admit), "discharge_time": iso(discharge),
        "demographics": {"age": age_at(dob, admit), "sex": normalize_sex(record.get("patientGenderName")), "race": "OTHER"},
        "diagnoses_icd": diagnoses, "labs": labs, "notes": notes,
        "target_like_features": target_like,
        "_admit": admit, "_discharge": discharge, "_codes": codes,
        "_note_blob": note_blob,
    }


def align_to_mimic_vocab(samples: list[dict], mimic_vocab_path: Path, audit: Counter) -> dict[str, int]:
    with open(mimic_vocab_path, encoding="utf-8") as handle:
        vocab = {str(k): int(v) for k, v in json.load(handle).items()}
    known = set(vocab)
    three_char = {f"10:{code[3:6]}": code for code in known if code.startswith("10:")}
    for sample in samples:
        for visit in sample["input_visits"]:
            remapped = []
            for item in visit.get("diagnoses_icd", []):
                code = item["code"]
                if code in known:
                    audit["icd_mapped_exact"] += 1
                elif f"10:{code[3:6]}" in known:
                    code = f"10:{code[3:6]}"; audit["icd_mapped_three_char"] += 1
                elif f"10:{code[3:6]}" in three_char:
                    code = three_char[f"10:{code[3:6]}"]; audit["icd_mapped_three_char"] += 1
                else:
                    audit["icd_unmapped_to_other_bucket"] += 1
                    continue
                remapped.append({**item, "code": code})
            visit["diagnoses_icd"] = remapped
    return vocab

TARGET_WORDS = re.compile(
    r"(đột\s*quỵ|nhồi\s*máu\s*não|xuất\s*huyết\s*não|chảy\s*máu\s não|"
    r"tai\s*biến\s*mạch\s*máu|stroke|cerebral\s*infarct|intracranial\s*hemorrhage)",
    re.IGNORECASE,
)
ACUTE_WORDS = re.compile(
    r"(cấp\s*tính|nhồi\s*máu\s*não\s*cấp|xuất\s*huyết\s não|chảy\s*máu\s*não|"
    r"đột\s*ngột|khởi\s*phát|mới\s*xuất\s*hiện|hôm\s*nay|sáng\s*nay|"
    r"ngày\s*nay|acute|sudden|new\s+onset|new\s+infarct|hemorrhage)",
    re.IGNORECASE,
)
FOCAL_WORDS = re.compile(
    r"(yếu\s*(nửa|1/2)?\s*người|liệt\s*(nửa|1/2)?\s*người|nói\s*khó|nói\s*ngọng|"
    r"méo\s*miệng|thất\s*ngôn|rối\s*loạn\s*ý\s*thức|tê\s*(nửa|1/2)?\s*người|"
    r"mất\s*thăng\s*bằng|hemiparesis|aphasia|facial\s*asymmetry)", re.IGNORECASE)
IMAGING_WORDS = re.compile(
    r"(ct|msct|clvt|mri|cộng\s*hưởng|dwi|hình\s*ảnh|tổn\s*thương|nhu\s*mô|"
    r"infarct|ischemi|hemorrhag|xuất\s*huyết|nhồi\s*máu)", re.IGNORECASE)
CHRONIC_WORDS = re.compile(
    # Do not treat the generic section heading “tiền sử” as chronic evidence:
    # almost every genuinely acute admission contains a past-medical-history
    # section.  Only explicit old/sequela/follow-up/uncertain language gates an
    # acute label.
    r"(cũ|di\s*chứng|mạn\s*tính|mạn|old|sequela|chronic|"
    r"history\s*of|follow[- ]?up|tái\s*khám|khám\s*lại|hẹn\s*khám|theo\s*dõi|"
    r"điều\s*trị\s*ra\s*viện|ra\s*viện\s+\d+|cải\s*thiện\s*(triệu\s*chứng)?|"
    r"đỡ\s*(yếu|liệt|đau|triệu\s*chứng)|duy\s*trì\s*thuốc|"
    r"nghi\s*ngờ|loại\s*trừ|chưa\s*loại\s*trừ|rule\s*out|suspect)", re.IGNORECASE)
TRANSFER_WORDS = re.compile(
    r"(chuyển\s*(viện|tuyến)|tiếp\s*nhận|điều\s*trị\s*tiếp|sau\s*mổ|"
    r"rehab|rehabilitation|transfer|continuation|cùng\s*đợt)", re.IGNORECASE)
NEGATED_WORDS = re.compile(
    # Require the disease concept (e.g. “xuất huyết não”), not a generic
    # phrase such as “không xuất huyết dưới da” in a physical examination.
    r"(không\s*(có|ghi\s*nhận)?\s*(dấu\s*hiệu\s*)?(đột\s*quỵ|nhồi\s*máu(?:\s*não)?|xuất\s*huyết\s*não|chảy\s*máu\s*não)|"
    r"loại\s*trừ\s*đột\s*quỵ|theo\s*dõi\s*đột\s*quỵ|rule\s*out\s*stroke)", re.IGNORECASE)
IMAGING_NEGATIVE_WORDS = re.compile(
    r"(chưa\s*(phát\s*hiện|ghi\s*nhận|thấy)\s*(bất\s*thường|tổn\s*thương|nhồi\s*máu|xuất\s*huyết)|"
    r"không\s*(ghi\s*nhận|thấy)\s*(tổn\s*thương|nhồi\s*máu|xuất\s*huyết)|"
    r"no\s*(acute\s*)?(infarct|hemorrhage|lesion)|normal\s*(brain\s*)?(ct|mri))", re.IGNORECASE)


def nfc(value: Any) -> str:
    return unicodedata.normalize("NFC", str(value or "")).strip()


def folded(value: str) -> str:
    value = unicodedata.normalize("NFD", value.lower())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(value).strip(), fmt)
        except ValueError:
            pass
    return None


def iso(value: datetime | None) -> str | None:
    return value.strftime("%Y-%m-%d %H:%M:%S") if value else None


def codes_of(record: dict) -> list[tuple[str, str]]:
    return icd_codes_of(record)


def has_code(codes: list[tuple[str, str]], prefixes: tuple[str, ...]) -> bool:
    return any(code.startswith(prefixes) for code, _ in codes)


def clinical_blob(record: dict) -> str:
    parts = []
    for field in CLINICAL_TEXT_FIELDS:
        if field in {"icdName", "icdText"}:
            continue
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(f"{field}: {nfc(value)}")
    return "\n".join(parts)


def raw_note_channels(record: dict) -> dict[str, str]:
    summary_fields = ("ptPathologicalHistory", "ptPathologicalHistoryFamily", "pathologicalProcess", "clinicalNote")
    exam_fields = ("clinicalSigns", "fullExam", "partExam")
    return {
        "__summary__": "\n".join(nfc(record.get(f)) for f in summary_fields if nfc(record.get(f))).strip(),
        "__exam__": "\n".join(nfc(record.get(f)) for f in exam_fields if nfc(record.get(f))).strip(),
    }


def compact_context(record: dict, max_chars: int = 5200) -> dict:
    fields = {k: nfc(record.get(k)) for k in CLINICAL_TEXT_FIELDS if nfc(record.get(k))}
    text = json.dumps(fields, ensure_ascii=False)
    if len(text) > max_chars:
        # Keep each field boundary intact where possible; the model only needs
        # enough context to identify acute/chronic/transfer semantics.
        fields = {k: v[: max(200, max_chars // max(len(fields), 1))] for k, v in fields.items()}
    return {
        "admit_time": str(record.get("inTime") or ""),
        "discharge_time": str(record.get("outTime") or ""),
        "icd_codes": [raw for _, raw in codes_of(record)],
        "icd_name": nfc(record.get("icdName")),
        "department": nfc(record.get("inDepartmentName")),
        "treatment_type": nfc(record.get("treatmentTypeName")),
        "clinical_text": fields,
    }


def deterministic_semantics(record: dict, previous: dict | None) -> dict:
    codes = codes_of(record)
    blob = clinical_blob(record)
    diagnosis_low = (nfc(record.get("icdName")) + " " + nfc(record.get("icdText"))).lower()
    raw_low = (blob + " " + diagnosis_low).lower()
    note_low = blob.lower()
    folded_low = folded(raw_low)
    def hit(pattern: re.Pattern) -> bool:
        # Source files contain both NFC and decomposed Vietnamese.  Matching
        # both spellings avoids silently turning every acute note into a
        # negative when accents have been stripped.
        return bool(pattern.search(raw_low) or pattern.search(folded_low))
    target = has_code(codes, TARGET_PREFIXES)
    tia = has_code(codes, TIA_PREFIXES)
    sequela = has_code(codes, SEQUELAE_PREFIXES)
    trauma = has_code(codes, TRAUMA_PREFIXES)
    target_mention_note = bool(TARGET_WORDS.search(note_low) or TARGET_WORDS.search(folded(note_low)))
    acute_note = bool(ACUTE_WORDS.search(note_low) or ACUTE_WORDS.search(folded(note_low)))
    focal_note = bool(FOCAL_WORDS.search(note_low) or FOCAL_WORDS.search(folded(note_low)))
    imaging_note = bool(IMAGING_WORDS.search(note_low) or IMAGING_WORDS.search(folded(note_low)))
    target_mention = bool(target_mention_note or TARGET_WORDS.search(diagnosis_low) or TARGET_WORDS.search(folded(diagnosis_low)))
    acute = bool(acute_note or ACUTE_WORDS.search(diagnosis_low) or ACUTE_WORDS.search(folded(diagnosis_low)))
    focal = bool(focal_note)
    imaging = bool(imaging_note or IMAGING_WORDS.search(diagnosis_low) or IMAGING_WORDS.search(folded(diagnosis_low)))
    chronic = hit(CHRONIC_WORDS)
    transfer = hit(TRANSFER_WORDS)
    negated = hit(NEGATED_WORDS)
    imaging_negative = hit(IMAGING_NEGATIVE_WORDS)
    emergency_text = " ".join([raw_low, nfc(record.get("inDepartmentName")).lower(), nfc(record.get("treatmentTypeName")).lower()])
    emergency_folded = folded(emergency_text)
    emergency = bool(re.search(r"cấp\s*cứu|cc1|trung\s*tâm\s*đột\s*quỵ", emergency_text, re.I) or
                     re.search(r"cap\s*cuu|trung\s*tam\s*dot\s*quy", emergency_folded, re.I))
    # ICD I62 is only accepted with a non-traumatic hemorrhage semantic signal.
    hemorrhage = bool(re.search(r"xuất\s*huyết|chảy\s*máu|hemorrhag|subarachnoid|não\s*thất", raw_low, re.I) or
                      re.search(r"xuat\s*huyet|chay\s*mau|hemorrhag|subarachnoid|nao\s*that", folded_low, re.I))
    strong_target = target and not tia and not sequela and not trauma
    if has_code(codes, ("I62",)) and not hemorrhage:
        strong_target = False
    high_confidence_acute = bool(
        strong_target and not negated and not chronic and
        (acute_note or focal_note or (imaging_note and target_mention_note) or emergency)
    )
    text_rescue = bool(
        not target and target_mention_note and not negated and not chronic and
        acute_note and (focal_note or imaging_note)
    )
    # A rough relative-onset estimate catches common phrases such as “cách vào
    # viện 2 tuần”.  The LLM can provide a more precise date below.
    onset = None
    relative = re.search(r"(?:cách|trước|từ)\s*(?:vào\s*viện\s*)?(\d+)\s*(ngày|tuần|tháng|năm)", raw_low)
    if not relative:
        relative = re.search(r"(?:cach|truoc|tu)\s*(?:vao\s*vien\s*)?(\d+)\s*(ngay|tuan|thang|nam)", folded_low)
    if relative:
        number = int(relative.group(1)); unit = relative.group(2)
        unit = folded(unit)
        days = number if unit == "ngay" else number * 7 if unit == "tuan" else number * 30 if unit == "thang" else number * 365
        admit = parse_iso(str(record.get("inTime")))
        if admit:
            onset = admit - timedelta(days=days)
    return {
        "icd_target": bool(target), "tia_or_sequela": bool(tia or sequela),
        "traumatic": bool(trauma), "target_mention": target_mention,
        "acute_language": acute, "focal_language": focal, "imaging_language": imaging,
        "chronic_language": chronic, "transfer_language": transfer, "negated": negated,
        "imaging_negative": imaging_negative,
        "emergency_context": emergency, "high_confidence_acute": high_confidence_acute,
        "text_rescue": text_rescue, "estimated_onset_time": iso(onset),
        "explicit_new_onset": bool(re.search(r"đột\s*ngột|khởi\s*phát|cách\s*vào\s*viện\s*\d+|"
                                               r"sáng\s*nay|hôm\s*nay|new\s+onset|sudden", raw_low, re.I) or
                                  re.search(r"dot\s*ngot|khoi\s*phat|cach\s*vao\s*vien\s*\d+|"
                                            r"sang\s*nay|hom\s*nay|new\s+onset|sudden", folded_low, re.I)),
        "deterministic_default": bool(high_confidence_acute or text_rescue),
    }


class QwenClient:
    def __init__(self, cache_dir: Path, env_file: Path, enabled: bool, workers: int = 2):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = enabled
        self.workers = max(1, min(int(workers), 2))
        self.url = "http://127.0.0.1:8010/v1/chat/completions"
        self.model = "qwen3.5-35b-a3b"
        self.api_key = ""
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("GENERATION_API_KEY="):
                    self.api_key = line.split("=", 1)[1].strip()
                elif line.startswith("GENERATION_SERVED_MODEL_NAME="):
                    self.model = line.split("=", 1)[1].strip()
                elif line.startswith("GENERATION_HOST_PORT="):
                    self.url = f"http://127.0.0.1:{line.split('=', 1)[1].strip()}/v1/chat/completions"
        self.stats = Counter()

    @staticmethod
    def _extract(text: str) -> dict:
        text = (text or "").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if match:
                try:
                    obj = json.loads(match.group(0))
                    return obj if isinstance(obj, dict) else {}
                except json.JSONDecodeError:
                    pass
        return {}

    def ask(self, task: str, payload: dict, system: str, user: str, max_tokens: int) -> dict:
        body_for_hash = {"task": task, "payload": payload, "system": system, "user": user, "version": 3}
        key = hashlib.sha256(json.dumps(body_for_hash, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{task}_{key}.json"
        if path.exists():
            self.stats["cache_hit"] += 1
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        if not self.enabled or not self.api_key:
            self.stats["disabled_or_missing_key"] += 1
            return {}
        request_body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for attempt in range(3):
            try:
                response = requests.post(self.url, json=request_body,
                                         headers={"Authorization": f"Bearer {self.api_key}"}, timeout=180)
                response.raise_for_status()
                raw = response.json()
                content = (((raw.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
                result = self._extract(content)
                if result:
                    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                    self.stats["request_ok"] += 1
                    return result
                self.stats["empty_json"] += 1
            except Exception:
                self.stats["request_retry"] += 1
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
        self.stats["request_failed"] += 1
        return {}


SEMANTIC_SYSTEM = """You are a conservative clinical data abstractor. You must not invent facts.
Determine whether the CURRENT encounter represents a NEW acute stroke after the previous
encounter's discharge. I60-I64 codes are only supporting evidence; chronic/old/sequela,
TIA (G45), rule-out, trauma, follow-up, rehabilitation, and transfer/continuation are false.
If evidence is insufficient, return false. Return JSON only, with exactly these keys:
acute_new_stroke (boolean), onset_date (YYYY-MM-DD or null), onset_relation (after_previous_discharge,
before_or_at_previous_discharge, same_episode, unknown), reason (short string), evidence_for (array),
evidence_against (array)."""


def semantic_label(client: QwenClient, record: dict, previous: dict | None, det: dict,
                   answer_override: dict | None = None) -> dict:
    # Obvious negatives are not sent to the LLM: this keeps the 7.6k build
    # tractable and prevents a verbose model from hallucinating an event.
    if (det["tia_or_sequela"] or det["traumatic"] or det["negated"] or
            (det["imaging_negative"] and not det["icd_target"]) or
            (det["chronic_language"] and not det["acute_language"])):
        return {"acute_new_stroke": False, "onset_date": None, "onset_relation": "unknown",
                "reason": "deterministic_exclusion", "evidence_for": [], "evidence_against": [k for k, v in det.items() if v]}
    needs_llm = bool(det["icd_target"] or det["target_mention"] or det["acute_language"] or det["focal_language"])
    answer = answer_override or {}
    if needs_llm and answer_override is None:
        context = {"previous_discharge": iso(parse_iso(str(previous.get("outTime")))) if previous else None,
                   "previous": compact_context(previous, 2600) if previous else None,
                   "current": compact_context(record, 6000)}
        answer = client.ask("semantic", context, SEMANTIC_SYSTEM,
            "Assess this timeline context. The previous encounter is context only; do not use future information.\n" +
            json.dumps(context, ensure_ascii=False), 280)
    result = dict(answer)
    # Text-rescue is intentionally not a safe offline fallback: without a
    # semantic answer, only the stronger ICD-backed deterministic rule may
    # produce a positive label.  This keeps transient LLM failures
    # conservative instead of turning a mention of an old stroke into an
    # event.
    fallback_default = det["high_confidence_acute"] if not answer else det["deterministic_default"]
    result["acute_new_stroke"] = bool(result.get("acute_new_stroke", fallback_default))
    relation = str(result.get("onset_relation") or "unknown").strip().lower()
    if relation not in {"after_previous_discharge", "before_or_at_previous_discharge", "same_episode", "unknown"}:
        relation = "unknown"
    result["onset_relation"] = relation
    onset = str(result.get("onset_date") or "").strip()
    result["onset_date"] = onset if re.fullmatch(r"\d{4}-\d{2}-\d{2}", onset) else det.get("estimated_onset_time")
    # Deterministic safety rails have priority over a hallucinated true label.
    if (det["tia_or_sequela"] or det["traumatic"] or det["negated"] or
            (det["imaging_negative"] and not det["icd_target"]) or
            (det["chronic_language"] and not det["acute_language"])):
        result["acute_new_stroke"] = False
        result["reason"] = "deterministic_exclusion"
    if result["acute_new_stroke"] and det["chronic_language"] and not (det["explicit_new_onset"] or det["high_confidence_acute"]):
        result["acute_new_stroke"] = False
        result["reason"] = "chronic_context_without_current_new_onset"
    if previous and relation in {"before_or_at_previous_discharge", "same_episode"}:
        result["acute_new_stroke"] = False
        result["reason"] = "onset_before_or_same_episode_as_previous_discharge"
    elif previous is None and relation in {"before_or_at_previous_discharge", "same_episode"}:
        # There is no prior discharge to compare for a patient's first
        # encounter.  Keep the acute status for audit/input semantics.
        result["onset_relation"] = "unknown"
    # A short-gap transfer/return with no explicit new onset is almost always
    # the same stroke episode in BN3 (the record often repeats the original
    # diagnosis and focal exam).  Keep genuine new presentations if the note
    # documents a fresh onset; otherwise choose the mandated conservative false.
    if previous and det["transfer_language"] and not det["explicit_new_onset"]:
        prev_discharge = parse_iso(str(previous.get("outTime") or ""))
        current_admit = parse_iso(str(record.get("inTime") or ""))
        if prev_discharge and current_admit and 0 <= (current_admit - prev_discharge).total_seconds() / 86400.0 <= 14:
            result["acute_new_stroke"] = False
            result["onset_relation"] = "same_episode"
            result["reason"] = "short_gap_transfer_without_new_onset"
    # A true result needs either a target code or explicit stroke semantics.
    # A target mention in the previous/history text is not enough.  Positive
    # labels require current-encounter ICD support or an explicit current-note
    # text rescue pattern; this blocks LLM leakage from the previous context.
    if result["acute_new_stroke"] and not (det["icd_target"] or det["text_rescue"]):
        result["acute_new_stroke"] = False
        result["reason"] = "no_current_target_or_text_rescue"
    if not result["acute_new_stroke"] and not result.get("reason"):
        result["reason"] = "no_new_acute_stroke_evidence"
    elif not result.get("reason"):
        result["reason"] = "deterministic_high_confidence_acute"
    result["evidence_for"] = result.get("evidence_for") if isinstance(result.get("evidence_for"), list) else []
    result["evidence_against"] = result.get("evidence_against") if isinstance(result.get("evidence_against"), list) else []
    return result


TRANSLATE_SYSTEM = """Translate Vietnamese clinical text to English faithfully for a medical NLP model.
Do not add, infer, normalize, or omit facts. Preserve negation, uncertainty, chronology, numbers,
units, medications, and section meaning. Return JSON only: one string value per input field."""


def translate_record(client: QwenClient, record: dict, answer_override: dict | None = None) -> dict[str, str]:
    fields = {field: nfc(record.get(field)) for field in TRANSLATION_FIELDS if nfc(record.get(field))}
    if not fields:
        return {field: "" for field in TRANSLATION_FIELDS}
    answer = answer_override if answer_override is not None else client.ask("translate", fields, TRANSLATE_SYSTEM,
        "Translate every field value and keep exactly the same field names:\n" + json.dumps(fields, ensure_ascii=False),
        1800)
    out = {}
    if isinstance(answer, dict) and ("__summary__" in answer or "__exam__" in answer):
        out["__summary__"] = nfc(answer.get("__summary__"))
        out["__exam__"] = nfc(answer.get("__exam__"))
        # Batch answers intentionally contain only the two model channels.
        # Do not count absent field-level keys as translation fallbacks.
        return out
    for field in TRANSLATION_FIELDS:
        value = answer.get(field, "")
        out[field] = nfc(value) if isinstance(value, str) else ""
        if fields.get(field) and not out[field]:
            out[field] = fields[field]
            client.stats["translation_field_fallback"] += 1
    return out


def _batch_chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def translate_batch(client: QwenClient, records: list[dict], batch_size: int = 12) -> dict[str, dict[str, str]]:
    """Translate several encounters per request (the endpoint is the bottleneck)."""
    jobs = []
    for record in records:
        summary_fields = ("ptPathologicalHistory", "ptPathologicalHistoryFamily", "pathologicalProcess", "clinicalNote")
        exam_fields = ("clinicalSigns", "fullExam", "partExam")
        fields = {
            "summary": "\n".join(nfc(record.get(f))[:1800] for f in summary_fields if nfc(record.get(f))).strip(),
            "exam": "\n".join(nfc(record.get(f))[:1200] for f in exam_fields if nfc(record.get(f))).strip(),
        }
        fields = {k: v for k, v in fields.items() if v}
        if fields:
            jobs.append((str(record.get("treatmentCode")), fields))
    results: dict[str, dict[str, str]] = {}
    def variants(value: str) -> tuple[str, ...]:
        return (value, str(int(value))) if value.isdigit() else (value,)
    def one(batch):
        payload = [{"id": ident, "fields": fields} for ident, fields in batch]
        answer = client.ask("translate_batch", {"items": payload}, TRANSLATE_SYSTEM,
            "Translate every `fields` object faithfully. Return only "
            "{\"items\":[{\"id\":string,\"fields\":{same field names and English strings}}]}.\n" +
            json.dumps(payload, ensure_ascii=False), 8192)
        out = {}
        for item in answer.get("items", []) if isinstance(answer.get("items"), list) else []:
            if isinstance(item, dict) and item.get("id") is not None and isinstance(item.get("fields"), dict):
                parsed = {str(k): nfc(v) for k, v in item["fields"].items() if isinstance(v, str)}
                parsed = {"__summary__": parsed.get("summary", ""), "__exam__": parsed.get("exam", "")}
                for key in variants(str(item["id"])): out[key] = parsed
        return batch, out
    batches = list(_batch_chunks(jobs, batch_size))
    if client.workers > 1 and len(batches) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=client.workers) as pool:
            pairs = list(pool.map(one, batches))
    else:
        pairs = [one(batch) for batch in batches]
    for batch, out in pairs:
        for ident, fields in batch:
            translated = out.get(ident) or out.get(str(int(ident)) if ident.isdigit() else ident) or {}
            # Missing/invalid batch items are filled by translate_record's exact
            # Vietnamese fallback, never by invented English text.
            results[ident] = translated
    return results


def semantic_batch(client: QwenClient, jobs: list[tuple[dict, dict | None, dict]], batch_size: int = 20) -> dict[str, dict]:
    """Run conservative semantic prompts in batches and return raw answers."""
    if not jobs:
        return {}
    def one(batch):
        payload = []
        for record, previous, det in batch:
            payload.append({
                "id": str(record.get("treatmentCode")),
                "previous_discharge": str(previous.get("outTime")) if previous else None,
                "previous": compact_context(previous, 1800) if previous else None,
                "current": compact_context(record, 4300),
            })
        answer = client.ask("semantic_batch", {"items": payload}, SEMANTIC_SYSTEM,
            "Assess each item independently. Return only {\"items\":[{\"id\":string,"
            "\"acute_new_stroke\":boolean,\"onset_date\":string|null,"
            "\"onset_relation\":string,\"reason\":string,\"evidence_for\":[],\"evidence_against\":[]}]}.\n" +
            json.dumps(payload, ensure_ascii=False), 8192)
        out = {}
        for item in answer.get("items", []) if isinstance(answer.get("items"), list) else []:
            if isinstance(item, dict) and item.get("id") is not None:
                out[str(item["id"])] = item
        return batch, out
    batches = list(_batch_chunks(jobs, batch_size))
    if client.workers > 1 and len(batches) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=client.workers) as pool:
            pairs = list(pool.map(one, batches))
    else:
        pairs = [one(batch) for batch in batches]
    result = {}
    for batch, out in pairs:
        for record, previous, det in batch:
            ident = str(record.get("treatmentCode")); result[ident] = out.get(ident) or out.get(str(int(ident)) if ident.isdigit() else ident) or {}
    return result


def build_visit(record: dict, client: QwenClient, previous_record: dict | None, stats: Counter,
                semantic_override: dict | None = None, translation_override: dict | None = None) -> dict:
    admit = parse_iso(str(record.get("inTime") or ""))
    discharge = parse_iso(str(record.get("outTime") or ""))
    old_stats = stats
    base = build_source_visit(record, "mimic", old_stats)
    det = deterministic_semantics(record, previous_record)
    semantic = semantic_label(client, record, previous_record, det, semantic_override)
    translation = translate_record(client, record, translation_override)
    notes_vi = {
        "summary": nfc(base.get("notes", {}).get("summary")),
        "exam": nfc(base.get("notes", {}).get("exam")),
    }
    # Batch translation returns the exact two model channels.  Individual
    # The batch path stores translated summary/exam channels; the individual
    # fallback retains field-level strings for a smoke/offline run.
    summary_fields = ("ptPathologicalHistory", "ptPathologicalHistoryFamily", "pathologicalProcess", "clinicalNote")
    exam_fields = ("clinicalSigns", "fullExam", "partExam")
    if "__summary__" in translation or "__exam__" in translation:
        notes_en = {"summary": nfc(translation.get("__summary__")), "exam": nfc(translation.get("__exam__"))}
    else:
        notes_en = {
            "summary": "\n".join(translation[f] for f in summary_fields if translation.get(f)).strip(),
            "exam": "\n".join(translation[f] for f in exam_fields if translation.get(f)).strip(),
        }
    notes_en = {k: strip_scheduling(v, stats) for k, v in notes_en.items()}
    notes_vi = {k: strip_scheduling(v, stats) for k, v in notes_vi.items()}
    codes = codes_of(record)
    base.pop("_note_blob", None)
    base.pop("_admit", None); base.pop("_discharge", None)
    base.pop("_is_target", None); base.pop("_is_acute", None); base.pop("_codes", None)
    base["notes_vi"] = notes_vi
    # Only the two sanitized model channels are exposed as English text.  Raw
    # field-level translations (which may contain a scheduling sentence) stay
    # inside the cache/audit path and cannot leak into HACED input.
    base["notes_en_fields"] = dict(notes_en)
    base["notes"] = notes_en
    base["acute_new_stroke"] = bool(semantic.get("acute_new_stroke", False))
    base["acute_new_stroke_reason"] = str(semantic.get("reason") or "insufficient_evidence_conservative_negative")
    base["acute_new_stroke_evidence"] = {
        "deterministic": det,
        "llm": semantic,
    }
    base["_admit"] = admit; base["_discharge"] = discharge; base["_codes"] = codes
    base["_det"] = det; base["_semantic"] = semantic
    base["_raw_record"] = record
    # The label field is mandatory and is validated again before writing.
    if not isinstance(base["acute_new_stroke"], bool):
        base["acute_new_stroke"] = False
    return base


def public_visit(visit: dict) -> dict:
    hidden = {"_admit", "_discharge", "_codes", "_det", "_semantic", "_raw_record"}
    return {k: v for k, v in visit.items() if k not in hidden and not k.startswith("_")}


def hard_signal(visit: dict) -> dict[str, bool]:
    det = visit["_det"]
    semantic = visit["_semantic"]
    # A hard negative is a semantic confuser, not merely a patient with a past
    # stroke.  Prior target alone occurs in almost every BN3 patient.
    chronic_target = bool(det["icd_target"] and not semantic.get("acute_new_stroke", False))
    return {
        "prior_stroke_or_tia": bool(has_code(visit["_codes"], TARGET_PREFIXES + TIA_PREFIXES + SEQUELAE_PREFIXES)),
        "prior_intracranial_hemorrhage": bool(has_code(visit["_codes"], ("I60", "I61", "I62"))),
        "traumatic_hemorrhage": bool(det["traumatic"]),
        "stroke_ruleout_language": bool(det["negated"] or (det["chronic_language"] and not det["acute_language"])),
        "focal_neuro_symptom_without_target": bool(det["focal_language"] and not det["icd_target"]),
        "note_mentions_stroke_but_no_target": bool(det["target_mention"] and not det["icd_target"]),
        "chronic_target_code_without_new_event": chronic_target,
        "same_episode_or_transfer": bool(semantic.get("onset_relation") == "same_episode" or det["transfer_language"]),
        "high_vascular_burden": bool(det["icd_target"] and not semantic.get("acute_new_stroke", False)),
    }


def build_samples(visits_by_patient: dict[str, list[dict]], stats: Counter) -> list[dict]:
    samples = []
    for patient_id, all_visits in sorted(visits_by_patient.items()):
        visits = sorted(all_visits, key=lambda v: (v["_discharge"] or v["_admit"], v["_admit"], v["visit_id"]))
        completed = [v for v in visits if v["_admit"] and v["_discharge"]]
        if len(completed) < 2:
            stats["patients_dropped_less_than_two_completed"] += 1
            continue
        patient_last = max(v["_discharge"] for v in completed)
        visit_hard = {v["visit_id"]: hard_signal(v) for v in visits}
        for i, index_visit in enumerate(completed):
            index_time = index_visit["_discharge"]
            # Include current encounter and only fully completed previous
            # encounters.  Overlapping records are not allowed to leak.
            history = [v for v in completed if v["_discharge"] <= index_time and v["_discharge"] >= index_visit["_discharge"] - timedelta(days=36500)]
            history = sorted(history, key=lambda v: (v["_discharge"], v["_admit"], v["visit_id"]))
            if not history or history[-1]["visit_id"] != index_visit["visit_id"]:
                stats["index_not_last_due_to_same_discharge"] += 1
                history = [v for v in history if v["_discharge"] <= index_time]
            # A future candidate must start after discharge and must be a
            # semantically acute event.  Use estimated onset when available so
            # “stroke 3 weeks ago” cannot become a new event for a later anchor.
            future = []
            for candidate in completed:
                if candidate["_admit"] <= index_time or candidate["visit_id"] == index_visit["visit_id"]:
                    continue
                sem = candidate["_semantic"]
                if not bool(candidate["acute_new_stroke"]):
                    continue
                event_time = candidate["_admit"]
                onset_str = sem.get("onset_date") or candidate["_det"].get("estimated_onset_time")
                parsed_onset = parse_iso(onset_str)
                if parsed_onset:
                    event_time = parsed_onset
                if event_time <= index_time:
                    stats["future_candidate_onset_before_anchor"] += 1
                    continue
                future.append((event_time, candidate))
            future.sort(key=lambda pair: pair[0])
            first_event_time, first_event = future[0] if future else (None, None)
            days_to_event = ((first_event_time - index_time).total_seconds() / 86400.0) if first_event_time else None
            labels, masks = {}, {}
            available_days = max(0.0, (patient_last - index_time).total_seconds() / 86400.0)
            for horizon in HORIZONS:
                key = f"stroke_{horizon}d"
                positive = days_to_event is not None and days_to_event <= horizon
                observed = bool(positive or available_days >= horizon)
                labels[key] = int(positive and observed)
                masks[key] = int(observed)
            tags = {key: any(visit_hard[v["visit_id"]].get(key, False) for v in history)
                    for key in next(iter(visit_hard.values())).keys()}
            confuser_keys = {
                "stroke_ruleout_language", "focal_neuro_symptom_without_target",
                "note_mentions_stroke_but_no_target", "chronic_target_code_without_new_event",
                "same_episode_or_transfer", "traumatic_hemorrhage",
            }
            # Do not turn “patient ever had a stroke” into a hard negative.
            # The candidate is anchored to the index encounter (and, at most,
            # the immediately preceding encounter), which is the information a
            # ranking loss can actually use at this prediction time.
            index_signal = hard_signal(index_visit)
            previous_signal = hard_signal(history[-2]) if len(history) > 1 else {}
            candidate_signal = any(index_signal.get(k, False) or previous_signal.get(k, False) for k in confuser_keys)
            tags["hard_negative_candidate"] = bool(
                candidate_signal and any(masks[f"stroke_{h}d"] for h in HORIZONS) and
                not any(labels[f"stroke_{h}d"] for h in HORIZONS)
            )
            # Loader-compatible aliases used by HACED hard-negative features.
            tags.update({
                "prior_target_event": tags["prior_stroke_or_tia"],
                "prior_related_event": tags["prior_intracranial_hemorrhage"],
                "target_ruleout_language": tags["stroke_ruleout_language"],
                "target_symptom_or_lab_signal": tags["focal_neuro_symptom_without_target"],
                "note_mentions_target_but_no_target": tags["note_mentions_stroke_but_no_target"],
                "high_chronic_risk_burden": tags["high_vascular_burden"],
                "cardiovascular_burden": tags["high_vascular_burden"],
                "renal_burden": False,
            })
            samples.append({
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"{int(patient_id)}_{index_visit['visit_id']}",
                "patient_id": int(patient_id), "subject_id": int(patient_id),
                "index_visit_id": index_visit["visit_id"], "index_time": iso(index_time),
                "index_time_definition": "discharge_time",
                "history_start_time": iso(history[0]["_admit"]), "history_end_time": iso(index_time),
                "history_length": len(history),
                "input_visits": [public_visit(v) for v in history],
                "index_visit": {
                    "visit_id": index_visit["visit_id"], "admit_time": iso(index_visit["_admit"]),
                    "discharge_time": iso(index_time), "demographics": index_visit["demographics"],
                },
                "labels": labels, "label_masks": masks,
                "event": {
                    "first_event_time": iso(first_event_time),
                    "first_event_visit_id": first_event["visit_id"] if first_event else None,
                    "first_event_codes": [raw for _, raw in (first_event["_codes"] if first_event else [])],
                    "days_to_event": round(days_to_event, 4) if days_to_event is not None else None,
                },
                "followup": {"censor_time": iso(patient_last), "available_days": round(available_days, 4), "censoring": "patient_last_discharge"},
                "hard_negative_tags": {k: bool(v) for k, v in tags.items()},
                "is_last_visit": bool(index_visit["visit_id"] == completed[-1]["visit_id"]),
            })
    return samples


def build_vocab(samples: list[dict]) -> dict[str, int]:
    counts = Counter()
    for sample in samples:
        for visit in sample["input_visits"]:
            for item in visit.get("diagnoses_icd", []):
                counts[str(item["code"])] += 1
    return {code: i for i, (code, _) in enumerate(sorted(counts.items(), key=lambda x: (-x[1], x[0])))}


def split_samples(samples: list[dict], seed: int, val_ratio: float, test_ratio: float) -> dict:
    patients = sorted({s["patient_id"] for s in samples})
    rng = random.Random(seed); rng.shuffle(patients)
    n_train = int(len(patients) * (1 - val_ratio - test_ratio)); n_val = int(len(patients) * (1 - test_ratio))
    assignment = {p: ("train" if i < n_train else "val" if i < n_val else "test") for i, p in enumerate(patients)}
    out = {"patients": {k: [] for k in ("train", "val", "test")}, "samples": {k: [] for k in ("train", "val", "test")}}
    for p, name in assignment.items(): out["patients"][name].append(p)
    for sample in samples:
        name = assignment[sample["patient_id"]]; sample["split"] = name; out["samples"][name].append(sample["sample_id"])
    return out


def audit(samples: list[dict]) -> dict:
    failures = Counter(); label = Counter(); reasons = Counter(); hard = Counter()
    for sample in samples:
        if sample.get("index_time_definition") != "discharge_time": failures["wrong_index_definition"] += 1
        if not sample["input_visits"]: failures["empty_history"] += 1
        last = sample["input_visits"][-1]
        if last.get("discharge_time") != sample["index_time"]: failures["current_visit_not_at_index_discharge"] += 1
        for visit in sample["input_visits"][:-1]:
            if not visit.get("discharge_time") or visit["discharge_time"] >= sample["index_time"]: failures["previous_visit_not_strictly_before_index"] += 1
        if sample["is_last_visit"] and any(sample["label_masks"][f"stroke_{h}d"] for h in HORIZONS): failures["last_visit_observed"] += 1
        for h in HORIZONS:
            key = f"stroke_{h}d"; y = sample["labels"][key]; m = sample["label_masks"][key]
            if y not in (0, 1) or m not in (0, 1): failures["non_binary_label_or_mask"] += 1
            if y and not m: failures["positive_unobserved"] += 1
            label[f"{key}_observed"] += m; label[f"{key}_positive"] += y
        ys = [sample["labels"][f"stroke_{h}d"] for h in HORIZONS]
        ms = [sample["label_masks"][f"stroke_{h}d"] for h in HORIZONS]
        if any(ys[i] > ys[i + 1] for i in range(len(ys) - 1)):
            failures["non_monotone_labels"] += 1
        # Follow-up can only disappear as the horizon grows.
        if any(ms[i] < ms[i + 1] for i in range(len(ms) - 1)):
            failures["non_monotone_masks"] += 1
        for visit in sample["input_visits"]:
            if not isinstance(visit.get("acute_new_stroke"), bool): failures["acute_new_stroke_not_boolean"] += 1
            reasons[visit.get("acute_new_stroke_reason", "missing")] += 1
        if sample["hard_negative_tags"].get("hard_negative_candidate"): hard["candidates"] += 1
        if sample["is_last_visit"]: hard["last_samples"] += 1
    return {"schema_version": SCHEMA_VERSION, "failures": dict(failures), "label_counts": dict(label), "label_reasons": dict(reasons), "hard_negative": dict(hard), "samples": len(samples), "patients": len({s["patient_id"] for s in samples})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="data/raw/BachMai/BN3/benh-an-dot-3-by-code")
    parser.add_argument("--output-dir", default="data/internal_postdischarge_haced_v2")
    parser.add_argument("--qwen-env", default="/home/azureuser/minhnion/Qwen-serving/.env")
    parser.add_argument("--no-llm", action="store_true", help="deterministic smoke/offline build")
    parser.add_argument("--semantic-only", action="store_true",
                        help="use Qwen for event semantics but keep Vietnamese note channels (faster label audit)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--align-icd-vocab", default=None,
                        help="optional source icd_vocab.json; rewrite local ICDs to exact/3-char source codes for zero-shot")
    parser.add_argument("--limit-patients", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    args = parser.parse_args()
    source = Path(args.source_dir); out = Path(args.output_dir)
    if not source.is_dir(): raise SystemExit(f"source not found: {source}")
    if "deid" in source.name.lower(): raise SystemExit("Use original BN3 folder, not deid export")
    out.mkdir(parents=True, exist_ok=True)
    client = QwenClient(out / "llm_cache", Path(args.qwen_env), not args.no_llm, args.workers)
    extraction = Counter(); raw = load_source_encounters(source, extraction)
    by_patient = defaultdict(list)
    for record in raw:
        pid = nfc(record.get("patientCode")); admit = parse_iso(str(record.get("inTime") or "")); discharge = parse_iso(str(record.get("outTime") or ""))
        if pid and admit and discharge and discharge >= admit: by_patient[pid].append(record)
    if args.limit_patients:
        by_patient = {pid: by_patient[pid] for pid in sorted(by_patient)[:args.limit_patients]}
    stats = Counter(); visits_by_patient = defaultdict(list)
    total = sum(len(v) for v in by_patient.values()); done = 0
    print(f"[1/5] {len(by_patient)} patients / {total} completed encounters; llm={not args.no_llm}", flush=True)
    jobs = []
    for pid, records in sorted(by_patient.items()):
        records.sort(key=lambda r: (parse_iso(str(r.get("outTime"))) or parse_iso(str(r.get("inTime"))), str(r.get("treatmentCode"))))
        previous = None
        for record in records:
            jobs.append((pid, record, previous))
            previous = record
    records_flat = [record for _, record, _ in jobs]
    print(f"  translating in batches ...", flush=True)
    if args.semantic_only:
        translation_answers = {str(r.get("treatmentCode")): raw_note_channels(r) for r in records_flat}
    else:
        translation_answers = translate_batch(client, records_flat)
    semantic_jobs = []
    for _, record, previous in jobs:
        det = deterministic_semantics(record, previous)
        needs_llm = bool(det["icd_target"] or det["target_mention"] or det["acute_language"] or det["focal_language"])
        if needs_llm and not (det["tia_or_sequela"] or det["traumatic"] or det["negated"] or (det["chronic_language"] and not det["acute_language"])):
            semantic_jobs.append((record, previous, det))
    print(f"  semantic adjudication in batches ({len(semantic_jobs)} candidates) ...", flush=True)
    semantic_answers = semantic_batch(client, semantic_jobs)

    # Requests are independent once the previous encounter context is attached;
    # two workers match the vLLM server's MAX_NUM_SEQS=2.  At this point all LLM
    # answers are cached/collected, so visit assembly is cheap and deterministic.
    def run_job(job):
        pid, record, previous = job
        local_stats = Counter()
        ident = str(record.get("treatmentCode"))
        det = deterministic_semantics(record, previous)
        raw_semantic = semantic_answers.get(ident) if ident in semantic_answers else {}
        visit = build_visit(record, client, previous, local_stats,
                            semantic_override=raw_semantic,
                            translation_override=translation_answers.get(ident, {}))
        return pid, visit, local_stats
    if client.workers > 1 and len(jobs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=client.workers) as pool:
            for pid, visit, local_stats in pool.map(run_job, jobs):
                visits_by_patient[pid].append(visit); stats.update(local_stats); done += 1
                if done % 250 == 0: print(f"  processed {done}/{total}; qwen={dict(client.stats)}", flush=True)
    else:
        for job in jobs:
            pid, visit, local_stats = run_job(job)
            visits_by_patient[pid].append(visit); stats.update(local_stats); done += 1
            if done % 250 == 0: print(f"  processed {done}/{total}; qwen={dict(client.stats)}", flush=True)
    print(f"[2/5] assembling discharge-indexed samples ...", flush=True)
    samples = build_samples(visits_by_patient, stats)
    if args.align_icd_vocab:
        # Reuse the repository's exact/three-character MIMIC alignment logic;
        # this changes only diagnosis token IDs, never labels or notes.
        vocab = align_to_mimic_vocab(samples, Path(args.align_icd_vocab), stats)
        stats["icd_vocab_aligned"] = 1
    else:
        vocab = build_vocab(samples)
    splits = split_samples(samples, args.seed, args.val_ratio, args.test_ratio)
    result_audit = audit(samples)
    result_audit["extraction"] = dict(extraction); result_audit["builder_stats"] = dict(stats); result_audit["llm"] = dict(client.stats)
    print(f"[3/5] {len(samples)} samples / {result_audit['patients']} patients", flush=True)
    print(f"[4/5] audit failures={result_audit['failures'] or 'none'}", flush=True)
    if result_audit["failures"]:
        raise SystemExit(f"quality audit failed: {result_audit['failures']}")
    # Write only after the quality gate passes.  This makes interrupted/failed
    # builds impossible to mistake for a trainable dataset.
    (out / "icd_vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    (out / "split.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out / "build_audit.json").write_text(json.dumps(result_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    label_stats = {"samples_total": len(samples), "horizons": {}}
    for h in HORIZONS:
        key = f"stroke_{h}d"; obs = sum(s["label_masks"][key] for s in samples); pos = sum(s["labels"][key] for s in samples)
        label_stats["horizons"][key] = {"observed": obs, "positive": pos, "prevalence_observed": pos / obs if obs else 0.0}
    (out / "label_stats.json").write_text(json.dumps(label_stats, indent=2), encoding="utf-8")
    with (out / "patients_multihorizon.jsonl").open("w", encoding="utf-8") as handle:
        for sample in samples: handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    note_language = "Vietnamese fallback (run with --no-llm/--semantic-only)" if (args.no_llm or args.semantic_only) else "English Qwen translation"
    manifest = [f"# {SCHEMA_VERSION}", "", "- Index: encounter discharge (`outTime`).", "- Input: all completed encounters through and including the index encounter.", "- Event: new acute I60-I64 stroke after discharge, semantic adjudication plus deterministic safety rails.", "- TIA, sequela/old stroke, trauma, rule-out, transfer and follow-up are negative.", "- Ambiguous cases are conservative false; inspect `acute_new_stroke_evidence` before physician review.", f"- `notes` language: {note_language}; Vietnamese originals are in `notes_vi` and translation channels are in `notes_en_fields`.", "- Future scheduling/treatment outcome fields are excluded from model input.", "- `patients_multihorizon_mimic_aligned.jsonl` and `icd_vocab_mimic_aligned.json` are a derived ICD-only view of this same cohort for MIMIC-checkpoint zero-shot inference.", "", "## Horizon statistics", "", "| horizon | observed | positive | prevalence |", "|---|---:|---:|---:|"]
    for h in HORIZONS:
        e = label_stats["horizons"][f"stroke_{h}d"]; manifest.append(f"| {h}d | {e['observed']} | {e['positive']} | {e['prevalence_observed']:.4f} |")
    manifest += ["", "## Audit", "", f"- Samples: {len(samples)}", f"- Patients: {result_audit['patients']}", f"- Last-visit samples: {sum(s['is_last_visit'] for s in samples)}", f"- Hard-negative candidates: {result_audit['hard_negative'].get('candidates', 0)}", f"- LLM statistics: `{dict(client.stats)}`", ""]
    (out / "cohort_manifest.md").write_text("\n".join(manifest), encoding="utf-8")
    print(f"[5/5] wrote {out / 'patients_multihorizon.jsonl'} ({(out / 'patients_multihorizon.jsonl').stat().st_size / 1e6:.1f} MB)", flush=True)
    for h in HORIZONS:
        print(f"  {h:>3}d: observed={label_stats['horizons'][f'stroke_{h}d']['observed']} positive={label_stats['horizons'][f'stroke_{h}d']['positive']}", flush=True)


if __name__ == "__main__":
    main()
