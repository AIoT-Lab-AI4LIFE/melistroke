#!/usr/bin/env python
"""Build the internal-hospital recurrent-stroke benchmark in HACED JSONL format.

The source is a per-treatment-code JSON export (``benh-an-dot-3-by-code``). The
output mirrors ``data/stroke_prediction_standard_v2_1`` field for field so that
``run_haced.py`` consumes it with no loader changes:

    patients_multihorizon.jsonl   one sample per index admission
    icd_vocab.json                {code: index}, frequency ordered
    split.json                    {"patients": {...}, "samples": {...}}
    label_stats.json              per-horizon observed/positive counts
    leakage_audit.json            machine-checkable leakage counters
    cohort_manifest.md            human-readable cohort card

Task
----
Recurrent acute stroke, multi-horizon. For every index admission that has at
least one fully discharged prior visit, predict whether the first *acute*
admission carrying an ICD-10 target code (I60-I64) occurs within H days.

The rules below are copied from the MIMIC-IV builder manifest so the two
datasets stay comparable:

* target codes      I60, I61, I62 (haemorrhagic), I63 (ischaemic), I64
                    G45 (TIA) and I69 (sequelae) are explicitly NOT targets
* input rule        every input visit needs admit AND discharge strictly
                    before ``index_time``
* label rule        event = first target-coded admission with admit time in
                    ``(index_time, index_time + H]``
* censoring         observed_only -- a horizon is masked unless the event
                    happened or the follow-up window is fully covered

Horizons 180d and 365d are emitted but masked everywhere: the seven-month
extraction window observes only 12.5% and 7.1% of them respectively. Keeping
all five keys leaves ``num_horizons=5``, so the horizon embedding table lines up
row for row with the MIMIC checkpoint and zero-shot transfer needs no surgery.

Usage
-----
    python tools/build_internal_dataset.py --output-dir data/internal_recurrent_v1
"""

from __future__ import annotations

import os

# Shared server: cap BLAS threads before numpy is imported, not after.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
import glob
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


SCHEMA_VERSION = "internal_recurrent_standard_v1"
DEFAULT_SOURCE = "data/internal_hospital/BN Đợt 3/benh-an-dot-3-by-code"
HORIZONS = [7, 30, 90, 180, 365]
# Horizons the seven-month window cannot observe; emitted but masked everywhere.
MASKED_HORIZONS = {180, 365}

TARGET_PREFIXES = ("I60", "I61", "I62", "I63", "I64")
TIA_PREFIXES = ("G45",)
SEQUELAE_PREFIXES = ("I69", "Z86")
TRAUMATIC_PREFIXES = ("S06",)
VASCULAR_PREFIXES = (
    "I10", "I11", "I12", "I13", "E10", "E11", "E12", "E13", "E14",
    "E78", "I48", "I50", "I70", "I25", "I20", "I65", "I67",
)
RENAL_PREFIXES = ("N18", "N19", "Z99")

# Same fifteen concepts as configs/haced_stroke.yaml, in the same order.
LAB_NAMES = [
    "glucose", "hba1c", "creatinine", "blood_urea_nitrogen", "total_cholesterol",
    "ldl_c", "hdl_c", "triglycerides", "pt", "inr", "aptt", "hemoglobin",
    "platelet_count", "white_blood_cells", "c_reactive_protein",
]

# name -> (regex over subclinicalResult, plausible native range)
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
LAB_RE = {name: re.compile(pat, re.IGNORECASE) for name, (pat, _) in LAB_PATTERNS.items()}

# Multiplicative factors converting the local units to the MIMIC-IV units.
# Only used with --lab-units mimic (needed for zero-shot, where the lab
# z-scoring statistics come from the MIMIC training folds).
LAB_UNIT_TO_MIMIC = {
    "glucose": 18.016,              # mmol/L -> mg/dL
    "creatinine": 1.0 / 88.4,       # umol/L -> mg/dL
    "blood_urea_nitrogen": 2.8,     # urea mmol/L -> BUN mg/dL
    "total_cholesterol": 38.67,     # mmol/L -> mg/dL
    "ldl_c": 38.67,
    "hdl_c": 38.67,
    "triglycerides": 88.57,
    "hemoglobin": 0.1,              # g/L -> g/dL
    # platelet_count G/L == K/uL, white_blood_cells G/L == K/uL,
    # hba1c %, pt s, inr ratio, aptt s, c_reactive_protein mg/L: unchanged.
}

VITAL_RANGES = {
    "temperature": (30.0, 43.0),
    "breathRate": (5.0, 60.0),
    "weight": (20.0, 250.0),
    "height": (50.0, 220.0),
    "bloodPressureMax": (50.0, 300.0),
    "bloodPressureMin": (20.0, 200.0),
    "pulse": (20.0, 250.0),
    "virBmi": (10.0, 70.0),
    "virBodySurfaceArea": (0.5, 3.0),
    "spo2": (50.0, 100.0),          # stored as a 0-1 fraction, rescaled first
}

# Vitals are written into the same `labs` list under `vital_*` names. The loader
# selects channels by name, so `data.lab_names` in the YAML decides which fifteen
# are used: the MIMIC panel for the faithful run, or a vitals-substituted panel
# for the ablation. One dataset, two configs, no code change.
VITAL_CHANNEL_NAMES = {
    "bloodPressureMax": "vital_sbp",
    "bloodPressureMin": "vital_dbp",
    "pulse": "vital_pulse",
    "temperature": "vital_temperature",
    "breathRate": "vital_resp_rate",
    "spo2": "vital_spo2",
    "virBmi": "vital_bmi",
}

TEXT_FIELDS = [
    "pathologicalProcess", "fullExam", "partExam", "clinicalSigns", "clinicalNote",
    "ptPathologicalHistory", "subclinicalResult", "treatmentDirection",
    "ptPathologicalHistoryFamily",
]
VITAL_FIELDS = list(VITAL_RANGES)

# Note channels. Two sources keep the shape of the MIMIC [discharge, radiology] setup.
NOTE_SOURCES = {
    "summary": ["ptPathologicalHistory", "ptPathologicalHistoryFamily", "pathologicalProcess", "clinicalNote"],
    "exam": ["clinicalSigns", "fullExam", "partExam"],
}

# Phrases that reveal a *scheduled future encounter*. The label is "another
# admission happens", so leaving these in lets the model read the answer off the
# history note. Whole sentences containing them are dropped.
# ``[\s_]`` rather than ``\s``: the word segmenter joins syllables with an
# underscore, so "tai_kham" has to trip the same pattern as "tai kham".
SCHEDULING_RE = re.compile(
    r"(h[eẹ]n[\s_]+kh[aá]m|t[aá]i[\s_]+kh[aá]m|kh[aá]m[\s_]+l[aạ]i|h[eẹ]n[\s_]+t[aá]i|"
    r"chuy[eể]n[\s_]+vi[eệ]n|chuy[eể]n[\s_]+tuy[eế]n|[đd]i[eề]u[\s_]+tr[iị][\s_]+ti[eế]p|"
    r"nh[aậ]p[\s_]+vi[eệ]n[\s_]+l[aạ]i|h[eẹ]n[\s_]+sau|ra[\s_]+vi[eệ]n[\s_]+h[eẹ]n)",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;\n\r])")

# Vietnamese equivalents of the note regexes the MIMIC builder uses.
VN_TARGET_MENTION_RE = re.compile(
    r"([đd][oộ]t\s*qu[yỵ]|nh[oồ]i\s*m[aá]u\s*n[aã]o|xu[aấ]t\s*huy[eế]t\s*n[aã]o|"
    r"ch[aả]y\s*m[aá]u\s*n[aã]o|tai\s*bi[eế]n\s*m[aạ]ch\s*m[aá]u|"
    r"xu[aấ]t\s*huy[eế]t\s*d[uư][oớ]i\s*nh[eệ]n)",
    re.IGNORECASE,
)
VN_RULEOUT_RE = re.compile(
    r"(lo[aạ]i\s*tr[uừ]\s*[đd][oộ]t\s*qu[yỵ]|theo\s*d[oõ]i\s*[đd][oộ]t\s*qu[yỵ]|"
    r"nghi\s*ng[oờ]\s*[đd][oộ]t\s*qu[yỵ]|ch[uư]a\s*lo[aạ]i\s*tr[uừ]|td\s*[đd][oộ]t\s*qu[yỵ])",
    re.IGNORECASE,
)
VN_FOCAL_RE = re.compile(
    r"(y[eế]u\s*n[uử]a\s*ng[uư][oờ]i|li[eệ]t\s*n[uử]a\s*ng[uư][oờ]i|n[oó]i\s*kh[oó]|"
    r"m[eé]o\s*mi[eệ]ng|th[aấ]t\s*ng[oô]n|t[eê]\s*n[uử]a\s*ng[uư][oờ]i|"
    r"n[oó]i\s*ng[oọ]ng|li[eệ]t\s*m[aặ]t|y[eế]u\s*t[uứ]\s*chi)",
    re.IGNORECASE,
)

TARGET_LIKE_FEATURE_NAMES = (
    "target_icd_family", "prior_or_sequelae_icd", "traumatic_intracranial_hemorrhage",
    "note_target_mention", "note_ruleout_language", "focal_neuro_symptom",
)

# The nine tags mirror the MIMIC schema. hard_negative_candidate deliberately
# drops prior_stroke_or_tia: it covers 94.1% of this cohort and its association
# with the event is inverted, so ORing it in makes the tag uninformative.
BASE_TAGS = (
    "prior_stroke_or_tia", "prior_intracranial_hemorrhage", "prior_sah_subdural",
    "traumatic_hemorrhage", "stroke_ruleout_language",
    "focal_neuro_symptom_without_target", "note_mentions_stroke_but_no_target",
    "high_vascular_burden", "severe_renal_burden",
)
CANDIDATE_TAGS = tuple(t for t in BASE_TAGS if t != "prior_stroke_or_tia")


# --------------------------------------------------------------------------- #
# source loading
# --------------------------------------------------------------------------- #

def merge_blocks(blocks: list[dict]) -> dict:
    """Collapse a multi-block file into one encounter.

    273 of the 7622 files hold a JSON list rather than an object: repeated saves
    of the same encounter. All identity fields (treatmentCode, patientCode,
    inTime, outTime, ICD, department) agree across blocks; only vitals and the
    exam free text differ, and some blocks are empty shells. Longest text wins,
    vitals take the median.
    """
    if len(blocks) == 1:
        return dict(blocks[0])
    merged = dict(blocks[-1])
    for field in TEXT_FIELDS:
        candidates = [b.get(field) for b in blocks]
        candidates = [c for c in candidates if isinstance(c, str) and c.strip()]
        merged[field] = max(candidates, key=len) if candidates else None
    for field in VITAL_FIELDS:
        values = []
        for block in blocks:
            raw = block.get(field)
            if raw is None:
                continue
            try:
                values.append(float(raw))
            except (TypeError, ValueError):
                continue
        merged[field] = float(statistics.median(values)) if values else None
    return merged


def parse_dt(value, fmt: str):
    if not value:
        return None
    try:
        return datetime.strptime(str(value).strip(), fmt)
    except (TypeError, ValueError):
        return None


def load_encounters(source_dir: Path, stats: Counter) -> list[dict]:
    encounters: dict[str, dict] = {}
    for path in sorted(glob.glob(str(source_dir / "*.json"))):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        blocks = payload if isinstance(payload, list) else [payload]
        stats["files_read"] += 1
        if len(blocks) > 1:
            stats["files_multi_block"] += 1
            stats["blocks_merged_away"] += len(blocks) - 1
        record = merge_blocks(blocks)
        # 131 of the source encounters store decomposed (NFD) Vietnamese. Every
        # phrase regex below is written against precomposed characters, so
        # without this they silently return no match -- which would zero out
        # target_like_features, the hard-negative tags and the lab patterns.
        for field in TEXT_FIELDS:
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


# --------------------------------------------------------------------------- #
# field extraction
# --------------------------------------------------------------------------- #

def icd_codes_of(record: dict) -> list[tuple[str, str]]:
    """Return [(normalised_code, raw_code)] from every diagnosis slot."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(raw):
        if not isinstance(raw, str):
            return
        raw = raw.strip().upper()
        if not raw:
            return
        norm = raw.replace(".", "").replace(" ", "")
        if not norm or norm in seen:
            return
        seen.add(norm)
        out.append((norm, raw))

    for key in ("icdCode", "inIcdCode", "inIcdSubCode"):
        add(record.get(key))
    for key in ("icdSubCode",):
        raw = record.get(key)
        if isinstance(raw, str):
            for part in raw.split(";"):
                add(part)
    return out


def has_prefix(codes: list[tuple[str, str]], prefixes: tuple[str, ...]) -> bool:
    return any(norm.startswith(prefixes) for norm, _ in codes)


def count_prefix(codes: list[tuple[str, str]], prefixes: tuple[str, ...]) -> int:
    return len({norm[:3] for norm, _ in codes if norm.startswith(prefixes)})


def is_acute_admission(record: dict, admit, discharge) -> bool:
    """Emergency arrival, or an inpatient stay of at least two days.

    Filters out scheduled outpatient follow-ups, which are still coded I63 and
    would otherwise inflate the 90-day event rate from 11.7% to 42.8%.
    """
    department = str(record.get("inDepartmentName") or "")
    if re.search(r"C[aấ]p\s*c[uứ]u|CC1|CC\s+L[UƯ]U", department, re.IGNORECASE):
        return True
    if str(record.get("treatmentTypeName") or "").strip() == "Điều trị nội trú":
        if admit and discharge:
            return (discharge - admit).total_seconds() / 86400.0 >= 2.0
    return False


def clean_vitals(record: dict) -> dict[str, float]:
    """Clip to physiological ranges. Raw extremes reach BP 141125 and BMI 228623."""
    out: dict[str, float] = {}
    for field, (low, high) in VITAL_RANGES.items():
        raw = record.get(field)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if field == "spo2":
            value = value * 100.0 if value <= 1.0 else value
        if math.isnan(value) or not (low <= value <= high):
            continue
        out[field] = value
    return out


def parse_labs(text: str | None, units: str, stats: Counter) -> list[dict]:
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


def strip_scheduling(text: str, stats: Counter) -> str:
    """Drop sentences announcing a future encounter."""
    if not text:
        return ""
    kept, removed = [], 0
    for sentence in SENTENCE_SPLIT_RE.split(text):
        if sentence.strip() and SCHEDULING_RE.search(sentence):
            removed += 1
            continue
        kept.append(sentence)
    if removed:
        stats["note_sentences_stripped"] += removed
        stats["notes_with_scheduling_language"] += 1
    text = "".join(kept)
    # A phrase can straddle a boundary ("dieu tri\ntiep"), leaving both halves
    # innocuous on their own. Excise whatever the sentence pass could not see.
    text, n_spans = SCHEDULING_RE.subn(" ", text)
    if n_spans:
        stats["note_spans_stripped_across_boundary"] += n_spans
    return text.strip()


# Set by main() when --word-segment is passed. PhoBERT-family encoders
# (vinai/phobert-*, demdecuong/vihealthbert-base-word) expect word-segmented
# input, and the training collate tokenizes raw strings, so segmentation has to
# happen here at build time to stay reproducible and auditable.
_SEGMENTER = None


def maybe_segment(text: str) -> str:
    if not text or _SEGMENTER is None:
        return text
    return "\n".join(_SEGMENTER(line) if line.strip() else line for line in text.split("\n"))


_WS_RE = re.compile(r"\s+")


def drop_contained_parts(parts: list[str], stats: Counter) -> list[str]:
    """Remove sections duplicated inside a longer sibling section.

    ``clinicalNote`` routinely restates ``pathologicalProcess`` verbatim, which
    burns a large slice of the 256-token budget on the same sentences twice.
    Longest section wins; surviving sections keep their original field order.
    """
    if len(parts) < 2:
        return parts
    flat = [_WS_RE.sub(" ", p).lower() for p in parts]
    order = sorted(range(len(parts)), key=lambda i: -len(flat[i]))
    keep: list[int] = []
    for i in order:
        if any(flat[i] in flat[j] for j in keep):
            stats["note_sections_deduplicated"] += 1
            continue
        keep.append(i)
    return [parts[i] for i in sorted(keep)]


def build_notes(record: dict, stats: Counter) -> tuple[dict[str, str], str]:
    """Return (notes written to the JSONL, raw blob used for regex features).

    The two differ when --word-segment is on: the encoder wants "yeu_nua_nguoi"
    but the phrase regexes below match on spaces, so features are always derived
    from the unsegmented text.
    """
    notes, raw_parts = {}, []
    for source, fields in NOTE_SOURCES.items():
        parts = [str(record.get(f)).strip() for f in fields if isinstance(record.get(f), str) and record.get(f).strip()]
        parts = drop_contained_parts(parts, stats)
        raw = strip_scheduling("\n".join(parts), stats)
        raw_parts.append(raw)
        notes[source] = strip_scheduling(maybe_segment(raw), stats)
    return notes, " ".join(raw_parts)


def age_at(dob, moment) -> float | None:
    if dob is None or moment is None:
        return None
    years = (moment - dob).days / 365.25
    return round(years, 2) if 0 <= years <= 120 else None


def normalize_sex(value) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).strip().lower()
    if text.startswith("nam") or text == "m":
        return "M"
    if text.startswith("n") or text == "f":
        return "F"
    return ""


# --------------------------------------------------------------------------- #
# visit + sample assembly
# --------------------------------------------------------------------------- #

def build_visit(record: dict, units: str, stats: Counter) -> dict:
    admit = parse_dt(record.get("inTime"), "%Y/%m/%d %H:%M:%S")
    discharge = parse_dt(record.get("outTime"), "%Y/%m/%d %H:%M:%S")
    dob = parse_dt(record.get("patientDob"), "%d/%m/%Y")
    codes = icd_codes_of(record)
    notes, note_blob = build_notes(record, stats)

    diagnoses = [
        {
            "code": f"10:{norm}",
            "raw_code": raw,
            "is_target_stroke": norm.startswith(TARGET_PREFIXES),
            "is_tia": norm.startswith(TIA_PREFIXES),
            "is_prior_or_sequelae": norm.startswith(SEQUELAE_PREFIXES),
            "is_traumatic_intracranial_hemorrhage": norm.startswith(TRAUMATIC_PREFIXES),
        }
        for norm, raw in codes
    ]

    # Supplied explicitly so the loader never falls back to its English
    # stroke-prefix heuristic (see CLAUDE.md, "Multi-task quirks").
    target_like = {
        "target_icd_family": float(has_prefix(codes, TARGET_PREFIXES)),
        "prior_or_sequelae_icd": float(has_prefix(codes, TIA_PREFIXES + SEQUELAE_PREFIXES)),
        "traumatic_intracranial_hemorrhage": float(has_prefix(codes, TRAUMATIC_PREFIXES)),
        "note_target_mention": float(bool(VN_TARGET_MENTION_RE.search(note_blob))),
        "note_ruleout_language": float(bool(VN_RULEOUT_RE.search(note_blob))),
        "focal_neuro_symptom": float(bool(VN_FOCAL_RE.search(note_blob))),
    }

    labs = parse_labs(record.get("subclinicalResult"), units, stats)
    for field, value in clean_vitals(record).items():
        channel = VITAL_CHANNEL_NAMES.get(field)
        if channel:
            labs.append({"name": channel, "value": round(value, 4)})
            stats[f"lab_hit_{channel}"] += 1

    return {
        "visit_id": int(record["treatmentCode"]),
        "admit_time": admit.strftime("%Y-%m-%d %H:%M:%S") if admit else None,
        "discharge_time": discharge.strftime("%Y-%m-%d %H:%M:%S") if discharge else None,
        "demographics": {
            "age": age_at(dob, admit),
            "sex": normalize_sex(record.get("patientGenderName")),
            "race": "OTHER",            # not recorded locally; keeps the 8-dim demo vector
        },
        "diagnoses_icd": diagnoses,
        "labs": labs,
        "notes": notes,
        "target_like_features": target_like,
        "_admit": admit,
        "_discharge": discharge,
        "_is_target": has_prefix(codes, TARGET_PREFIXES),
        "_is_acute": is_acute_admission(record, admit, discharge),
        "_codes": codes,
        "_note_blob": note_blob,
    }


def public_visit(visit: dict) -> dict:
    return {k: v for k, v in visit.items() if not k.startswith("_")}


def history_tags(history: list[dict]) -> dict[str, bool]:
    history_has_target = any(v["_is_target"] for v in history)
    blob = " ".join(v["_note_blob"] for v in history)
    tags = {
        "prior_stroke_or_tia": any(
            has_prefix(v["_codes"], TARGET_PREFIXES + TIA_PREFIXES + SEQUELAE_PREFIXES) for v in history
        ),
        "prior_intracranial_hemorrhage": any(has_prefix(v["_codes"], ("I60", "I61", "I62")) for v in history),
        "prior_sah_subdural": any(has_prefix(v["_codes"], ("I60", "I62")) for v in history),
        "traumatic_hemorrhage": any(has_prefix(v["_codes"], TRAUMATIC_PREFIXES) for v in history),
        "stroke_ruleout_language": bool(VN_RULEOUT_RE.search(blob)),
        "focal_neuro_symptom_without_target": bool(VN_FOCAL_RE.search(blob)) and not history_has_target,
        "note_mentions_stroke_but_no_target": bool(VN_TARGET_MENTION_RE.search(blob)) and not history_has_target,
        "high_vascular_burden": any(count_prefix(v["_codes"], VASCULAR_PREFIXES) >= 2 for v in history),
        "severe_renal_burden": any(has_prefix(v["_codes"], RENAL_PREFIXES) for v in history),
    }
    tags["hard_negative_candidate"] = any(tags[t] for t in CANDIDATE_TAGS)
    # Generic aliases the loader also knows about (HARD_NEGATIVE_TAG_NAMES).
    tags["prior_target_event"] = tags["prior_stroke_or_tia"]
    tags["prior_related_event"] = tags["prior_intracranial_hemorrhage"]
    tags["target_ruleout_language"] = tags["stroke_ruleout_language"]
    tags["target_symptom_or_lab_signal"] = tags["focal_neuro_symptom_without_target"]
    tags["note_mentions_target_but_no_target"] = tags["note_mentions_stroke_but_no_target"]
    tags["high_chronic_risk_burden"] = tags["high_vascular_burden"]
    tags["cardiovascular_burden"] = tags["high_vascular_burden"]
    tags["renal_burden"] = tags["severe_renal_burden"]
    return tags


def build_samples(visits_by_patient, data_end, event_mode: str, min_history: int,
                  audit: Counter) -> list[dict]:
    samples = []
    for patient_code, visits in sorted(visits_by_patient.items()):
        visits = sorted(visits, key=lambda v: v["_admit"])
        for i, index_visit in enumerate(visits):
            index_time = index_visit["_admit"]

            history, excluded_overlap, excluded_no_discharge = [], 0, 0
            for j, candidate in enumerate(visits):
                if j == i:
                    continue
                if candidate["_admit"] >= index_time:
                    continue
                discharge = candidate["_discharge"]
                if discharge is None:
                    # Cannot prove the stay ended before the index. MIMIC sets
                    # require_history_discharge_before_index, so drop it rather
                    # than fall back to the admit time.
                    excluded_no_discharge += 1
                    continue
                if discharge >= index_time:
                    excluded_overlap += 1        # mirrors MIMIC discharge_at_or_after_index
                    continue
                history.append(candidate)
            audit["excluded_history_discharge_at_or_after_index"] += excluded_overlap
            audit["excluded_history_missing_discharge_time"] += excluded_no_discharge
            if len(history) < min_history:
                audit["skipped_insufficient_history"] += 1
                continue

            def is_event(v):
                if event_mode == "any":
                    return v["_is_target"]
                return v["_is_target"] and v["_is_acute"]

            future = [
                (v["_admit"] - index_time).total_seconds() / 86400.0
                for v in visits
                if v is not index_visit and v["_admit"] > index_time and is_event(v)
            ]
            days_to_event = min(future) if future else None
            available = (data_end - index_time).total_seconds() / 86400.0

            labels, masks = {}, {}
            for horizon in HORIZONS:
                key = f"stroke_{horizon}d"
                positive = days_to_event is not None and days_to_event <= horizon
                observed = positive or available >= horizon
                if horizon in MASKED_HORIZONS:
                    observed = False
                labels[key] = int(positive and observed)
                masks[key] = int(observed)

            first_event = next(
                (v for v in visits
                 if v is not index_visit and v["_admit"] > index_time and is_event(v)),
                None,
            )
            samples.append({
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"{int(patient_code)}_{index_visit['visit_id']}",
                "patient_id": int(patient_code),
                "subject_id": int(patient_code),
                "index_visit_id": index_visit["visit_id"],
                "index_time": index_time.strftime("%Y-%m-%d %H:%M:%S"),
                "history_start_time": history[0]["_admit"].strftime("%Y-%m-%d %H:%M:%S"),
                "history_end_time": (history[-1]["_discharge"] or history[-1]["_admit"]).strftime("%Y-%m-%d %H:%M:%S"),
                "history_length": len(history),
                "input_visits": [public_visit(v) for v in history],
                "index_visit": {
                    # Only the anchor. Diagnoses, notes, labs and outcome fields of
                    # the index encounter are never exposed.
                    "visit_id": index_visit["visit_id"],
                    "admit_time": index_visit["admit_time"],
                    "discharge_time": index_visit["discharge_time"],
                    "demographics": index_visit["demographics"],
                },
                "labels": labels,
                "label_masks": masks,
                "event": {
                    "first_event_time": first_event["admit_time"] if first_event else None,
                    "first_event_visit_id": first_event["visit_id"] if first_event else None,
                    "first_event_codes": [raw for _, raw in (first_event["_codes"] if first_event else [])],
                    "days_to_event": round(days_to_event, 4) if days_to_event is not None else None,
                },
                "followup": {
                    "censor_time": data_end.strftime("%Y-%m-%d %H:%M:%S"),
                    "available_days": round(available, 4),
                },
                "hard_negative_tags": history_tags(history),
                "is_last_visit": bool(i == len(visits) - 1),
            })
    return samples


# --------------------------------------------------------------------------- #
# vocabulary, splits, audit
# --------------------------------------------------------------------------- #

def build_icd_vocab(samples: list[dict]) -> dict[str, int]:
    counts: Counter = Counter()
    for sample in samples:
        for visit in sample["input_visits"]:
            for item in visit["diagnoses_icd"]:
                counts[item["code"]] += 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {code: idx for idx, (code, _) in enumerate(ranked)}


def align_to_mimic_vocab(samples: list[dict], mimic_vocab_path: Path, audit: Counter) -> dict[str, int]:
    """Rewrite codes onto the MIMIC vocabulary so a MIMIC checkpoint can be run
    zero-shot. Exact ICD-10 match first, then a three-character backoff."""
    with open(mimic_vocab_path) as handle:
        vocab = {str(k): int(v) for k, v in json.load(handle).items()}
    known = set(vocab)
    three_char = {}
    for code in known:
        if code.startswith("10:"):
            three_char.setdefault(f"10:{code[3:6]}", code)

    for sample in samples:
        for visit in sample["input_visits"]:
            remapped = []
            for item in visit["diagnoses_icd"]:
                code = item["code"]
                if code in known:
                    audit["icd_mapped_exact"] += 1
                elif f"10:{code[3:6]}" in known:
                    code = f"10:{code[3:6]}"
                    audit["icd_mapped_three_char"] += 1
                elif f"10:{code[3:6]}" in three_char:
                    code = three_char[f"10:{code[3:6]}"]
                    audit["icd_mapped_three_char"] += 1
                else:
                    audit["icd_unmapped_to_other_bucket"] += 1
                    code = None
                if code is None:
                    continue
                remapped.append({**item, "code": code})
            visit["diagnoses_icd"] = remapped
    return vocab


def build_splits(samples: list[dict], n_folds: int, seed: int,
                 val_ratio: float) -> tuple[dict, dict[int, int]]:
    patients = sorted({s["patient_id"] for s in samples})
    rng = np.random.RandomState(seed)
    order = np.array(patients)
    rng.shuffle(order)
    n = len(order)
    n_train, n_val = int(n * (1 - val_ratio - 0.2)), int(n * (1 - 0.2))
    assign = {}
    for rank, patient in enumerate(order.tolist()):
        if rank < n_train:
            assign[patient] = "train"
        elif rank < n_val:
            assign[patient] = "val"
        else:
            assign[patient] = "test"
    fold_of = {int(p): int(rank % n_folds) for rank, p in enumerate(order.tolist())}

    patient_split = defaultdict(list)
    for patient, name in assign.items():
        patient_split[name].append(int(patient))
    sample_split = defaultdict(list)
    for sample in samples:
        name = assign[sample["patient_id"]]
        sample["split"] = name
        sample["fold"] = fold_of[sample["patient_id"]]
        sample_split[name].append(sample["sample_id"])
    return (
        {
            "patients": {k: sorted(v) for k, v in patient_split.items()},
            "samples": {k: sorted(v) for k, v in sample_split.items()},
            "folds": {str(k): v for k, v in fold_of.items()},
        },
        fold_of,
    )


def run_leakage_audit(samples: list[dict], audit: Counter) -> dict:
    violations = Counter()
    for sample in samples:
        index_time = datetime.strptime(sample["index_time"], "%Y-%m-%d %H:%M:%S")
        index_id = sample["index_visit_id"]
        for visit in sample["input_visits"]:
            admit = datetime.strptime(visit["admit_time"], "%Y-%m-%d %H:%M:%S")
            if admit >= index_time:
                violations["input_visit_admit_time_violations"] += 1
            discharge = visit["discharge_time"]
            if discharge is None or datetime.strptime(discharge, "%Y-%m-%d %H:%M:%S") >= index_time:
                violations["input_visit_discharge_time_violations"] += 1
            if visit["visit_id"] == index_id:
                violations["index_visit_leaked_into_history"] += 1
            for banned in ("treatmentEndTypeName", "treatmentResultName", "treatmentDirection", "outCode", "endCode"):
                if banned in visit:
                    violations["outcome_field_in_input_visit"] += 1
            # Per source, not on the concatenation: the loader renders sources as
            # "[summary]\n...\n\n[exam]\n...", so a phrase cannot bridge them and
            # joining with a space would invent violations that never reach the
            # tokenizer.
            for note_text in visit["notes"].values():
                if SCHEDULING_RE.search(note_text):
                    violations["scheduling_language_remaining"] += 1
        event_days = sample["event"]["days_to_event"]
        if event_days is not None and event_days <= 0:
            violations["event_not_strictly_after_index"] += 1
        for horizon in MASKED_HORIZONS:
            if sample["label_masks"][f"stroke_{horizon}d"] != 0:
                violations["unobservable_horizon_not_masked"] += 1
    return {**{k: int(v) for k, v in violations.items()}, "_counters": {k: int(v) for k, v in audit.items()}}


def label_statistics(samples: list[dict]) -> dict:
    stats = {"samples_total": len(samples), "horizons": {}, "splits": {}}
    for horizon in HORIZONS:
        key = f"stroke_{horizon}d"
        observed = sum(s["label_masks"][key] for s in samples)
        positive = sum(s["labels"][key] for s in samples if s["label_masks"][key])
        stats["horizons"][key] = {
            "total": len(samples),
            "observed": observed,
            "positive": positive,
            "prevalence_observed": (positive / observed) if observed else 0.0,
            "observed_fraction": observed / len(samples) if samples else 0.0,
        }
    for name in ("train", "val", "test"):
        subset = [s for s in samples if s.get("split") == name]
        entry = {"samples": len(subset), "patients": len({s["patient_id"] for s in subset}), "horizons": {}}
        for horizon in HORIZONS:
            key = f"stroke_{horizon}d"
            observed = sum(s["label_masks"][key] for s in subset)
            positive = sum(s["labels"][key] for s in subset if s["label_masks"][key])
            entry["horizons"][key] = {
                "observed": observed,
                "positive": positive,
                "prevalence_observed": (positive / observed) if observed else 0.0,
            }
        stats["splits"][name] = entry
    return stats


def write_manifest(path: Path, samples: list[dict], label_stats: dict, leakage: dict,
                   args, extraction: dict) -> None:
    lengths = sorted(s["history_length"] for s in samples)

    def pct(p):
        return lengths[min(int(len(lengths) * p), len(lengths) - 1)] if lengths else 0

    tag_counts = Counter()
    for sample in samples:
        for tag, value in sample["hard_negative_tags"].items():
            if value:
                tag_counts[tag] += 1

    lines = [
        f"# {SCHEMA_VERSION}",
        "",
        "## Task",
        "",
        "- Target: `recurrent_acute_stroke`",
        f"- Horizons: `{HORIZONS}` days (`{sorted(MASKED_HORIZONS)}` emitted but masked everywhere)",
        "- Sample unit: `index_admission`",
        "- Input rule: every input visit needs admit and discharge strictly before index_time",
        f"- Event rule: first {'target-coded' if args.event_mode == 'any' else 'ACUTE target-coded'} "
        "admission with admit time in (index_time, index_time + horizon]",
        "- Censoring policy: `observed_only`",
        f"- Administrative censor time: `{args.data_end}`",
        "",
        "## Counts",
        "",
        f"- Source files read: {extraction.get('files_read', 0)}",
        f"- Multi-block files merged: {extraction.get('files_multi_block', 0)} "
        f"({extraction.get('blocks_merged_away', 0)} redundant blocks dropped)",
        f"- Samples written: {len(samples)}",
        f"- Eligible patients: {len({s['patient_id'] for s in samples})}",
        f"- Samples skipped for insufficient history: {leakage['_counters'].get('skipped_insufficient_history', 0)}",
        f"- History visits excluded (discharge at/after index): "
        f"{leakage['_counters'].get('excluded_history_discharge_at_or_after_index', 0)}",
        f"- History length summary: min {lengths[0] if lengths else 0}, median {pct(0.5)}, "
        f"p75 {pct(0.75)}, p95 {pct(0.95)}, max {lengths[-1] if lengths else 0}",
        f"- Samples that are the patient's last observed visit: "
        f"{sum(1 for s in samples if s['is_last_visit'])}",
        "",
        "## Label Statistics",
        "",
        "| Horizon | Total | Observed | Positive | Prevalence observed |",
        "|---|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        key = f"stroke_{horizon}d"
        entry = label_stats["horizons"][key]
        lines.append(
            f"| {key} | {entry['total']} | {entry['observed']} | {entry['positive']} | "
            f"{entry['prevalence_observed']:.6f} |"
        )
    lines += [
        "",
        "## Hard-negative tags",
        "",
        "`hard_negative_candidate` is the OR of every tag except `prior_stroke_or_tia`, which",
        "covers ~94% of this cohort and is inversely associated with the event.",
        "",
        "| Tag | Samples | Rate |",
        "|---|---:|---:|",
    ]
    for tag in BASE_TAGS + ("hard_negative_candidate",):
        count = tag_counts.get(tag, 0)
        lines.append(f"| {tag} | {count} | {count / max(len(samples), 1):.3f} |")
    lines += [
        "",
        "## Leakage Audit",
        "",
    ]
    for key, value in sorted(leakage.items()):
        if key != "_counters":
            lines.append(f"- {key}: {value}")
    lines += [
        "",
        "## Known limitations",
        "",
        "- Cohort selection requires two or more encounters in the extraction window, so the",
        "  negative class is depleted and absolute prevalence is not comparable to MIMIC-IV.",
        "  Compare discrimination and gate behaviour, not calibration.",
        "- Samples that are the patient's last observed visit are negative by construction.",
        "  Report performance stratified on `is_last_visit`.",
        "- Notes are Vietnamese; the frozen text encoder differs from Clinical-Longformer.",
        "- Target codes are frequent in the input vocabulary here, unlike MIMIC-IV where they",
        "  fall outside the top 256. Prior stroke is a strong, legitimate feature.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", default=DEFAULT_SOURCE,
                        help="directory of per-treatment-code JSON files (use the ORIGINAL, not the de-identified copy)")
    parser.add_argument("--output-dir", default="data/internal_recurrent_v1")
    parser.add_argument("--event-mode", choices=["acute", "any"], default="acute",
                        help="'acute' = primary definition; 'any' = E1 sensitivity run")
    parser.add_argument("--data-end", default=None,
                        help="administrative censor time YYYY-MM-DD HH:MM:SS (default: latest discharge in the source)")
    parser.add_argument("--min-history", type=int, default=1)
    parser.add_argument("--lab-units", choices=["native", "mimic"], default="native",
                        help="'mimic' converts local units for zero-shot transfer")
    parser.add_argument("--word-segment", action="store_true",
                        help="run underthesea word segmentation on notes; required by PhoBERT-family "
                             "encoders such as demdecuong/vihealthbert-base-word")
    parser.add_argument("--align-icd-vocab", default=None,
                        help="path to a MIMIC icd_vocab.json; remaps codes for zero-shot transfer")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-patients", type=int, default=0, help="smoke test: keep only N patients")
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    if not source_dir.is_dir():
        raise SystemExit(f"source directory not found: {source_dir}")
    if "deid" in source_dir.name:
        raise SystemExit(
            "refusing to build from the de-identified export: patientDob is randomised there, "
            "which destroys age, and dates inside the narrative are shifted."
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.word_segment:
        global _SEGMENTER
        from underthesea import word_tokenize
        _SEGMENTER = lambda line: word_tokenize(line, format="text")  # noqa: E731
        print("word segmentation: underthesea (PhoBERT-family input)")

    extraction: Counter = Counter()
    audit: Counter = Counter()

    print(f"[1/7] reading {source_dir} ...")
    encounters = load_encounters(source_dir, extraction)
    print(f"      {extraction['files_read']} files -> {len(encounters)} encounters "
          f"({extraction['files_multi_block']} multi-block merged)")

    print("[2/7] building visits ...")
    visits_by_patient: dict[str, list[dict]] = defaultdict(list)
    dropped = 0
    for record in encounters:
        patient_code = str(record.get("patientCode") or "").strip()
        if not patient_code:
            dropped += 1
            continue
        visit = build_visit(record, args.lab_units, extraction)
        if visit["_admit"] is None:
            dropped += 1
            continue
        visits_by_patient[patient_code].append(visit)
    extraction["dropped_visits"] = dropped

    # Derived from the whole extraction, before --limit-patients, so a smoke run
    # censors at the same date as the full build.
    if args.data_end:
        data_end = datetime.strptime(args.data_end, "%Y-%m-%d %H:%M:%S")
    else:
        data_end = max(
            (v["_discharge"] or v["_admit"])
            for visits in visits_by_patient.values() for v in visits
        )
        args.data_end = data_end.strftime("%Y-%m-%d %H:%M:%S")

    if args.limit_patients:
        keep = sorted(visits_by_patient)[: args.limit_patients]
        visits_by_patient = {k: visits_by_patient[k] for k in keep}
    n_visits = sum(len(v) for v in visits_by_patient.values())
    print(f"      {n_visits} visits / {len(visits_by_patient)} patients (dropped {dropped})")
    print(f"      administrative censor time = {args.data_end}")

    print(f"[3/7] assembling samples (event-mode={args.event_mode}) ...")
    samples = build_samples(visits_by_patient, data_end, args.event_mode, args.min_history, audit)
    if not samples:
        raise SystemExit("no samples produced; check --min-history and the source data")
    print(f"      {len(samples)} samples / {len({s['patient_id'] for s in samples})} patients")

    print("[4/7] ICD vocabulary ...")
    if args.align_icd_vocab:
        vocab = align_to_mimic_vocab(samples, Path(args.align_icd_vocab), audit)
        print(f"      aligned to MIMIC vocab ({len(vocab)} codes): "
              f"exact {audit['icd_mapped_exact']}, 3-char {audit['icd_mapped_three_char']}, "
              f"unmapped {audit['icd_unmapped_to_other_bucket']}")
    else:
        vocab = build_icd_vocab(samples)
        print(f"      {len(vocab)} distinct codes built from history visits")
    (output_dir / "icd_vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    print("[5/7] splits ...")
    splits, _ = build_splits(samples, args.n_folds, args.seed, args.val_ratio)
    (output_dir / "split.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"      patients train/val/test = "
          f"{len(splits['patients']['train'])}/{len(splits['patients']['val'])}/{len(splits['patients']['test'])}")

    print("[6/7] leakage audit ...")
    leakage = run_leakage_audit(samples, audit)
    hard_failures = {k: v for k, v in leakage.items() if k != "_counters" and v}
    for key, value in sorted(hard_failures.items()):
        print(f"      !! {key}: {value}")
    (output_dir / "leakage_audit.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")

    print("[7/7] writing outputs ...")
    stats = label_statistics(samples)
    (output_dir / "label_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_manifest(output_dir / "cohort_manifest.md", samples, stats, leakage, args, extraction)

    jsonl_path = output_dir / "patients_multihorizon.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print()
    print(f"wrote {jsonl_path} ({jsonl_path.stat().st_size / 1e6:.1f} MB)")
    print(f"{'horizon':<14}{'observed':>10}{'obs%':>8}{'positive':>10}{'prevalence':>12}")
    for horizon in HORIZONS:
        entry = stats["horizons"][f"stroke_{horizon}d"]
        print(f"{'stroke_%dd' % horizon:<14}{entry['observed']:>10}"
              f"{entry['observed_fraction'] * 100:>7.1f}%{entry['positive']:>10}"
              f"{entry['prevalence_observed'] * 100:>11.2f}%")
    hits = {k[len("lab_hit_"):]: v for k, v in extraction.items() if k.startswith("lab_hit_")}
    lab_hits = {k: v for k, v in hits.items() if not k.startswith("vital_")}
    vital_hits = {k: v for k, v in hits.items() if k.startswith("vital_")}
    n_enc = max(extraction["files_read"], 1)
    print(f"\nchannel coverage over all {n_enc} encounters "
          f"(counted before --limit-patients):")
    print(f"  labs   {len(lab_hits)}/{len(LAB_NAMES)} concepts seen, "
          f"{sum(lab_hits.values())} values, {sum(lab_hits.values()) / n_enc:.2f} per encounter")
    print(f"  vitals {len(vital_hits)}/{len(VITAL_CHANNEL_NAMES)} channels seen, "
          f"{sum(vital_hits.values())} values, {sum(vital_hits.values()) / n_enc:.2f} per encounter")
    print(f"note sentences stripped for scheduling language: {extraction['note_sentences_stripped']}")
    if hard_failures:
        raise SystemExit("leakage audit reported violations; do not train on this build")
    print("leakage audit clean.")


if __name__ == "__main__":
    main()
