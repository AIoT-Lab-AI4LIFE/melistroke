#!/usr/bin/env python3
"""Build the Bach Mai BN3 admission-indexed stroke benchmark.

The cohort intentionally mirrors ``stroke_prediction_standard_v2_1``:

* every eligible encounter after the first completed encounter is an index
  admission and ``index_time`` is its admission time;
* model input contains only encounters discharged strictly before index time;
* the index encounter is never part of model input;
* the outcome is the first semantically adjudicated acute-stroke admission at
  or after index time (an event in the index encounter has ``days_to_event=0``);
* negative horizons are observed only while follow-up is available.

One canonical JSONL is emitted.  Source-compatible zero-shot and hybrid
transfer learning use different vocabularies at load time; they do not use
duplicated cohorts.  The builder also performs strict, unit-aware extraction
of the fifteen MIMIC stroke lab channels and keeps the raw extraction
provenance for audit.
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
import tempfile
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import requests


HORIZONS = (7, 30, 90, 180, 365)
SCHEMA_VERSION = "internal_stroke_history_to_index_v3"
TARGET_PREFIXES = ("I60", "I61", "I62", "I63", "I64")
TIA_PREFIXES = ("G45",)
SEQUELAE_PREFIXES = ("I69", "Z86")
TRAUMA_PREFIXES = ("S06",)
LAB_NAMES = (
    "glucose", "hba1c", "creatinine", "blood_urea_nitrogen",
    "total_cholesterol", "ldl_c", "hdl_c", "triglycerides",
    "pt", "inr", "aptt", "hemoglobin", "platelet_count",
    "white_blood_cells", "c_reactive_protein",
)
TEXT_FIELDS = (
    "ptPathologicalHistory", "ptPathologicalHistoryFamily",
    "pathologicalProcess", "clinicalSigns", "fullExam", "partExam",
    "clinicalNote",
)
SOURCE_TEXT_FIELDS = TEXT_FIELDS + ("subclinicalResult",)
VITAL_FIELDS = (
    "temperature", "breathRate", "weight", "height", "bloodPressureMax",
    "bloodPressureMin", "pulse", "virBmi", "virBodySurfaceArea", "spo2",
)
VITAL_RANGES = {
    "temperature": (30.0, 43.0), "breathRate": (5.0, 60.0),
    "weight": (20.0, 250.0), "height": (50.0, 220.0),
    "bloodPressureMax": (50.0, 300.0), "bloodPressureMin": (20.0, 200.0),
    "pulse": (20.0, 250.0), "virBmi": (10.0, 70.0),
    "virBodySurfaceArea": (0.5, 3.0), "spo2": (50.0, 100.0),
}

NUMBER = r"(?P<value>\d+(?:[.,]\d+)?)"
UNIT = r"(?P<unit>µ?mol/?[lL]|u?mol/?[lL]|micromol/?[lL]|mg/?d[lL]|g/?[lL]|g/?d[lL]|%|giây|s(?:ec(?:ond)?s?)?)?"
SEP = r"\s*(?:\*\s*)?(?::|=|-)?\s*"


def _rx(label: str, *, flags: int = re.IGNORECASE) -> re.Pattern:
    return re.compile(label + SEP + NUMBER + r"\s*" + UNIT, flags)


# Patterns are deliberately assay-specific.  They must not match an analyte
# mentioned inside another analyte's verbose Vietnamese description.
LAB_PATTERNS: dict[str, tuple[re.Pattern, ...]] = {
    "glucose": (
        _rx(r"(?:Định\s*lượng\s+)?Glucose\s*(?:\[(?:Máu|M[aá]u)\]|(?:trong\s+)?m[aá]u)?"),
    ),
    "hba1c": (_rx(r"(?:Định\s*lượng\s+)?HbA1c"),),
    "creatinine": (
        _rx(r"(?:Định\s*lượng\s+)?Creatinin(?:e)?\s*(?:\[(?:Máu|M[aá]u)\]|(?:trong\s+)?m[aá]u)?"),
    ),
    "blood_urea_nitrogen": (
        _rx(r"(?:Định\s*lượng\s+)?Ur[êe](?:a)?\s*(?:\[(?:Máu|M[aá]u)\]|(?:trong\s+)?m[aá]u)?"),
    ),
    "total_cholesterol": (
        _rx(r"(?:Định\s*lượng\s+)?Cholesterol\s*(?:to[aà]n\s*ph[aầ]n|TP)"),
        _rx(r"(?:^|[;\n\r])\s*Cholesterol(?![^:\n\r;]{0,80}(?:LDL|HDL|lipoprotein))"),
    ),
    "ldl_c": (
        _rx(r"(?:Định\s*lượng\s+)?LDL\s*-?\s*C(?:\s*\([^)]{0,140}\))?"),
    ),
    "hdl_c": (
        _rx(r"(?:Định\s*lượng\s+)?HDL\s*-?\s*C(?:\s*\([^)]{0,140}\))?"),
    ),
    "triglycerides": (_rx(r"(?:Định\s*lượng\s+)?Triglycerid(?:e|es)?"),),
    "pt": (
        _rx(r"(?<!A)\bPT\s*\(\s*s\s*\)"),
        _rx(r"(?<!A)\bPT(?!\s*(?:-|\()?\s*(?:INR|%))"),
    ),
    "inr": (
        _rx(r"(?:\bPT\s*-\s*)?\bINR\b"),
    ),
    "aptt": (
        _rx(r"\bAPTT\s*\(\s*s\s*\)"),
        _rx(r"\bAPTT(?!\s*\(\s*Bệnh\s*/\s*Chứng\s*\))"),
    ),
    "hemoglobin": (
        _rx(r"(?<![A-Z])\bHGB\b(?:\s*\(\s*Hemoglobin\s*\))?"),
        _rx(r"(?<!MCH\s)\bHemoglobin\b"),
    ),
    "platelet_count": (
        _rx(r"\bPLT\b(?:\s*\(\s*Số\s*lượng\s*tiểu\s*cầu\s*\))?"),
    ),
    "white_blood_cells": (
        _rx(r"\bWBC\b(?:\s*\(\s*Số\s*lượng\s*bạch\s*cầu\s*\))?"),
    ),
    "c_reactive_protein": (
        _rx(r"(?:Định\s*lượng\s+)?CRP(?:\s*\(\s*C\s*-?\s*Reactive\s+Protein\s*\))?"),
        _rx(r"C\s*-?\s*reactive\s+protein"),
    ),
}

CANONICAL_RANGES = {
    "glucose": (20.0, 1500.0), "hba1c": (3.0, 25.0),
    "creatinine": (0.1, 30.0), "blood_urea_nitrogen": (1.0, 300.0),
    "total_cholesterol": (20.0, 1000.0), "ldl_c": (2.0, 600.0),
    "hdl_c": (2.0, 250.0), "triglycerides": (5.0, 3000.0),
    "pt": (5.0, 150.0), "inr": (0.5, 15.0), "aptt": (10.0, 200.0),
    "hemoglobin": (2.0, 25.0), "platelet_count": (5.0, 1500.0),
    "white_blood_cells": (0.1, 200.0), "c_reactive_protein": (0.0, 1000.0),
}

IMAGING_START_RE = re.compile(
    r"(?:Chụp\s+(?:cộng\s*hưởng\s*từ|cắt\s*lớp\s*vi\s*tính|CLVT|MRI|CT)|"
    r"Cộng\s*hưởng\s*từ|MRI\b|CLVT\b|CTA\b|MRA\b|"
    r"Doppler\s+(?:động\s*mạch\s*cảnh|xuyên\s*sọ)|"
    r"Siêu\s*âm\s+Doppler)", re.IGNORECASE,
)
NEXT_SECTION_RE = re.compile(
    r"(?=\s*(?:[-+]\s*)?(?:Xét\s*nghiệm|Sinh\s*hóa|Đông\s*máu|"
    r"Chẩn\s*đoán\s*hình\s*ảnh|Siêu\s*âm|Chụp\s+|Doppler\s+|"
    r"WBC\b|HGB\b|PLT\b|APTT\b|PT\b|Định\s*lượng\s+))",
    re.IGNORECASE,
)
NEURO_IMAGING_RE = re.compile(
    r"(sọ\s*não|não|mạch\s*não|động\s*mạch\s*cảnh|xuyên\s*sọ|brain|cerebr|intracran)",
    re.IGNORECASE,
)
TARGET_TEXT_RE = re.compile(
    r"(đột\s*quỵ|nhồi\s*máu\s*não|xuất\s*huyết\s*não|chảy\s*máu\s*não|"
    r"tai\s*biến\s*mạch\s*máu|stroke|cerebral\s*infarct|intracranial\s*hemorrhage)",
    re.IGNORECASE,
)
ACUTE_TEXT_RE = re.compile(
    r"(cấp\s*tính|nhồi\s*máu(?:\s*não)?\s*cấp|"
    r"xuất\s*huyết\s*(?:não|nội\s*sọ|dưới\s*nhện|não\s*thất)|"
    r"chảy\s*máu\s*(?:não|nội\s*sọ)|khởi\s*phát|"
    r"đột\s*ngột|mới\s*xuất\s*hiện|acute|new\s+onset|recent\s+infarct)",
    re.IGNORECASE,
)
CHRONIC_TEXT_RE = re.compile(
    r"(di\s*chứng|tiền\s*sử|cũ|mạn|ổ\s*khuyết|thoái\s*hóa|sequela|history\s+of|old\s+infarct|chronic)",
    re.IGNORECASE,
)
NEGATED_TEXT_RE = re.compile(
    r"(không\s*(?:ghi\s*nhận|thấy|có)?\s*(?:tổn\s*thương|nhồi\s*máu|xuất\s*huyết|đột\s*quỵ)|"
    r"chưa\s*(?:phát\s*hiện|ghi\s*nhận|thấy)|loại\s*trừ|theo\s*dõi|"
    r"no\s+(?:acute\s+)?(?:infarct|hemorrhage)|rule\s*out)",
    re.IGNORECASE,
)
FOCAL_TEXT_RE = re.compile(
    r"(liệt\s*nửa\s*người|yếu\s*nửa\s*người|méo\s*miệng|nói\s*khó|thất\s*ngôn|"
    r"hemiparesis|hemiplegia|facial\s*droop|aphasia|dysarthria)", re.IGNORECASE,
)
EMERGENCY_RE = re.compile(r"(cấp\s*cứu|trung\s*tâm\s*đột\s*quỵ|stroke\s*center|cc1)", re.IGNORECASE)


def nfc(value: Any) -> str:
    return unicodedata.normalize("NFC", str(value or "")).strip()


def folded(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(value or "").lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def parse_time(value: Any) -> datetime | None:
    text = nfc(value)
    if not text:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
        "%d/%m/%Y %H:%M:%S", "%d/%m/%Y",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    return None


def iso(value: datetime | None) -> str | None:
    return value.strftime("%Y-%m-%d %H:%M:%S") if value else None


def age_at(dob: datetime | None, moment: datetime | None) -> float | None:
    if dob is None or moment is None:
        return None
    years = (moment - dob).days / 365.25
    return round(years, 2) if 0 <= years <= 120 else None


def normalize_sex(value: Any) -> str:
    text = folded(nfc(value))
    if text.startswith("nam") or text == "m":
        return "M"
    if text.startswith("nu") or text == "f":
        return "F"
    return ""


def normalize_unit(unit: Any) -> str:
    text = folded(nfc(unit)).replace(" ", "").replace("μ", "u").replace("µ", "u")
    text = text.replace("lit", "l")
    aliases = {
        "mmol": "mmol/l", "mmol/l": "mmol/l",
        "umol": "umol/l", "umol/l": "umol/l", "micromol/l": "umol/l",
        "mg/dl": "mg/dl", "g/l": "g/l", "g/dl": "g/dl",
        "giay": "sec", "s": "sec", "sec": "sec", "second": "sec", "seconds": "sec",
        "%": "%",
    }
    return aliases.get(text, text)


def _to_float(raw: Any) -> float | None:
    try:
        value = float(str(raw).replace(",", "."))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _canonical_lab_value(name: str, raw_value: float, raw_unit: str) -> tuple[float | None, str, str]:
    """Return canonical MIMIC-scale value, unit and conversion provenance."""

    unit = normalize_unit(raw_unit)
    value = float(raw_value)
    rule = "identity"
    if name == "glucose":
        if unit == "mmol/l" or (not unit and value < 40):
            value *= 18.016; rule = "mmol_l_to_mg_dl"
        canonical_unit = "mg/dL"
    elif name == "creatinine":
        # This export commonly prints 'mmol' for values (e.g. 62--100) that are
        # clinically micromol/L.  The numeric scale plus the blood assay label is
        # therefore part of the explicit conversion rule and is audited.
        if unit in {"umol/l", "mmol/l"} or (not unit and value >= 20):
            value /= 88.4; rule = "umol_l_scale_to_mg_dl"
        canonical_unit = "mg/dL"
    elif name == "blood_urea_nitrogen":
        if unit == "mmol/l" or (not unit and value < 40):
            value *= 2.801; rule = "urea_mmol_l_to_bun_mg_dl"
        canonical_unit = "mg/dL"
    elif name in {"total_cholesterol", "ldl_c", "hdl_c"}:
        if unit == "mmol/l" or (not unit and value < 20):
            value *= 38.67; rule = "mmol_l_to_mg_dl"
        canonical_unit = "mg/dL"
    elif name == "triglycerides":
        if unit == "mmol/l" or (not unit and value < 40):
            value *= 88.57; rule = "mmol_l_to_mg_dl"
        canonical_unit = "mg/dL"
    elif name == "hemoglobin":
        if unit == "g/l" or (not unit and value > 25):
            value *= 0.1; rule = "g_l_to_g_dl"
        canonical_unit = "g/dL"
    elif name in {"pt", "aptt"}:
        canonical_unit = "sec"
    elif name == "inr":
        canonical_unit = "ratio"
    elif name in {"platelet_count", "white_blood_cells"}:
        canonical_unit = "10^9/L"
    elif name == "hba1c":
        canonical_unit = "%"
    elif name == "c_reactive_protein":
        canonical_unit = "mg/L"
    else:
        canonical_unit = unit
    low, high = CANONICAL_RANGES[name]
    if not low <= value <= high:
        return None, canonical_unit, rule
    return float(value), canonical_unit, rule


def _valid_assay_match(name: str, match: re.Match) -> bool:
    full = folded(match.group(0))
    unit = normalize_unit(match.groupdict().get("unit"))
    if name == "pt":
        if "inr" in full or "%" in full or "pt%" in full:
            return False
        return "(s)" in full.replace(" ", "") or unit == "sec"
    if name == "aptt":
        if "benh/chung" in full.replace(" ", ""):
            return False
        return "(s)" in full.replace(" ", "") or unit == "sec" or _to_float(match.group("value")) >= 10
    if name == "inr":
        return _to_float(match.group("value")) is not None
    if name == "hemoglobin":
        return not re.search(r"\bMCHC?\b", match.group(0), re.IGNORECASE)
    return True


def parse_labs(text: str | None, stats: Counter | None = None) -> list[dict]:
    stats = stats if stats is not None else Counter()
    text = nfc(text)
    if not text:
        return []
    by_name: dict[str, list[dict]] = defaultdict(list)
    occupied: list[tuple[int, int, str]] = []
    for name in LAB_NAMES:
        seen_spans: set[tuple[int, int]] = set()
        for pattern in LAB_PATTERNS[name]:
            for match in pattern.finditer(text):
                span = match.span()
                if span in seen_spans:
                    continue
                seen_spans.add(span)
                if not _valid_assay_match(name, match):
                    stats[f"lab_rejected_semantic_{name}"] += 1
                    continue
                raw_value = _to_float(match.group("value"))
                if raw_value is None:
                    stats[f"lab_rejected_non_numeric_{name}"] += 1
                    continue
                raw_unit = nfc(match.groupdict().get("unit"))
                value, unit, conversion = _canonical_lab_value(name, raw_value, raw_unit)
                if value is None:
                    stats[f"lab_rejected_range_{name}"] += 1
                    continue
                # No accepted span may represent two different assays.
                for start, end, other in occupied:
                    if max(start, span[0]) < min(end, span[1]) and other != name:
                        raise ValueError(
                            f"Cross-lab parser collision: {other} and {name} both matched "
                            f"{text[max(0, span[0]-30):span[1]+30]!r}"
                        )
                occupied.append((span[0], span[1], name))
                by_name[name].append({
                    "value": value,
                    "unit": unit,
                    "raw_value": raw_value,
                    "raw_unit": raw_unit or None,
                    "source_span": match.group(0).strip(),
                    "parser_rule": conversion,
                })
                stats[f"lab_measurements_{name}"] += 1
    out = []
    for name in LAB_NAMES:
        rows = by_name.get(name, [])
        if not rows:
            continue
        values = [row["value"] for row in rows]
        median = float(statistics.median(values))
        out.append({
            "name": name,
            "value": round(median, 6),
            "unit": rows[0]["unit"],
            "aggregation": "median",
            "n_measurements": len(rows),
            "measurements": rows,
        })
        stats[f"lab_encounters_{name}"] += 1
    return out


def extract_imaging(text: str | None) -> tuple[str, str]:
    """Extract radiology-like spans and the neuroimaging subset."""

    text = nfc(text)
    if not text:
        return "", ""
    starts = [m.start() for m in IMAGING_START_RE.finditer(text)]
    spans: list[str] = []
    for index, start in enumerate(starts):
        hard_end = starts[index + 1] if index + 1 < len(starts) else min(len(text), start + 1400)
        chunk = text[start:hard_end]
        # Stop at the next clearly unrelated section, but keep at least the
        # procedure label and its result.
        section = NEXT_SECTION_RE.search(chunk[20:])
        if section:
            chunk = chunk[: 20 + section.start()]
        chunk = re.sub(r"\s+", " ", chunk).strip(" ;+-\r\n")
        if len(chunk) >= 12 and chunk not in spans:
            spans.append(chunk)
    radiology = "\n".join(spans)
    neuro = "\n".join(span for span in spans if NEURO_IMAGING_RE.search(span))
    return radiology, neuro


def merge_blocks(blocks: list[dict]) -> dict:
    if len(blocks) == 1:
        return dict(blocks[0])
    merged = dict(blocks[-1])
    for field in SOURCE_TEXT_FIELDS:
        values = [nfc(block.get(field)) for block in blocks if nfc(block.get(field))]
        merged[field] = max(values, key=len) if values else None
    for field in VITAL_FIELDS:
        values = [_to_float(block.get(field)) for block in blocks]
        values = [value for value in values if value is not None]
        merged[field] = statistics.median(values) if values else None
    return merged


def load_encounters(source_dir: Path, stats: Counter, max_records: int | None = None) -> list[dict]:
    encounters: dict[str, dict] = {}
    for path in sorted(glob.glob(str(source_dir / "*.json"))):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        blocks = payload if isinstance(payload, list) else [payload]
        blocks = [block for block in blocks if isinstance(block, dict)]
        stats["files_read"] += 1
        stats["raw_blocks"] += len(blocks)
        if not blocks:
            stats["dropped_empty_file"] += 1
            continue
        record = merge_blocks(blocks)
        for field in SOURCE_TEXT_FIELDS:
            record[field] = nfc(record.get(field)) or None
        treatment = nfc(record.get("treatmentCode"))
        if not treatment:
            stats["dropped_no_treatment_code"] += 1
            continue
        if treatment in encounters:
            # Retain the richer duplicate deterministically.
            old = encounters[treatment]
            old_len = sum(len(nfc(old.get(field))) for field in SOURCE_TEXT_FIELDS)
            new_len = sum(len(nfc(record.get(field))) for field in SOURCE_TEXT_FIELDS)
            if new_len > old_len:
                encounters[treatment] = record
            stats["duplicate_treatment_code"] += 1
            continue
        encounters[treatment] = record
        if max_records and len(encounters) >= int(max_records):
            break
    return list(encounters.values())


def icd_codes_of(record: dict) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        if not isinstance(value, str):
            return
        for raw in re.split(r"[;,|]", value):
            raw = raw.strip().upper()
            code = re.sub(r"[^A-Z0-9]", "", raw)
            if code and code not in seen:
                seen.add(code)
                result.append((code, raw))

    for key in ("icdCode", "inIcdCode", "inIcdSubCode", "icdSubCode"):
        add(record.get(key))
    return result


def has_prefix(codes: Iterable[tuple[str, str]], prefixes: tuple[str, ...]) -> bool:
    return any(code.startswith(prefixes) for code, _ in codes)


def clean_vitals(record: dict, stats: Counter) -> dict[str, float]:
    result = {}
    for field, (low, high) in VITAL_RANGES.items():
        value = _to_float(record.get(field))
        if value is None:
            continue
        if field == "spo2" and 0 < value <= 1:
            value *= 100.0
        if low <= value <= high:
            result[field] = round(value, 4)
            stats[f"vital_valid_{field}"] += 1
        else:
            stats[f"vital_rejected_{field}"] += 1
    return result


def build_note_channels(record: dict) -> dict[str, str]:
    discharge_parts = []
    for field in TEXT_FIELDS:
        value = nfc(record.get(field))
        if value:
            discharge_parts.append(f"[{field}] {value}")
    radiology, _ = extract_imaging(record.get("subclinicalResult"))
    return {"discharge": "\n".join(discharge_parts), "radiology": radiology}


def numeric_signature(text: str) -> list[str]:
    # Capture complete digit sequences even in clinical tokens such as G15,
    # I63 or HbA1c.  The previous negative look-behind could see only the
    # trailing ``5`` in G15 and incorrectly reject the faithful English GCS 15.
    values = re.findall(r"\d+(?:[.,]\d+)?", text or "")
    return sorted(value.replace(",", ".").lstrip("0") or "0" for value in values)


def numeric_sequence(text: str) -> list[str]:
    """Ordered counterpart of ``numeric_signature`` for strict translation QC."""

    values = re.findall(r"\d+(?:[.,]\d+)?", text or "")
    return [value.replace(",", ".").lstrip("0") or "0" for value in values]


class QwenClient:
    def __init__(self, cache_dir: Path, env_file: Path, enabled: bool, workers: int = 2):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = bool(enabled)
        self.workers = max(1, min(int(workers), 2))
        self.url = "http://127.0.0.1:8010/v1/chat/completions"
        self.model = "qwen3.5-35b-a3b"
        self.api_key = ""
        self._stats_lock = threading.Lock()
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("GENERATION_API_KEY="):
                    self.api_key = line.split("=", 1)[1].strip()
                elif line.startswith("GENERATION_SERVED_MODEL_NAME="):
                    self.model = line.split("=", 1)[1].strip()
                elif line.startswith("GENERATION_HOST_PORT="):
                    port = line.split("=", 1)[1].strip()
                    self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.stats = Counter()

    def bump(self, key: str, amount: int = 1) -> None:
        """Update request counters safely when two vLLM sequences run in parallel."""

        with self._stats_lock:
            self.stats[key] += int(amount)

    def stats_snapshot(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self.stats)

    def merge_stats(self, values: Counter | dict[str, int]) -> None:
        with self._stats_lock:
            self.stats.update(values)

    @staticmethod
    def _json_object(text: str) -> dict:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.I | re.S)
        try:
            value = json.loads(text)
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if not match:
                return {}
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                return {}

    def cache_path_for(self, task: str, payload: dict, system: str, user: str) -> Path:
        cache_payload = {"version": 1, "task": task, "payload": payload, "system": system, "user": user}
        key = hashlib.sha256(json.dumps(cache_payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{task}_{key}.json"

    def invalidate_cached_answer(self, task: str, payload: dict, system: str, user: str) -> None:
        """Remove a schema-valid JSON response that failed downstream QC."""

        self.cache_path_for(task, payload, system, user).unlink(missing_ok=True)

    def ask(
        self,
        task: str,
        payload: dict,
        system: str,
        user: str,
        max_tokens: int,
        *,
        allow_request: bool = True,
    ) -> dict:
        cache_path = self.cache_path_for(task, payload, system, user)
        if cache_path.exists():
            try:
                self.bump("cache_hit")
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.bump("bad_cache")
        if not allow_request:
            self.bump("cache_miss_without_request")
            return {}
        if not self.enabled or not self.api_key:
            self.bump("disabled_or_missing_key")
            return {}
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": int(max_tokens),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for attempt in range(3):
            try:
                response = requests.post(
                    self.url, json=request,
                    headers={"Authorization": f"Bearer {self.api_key}"}, timeout=240,
                )
                response.raise_for_status()
                content = (((response.json().get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
                answer = self._json_object(content)
                if answer:
                    cache_path.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
                    self.bump("request_ok")
                    return answer
                self.bump("empty_json")
            except Exception:
                self.bump("request_retry")
                if attempt < 2:
                    time.sleep(0.75 * (attempt + 1))
        self.bump("request_failed")
        return {}


def indexed_response_items(answer: dict) -> dict[str, dict]:
    """Normalize either {id: object} or {items: [{id: ...}, ...]} replies."""

    raw = answer.get("items", answer) if isinstance(answer, dict) else {}
    if isinstance(raw, dict):
        return {str(key): value for key, value in raw.items() if isinstance(value, dict)}
    if isinstance(raw, list):
        result = {}
        for item in raw:
            if not isinstance(item, dict) or item.get("id") is None:
                continue
            result[str(item["id"])] = item
        return result
    return {}


def response_item(items: dict[str, dict], ident: str) -> dict:
    if ident in items:
        return items[ident]
    try:
        return items.get(str(int(ident)), {})
    except ValueError:
        return {}


TRANSLATION_SYSTEM = """Translate Vietnamese clinical text to English faithfully for a medical NLP model.
Do not summarize, infer, normalize, add, or omit facts. Preserve negation, uncertainty, chronology,
all units, medications, section meaning, and every __NUMxxxx__ placeholder exactly once and unchanged.
The placeholders protect the original numbers and must never be translated or removed. Return JSON only.
For each item id return exactly two strings named discharge and radiology."""

SEMANTIC_SYSTEM = """You are a conservative clinical phenotype abstractor. Decide whether each CURRENT
encounter is an acute stroke admission. I60-I64 codes are supporting evidence, never sufficient alone.
Use only the current encounter's presentation, diagnosis and neuroimaging. Acute ischemic stroke,
intracerebral/subarachnoid/non-traumatic intracranial hemorrhage are true. Isolated TIA, traumatic
hemorrhage, old stroke, sequela/history, rehabilitation/follow-up, rule-out, and negative workup are
false. A transfer from another hospital can still be a true acute-stroke admission. Do not invent facts.
Return JSON only, mapping each id to exactly: acute_stroke_admission (boolean), subtype
(ischemic|hemorrhagic|unspecified|none), reason (short string), evidence_for (array), evidence_against
(array). Never return null for acute_stroke_admission."""

TRANSLATION_CHANNEL_SYSTEM = """Translate one Vietnamese clinical-text channel into English verbatim.
Do not summarize, infer, normalize clinical facts, add, or omit information. Translate every section in
the original order, including terse fragments. Preserve negation, uncertainty, medications, units and
every __NUMxxxx__ placeholder exactly once and unchanged. Expand only unambiguous Vietnamese clinical
abbreviations into their English medical equivalents (for example THA=hypertension, DTĐ/ĐTĐ=diabetes
mellitus, NMN=cerebral infarction, TBMMN=stroke). Return JSON only as {"translation": "..."}."""

TRANSLATION_CHANNEL_STRICT_SYSTEM = """Translate one Vietnamese clinical-text channel into English
verbatim. Do not summarize, infer, normalize clinical facts, add, duplicate, or omit information.
Translate every fragment once and in the original order. Every source Arabic number and clinical Roman
numeral has already been replaced by a __NUMxxxx_VALUE_x__ placeholder whose suffix exposes the value
for context. Therefore NEVER emit a literal Arabic
digit 0-9 yourself: any literal digit would be invented. Copy every placeholder exactly once, unchanged,
and use English words if ordinary prose requires a number word. The placeholder_guide is read-only
context: use it to interpret Vietnamese shorthand but never copy its values directly into the output.
In Vietnamese notes, T<month>/<year> means month/year (for example August 2024), and <hour>h followed
by a day/date is a clock time, not a duration. Preserve negation, uncertainty,
medications, units, section tags and line structure. Expand only unambiguous Vietnamese clinical
abbreviations (THA=hypertension, DTĐ/ĐTĐ=diabetes mellitus, NMN=cerebral infarction, TBMMN=stroke).
Return JSON only as {"translation": "..."}."""


NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?")
PROTECTED_NUMBER_PLACEHOLDER_RE = re.compile(r"__NUM\d{4}(?:_[A-Z0-9]+)*__")
CLINICAL_NUMBER_TOKEN_RE = re.compile(
    r"\d+(?:[.,]\d+)?|"
    r"(?<!\w)(?:XII|XI|IX|VIII|VII|VI|V|IV|III|II|I)(?!\w)",
)
VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ]|"
    r"[áàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    re.IGNORECASE,
)
UNTRANSLATED_VIETNAMESE_RE = re.compile(
    r"\b(?:benh\s+nhan|dieu\s+tri|tien\s+su|nhap\s+vien|xuat\s+vien|"
    r"tai\s+kham|tinh\s+tiep\s+xuc|khong\s+ghi\s+nhan|chong\s+mat|dau\s+dau)\b",
    re.IGNORECASE,
)


def protect_numbers(text: str) -> tuple[str, dict[str, str]]:
    mapping: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        token = f"__NUM{len(mapping):04d}__"
        mapping[token] = match.group(0)
        return token

    return NUMBER_TOKEN_RE.sub(replace, text or ""), mapping


def protect_clinical_numbers(text: str) -> tuple[str, dict[str, str]]:
    """Protect Arabic values and standalone clinical Roman numerals.

    The original batch cache predates Roman-numeral protection, so this stricter
    variant is used by v2 channel repair without invalidating good batch cache.
    """

    mapping: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        token = f"__NUM{len(mapping):04d}__"
        mapping[token] = match.group(0)
        return token

    return CLINICAL_NUMBER_TOKEN_RE.sub(replace, text or ""), mapping


def protect_contextual_clinical_numbers(text: str) -> tuple[str, dict[str, str]]:
    """Protect values while exposing each value inside an immutable v3 token."""

    mapping: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        value = match.group(0)
        encoded = (
            value.upper()
            .replace(",", "_COMMA_")
            .replace(".", "_DOT_")
        )
        token = f"__NUM{len(mapping):04d}_VALUE_{encoded}__"
        mapping[token] = value
        return token

    return CLINICAL_NUMBER_TOKEN_RE.sub(replace, text or ""), mapping


def restore_numbers(text: str, mapping: dict[str, str]) -> str | None:
    restored = str(text or "")
    for token, value in mapping.items():
        if restored.count(token) != 1:
            return None
        restored = restored.replace(token, value)
    # No invented or leaked placeholder is accepted.
    if PROTECTED_NUMBER_PLACEHOLDER_RE.search(restored):
        return None
    return restored


def clean_duplicate_protected_numbers(text: str, mapping: dict[str, str]) -> str:
    """Remove a value that the model duplicated immediately beside its token.

    Example: Vietnamese heart sounds ``T1-T2`` are protected as
    ``T__NUM0001__-T__NUM0002__``.  A translator may correctly change ``T`` to
    ``S`` but emit ``S1__NUM0001__``.  Removing only an adjacent exact duplicate
    is lossless; all other unprotected generated digits remain a QC failure.
    """

    cleaned = str(text or "")
    for token, value in mapping.items():
        escaped_token = re.escape(token)
        escaped_value = re.escape(value)
        cleaned = re.sub(escaped_value + rf"(?={escaped_token})", "", cleaned)
        cleaned = re.sub(rf"(?<={escaped_token}){escaped_value}", "", cleaned)
    return cleaned


def normalize_english_clinical_abbreviations(text: str) -> str:
    """Normalize a small, unambiguous Vietnamese abbreviation glossary.

    These tokens otherwise survive otherwise-good translations and are poorly
    represented by Clinical-Longformer.  The Vietnamese source remains stored
    unchanged in ``notes_vi``.
    """

    replacements = (
        (r"(?<!\w)(?:ĐTĐ|DTĐ)\s*II(?!\w)", "type II diabetes mellitus"),
        (r"(?<!\w)(?:ĐTĐ|DTĐ)\s*2(?!\w)", "type 2 diabetes mellitus"),
        (r"(?<!\w)(?:ĐTĐ|DTĐ)(?!\w)", "diabetes mellitus"),
        (r"(?<!\w)THA(?!\w)", "hypertension"),
        (r"(?<!\w)TBMMN(?!\w)", "stroke"),
        (r"(?<!\w)NMN(?!\w)", "cerebral infarction"),
    )
    normalized = str(text or "")
    for pattern, replacement in replacements:
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    return normalized


def prepare_vietnamese_for_strict_translation(text: str) -> str:
    """Clarify unambiguous Vietnamese shorthand without changing any fact."""

    prepared = str(text or "")
    # T8/2024 is the common Vietnamese month/year notation, not vertebral T8
    # and not "eight years". This expansion retains both numeric values.
    prepared = re.sub(
        r"\bT(?=\s*\d{1,2}\s*/\s*\d{4}\b)",
        "tháng ",
        prepared,
        flags=re.IGNORECASE,
    )
    # Repair a frequent line-wrap/export artifact: "cách ngày / vào viện N
    # ngày" means "N days before admission", not two separate durations.
    prepared = re.sub(
        r"\bcách\s+ngày\s+vào\s+viện\s+(\d+)\s+ngày\b",
        r"cách vào viện \1 ngày",
        prepared,
        flags=re.IGNORECASE,
    )
    # Preserve explicitly missing durations instead of allowing the translator
    # to borrow an unrelated number from another sentence.
    prepared = re.sub(
        r"\bcách\s+(tháng|ngày|năm)\b",
        lambda match: f"[duration not recorded] { {'thang': 'months', 'ngay': 'days', 'nam': 'years'}[folded(match.group(1))] }",
        prepared,
        flags=re.IGNORECASE,
    )
    # Translate unambiguous units next to values before hiding the values. This
    # prevents a model from swapping roles in phrases such as "2 bên 3 lần"
    # (bilateral / three times) while keeping every source number in place.
    unit_map = {
        "bên": "sides", "lần": "times", "ngày": "days", "tuần": "weeks",
        "tháng": "months", "năm": "years", "giờ": "hours", "phút": "minutes",
        "điểm": "points", "viên": "tablets",
    }
    for vietnamese, english in unit_map.items():
        prepared = re.sub(
            rf"(\d+(?:[.,]\d+)?)\s+{vietnamese}\b",
            rf"\1 {english}",
            prepared,
            flags=re.IGNORECASE,
        )
    prepared = re.sub(
        r"\byếu\s+1\s*/\s*2\s+người\s+(trái|phải)\b",
        r"yếu nửa người \1 (source notation 1/2)",
        prepared,
        flags=re.IGNORECASE,
    )
    return prepared


def normalize_english_temporal_shorthand(text: str) -> str:
    """Make retained Vietnamese clock/month notation explicit in English."""

    normalized = str(text or "")
    normalized = re.sub(
        r"\bT(0?[1-9]|1[0-2])\s*/\s*(\d{4})\b",
        r"month \1/\2",
        normalized,
        flags=re.IGNORECASE,
    )
    normalized = re.sub(r"\b(\d{1,2})h(\d{1,2})\b", r"\1:\2", normalized)
    normalized = re.sub(r"\b(\d{1,2})h\b", r"\1 o'clock", normalized)
    normalized = re.sub(r"\b(\d{1,2})\s+hours\s+on\s+day\b", r"\1 o'clock on", normalized, flags=re.I)
    return normalized


def translation_quality_reasons(source: str, candidate: str) -> list[str]:
    """Return machine-checkable reasons a translation cannot be accepted."""

    source = nfc(source)
    candidate = nfc(candidate)
    if not source:
        return [] if not candidate else ["invented_text_for_empty_source"]
    reasons = []
    if not candidate:
        return ["missing_translation"]
    if numeric_signature(source) != numeric_signature(candidate):
        reasons.append("numeric_signature_mismatch")
    if len(source) >= 40:
        ratio = len(candidate) / len(source)
        if ratio < 0.60:
            reasons.append("possible_omission_by_length")
        elif ratio > 2.20:
            reasons.append("possible_invention_by_length")
    vi_chars = len(VIETNAMESE_DIACRITIC_RE.findall(candidate))
    if vi_chars >= 2 and vi_chars / max(len(candidate), 1) >= 0.003:
        reasons.append("substantial_untranslated_vietnamese")
    if UNTRANSLATED_VIETNAMESE_RE.search(folded(candidate)):
        reasons.append("untranslated_vietnamese_phrase")
    return reasons


def split_translation_chunks(text: str, max_chars: int = 1400) -> list[str]:
    """Split without dropping content, preferring clinical section boundaries."""

    text = nfc(text)
    if len(text) <= max_chars:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            lower = start + max_chars // 2
            candidates = [
                (text.rfind("\n", lower, end), 1),
                (text.rfind("; ", lower, end), 2),
                (text.rfind(". ", lower, end), 2),
                (text.rfind(" ", lower, end), 1),
            ]
            boundary, width = max(candidates, key=lambda value: value[0])
            if boundary > start:
                end = boundary + width
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return chunks


def _translation_from_answer(answer: dict) -> str:
    if not isinstance(answer, dict):
        return ""
    item = answer.get("item", answer)
    if not isinstance(item, dict):
        return ""
    return nfc(item.get("translation") or item.get("text"))


def _translate_channel_piece(
    client: QwenClient,
    ident: str,
    channel: str,
    source: str,
    piece_id: str,
    *,
    task: str = "translate_admission_channel_v2",
    system_prompt: str = TRANSLATION_CHANNEL_SYSTEM,
    attempts: int = 2,
    allow_request: bool = True,
) -> str | None:
    prompt_source = (
        prepare_vietnamese_for_strict_translation(source)
        if task == "translate_admission_channel_v3" else source
    )
    if task == "translate_admission_channel_v3":
        protected, mapping = protect_contextual_clinical_numbers(prompt_source)
    else:
        protected, mapping = protect_clinical_numbers(prompt_source)
    for attempt in range(1, int(attempts) + 1):
        payload = {
            "id": ident, "channel": channel, "piece": piece_id,
            "attempt": attempt, "text": protected,
        }
        if task == "translate_admission_channel_v3":
            payload["placeholder_guide"] = mapping
        user_prompt = (
            "Translate this complete channel/piece without omission:\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        answer = client.ask(
            task, payload, system_prompt, user_prompt,
            max_tokens=min(7000, max(1200, int(len(protected) * 1.6) + 256)),
            allow_request=allow_request,
        )
        raw_translation = clean_duplicate_protected_numbers(_translation_from_answer(answer), mapping)
        # The protected input contains no literal Arabic digits outside token
        # identifiers. Any remaining generated digit is unsupported and must
        # be retried rather than silently accepted.
        without_tokens = PROTECTED_NUMBER_PLACEHOLDER_RE.sub("", raw_translation)
        if re.search(r"\d", without_tokens):
            # Some Qwen responses replace every contextual token with its exact
            # value despite the instruction. This is safe only when replacement
            # is all-or-none and the complete ordered numeric sequence remains
            # identical; mixed literal/token output is still rejected.
            literal_candidate = normalize_english_temporal_shorthand(
                normalize_english_clinical_abbreviations(raw_translation)
            )
            all_tokens_replaced = bool(mapping) and not PROTECTED_NUMBER_PLACEHOLDER_RE.search(raw_translation)
            if (
                task == "translate_admission_channel_v3"
                and all_tokens_replaced
                and numeric_sequence(source) == numeric_sequence(literal_candidate)
                and not translation_quality_reasons(source, literal_candidate)
            ):
                client.bump("translation_v3_accepted_exact_ordered_literal_replacement")
                return literal_candidate
            client.bump(f"{task}_rejected_literal_digit")
            client.invalidate_cached_answer(task, payload, system_prompt, user_prompt)
            continue
        restored = restore_numbers(raw_translation, mapping)
        candidate = (
            normalize_english_temporal_shorthand(
                normalize_english_clinical_abbreviations(nfc(restored))
            )
            if restored is not None else ""
        )
        reasons = translation_quality_reasons(source, candidate)
        if not reasons:
            return candidate
        for reason in reasons:
            client.bump(f"{task}_rejected_{reason}")
        client.invalidate_cached_answer(task, payload, system_prompt, user_prompt)
    return None


def _strict_translation_recursive(
    client: QwenClient,
    ident: str,
    channel: str,
    source: str,
    piece_id: str,
    depth: int = 0,
) -> str | None:
    translated = _translate_channel_piece(
        client, ident, channel, source, piece_id,
        task="translate_admission_channel_v3",
        system_prompt=TRANSLATION_CHANNEL_STRICT_SYSTEM,
        attempts=3,
        allow_request=True,
    )
    if translated is not None:
        return translated
    if depth >= 7 or len(source) <= 30:
        return None

    # Progressively smaller chunks isolate ambiguous prose and reduce the
    # probability of placeholder duplication.  Prefer clinical boundaries;
    # the 30-character floor is reserved for the rare phrases that repeatedly
    # violate placeholder constraints at broader context sizes.
    max_chars = max(30, min(700, len(source) // 2))
    chunks = split_translation_chunks(source, max_chars=max_chars)
    if len(chunks) <= 1:
        return None
    client.bump("translation_v3_recursive_splits")
    translated_chunks = []
    for index, chunk in enumerate(chunks):
        value = _strict_translation_recursive(
            client, ident, channel, chunk, f"{piece_id}_{index}", depth + 1,
        )
        if value is None:
            return None
        translated_chunks.append(value)
    combined = "\n".join(translated_chunks)
    return combined if not translation_quality_reasons(source, combined) else None


def repair_translation_channel(
    client: QwenClient,
    job: tuple[str, str, str],
) -> tuple[str, str, str | None]:
    """Reuse accepted v2 cache, then repair only unresolved channels with strict v3."""

    ident, channel, source = job
    # Never repeat the permissive v2 request. Successful v2 answers are read
    # from cache; a cache miss goes directly to the stricter v3 prompt.
    whole = _translate_channel_piece(
        client, ident, channel, source, "whole", allow_request=False,
    )
    if whole is not None:
        client.bump("translation_v2_whole_cache_reused")
        return ident, channel, whole
    chunks = split_translation_chunks(source)
    translated_chunks = []
    for index, chunk in enumerate(chunks):
        translated = _translate_channel_piece(
            client, ident, channel, chunk, f"chunk_{index}", allow_request=False,
        )
        if translated is None:
            translated_chunks = []
            break
        translated_chunks.append(translated)
    if translated_chunks:
        combined = "\n".join(translated_chunks)
        if not translation_quality_reasons(source, combined):
            client.bump("translation_v2_chunk_cache_reused")
            return ident, channel, combined

    strict = _strict_translation_recursive(
        client, ident, channel, source, "strict_whole",
    )
    if strict is not None:
        client.bump("translation_channels_repaired_v3")
    return ident, channel, strict


def _translation_batches(jobs: list[tuple[str, dict[str, str]]], batch_size: int, max_chars: int = 12000):
    batch: list[tuple[str, dict[str, str]]] = []
    chars = 0
    for job in jobs:
        size = sum(len(value) for value in job[1].values())
        if batch and (len(batch) >= batch_size or chars + size > max_chars):
            yield batch
            batch = []; chars = 0
        batch.append(job); chars += size
    if batch:
        yield batch


def translate_batch(client: QwenClient, jobs: list[tuple[str, dict[str, str]]], batch_size: int = 8) -> dict[str, dict[str, str]]:
    if not client.enabled:
        return {ident: channels for ident, channels in jobs}
    results: dict[str, dict[str, str]] = {}
    repair_jobs: list[tuple[str, str, str]] = []
    completed = 0
    for batch in _translation_batches(jobs, batch_size):
        protected: dict[str, tuple[dict[str, str], dict[str, dict[str, str]]]] = {}
        payload_items = []
        for ident, channels in batch:
            protected_channels = {}; mappings = {}
            for channel, source in channels.items():
                protected_channels[channel], mappings[channel] = protect_numbers(source)
            protected[ident] = (protected_channels, mappings)
            payload_items.append({"id": ident, **protected_channels})
        payload = {"items": payload_items}
        answer = client.ask(
            "translate_admission_batch", payload, TRANSLATION_SYSTEM,
            "Translate every item and retain the same ids:\n" + json.dumps(payload, ensure_ascii=False),
            max_tokens=7000,
        )
        items = indexed_response_items(answer)
        for ident, source in batch:
            translated = response_item(items, ident)
            protected_channels, mappings = protected[ident]
            candidate = {}
            for channel in ("discharge", "radiology"):
                restored = restore_numbers(nfc(translated.get(channel)), mappings[channel])
                candidate[channel] = (
                    normalize_english_clinical_abbreviations(nfc(restored))
                    if restored is not None else ""
                )
            invalid_channels = []
            for channel in ("discharge", "radiology"):
                if source[channel]:
                    client.stats["translation_channels_nonempty"] += 1
                reasons = translation_quality_reasons(source[channel], candidate[channel])
                if reasons:
                    invalid_channels.append(channel)
                    for reason in reasons:
                        client.stats[f"translation_initial_{reason}"] += 1
            if invalid_channels:
                single_payload = {"id": ident, **protected_channels}
                retry = client.ask(
                    "translate_admission_single", single_payload, TRANSLATION_SYSTEM,
                    "Translate this item exactly and preserve every __NUMxxxx__ placeholder:\n" + json.dumps(single_payload, ensure_ascii=False),
                    max_tokens=2400,
                )
                retry_item = retry.get("item", retry) if isinstance(retry, dict) else {}
                for channel in invalid_channels:
                    restored = restore_numbers(nfc(retry_item.get(channel)), mappings[channel])
                    retried = (
                        normalize_english_clinical_abbreviations(nfc(restored))
                        if restored is not None else ""
                    )
                    if not translation_quality_reasons(source[channel], retried):
                        candidate[channel] = retried
                        client.stats["translation_channels_recovered_by_existing_single"] += 1
            for channel in ("discharge", "radiology"):
                if not source[channel]:
                    candidate[channel] = ""
                else:
                    reasons = translation_quality_reasons(source[channel], candidate[channel])
                    if reasons:
                        repair_jobs.append((ident, channel, source[channel]))
                        candidate[channel] = ""
            results[ident] = candidate
        completed += len(batch)
        print(f"  translation {completed}/{len(jobs)} | {client.stats_snapshot()}", flush=True)

    client.stats["translation_channels_queued_for_v2_repair"] = len(repair_jobs)
    if repair_jobs:
        repair_source = {(ident, channel): source for ident, channel, source in repair_jobs}
        print(
            f"  repairing {len(repair_jobs)} failed translation channels "
            f"with {client.workers} concurrent sequence(s) ...",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=client.workers) as pool:
            repaired_rows = pool.map(
                lambda job: repair_translation_channel(client, job),
                repair_jobs,
            )
            for index, (ident, channel, repaired) in enumerate(repaired_rows, start=1):
                source = repair_source[(ident, channel)]
                if repaired is not None and not translation_quality_reasons(source, repaired):
                    results[ident][channel] = repaired
                    client.bump("translation_channels_repaired_after_qc")
                else:
                    # Keep a mandatory string in the intermediate object, but
                    # fail the pre-semantic quality gate below.  A research
                    # build must never silently feed Vietnamese fallback text
                    # into Clinical-Longformer.
                    results[ident][channel] = source
                    client.bump("translation_fallback_numeric_or_missing")
                    client.bump("translation_channels_unrepaired")
                if index % 25 == 0 or index == len(repair_jobs):
                    print(
                        f"  translation repair {index}/{len(repair_jobs)} | {client.stats_snapshot()}",
                        flush=True,
                    )
    return results


def deterministic_event_evidence(record: dict, neuro_imaging: str) -> dict:
    codes = icd_codes_of(record)
    text = "\n".join(nfc(record.get(field)) for field in TEXT_FIELDS if nfc(record.get(field)))
    diagnosis = " ".join(nfc(record.get(field)) for field in ("icdName", "icdText", "inIcdName"))
    blob = "\n".join((text, diagnosis, neuro_imaging))
    target = has_prefix(codes, TARGET_PREFIXES)
    tia = has_prefix(codes, TIA_PREFIXES)
    sequela = has_prefix(codes, SEQUELAE_PREFIXES)
    trauma = has_prefix(codes, TRAUMA_PREFIXES)
    target_text = bool(TARGET_TEXT_RE.search(blob) or TARGET_TEXT_RE.search(folded(blob)))
    acute = bool(ACUTE_TEXT_RE.search(blob) or ACUTE_TEXT_RE.search(folded(blob)))
    chronic = bool(CHRONIC_TEXT_RE.search(blob) or CHRONIC_TEXT_RE.search(folded(blob)))
    negated = bool(NEGATED_TEXT_RE.search(blob) or NEGATED_TEXT_RE.search(folded(blob)))
    focal = bool(FOCAL_TEXT_RE.search(blob) or FOCAL_TEXT_RE.search(folded(blob)))
    emergency_text = " ".join((blob, nfc(record.get("inDepartmentName")), nfc(record.get("treatmentTypeName"))))
    emergency = bool(EMERGENCY_RE.search(emergency_text) or EMERGENCY_RE.search(folded(emergency_text)))
    positive_imaging = bool(neuro_imaging and target_text and acute and not negated)
    strong = bool(
        not trauma and not (tia and not target) and not (sequela and not target)
        and ((target and (positive_imaging or focal or (acute and target_text))) or positive_imaging)
        and not (chronic and not acute and not positive_imaging)
    )
    return {
        "icd_target": target, "tia": tia, "sequela": sequela, "traumatic": trauma,
        "target_text": target_text, "acute_text": acute, "chronic_text": chronic,
        "negated_text": negated, "focal_text": focal, "emergency_context": emergency,
        "positive_neuroimaging": positive_imaging, "deterministic_strong": strong,
    }


def semantic_payload(record: dict, neuro_imaging: str, evidence: dict) -> dict:
    text = {}
    remaining = 7000
    for field in TEXT_FIELDS:
        value = nfc(record.get(field))
        if not value or remaining <= 0:
            continue
        budget = min(1800, remaining)
        if len(value) > budget:
            head = max(200, int(budget * 0.72))
            value = value[:head] + "\n[...middle omitted for context limit...]\n" + value[-(budget - head):]
        text[field] = value
        remaining -= len(value)
    return {
        "id": nfc(record.get("treatmentCode")),
        "admit_time": nfc(record.get("inTime")),
        "discharge_time": nfc(record.get("outTime")),
        "icd_codes": [raw for _, raw in icd_codes_of(record)],
        "icd_name": nfc(record.get("icdName")),
        "department": nfc(record.get("inDepartmentName")),
        "treatment_type": nfc(record.get("treatmentTypeName")),
        "clinical_text": text,
        "neuroimaging": neuro_imaging[:3500],
        "deterministic_evidence": evidence,
    }


def _semantic_batches(jobs: list[tuple[dict, str, dict]], batch_size: int, max_chars: int = 60000):
    batch = []; chars = 0
    for job in jobs:
        size = len(json.dumps(semantic_payload(*job), ensure_ascii=False))
        if batch and (len(batch) >= batch_size or chars + size > max_chars):
            yield batch
            batch = []; chars = 0
        batch.append(job); chars += size
    if batch:
        yield batch


def semantic_quality_reasons(item: dict) -> list[str]:
    """Validate the complete adjudication schema, not only the boolean label."""

    if not isinstance(item, dict):
        return ["not_an_object"]
    reasons = []
    label = item.get("acute_stroke_admission")
    subtype = nfc(item.get("subtype")).lower()
    if not isinstance(label, bool):
        reasons.append("missing_boolean_label")
    if subtype not in {"ischemic", "hemorrhagic", "unspecified", "none"}:
        reasons.append("invalid_subtype")
    elif isinstance(label, bool):
        if label and subtype == "none":
            reasons.append("positive_with_none_subtype")
        if not label and subtype != "none":
            reasons.append("negative_with_positive_subtype")
    if not nfc(item.get("reason")):
        reasons.append("missing_reason")
    for key in ("evidence_for", "evidence_against"):
        evidence = item.get(key)
        if not isinstance(evidence, list) or not all(isinstance(value, str) for value in evidence):
            reasons.append(f"invalid_{key}")
    return reasons


def repair_semantic_item(client: QwenClient, payload_item: dict) -> dict:
    """Retry a missing/partial batched phenotype as one independently checked item."""

    ident = str(payload_item["id"])
    for attempt in range(1, 3):
        payload = {"attempt": attempt, "item": payload_item}
        user_prompt = (
            "Adjudicate this one current encounter and return the complete required object. "
            "Do not omit either evidence array:\n" + json.dumps(payload, ensure_ascii=False)
        )
        answer = client.ask(
            "semantic_admission_single_v2", payload, SEMANTIC_SYSTEM, user_prompt,
            max_tokens=1800,
        )
        candidate = answer.get("item", answer) if isinstance(answer, dict) else {}
        # Accept keyed responses too, while preserving the exact id.
        if isinstance(candidate, dict) and ident in candidate and isinstance(candidate[ident], dict):
            candidate = candidate[ident]
        if not semantic_quality_reasons(candidate):
            return candidate
        client.invalidate_cached_answer(
            "semantic_admission_single_v2", payload, SEMANTIC_SYSTEM, user_prompt,
        )
    return {}


def semantic_batch(client: QwenClient, jobs: list[tuple[dict, str, dict]], batch_size: int = 16) -> dict[str, dict]:
    if not client.enabled:
        return {}
    results: dict[str, dict] = {}
    batches = list(_semantic_batches(jobs, batch_size))
    completed = 0

    def adjudicate_batch(batch: list[tuple[dict, str, dict]]) -> tuple[dict[str, dict], Counter]:
        payload = {"items": [semantic_payload(record, imaging, evidence) for record, imaging, evidence in batch]}
        answer = client.ask(
            "semantic_admission_batch", payload, SEMANTIC_SYSTEM,
            "Adjudicate every current encounter independently:\n" + json.dumps(payload, ensure_ascii=False),
            max_tokens=7000,
        )
        items = indexed_response_items(answer)
        batch_results = {}
        batch_stats = Counter()
        for payload_item in payload["items"]:
            ident = str(payload_item["id"])
            item = response_item(items, ident)
            reasons = semantic_quality_reasons(item)
            if reasons:
                batch_stats["semantic_items_queued_for_single_repair"] += 1
                for reason in reasons:
                    batch_stats[f"semantic_initial_{reason}"] += 1
                item = repair_semantic_item(client, payload_item)
                if semantic_quality_reasons(item):
                    batch_stats["semantic_items_unrepaired"] += 1
                    item = {}
                else:
                    batch_stats["semantic_items_repaired"] += 1
            batch_results[ident] = item
        return batch_results, batch_stats

    # The serving configuration permits two simultaneous sequences.  Parallel
    # batches halve wall time without increasing the requested model capacity.
    with concurrent.futures.ThreadPoolExecutor(max_workers=client.workers) as pool:
        for batch, (batch_results, batch_stats) in zip(
            batches,
            pool.map(adjudicate_batch, batches),
        ):
            results.update(batch_results)
            client.merge_stats(batch_stats)
            completed += len(batch)
            print(f"  semantics {completed}/{len(jobs)} | {client.stats_snapshot()}", flush=True)
    return results


def resolve_event_label(evidence: dict, llm: dict) -> dict:
    llm_bool = llm.get("acute_stroke_admission")
    label = bool(llm_bool) if isinstance(llm_bool, bool) else bool(evidence["deterministic_strong"])
    reason = nfc(llm.get("reason")) or (
        "deterministic_strong_current_acute_stroke" if label else "insufficient_current_acute_stroke_evidence"
    )
    # Safety rails are intentionally asymmetric: deterministic exclusions may
    # veto an LLM hallucination, while a strong current imaging phenotype can
    # rescue a missing/unreliable ICD code.
    if evidence["traumatic"]:
        label = False; reason = "traumatic_intracranial_hemorrhage_excluded"
    if (evidence["tia"] or evidence["sequela"]) and not evidence["icd_target"] and not evidence["positive_neuroimaging"]:
        label = False; reason = "tia_history_or_sequela_without_acute_stroke"
    if evidence["negated_text"] and not evidence["positive_neuroimaging"] and not evidence["deterministic_strong"]:
        label = False; reason = "negative_or_ruleout_without_positive_neuroimaging"
    if label and not (
        evidence["positive_neuroimaging"]
        or (
            evidence["icd_target"]
            and (evidence["acute_text"] or evidence["focal_text"])
            and not (evidence["chronic_text"] and not evidence["acute_text"])
        )
    ):
        label = False; reason = "icd_without_current_acute_semantic_corroboration"
    subtype = nfc(llm.get("subtype")).lower()
    if subtype not in {"ischemic", "hemorrhagic", "unspecified", "none"}:
        subtype = "unspecified" if label else "none"
    if not label:
        subtype = "none"
    return {
        "acute_stroke_admission": bool(label),
        "subtype": subtype,
        "reason": reason,
        "evidence_for": llm.get("evidence_for") if isinstance(llm.get("evidence_for"), list) else [],
        "evidence_against": llm.get("evidence_against") if isinstance(llm.get("evidence_against"), list) else [],
        "deterministic": evidence,
        "llm_used": isinstance(llm_bool, bool),
    }


def target_like_features(visit: dict) -> dict[str, float]:
    codes = [(item["code"].split(":", 1)[-1], item.get("raw_code", "")) for item in visit["diagnoses_icd"]]
    notes = "\n".join((visit.get("notes_vi") or {}).values())
    return {
        "target_icd_family": float(has_prefix(codes, TARGET_PREFIXES)),
        "prior_or_sequelae_icd": float(has_prefix(codes, TIA_PREFIXES + SEQUELAE_PREFIXES)),
        "traumatic_intracranial_hemorrhage": float(has_prefix(codes, TRAUMA_PREFIXES)),
        "note_target_mention": float(bool(TARGET_TEXT_RE.search(notes) or TARGET_TEXT_RE.search(folded(notes)))),
        "note_ruleout_language": float(bool(NEGATED_TEXT_RE.search(notes) or NEGATED_TEXT_RE.search(folded(notes)))),
        "focal_neuro_symptom": float(bool(FOCAL_TEXT_RE.search(notes) or FOCAL_TEXT_RE.search(folded(notes)))),
    }


def build_visit(record: dict, translated: dict[str, str], semantic: dict, stats: Counter) -> dict:
    admit = parse_time(record.get("inTime")); discharge = parse_time(record.get("outTime"))
    dob = parse_time(record.get("patientDob"))
    notes_vi = build_note_channels(record)
    diagnoses = []
    for code, raw in icd_codes_of(record):
        diagnoses.append({
            "code": f"10:{code}", "raw_code": raw, "icd_version": 10,
            "is_target_stroke": code.startswith(TARGET_PREFIXES),
            "is_tia": code.startswith(TIA_PREFIXES),
            "is_prior_or_sequelae": code.startswith(SEQUELAE_PREFIXES),
            "is_traumatic_intracranial_hemorrhage": code.startswith(TRAUMA_PREFIXES),
        })
    visit = {
        "visit_id": int(nfc(record.get("treatmentCode"))),
        "admit_time": iso(admit), "discharge_time": iso(discharge),
        "demographics": {
            "age": age_at(dob, admit), "sex": normalize_sex(record.get("patientGenderName")), "race": "OTHER",
        },
        "audit_demographics": {
            "ethnicity": nfc(record.get("ethnicName")) or None,
            "nationality": nfc(record.get("nationalName")) or None,
            "province": nfc(record.get("provinceName")) or None,
        },
        "diagnoses_icd": diagnoses,
        "labs": parse_labs(record.get("subclinicalResult"), stats),
        "vitals": clean_vitals(record, stats),
        "notes": {"discharge": translated.get("discharge", ""), "radiology": translated.get("radiology", "")},
        "notes_vi": notes_vi,
        "acute_stroke_admission": bool(semantic["acute_stroke_admission"]),
        "acute_stroke_admission_reason": semantic["reason"],
        "acute_stroke_admission_evidence": semantic,
        "_admit": admit, "_discharge": discharge,
    }
    visit["target_like_features"] = target_like_features(visit)
    return visit


def _risk_prefix(code: str, prefixes: tuple[str, ...]) -> bool:
    code = code.split(":", 1)[-1]
    return code.startswith(prefixes)


def hard_negative_tags(history: list[dict], labels: dict[str, int]) -> dict[str, bool]:
    codes = [item["code"] for visit in history for item in visit.get("diagnoses_icd", [])]
    text = "\n".join(value for visit in history for value in (visit.get("notes_vi") or {}).values())
    prior = any(_risk_prefix(code, TARGET_PREFIXES + TIA_PREFIXES + SEQUELAE_PREFIXES) for code in codes)
    hemorrhage = any(_risk_prefix(code, ("I60", "I61", "I62")) for code in codes)
    trauma = any(_risk_prefix(code, TRAUMA_PREFIXES) for code in codes)
    hypertension = any(_risk_prefix(code, ("I10", "I11", "I12", "I13", "I15")) for code in codes)
    diabetes = any(_risk_prefix(code, ("E10", "E11", "E13", "E14")) for code in codes)
    cardiac = any(_risk_prefix(code, ("I48", "I50")) for code in codes)
    athero = any(_risk_prefix(code, ("I65", "I66", "I70", "I73")) for code in codes)
    renal = any(_risk_prefix(code, ("N18", "N19")) for code in codes)
    target_mention = bool(TARGET_TEXT_RE.search(text) or TARGET_TEXT_RE.search(folded(text)))
    ruleout = bool(NEGATED_TEXT_RE.search(text) or NEGATED_TEXT_RE.search(folded(text)))
    focal = bool(FOCAL_TEXT_RE.search(text) or FOCAL_TEXT_RE.search(folded(text)))
    tags = {
        "prior_stroke_or_tia": prior,
        "prior_intracranial_hemorrhage": hemorrhage,
        "prior_sah_subdural": any(_risk_prefix(code, ("I60", "I62")) for code in codes),
        "traumatic_hemorrhage": trauma,
        "stroke_ruleout_language": ruleout,
        "focal_neuro_symptom_without_target": focal and not prior,
        "note_mentions_stroke_but_no_target": target_mention and not prior,
        "high_vascular_burden": sum((hypertension, diabetes, cardiac, athero, renal)) >= 2,
        "severe_renal_burden": renal,
    }
    tags["hard_negative_candidate"] = bool(any(tags.values()) and not any(labels.values()))
    return tags


def _public_visit(visit: dict) -> dict:
    return {key: value for key, value in visit.items() if not key.startswith("_")}


def build_samples(visits_by_patient: dict[str, list[dict]], stats: Counter) -> list[dict]:
    samples = []
    for patient_id, raw_visits in sorted(visits_by_patient.items()):
        visits = sorted(raw_visits, key=lambda v: (v["_admit"], v["visit_id"]))
        censor_candidates = [moment for visit in visits for moment in (visit["_admit"], visit["_discharge"]) if moment]
        if len(visits) < 2 or not censor_candidates:
            stats["patients_dropped_less_than_two_visits"] += 1
            continue
        censor_time = max(censor_candidates)
        events = [(visit["_admit"], visit) for visit in visits if visit["acute_stroke_admission"]]
        events.sort(key=lambda item: (item[0], item[1]["visit_id"]))
        for index_pos in range(1, len(visits)):
            index_visit = visits[index_pos]
            index_time = index_visit["_admit"]
            history = [visit for visit in visits[:index_pos] if visit["_discharge"] and visit["_discharge"] < index_time]
            if not history:
                stats["samples_skipped_no_completed_history"] += 1
                continue
            history = sorted(history, key=lambda v: (v["_admit"], v["visit_id"]))
            first_event = next(((event_time, event) for event_time, event in events if event_time >= index_time), None)
            event_time, event_visit = first_event if first_event else (None, None)
            days_to_event = (event_time - index_time).total_seconds() / 86400.0 if event_time else None
            labels: dict[str, int] = {}
            masks: dict[str, int] = {}
            for horizon in HORIZONS:
                key = f"stroke_{horizon}d"
                positive = event_time is not None and event_time <= index_time + timedelta(days=horizon)
                observed = positive or censor_time >= index_time + timedelta(days=horizon)
                labels[key] = int(positive)
                masks[key] = int(observed)
            public_history = [_public_visit(visit) for visit in history]
            tags = hard_negative_tags(public_history, labels)
            samples.append({
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"{patient_id}_{index_visit['visit_id']}",
                "patient_id": int(patient_id), "subject_id": int(patient_id),
                "index_visit_id": index_visit["visit_id"],
                "index_time": iso(index_time), "index_time_definition": "index_admission_inTime",
                "history_start_time": iso(history[0]["_admit"]),
                "history_end_time": iso(history[-1]["_discharge"]),
                "history_length": len(history), "input_visits": public_history,
                "index_visit": {
                    "visit_id": index_visit["visit_id"], "admit_time": iso(index_visit["_admit"]),
                    "discharge_time": iso(index_visit["_discharge"]),
                    "demographics": index_visit["demographics"],
                },
                "labels": labels, "label_masks": masks,
                "event": {
                    "first_event_time": iso(event_time),
                    "first_event_visit_id": event_visit["visit_id"] if event_visit else None,
                    "first_event_subtype": (
                        event_visit["acute_stroke_admission_evidence"].get("subtype") if event_visit else None
                    ),
                    "days_to_event": days_to_event,
                },
                "followup": {"censor_time": iso(censor_time)},
                "hard_negative_tags": tags,
            })
    return samples


def disable_unsupported_horizons(samples: list[dict], min_class_count: int) -> dict[str, dict]:
    support = {}
    for horizon in HORIZONS:
        key = f"stroke_{horizon}d"
        observed = [sample for sample in samples if sample["label_masks"][key]]
        positives = sum(sample["labels"][key] for sample in observed)
        negatives = len(observed) - positives
        active = positives >= min_class_count and negatives >= min_class_count
        support[key] = {
            "observed_before_support_gate": len(observed),
            "positive_before_support_gate": positives,
            "negative_before_support_gate": negatives,
            "active": active, "min_class_count": min_class_count,
        }
        if not active:
            for sample in samples:
                sample["label_masks"][key] = 0
    return support


def patient_split(samples: list[dict], seed: int, val_ratio: float, test_ratio: float) -> dict:
    patients = sorted({int(sample["patient_id"]) for sample in samples})
    random.Random(seed).shuffle(patients)
    n_test = int(round(len(patients) * test_ratio))
    n_val = int(round(len(patients) * val_ratio))
    split = {
        "patients": {
            "test": sorted(patients[:n_test]),
            "val": sorted(patients[n_test:n_test + n_val]),
            "train": sorted(patients[n_test + n_val:]),
        }
    }
    lookup = {patient: name for name, ids in split["patients"].items() for patient in ids}
    split["samples"] = {name: [] for name in ("train", "val", "test")}
    for sample in samples:
        name = lookup[int(sample["patient_id"])]
        sample["split"] = name
        split["samples"][name].append(sample["sample_id"])
    return split


def build_vocabs(samples: list[dict], mimic_vocab_path: Path, residual_min_patients: int) -> tuple[dict, dict, dict, dict]:
    with mimic_vocab_path.open(encoding="utf-8") as handle:
        source_full = {str(code): int(idx) for code, idx in json.load(handle).items()}
    source_order = [code for code, _ in sorted(source_full.items(), key=lambda item: item[1])]
    source_active = source_order[:256]
    code_patients: dict[str, set[int]] = defaultdict(set)
    code_occurrences = Counter()
    for sample in samples:
        pid = int(sample["patient_id"])
        for visit in sample["input_visits"]:
            for item in visit.get("diagnoses_icd", []):
                code = str(item["code"])
                code_patients[code].add(pid); code_occurrences[code] += 1
    native_order = sorted(code_patients, key=lambda code: (-len(code_patients[code]), -code_occurrences[code], code))
    internal_vocab = {code: idx for idx, code in enumerate(native_order)}
    residual = [
        code for code in native_order
        if code not in set(source_active) and len(code_patients[code]) >= residual_min_patients
    ]
    hybrid_order = source_active + residual
    hybrid_vocab = {code: idx for idx, code in enumerate(hybrid_order)}
    source_vocab = {code: idx for idx, code in enumerate(source_order)}
    transfer_map = {
        "source_active_codes": len(source_active),
        "residual_start_index": len(source_active),
        "residual_codes": residual,
        "residual_min_patients": residual_min_patients,
        "other_bucket_policy": "activate OTHER for every residual or unknown code",
        "exact_source_overlap": sum(code in set(source_active) for code in native_order),
        "native_vocab_size": len(native_order), "hybrid_vocab_size_without_other": len(hybrid_order),
    }
    return source_vocab, internal_vocab, hybrid_vocab, transfer_map


def audit_dataset(samples: list[dict], visits_by_patient: dict[str, list[dict]], support: dict) -> dict:
    failures = Counter(); label_stats = {}
    seen_samples = set()
    for sample in samples:
        if sample["sample_id"] in seen_samples:
            failures["duplicate_sample_id"] += 1
        seen_samples.add(sample["sample_id"])
        index_time = parse_time(sample["index_time"])
        if any(visit["visit_id"] == sample["index_visit_id"] for visit in sample["input_visits"]):
            failures["index_visit_in_input"] += 1
        for visit in sample["input_visits"]:
            discharge = parse_time(visit.get("discharge_time"))
            if not discharge or discharge >= index_time:
                failures["history_not_discharged_strictly_before_index"] += 1
            if not isinstance(visit.get("acute_stroke_admission"), bool):
                failures["event_not_boolean"] += 1
        ordered_labels = [sample["labels"][f"stroke_{h}d"] for h in HORIZONS]
        if ordered_labels != sorted(ordered_labels):
            failures["non_monotonic_labels"] += 1
        event_time = parse_time(sample["event"].get("first_event_time"))
        if event_time and event_time < index_time:
            failures["event_before_index"] += 1
    for horizon in HORIZONS:
        key = f"stroke_{horizon}d"
        observed = [sample for sample in samples if sample["label_masks"][key]]
        positives = sum(sample["labels"][key] for sample in observed)
        label_stats[key] = {
            "observed": len(observed), "positive": positives,
            "negative": len(observed) - positives,
            "prevalence": positives / len(observed) if observed else None,
            **support[key],
        }
    all_visits = [visit for visits in visits_by_patient.values() for visit in visits]
    return {
        "schema_version": SCHEMA_VERSION,
        "patients": len({sample["patient_id"] for sample in samples}),
        "samples": len(samples), "unique_encounters": len(all_visits),
        "acute_stroke_admissions": sum(visit["acute_stroke_admission"] for visit in all_visits),
        "history_length": {
            "min": min((sample["history_length"] for sample in samples), default=0),
            "median": statistics.median((sample["history_length"] for sample in samples)) if samples else 0,
            "max": max((sample["history_length"] for sample in samples), default=0),
        },
        "label_stats": label_stats, "failures": dict(failures),
    }


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def json_dump(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def jsonl_dump(path: Path, rows: Iterable[dict]) -> None:
    atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/internal_stroke_admission_v3"))
    parser.add_argument("--mimic-vocab", type=Path, default=Path("data/stroke_prediction_standard_v2_1/icd_vocab.json"))
    parser.add_argument("--mimic-lab-stats", type=Path, default=Path("data/internal_postdischarge_haced_v2/mimic_lab_stats.json"))
    parser.add_argument("--qwen-env", type=Path, default=Path("/home/azureuser/minhnion/Qwen-serving/.env"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-llm", action="store_true", help="Deterministic smoke/debug build; full research build should use Qwen.")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--min-horizon-class-count", type=int, default=20)
    parser.add_argument("--residual-min-patients", type=int, default=5)
    parser.add_argument(
        "--max-translation-fallback-rate", type=float, default=0.0,
        help="Maximum unrepaired English-translation rate; research builds default to zero.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    source = args.source_dir.resolve(); output = args.output_dir.resolve()
    if not source.is_dir():
        raise SystemExit(f"Source directory not found: {source}")
    if not args.mimic_vocab.exists():
        raise SystemExit(f"MIMIC vocabulary not found: {args.mimic_vocab}")
    output.mkdir(parents=True, exist_ok=True)
    client = QwenClient(output / "llm_cache", args.qwen_env, not args.no_llm, args.workers)
    extraction = Counter()
    records = load_encounters(source, extraction, args.max_records)
    by_patient: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        pid = nfc(record.get("patientCode")); admit = parse_time(record.get("inTime")); discharge = parse_time(record.get("outTime"))
        if not pid or not admit or not discharge or discharge < admit:
            extraction["dropped_invalid_patient_or_time"] += 1
            continue
        by_patient[pid].append(record)
    records = [record for pid in sorted(by_patient) for record in sorted(by_patient[pid], key=lambda row: (parse_time(row.get("inTime")), nfc(row.get("treatmentCode"))))]
    print(f"[1/6] loaded {len(records)} completed encounters / {len(by_patient)} patients", flush=True)

    note_jobs = [(nfc(record.get("treatmentCode")), build_note_channels(record)) for record in records]
    translations = translate_batch(client, note_jobs)
    if client.enabled:
        translation_stats = client.stats_snapshot()
        nonempty_channels = int(translation_stats.get("translation_channels_nonempty", 0))
        unrepaired_channels = int(translation_stats.get("translation_channels_unrepaired", 0))
        fallback_rate = unrepaired_channels / max(nonempty_channels, 1)
        json_dump(output / "translation_audit.json", {
            "nonempty_channels": nonempty_channels,
            "unrepaired_channels": unrepaired_channels,
            "fallback_rate": fallback_rate,
            "maximum_allowed_fallback_rate": float(args.max_translation_fallback_rate),
            "stats": translation_stats,
        })
        if fallback_rate > float(args.max_translation_fallback_rate):
            raise SystemExit(
                "Translation quality gate failed before semantic adjudication: "
                f"{unrepaired_channels}/{nonempty_channels} channels unrepaired "
                f"({fallback_rate:.4%}); allowed={args.max_translation_fallback_rate:.4%}. "
                "Rerun the same command to retry only cached failures."
            )
    semantic_jobs = []
    evidence_by_id = {}
    imaging_by_id = {}
    for record in records:
        ident = nfc(record.get("treatmentCode")); _, neuro = extract_imaging(record.get("subclinicalResult"))
        evidence = deterministic_event_evidence(record, neuro)
        evidence_by_id[ident] = evidence; imaging_by_id[ident] = neuro
        if evidence["icd_target"] or evidence["target_text"] or evidence["focal_text"] or evidence["positive_neuroimaging"]:
            semantic_jobs.append((record, neuro, evidence))
    print(f"[2/6] adjudicating {len(semantic_jobs)} candidate encounters", flush=True)
    semantic_answers = semantic_batch(client, semantic_jobs)
    if client.enabled:
        semantic_answers_count = sum(not semantic_quality_reasons(answer) for answer in semantic_answers.values())
        client.merge_stats({
            "semantic_candidates": len(semantic_jobs),
            "semantic_complete_answers": semantic_answers_count,
            # Retained in artifacts for compatibility with the first v3 run.
            "semantic_boolean_answers": sum(
                isinstance(answer.get("acute_stroke_admission"), bool)
                for answer in semantic_answers.values()
            ),
        })
        json_dump(output / "semantic_audit.json", {
            "candidate_encounters": len(semantic_jobs),
            "complete_answers": semantic_answers_count,
            "stats": client.stats_snapshot(),
        })
        if semantic_answers_count != len(semantic_jobs):
            raise SystemExit(
                "Semantic quality gate failed before cohort assembly: "
                f"{semantic_answers_count}/{len(semantic_jobs)} complete adjudications. "
                "Rerun the same command to retry only cached failures."
            )

    build_stats = Counter(); visits_by_patient: dict[str, list[dict]] = defaultdict(list)

    def assemble(record: dict) -> tuple[str, dict, Counter]:
        local = Counter(); ident = nfc(record.get("treatmentCode")); pid = nfc(record.get("patientCode"))
        semantic = resolve_event_label(evidence_by_id[ident], semantic_answers.get(ident, {}))
        visit = build_visit(record, translations.get(ident, build_note_channels(record)), semantic, local)
        return pid, visit, local

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for pid, visit, local in pool.map(assemble, records):
            visits_by_patient[pid].append(visit); build_stats.update(local)
    print("[3/6] building admission-indexed samples", flush=True)
    samples = build_samples(visits_by_patient, build_stats)
    support = disable_unsupported_horizons(samples, args.min_horizon_class_count)
    split = patient_split(samples, args.seed, args.val_ratio, args.test_ratio)
    source_vocab, internal_vocab, hybrid_vocab, transfer_map = build_vocabs(
        samples, args.mimic_vocab, args.residual_min_patients,
    )
    audit = audit_dataset(samples, visits_by_patient, support)
    audit["source_extraction"] = dict(extraction)
    audit["builder_stats"] = dict(build_stats)
    audit["llm_stats"] = client.stats_snapshot()
    if not samples:
        audit["failures"]["no_trainable_samples"] = 1
    if client.enabled:
        nonempty_channels = int(client.stats.get("translation_channels_nonempty", 0))
        fallback_channels = int(client.stats.get("translation_channels_unrepaired", 0))
        fallback_rate = fallback_channels / max(nonempty_channels, 1)
        audit["translation_fallback_rate"] = fallback_rate
        if fallback_rate > float(args.max_translation_fallback_rate):
            audit["failures"]["translation_fallback_rate_exceeded"] = round(fallback_rate, 6)
        semantic_candidates = int(client.stats.get("semantic_candidates", 0))
        semantic_answers_count = int(client.stats.get("semantic_complete_answers", 0))
        if semantic_candidates and semantic_answers_count != semantic_candidates:
            audit["failures"]["semantic_answer_coverage_below_100pct"] = {
                "candidates": semantic_candidates, "boolean_answers": semantic_answers_count,
            }
    print(f"[4/6] cohort={audit['samples']} samples; active horizons={[key for key, value in support.items() if value['active']]}", flush=True)
    if audit["failures"]:
        raise SystemExit(f"Quality gate failed: {audit['failures']}")

    public_encounters = []
    for pid, visits in sorted(visits_by_patient.items()):
        for visit in sorted(visits, key=lambda row: (row["_admit"], row["visit_id"])):
            public_encounters.append({"patient_id": int(pid), **_public_visit(visit)})
    print("[5/6] writing canonical cohort and audit artifacts atomically", flush=True)
    jsonl_dump(output / "encounters.jsonl", public_encounters)
    jsonl_dump(output / "patients_multihorizon.jsonl", samples)
    json_dump(output / "icd_vocab_mimic_source.json", source_vocab)
    json_dump(output / "icd_vocab_internal.json", internal_vocab)
    json_dump(output / "icd_vocab_hybrid.json", hybrid_vocab)
    json_dump(output / "icd_transfer_map.json", transfer_map)
    json_dump(output / "split.json", split)
    json_dump(output / "label_stats.json", audit["label_stats"])
    json_dump(output / "modality_audit.json", audit)
    json_dump(output / "lab_parse_audit.json", {
        key: value for key, value in build_stats.items() if key.startswith("lab_") or key.startswith("vital_")
    })
    if args.mimic_lab_stats.exists():
        payload = json.loads(args.mimic_lab_stats.read_text(encoding="utf-8"))
        json_dump(output / "mimic_lab_stats.json", payload)
    manifest = [
        f"# {SCHEMA_VERSION}", "",
        "- Index unit: hospital encounter admission (`inTime`).",
        "- Input: only completed encounters with discharge strictly before index time.",
        "- Index encounter is label-only and is never present in model input.",
        "- Event: mandatory semantic `acute_stroke_admission` boolean; event time is encounter admission.",
        "- Censoring: observed-only through the last known encounter timestamp.",
        "- Canonical cohort is shared by zero-shot, transfer fine-tune and scratch.",
        f"- LLM enabled: {not args.no_llm}; model={client.model}.", "",
        "## Horizon support", "", "| horizon | observed | positive | negative | active |",
        "|---|---:|---:|---:|:---:|",
    ]
    for key, row in audit["label_stats"].items():
        manifest.append(f"| {key} | {row['observed']} | {row['positive']} | {row['negative']} | {row['active']} |")
    atomic_write_text(output / "cohort_manifest.md", "\n".join(manifest) + "\n")
    print(f"[6/6] complete: {output}", flush=True)


if __name__ == "__main__":
    main()
