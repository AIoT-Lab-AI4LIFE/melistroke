"""Source-grounded clinical timeline, independent of outcomes and English notes.

This is deliberately a conservative first experiment, not an LLM summary or a
clinical gold standard. Missing/conflicting facts remain NaN. Numeric scores
are encounter-documented observations, never assumed discharge measurements.
"""
from __future__ import annotations

from collections import Counter
import re
import unicodedata

import numpy as np

from src.haced.clinical_features import days, number, validate_history, vital_value, VITAL_RANGES

VERSION = "clinical_timeline_v1"
LABS = ("glucose", "hba1c", "creatinine", "ldl_c", "inr", "platelet_count")
CONCEPTS = {
    "hypertension": (r"tang\s+huyet\s+ap|\btha\b", ("I10", "I11", "I12", "I13", "I15")),
    "diabetes": (r"dai\s+thao\s+duong|\bdtd\b", ("E10", "E11", "E12", "E13", "E14")),
    "atrial_fibrillation": (r"rung\s+nhi", ("I48",)),
    "heart_failure": (r"suy\s+tim", ("I50",)),
    "stroke_sequelae": (r"di\s+chung\s+(?:dot\s+quy|tai\s+bien|nhoi\s+mau\s+nao|chay\s+mau\s+nao|xuat\s+huyet\s+nao)", ("I69",)),
    "motor_deficit": (r"liet\s+(?:nua|1\s*/\s*2|van\s+dong)|yeu\s+(?:nua|tay|chan)", ()),
    "aphasia": (r"that\s+ngon", ()),
    "dysarthria": (r"noi\s+kho|noi\s+ngong", ()),
    "exam_stable": (r"\bon\s+dinh\b|khong\s+thay\s+doi", ()),
}
EXAM_SECTIONS = {"fullexam", "partexam"}
HISTORY_SECTIONS = {"ptpathologicalhistory", "clinicalnote", "pathologicalprocess", "fullexam", "partexam"}
TAG = re.compile(r"\[([A-Za-z][A-Za-z0-9_]*)\]")
NEGATION = re.compile(r"(?:\bkhong(?:\s+co)?|\bphu\s+nhan|\bchua\s+(?:ghi\s+nhan|phat\s+hien))\b")
DIRECT_NEGATION = re.compile(
    r"\b(?:khong(?:\s+(?:co|bi|mac|ghi\s+nhan|phat\s+hien|thay))?|phu\s+nhan|"
    r"chua\s+(?:ghi\s+nhan|phat\s+hien))\s*(?:(?:cac\s+)?(?:dau\s+hieu|trieu\s+chung|tien\s+su|benh\s+su|benh)\s*)?$"
)
UNCERTAIN = re.compile(r"\b(?:theo\s+doi|nghi(?:\s+ngo)?|chua\s+loai\s+tru|co\s+the|td)\b|\?")
SCORE_PATTERNS = {
    "nihss": re.compile(r"\bNIHSS\s*(?:score\s*)?(?::|=)?\s*(-?\d+(?:[.,]\d+)?)(?:\s*/\s*(\d+))?", re.I),
    "gcs": re.compile(r"\b(?:Glasgow|GCS)\s*(?::|=)?\s*(-?\d+(?:[.,]\d+)?)(?:\s*/\s*(\d+))?", re.I),
}


def folded(text):
    return "".join(c for c in unicodedata.normalize("NFD", str(text).lower().replace("đ", "d"))
                   if unicodedata.category(c) != "Mn")


def sections(text):
    """Preserve exact original offsets; do not concatenate unrelated sections."""
    matches = list(TAG.finditer(text))
    if not matches:
        yield "unsectioned", 0, text
    for i, match in enumerate(matches):
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        yield match[1].lower(), match.end(), text[match.end():end]


def evidence(channel, section, offset, match, text, status, value=None):
    start, end = offset + match.start(), offset + match.end()
    return {"channel": channel, "section": section, "start": start, "end": end,
            "quote": text[match.start():match.end()], "status": status, "value": value}


def score_fact(visit, name):
    """One unique valid score per encounter. Ranges, trends, dates -> missing."""
    observations, receipts = [], []
    text = str((visit.get("notes_vi") or {}).get("discharge", ""))
    for section, offset, body in sections(text):
        if section not in EXAM_SECTIONS:  # A score in the past-history is not a current exam score.
            continue
        matches = list(SCORE_PATTERNS[name].finditer(body))
        marker = r"\bNIHSS\b" if name == "nihss" else r"\b(?:Glasgow|GCS)\b"
        for mention in re.finditer(marker, body, re.I):
            if not any(m.start() == mention.start() for m in matches):
                receipts.append(evidence("discharge", section, offset, mention, body, "missing_or_unsupported_score"))
        for match in matches:
            value = number(match[1]); denominator = match[2]
            before = folded(body[max(0, match.start()-35):match.start()])
            after = folded(body[match.end():match.end()+25])
            low, high = (0, 42) if name == "nihss" else (3, 15)
            status = "accepted"
            if (value is None or not value.is_integer() or not low <= value <= high
                    or denominator is not None and int(denominator) != high):
                status = "invalid_value"
            if (re.match(r"\s*(?:[-–→]|den\b|xuong\b|len\b)", after)
                    or re.search(r"\b(?:truoc|cu|tien\s+su|ban\s+dau)\s*[:=]?\s*$", before)
                    or UNCERTAIN.search(before[-20:])):
                status = "ambiguous_time_or_range"
            receipts.append(evidence("discharge", section, offset, match, body, status, value))
            if status == "accepted":
                observations.append(value)
    values = set(observations)
    ambiguous = any(r["status"] != "accepted" for r in receipts)
    if len(values) > 1 or ambiguous:
        for receipt in receipts:
            if receipt["status"] == "accepted":
                receipt["status"] = "conflicting_values" if len(values) > 1 else "ambiguous_encounter"
    return (next(iter(values)) if len(values) == 1 and not ambiguous else np.nan), receipts


def concept_fact(visit, name):
    """Asserted/negated/unknown; a mere mention is never a positive by default."""
    expression, prefixes = CONCEPTS[name]
    signs, receipts = set(), []
    for item in visit.get("diagnoses_icd") or []:
        code = re.sub(r"[^A-Z0-9]", "", str(item.get("raw_code") or item.get("code", "").split(":")[-1]).upper())
        if prefixes and code.startswith(prefixes):
            signs.add(1)
            receipts.append({"channel": "diagnoses_icd", "code": code, "status": "affirmed", "value": 1})
    text = str((visit.get("notes_vi") or {}).get("discharge", ""))
    # Vietnamese folding preserves character offsets for normal NFC clinical text.
    # Search folded clauses, then recover exact original fragments independently.
    text = unicodedata.normalize("NFC", text)
    for section, offset, body in sections(text):
        allowed = EXAM_SECTIONS if name in {"motor_deficit", "aphasia", "dysarthria", "exam_stable"} else HISTORY_SECTIONS
        if section not in allowed:
            continue
        for clause in re.finditer(r"[^\n;.!?]+[?]?", body):
            original = clause[0]; normalized = folded(original)
            for match in re.finditer(expression, normalized):
                if match[0] == "tha" and not re.search(r"\bTHA\b", original):
                    continue  # Vietnamese 'thả' is not the abbreviation THA.
                left = normalized[:match.start()]
                # A comma separates a different assertion (e.g. no fever, hypertension).
                left = re.split(r",|\bnhung\b|\btuy\s+nhien\b", left)[-1]
                right = normalized[match.end():]
                earlier_clause = normalized[:match.start()]
                shared_negative_list = (bool(re.search(r",|\bva\b", earlier_clause))
                                        and NEGATION.search(earlier_clause) is not None)
                family = re.search(r"\b(?:bo|me|anh|chi|em|gia\s+dinh)\s+(?:bi|mac|co|tien\s+su)\b", earlier_clause)
                uncertain = (UNCERTAIN.search(left[-50:]) is not None or right.lstrip().startswith("?")
                             or shared_negative_list or family is not None)
                # Negation of a different finding must not flip this concept:
                # 'không đau đầu nói ngọng' still documents dysarthria.
                negated = DIRECT_NEGATION.search(left[-90:]) is not None or bool(re.match(r"\s*\(\s*[-−]\s*\)", right))
                if name == "exam_stable" and re.search(r"\bchua\s*$", left):
                    negated = True
                status = "uncertain" if uncertain else "negated" if negated else "affirmed"
                if not uncertain:
                    signs.add(-1 if negated else 1)
                # Clause-level quote remains exact even with decomposed Unicode.
                receipt = evidence("discharge", section, offset, clause, body, status,
                                   None if uncertain else -1 if negated else 1)
                receipts.append(receipt)
    value = next(iter(signs)) if len(signs) == 1 and not any(r["status"] == "uncertain" for r in receipts) else np.nan
    if len(signs) > 1:
        for receipt in receipts:
            receipt["conflict"] = True
    return float(value), receipts


def extract_visit(visit):
    facts, receipts = {}, {}
    for name in SCORE_PATTERNS:
        facts[name], receipts[name] = score_fact(visit, name)
    for name in CONCEPTS:
        facts[name], receipts[name] = concept_fact(visit, name)
    return {"facts": facts, "evidence": receipts}


def feature_names():
    names = ["history_length", "last_admission_age_days", "last_discharge_age_days", "last_stay_days",
             "known_acute_age_days", "age_at_index", "sex_male"]
    for name in (*VITAL_RANGES, *LABS, *SCORE_PATTERNS):
        names.extend(f"{name}_{suffix}" for suffix in ("last", "age_days", "delta"))
    for name in CONCEPTS:
        names.extend((name+"_last_assertion", name+"_age_days"))
    return names


def build_timeline(record, *, max_visits=50, visit_cache=None):
    """Only index_time and completed input_visits may influence features.

    An invalid/conflicting new measurement clears the carry-forward for that
    variable: stale observations must not conceal a newer ambiguous exam.
    """
    visits = list(record.get("__input_visits_truncated__", record.get("input_visits", [])))[-max_visits:]
    index = validate_history(record, visits)
    if any(str(v.get("visit_id")) == str(record.get("index_visit_id")) for v in visits):
        raise ValueError("Index encounter cannot be a historical feature source.")
    values, last_acute = {}, None
    from src.haced.clinical_features import timestamp
    for visit in visits:
        admit, available = timestamp(visit["admit_time"]), timestamp(visit["discharge_time"])
        if visit.get("acute_stroke_admission") is True:
            last_acute = admit
        key = (str(record.get("patient_id")), str(visit.get("visit_id")))
        facts = (visit_cache[key] if visit_cache is not None else extract_visit(visit))
        current = {name: vital_value(visit, name) for name in VITAL_RANGES}
        for name in LABS:
            candidates = [number(lab.get("value")) for lab in visit.get("labs", []) if lab.get("name") == name]
            candidates = [v for v in candidates if v is not None]
            current[name] = candidates[0] if len(set(candidates)) == 1 else None
        current.update(facts["facts"])
        for name, raw in current.items():
            value = number(raw)
            if value is not None:
                old = values.get(name)
                delta = value-old[0] if old is not None and name not in CONCEPTS else np.nan
                values[name] = (value, available, delta)
            elif name in facts["evidence"] and facts["evidence"][name]:
                values.pop(name, None)  # Explicit ambiguous/uncertain/conflicting documentation.
    last = visits[-1]
    admit, discharge = timestamp(last["admit_time"]), timestamp(last["discharge_time"])
    age = number((last.get("demographics") or {}).get("age"))
    sex = str((last.get("demographics") or {}).get("sex", "")).upper()
    row = [len(visits), days(index, admit), days(index, discharge), days(discharge, admit),
           days(index, last_acute) if last_acute is not None else np.nan,
           age + days(index, admit)/365.25 if age is not None and 0 <= age <= 120 else np.nan,
           1. if sex in {"M", "MALE"} else 0. if sex in {"F", "FEMALE"} else np.nan]
    for name in (*VITAL_RANGES, *LABS, *SCORE_PATTERNS, *CONCEPTS):
        current = values.get(name)
        row.extend([current[0], days(index, current[1])] if current else [np.nan, np.nan])
        if name not in CONCEPTS:
            row.append(current[2] if current else np.nan)
    result = np.asarray(row, dtype=np.float32)
    if len(result) != len(feature_names()) or np.isinf(result).any():
        raise ValueError("Invalid clinical timeline schema/numerics.")
    return result


def coverage(matrix):
    return [{"feature": name, "observed": int(np.isfinite(matrix[:, j]).sum()),
             "total": len(matrix), "coverage": float(np.isfinite(matrix[:, j]).mean())}
            for j, name in enumerate(feature_names())]


def evidence_counts(cache):
    counts = Counter()
    for extracted in cache.values():
        for name, receipts in extracted["evidence"].items():
            for receipt in receipts:
                counts[f"{name}/{receipt['status']}"] += 1
                if receipt.get("conflict"):
                    counts[f"{name}/conflict"] += 1
    return dict(counts)
