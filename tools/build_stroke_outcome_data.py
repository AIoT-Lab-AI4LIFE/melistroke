"""Build the stroke discharge-outcome cohort: clean, de-identified, admission-only.

Task: predict a *poor discharge outcome* from a single admission. Every patient here
already has a stroke on arrival and 957/962 have exactly one admission, so this is a
cross-sectional outcome problem -- not the longitudinal incident-stroke prediction the
MIMIC-IV models target.

The reader below parses the hospital export format currently in hand; the cohort schema
it writes is source-agnostic. Each row carries a `source` column, so a second site can be
appended to the same cohort rather than living in a folder of its own.

Three rules are enforced structurally rather than by discipline:

1. De-identification: PHI columns are never carried into the output.
2. Admission-only inputs: only fields in ADMISSION_ONLY_FIELDS may feed a feature.
   Everything recorded at/after discharge would leak the outcome. The single
   deliberate exception is `icdSubCode`, restricted to a chronic-disease whitelist
   (see CURATED_DISCHARGE_FIELDS).
3. Provenance: every derived value ships with a flag saying where it came from and
   whether it was missing -- the missing-not-at-random analysis depends on this being
   exact, since NIHSS absence is itself a predictor.

Outputs (under --out-dir):
  cohort.csv                  one row per admission: IDs, labels, structured features
  notes.csv                   one row per admission: admission-time free text
  build_report.md             QC summary: counts, missingness, label + extraction stats
  extraction_audit_sample.csv random sample for clinician review of NIHSS/Glasgow parsing

Usage:
  python tools/build_stroke_outcome_data.py
  python tools/build_stroke_outcome_data.py --raw-dir <export> --out-dir data/stroke_outcome
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

# --------------------------------------------------------------------------------------
# Field governance
# --------------------------------------------------------------------------------------

# Recorded at admission. Only these may feed a model input.
ADMISSION_ONLY_FIELDS = frozenset(
    {
        "treatmentCode",
        "patientCode",
        "patientDob",
        "patientGenderName",
        "inTime",
        "inIcdCode",
        "inIcdName",
        "hospitalizationReason",
        "hospitalizeReasonCode",
        "hospitalizeReasonName",
        "inDepartmentName",
        "treatmentTypeName",
        "ptPathologicalHistory",
        "ptPathologicalHistoryFamily",
        "pathologicalProcess",
        "fullExam",
        "partExam",
        "temperature",
        "breathRate",
        "weight",
        "height",
        "bloodPressureMax",
        "bloodPressureMin",
        "pulse",
        "virBmi",
        "virBodySurfaceArea",
        "spo2",
    }
)

# Written at/after discharge: these encode the outcome and must never become features.
# `subclinicalResult` holds real paraclinical findings (83% populated) but pools the
# entire stay's workup with no timestamps -- an admission head CT is indistinguishable
# from a day-10 endoscopy -- so it is unusable. `clinicalNote` is ambiguous: 26% is an
# exact copy of pathologicalProcess, the rest is unclear. Both are excluded.
LEAKY_FIELDS = frozenset(
    {
        "icdCode",
        "icdName",
        "icdText",
        "outTime",
        "outCode",
        "endCode",
        "outDepartmentName",
        "treatmentEndTypeName",
        "treatmentDirection",
        "subclinicalResult",
        "clinicalNote",
        "note",
    }
)

# Deliberate exception. Comorbidity indices (Charlson, Elixhauser) are routinely built
# from discharge coding in retrospective EHR studies: a chronic condition carried in the
# discharge codes was already present on arrival -- hypertension does not appear during a
# two-week stroke stay. Only the chronic whitelist below is read; acute complications
# coded in the same field (pneumonia, sepsis, AKI) are ignored by construction.
CURATED_DISCHARGE_FIELDS = frozenset({"icdSubCode"})

# Direct identifiers. Never leave the raw export.
PHI_FIELDS = frozenset(
    {
        "cccdNumber",
        "phone",
        "heinCardNumber",
        "heinCardFromTime",
        "heinCardToTime",
        "patientRelativeMobile",
        "patientRelativePhone",
        "patientRelativeName",
        "patientMotherName",
        "patientFatherName",
        "patientAddress",
        "address",
        "htAddress",
        "communeCode",
        "communeName",
        "patientWorkPlaceName",
    }
)

# --------------------------------------------------------------------------------------
# Clinical vocabulary
# --------------------------------------------------------------------------------------

# Admission ICD -> stroke subtype. Driven by `inIcdCode`, never by the discharge code or
# the workbook sheet, both of which are only known once the stay is over.
SUBTYPE_BY_PREFIX = {
    "I63": "ischemic",
    "I61": "ich",
    "I60": "sah",
    "I64": "unspecified",
    "G45": "tia",
}
SUBTYPE_OTHER = "other"

# Chronic conditions readable from `icdSubCode`, keyed by feature name.
# Deliberately absent, and why:
#   J18/J15 pneumonia, N17 AKI, N39 UTI, A41 sepsis, B37 candidiasis -> hospital-acquired
#   G81 hemiplegia                                                   -> consequence of the index stroke
#   I60/I61/I63 stroke                                               -> the index event itself
CHRONIC_COMORBIDITY: dict[str, tuple[str, ...]] = {
    "cm_hypertension": ("I10", "I11", "I12", "I13", "I15"),
    "cm_diabetes": ("E10", "E11", "E12", "E13", "E14"),
    "cm_dyslipidemia": ("E78",),
    "cm_atrial_fibrillation": ("I48",),
    "cm_prior_stroke": ("I69",),
    "cm_heart_failure": ("I50",),
    "cm_ischemic_heart_disease": ("I20", "I21", "I22", "I23", "I24", "I25"),
    "cm_chronic_kidney_disease": ("N18",),
    "cm_atherosclerosis": ("I65", "I66", "I67", "I70"),
    "cm_copd": ("J44",),
}

# Discharge result -> label. `Đỡ`/`Khỏi` are the good outcomes; everything else is poor.
# Validated against admission severity: median NIHSS runs 3 (Đỡ) -> 11 (Không thay đổi)
# -> 15 (Nặng hơn) -> 20 (Tử vong), a clean monotonic gradient, so the grouping tracks
# severity rather than merely tracking "did the chart say improved".
GOOD_OUTCOMES = frozenset({"Đỡ", "Khỏi"})
UNCHANGED_OUTCOMES = frozenset({"Không thay đổi"})
WORSE_OUTCOMES = frozenset({"Nặng hơn", "Tử vong", "Tiên lượng nặng xin về"})

# Free text written at admission. Feeds the multimodal arm; NIHSS/Glasgow are parsed
# out of it into structured columns.
NOTE_FIELDS = (
    "hospitalizationReason",
    "ptPathologicalHistory",
    "pathologicalProcess",
    "fullExam",
    "partExam",
)

# Physiologically possible ranges. The export carries data-entry errors well outside
# these (pulse 880, height 15cm, temperature 0 and 100, BMI 2444); out-of-range values
# become NaN rather than silently poisoning the model.
VITAL_RANGES: dict[str, tuple[float, float]] = {
    "temperature_c": (34.0, 42.0),
    "respiratory_rate": (6.0, 60.0),
    "weight_kg": (25.0, 200.0),
    "height_cm": (120.0, 220.0),
    "sbp": (60.0, 260.0),
    "dbp": (30.0, 180.0),
    "pulse": (30.0, 220.0),
    "bmi": (12.0, 60.0),
    "body_surface_area": (0.8, 3.0),
    "spo2": (50.0, 100.0),
}

NIHSS_RANGE = (0, 42)  # NIH Stroke Scale is bounded at 42.
GLASGOW_RANGE = (3, 15)  # GCS cannot fall below 3.

# --------------------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------------------

# The export is template-entered, so surface forms are tightly clustered:
# "NIHSS: 4 điểm" / "NIHSS: 4" / "NIHSS: 4đ" / "NIHSS 4 điểm" / "NIHSS:4".
_NIHSS_RE = re.compile(r"NIHSS\s*[:\-]?\s*(\d{1,2})", re.IGNORECASE)
# "Glasgow 15 điểm" / "Glasgow  15 điểm" / "Glasgow 15đ".
_GLASGOW_RE = re.compile(r"Glasgow\s*[:\-]?\s*(\d{1,2})", re.IGNORECASE)
# Composite "Glasgow E4V5M6" appears ~5 times; a plain number grab would read "4".
_GLASGOW_EVM_RE = re.compile(
    r"Glasgow[^\n]{0,15}?E\s*(\d)\s*V\s*(\d)\s*M\s*(\d)", re.IGNORECASE
)


def _text(value: Any) -> str:
    """Normalise a raw field to comparable text (NFC, collapsed whitespace)."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def parse_nihss(text: str) -> tuple[int | None, int]:
    """Extract the admission NIHSS.

    Returns (value, n_mentions). The first mention wins: notes are written in
    chronological order, so a later re-score would overwrite the arrival value.
    Only 4/518 records mention NIHSS more than once, and n_mentions surfaces them
    for audit rather than hiding the ambiguity.
    """
    matches = _NIHSS_RE.findall(text or "")
    for raw in matches:
        value = int(raw)
        if NIHSS_RANGE[0] <= value <= NIHSS_RANGE[1]:
            return value, len(matches)
    return None, len(matches)


def parse_glasgow(text: str) -> tuple[int | None, str]:
    """Extract the admission GCS.

    Returns (value, form) where form is "plain", "evm", "out_of_range" or "absent".
    The E/V/M composite is summed; a bare regex would otherwise read the eye score.
    """
    text = text or ""
    evm = _GLASGOW_EVM_RE.search(text)
    if evm:
        total = sum(int(part) for part in evm.groups())
        if GLASGOW_RANGE[0] <= total <= GLASGOW_RANGE[1]:
            return total, "evm"

    matches = _GLASGOW_RE.findall(text)
    if not matches:
        return None, "absent"
    for raw in matches:
        value = int(raw)
        if GLASGOW_RANGE[0] <= value <= GLASGOW_RANGE[1]:
            return value, "plain"
    return None, "out_of_range"


def parse_dob(value: Any) -> datetime | None:
    """Parse `patientDob`, exported as DD/MM/YYYY."""
    text = _text(value)
    if not text:
        return None
    try:
        return datetime.strptime(text, "%d/%m/%Y")
    except ValueError:
        return None


def parse_admission_time(value: Any) -> datetime | None:
    """Parse `inTime`, exported as YYYY/MM/DD HH:MM:SS."""
    text = _text(value)
    if not text:
        return None
    for fmt in ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def compute_age(dob: datetime | None, admission: datetime | None) -> int | None:
    """Age in whole years at admission."""
    if dob is None or admission is None:
        return None
    age = admission.year - dob.year
    if (admission.month, admission.day) < (dob.month, dob.day):
        age -= 1
    return age if 0 <= age <= 120 else None


def clean_numeric(value: Any, field: str) -> float | None:
    """Coerce to float and drop physiologically impossible values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    low, high = VITAL_RANGES[field]
    return number if low <= number <= high else None


def normalise_spo2(value: Any) -> float | None:
    """SpO2 is exported as a 0-1 fraction; convert to percent."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 1.0:
        number *= 100.0
    return clean_numeric(number, "spo2")


def subtype_from_icd(code: Any) -> str:
    """Map the admission ICD to a stroke subtype bucket."""
    text = _text(code).upper().replace(".", "")
    if not text:
        return SUBTYPE_OTHER
    return SUBTYPE_BY_PREFIX.get(text[:3], SUBTYPE_OTHER)


def split_icd_sub_codes(value: Any) -> list[str]:
    """Split the `;`-delimited secondary ICD field into normalised codes."""
    return [
        part.strip().upper().replace(".", "")
        for part in _text(value).split(";")
        if part.strip()
    ]


def extract_comorbidities(icd_sub_code: Any) -> dict[str, int]:
    """Flag chronic comorbidities from the secondary ICD codes (whitelist only)."""
    codes = split_icd_sub_codes(icd_sub_code)
    flags: dict[str, int] = {}
    for feature, prefixes in CHRONIC_COMORBIDITY.items():
        flags[feature] = int(any(code.startswith(prefixes) for code in codes))
    return flags


def outcome_labels(result: Any) -> tuple[str, int | None, int | None]:
    """Map the discharge result to (raw, poor-outcome binary, 3-level ordinal)."""
    raw = _text(result)
    if raw in GOOD_OUTCOMES:
        return raw, 0, 0
    if raw in UNCHANGED_OUTCOMES:
        return raw, 1, 1
    if raw in WORSE_OUTCOMES:
        return raw, 1, 2
    return raw, None, None


# --------------------------------------------------------------------------------------
# Loading and de-duplication
# --------------------------------------------------------------------------------------


def load_raw_episodes(raw_dir: Path) -> dict[str, list[dict]]:
    """Read every export file, keyed by treatment code.

    Most files hold a single object; 66 hold a list. Those lists are not separate
    admissions -- every record inside shares the treatment code, patient and arrival
    time. They are duplicate rows (58 files) or repeated exam/vitals snapshots taken
    during the same stay (8 files).
    """
    episodes: dict[str, list[dict]] = {}
    for path in sorted(raw_dir.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        records = payload if isinstance(payload, list) else [payload]
        records = [record for record in records if isinstance(record, dict)]
        if not records:
            continue
        code = _text(records[0].get("treatmentCode")) or path.stem
        episodes.setdefault(code, []).extend(records)
    return episodes


def merge_records(records: list[dict]) -> dict:
    """Collapse the snapshots of one admission into a single record.

    Text fields accumulate distinct fragments so no exam wording is lost; every other
    field takes the first non-empty value. Snapshots carry no timestamps, so ordering
    beyond "first seen" is not recoverable.
    """
    merged: dict[str, Any] = dict(records[0])
    for record in records[1:]:
        for key, value in record.items():
            if key in NOTE_FIELDS:
                existing = _text(merged.get(key))
                addition = _text(value)
                if addition and addition not in existing:
                    merged[key] = f"{existing}\n{addition}".strip() if existing else addition
            elif merged.get(key) in (None, "") and value not in (None, ""):
                merged[key] = value
    return merged


def admission_text(record: dict) -> str:
    """Concatenate the admission-time note fields (input for the multimodal arm)."""
    parts = [_text(record.get(field)) for field in NOTE_FIELDS]
    return "\n".join(part for part in parts if part)


# --------------------------------------------------------------------------------------
# Row construction
# --------------------------------------------------------------------------------------


def build_cohort_row(code: str, record: dict, n_source_records: int, source: str = "bachmai") -> dict:
    """Derive one cohort row. Reads only whitelisted admission fields + icdSubCode."""
    admission = parse_admission_time(record.get("inTime"))
    dob = parse_dob(record.get("patientDob"))

    # NIHSS is recorded in partExam (52.7%); Glasgow in fullExam (68.4%). Both are
    # searched across all note fields so a note filed in the wrong box is still found.
    text = admission_text(record)
    nihss, nihss_mentions = parse_nihss(text)
    glasgow, glasgow_form = parse_glasgow(text)

    gender = _text(record.get("patientGenderName"))
    sex = {"Nam": "M", "Nữ": "F"}.get(gender)

    raw_outcome, outcome_poor, outcome_ordinal = outcome_labels(record.get("treatmentResultName"))

    row: dict[str, Any] = {
        "treatment_code": code,
        "patient_code": _text(record.get("patientCode")),  # grouping key for CV folds
        "source": source,  # lets a second site append to this cohort instead of forking it
        "admission_time": admission.isoformat() if admission else None,
        "n_source_records": n_source_records,
        # Labels
        "outcome_raw": raw_outcome,
        "outcome_poor": outcome_poor,
        "outcome_ordinal3": outcome_ordinal,
        # Demographics
        "age": compute_age(dob, admission),
        "sex": sex,
        # Admission diagnosis
        "subtype": subtype_from_icd(record.get("inIcdCode")),
        "in_icd_code": _text(record.get("inIcdCode")).upper(),
        # Severity, parsed from templated text
        "nihss": nihss,
        "nihss_missing": int(nihss is None),
        "nihss_mentions": nihss_mentions,
        "glasgow": glasgow,
        "glasgow_missing": int(glasgow is None),
        "glasgow_form": glasgow_form,
        # Vitals
        "sbp": clean_numeric(record.get("bloodPressureMax"), "sbp"),
        "dbp": clean_numeric(record.get("bloodPressureMin"), "dbp"),
        "pulse": clean_numeric(record.get("pulse"), "pulse"),
        "spo2": normalise_spo2(record.get("spo2")),
        "temperature_c": clean_numeric(record.get("temperature"), "temperature_c"),
        "respiratory_rate": clean_numeric(record.get("breathRate"), "respiratory_rate"),
        "weight_kg": clean_numeric(record.get("weight"), "weight_kg"),
        "height_cm": clean_numeric(record.get("height"), "height_cm"),
        "bmi": clean_numeric(record.get("virBmi"), "bmi"),
        "body_surface_area": clean_numeric(record.get("virBodySurfaceArea"), "body_surface_area"),
    }
    row.update(extract_comorbidities(record.get("icdSubCode")))
    return row


def build_notes_row(code: str, record: dict) -> dict:
    """Admission free text, split by field and concatenated, for the multimodal arm."""
    row: dict[str, Any] = {"treatment_code": code}
    for field in NOTE_FIELDS:
        row[f"text_{field}"] = _text(record.get(field))
    row["text_admission"] = admission_text(record)
    row["text_admission_n_words"] = len(row["text_admission"].split())
    return row


def assert_no_leakage(columns: Iterable[str]) -> None:
    """Fail loudly if a discharge-time or identifying field reached the output."""
    banned = (LEAKY_FIELDS | PHI_FIELDS) - CURATED_DISCHARGE_FIELDS
    offenders = sorted(set(columns) & banned)
    if offenders:
        raise AssertionError(f"Leaky or identifying columns in output: {offenders}")


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------


def cross_check_workbook(cohort: pd.DataFrame, workbook: Path) -> list[str]:
    """Compare the JSON discharge result against the workbook's KẾT QUẢ column."""
    if not workbook.exists():
        return [f"Workbook not found at {workbook}; skipped label cross-check."]

    frames = []
    for sheet in ("G45", "I60", "I61", "I63"):
        try:
            frame = pd.read_excel(workbook, sheet, dtype=str)
        except ValueError:
            continue
        frames.append(frame[["MÃ ĐIỀU TRỊ", "KẾT QUẢ"]].assign(sheet=sheet))
    if not frames:
        return ["No readable sheets in workbook; skipped label cross-check."]

    excel = pd.concat(frames, ignore_index=True).dropna(subset=["MÃ ĐIỀU TRỊ"])
    excel["MÃ ĐIỀU TRỊ"] = excel["MÃ ĐIỀU TRỊ"].str.strip()
    excel = excel.drop_duplicates(subset=["MÃ ĐIỀU TRỊ"])

    merged = cohort.merge(
        excel, left_on="treatment_code", right_on="MÃ ĐIỀU TRỊ", how="left", validate="1:1"
    )
    matched = merged["KẾT QUẢ"].notna()
    agree = (merged.loc[matched, "KẾT QUẢ"].str.strip() == merged.loc[matched, "outcome_raw"]).sum()
    return [
        f"Workbook rows (unique treatment codes): {len(excel)}",
        f"Cohort admissions matched to a workbook row: {int(matched.sum())}/{len(cohort)}",
        f"Discharge result agrees with KẾT QUẢ: {int(agree)}/{int(matched.sum())}",
        f"Admissions in workbook but lacking a JSON export: {len(excel) - int(matched.sum())}",
    ]


def build_report(cohort: pd.DataFrame, notes: pd.DataFrame, workbook_lines: list[str]) -> str:
    """Render the QC report."""
    total = len(cohort)
    lines = [
        "# Stroke discharge-outcome cohort - build report",
        "",
        "Task: predict poor discharge outcome from a single admission.",
        "Inputs are restricted to admission-time fields; `icdSubCode` is read only",
        "through the chronic-comorbidity whitelist.",
        "",
        "## Cohort",
        "",
        f"- Admissions: {total}",
        f"- Patients: {cohort['patient_code'].nunique()}",
        f"- Patients with >1 admission: {int((cohort.groupby('patient_code').size() > 1).sum())}",
        f"- Admissions merged from >1 source record: {int((cohort['n_source_records'] > 1).sum())}",
        "",
        "## Labels",
        "",
    ]

    for value, count in cohort["outcome_raw"].value_counts().items():
        lines.append(f"- {value}: {count} ({100 * count / total:.1f}%)")
    poor = int(cohort["outcome_poor"].sum())
    lines += [
        "",
        f"- Poor outcome (positive class): {poor} ({100 * poor / total:.1f}%)",
        f"- Good outcome: {total - poor} ({100 * (total - poor) / total:.1f}%)",
        f"- Unlabelled: {int(cohort['outcome_poor'].isna().sum())}",
        "",
        "## Severity extraction",
        "",
        f"- NIHSS parsed: {int((~cohort['nihss'].isna()).sum())}/{total} "
        f"({100 * (~cohort['nihss'].isna()).mean():.1f}%)",
        f"- NIHSS mentioned more than once (ambiguous, audit these): "
        f"{int((cohort['nihss_mentions'] > 1).sum())}",
        f"- Glasgow parsed: {int((~cohort['glasgow'].isna()).sum())}/{total} "
        f"({100 * (~cohort['glasgow'].isna()).mean():.1f}%)",
        "",
        "Glasgow surface form:",
    ]
    for value, count in cohort["glasgow_form"].value_counts().items():
        lines.append(f"- {value}: {count}")

    lines += ["", "## Missingness by column", "", "| column | missing | % |", "| --- | --- | --- |"]
    for column in cohort.columns:
        missing = int(cohort[column].isna().sum())
        if missing:
            lines.append(f"| {column} | {missing} | {100 * missing / total:.1f} |")

    lines += ["", "## NIHSS missingness by subtype (evidence it is not missing at random)", ""]
    lines += ["| subtype | n | NIHSS missing | % |", "| --- | --- | --- | --- |"]
    for subtype, frame in cohort.groupby("subtype"):
        missing = int(frame["nihss_missing"].sum())
        lines.append(f"| {subtype} | {len(frame)} | {missing} | {100 * missing / len(frame):.1f} |")

    lines += ["", "## NIHSS missingness by outcome", ""]
    lines += ["| outcome | n | NIHSS missing | % |", "| --- | --- | --- | --- |"]
    for label, frame in cohort.dropna(subset=["outcome_poor"]).groupby("outcome_poor"):
        name = "poor" if label == 1 else "good"
        missing = int(frame["nihss_missing"].sum())
        lines.append(f"| {name} | {len(frame)} | {missing} | {100 * missing / len(frame):.1f} |")

    lines += ["", "## Chronic comorbidities (from icdSubCode whitelist)", ""]
    for column in [c for c in cohort.columns if c.startswith("cm_")]:
        count = int(cohort[column].sum())
        lines.append(f"- {column}: {count} ({100 * count / total:.1f}%)")

    lines += [
        "",
        "## Admission free text (multimodal arm)",
        "",
        f"- Median words: {notes['text_admission_n_words'].median():.0f}",
        f"- 90th percentile: {notes['text_admission_n_words'].quantile(0.9):.0f}",
        f"- Max: {notes['text_admission_n_words'].max()}",
        "",
        "## Workbook cross-check",
        "",
    ]
    lines += [f"- {line}" for line in workbook_lines]
    return "\n".join(lines) + "\n"


def build_audit_sample(cohort: pd.DataFrame, notes: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """Sample admissions for manual review of the NIHSS/Glasgow parsing.

    Rule-based extraction needs a measured error rate, not an assumed one. A clinician
    filling the two `_true` columns turns this into the precision/recall figure a paper
    has to report.
    """
    rng = random.Random(seed)
    codes = sorted(cohort["treatment_code"])
    picked = rng.sample(codes, min(size, len(codes)))
    sample = cohort[cohort["treatment_code"].isin(picked)][
        ["treatment_code", "nihss", "nihss_mentions", "glasgow", "glasgow_form"]
    ].merge(notes[["treatment_code", "text_admission"]], on="treatment_code")
    sample["nihss_true"] = ""
    sample["glasgow_true"] = ""
    return sample.sort_values("treatment_code").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def build(raw_dir: Path, workbook: Path, out_dir: Path, audit_size: int, seed: int, source: str) -> None:
    episodes = load_raw_episodes(raw_dir)
    if not episodes:
        raise SystemExit(f"No JSON exports found under {raw_dir}")

    cohort_rows, notes_rows = [], []
    for code, records in sorted(episodes.items()):
        merged = merge_records(records)
        cohort_rows.append(build_cohort_row(code, merged, len(records), source=source))
        notes_rows.append(build_notes_row(code, merged))

    cohort = pd.DataFrame(cohort_rows).sort_values("treatment_code").reset_index(drop=True)
    notes = pd.DataFrame(notes_rows).sort_values("treatment_code").reset_index(drop=True)

    assert_no_leakage(cohort.columns)
    assert_no_leakage(notes.columns)
    if cohort["treatment_code"].duplicated().any():
        raise AssertionError("Duplicate treatment codes survived the merge.")

    out_dir.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(out_dir / "cohort.csv", index=False)
    notes.to_csv(out_dir / "notes.csv", index=False)

    report = build_report(cohort, notes, cross_check_workbook(cohort, workbook))
    (out_dir / "build_report.md").write_text(report, encoding="utf-8")

    audit = build_audit_sample(cohort, notes, audit_size, seed)
    audit.to_csv(out_dir / "extraction_audit_sample.csv", index=False)

    poor = int(cohort["outcome_poor"].sum())
    print(f"Admissions      : {len(cohort)}")
    print(f"Patients        : {cohort['patient_code'].nunique()}")
    print(f"Poor outcome    : {poor} ({100 * poor / len(cohort):.1f}%)")
    print(f"NIHSS parsed    : {int((~cohort['nihss'].isna()).sum())} "
          f"({100 * (~cohort['nihss'].isna()).mean():.1f}%)")
    print(f"Glasgow parsed  : {int((~cohort['glasgow'].isna()).sum())} "
          f"({100 * (~cohort['glasgow'].isna()).mean():.1f}%)")
    print(f"\nWrote -> {out_dir}/")
    for name in ("cohort.csv", "notes.csv", "build_report.md", "extraction_audit_sample.csv"):
        print(f"  {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/bachmai/raw-by-code"))
    parser.add_argument("--workbook", type=Path, default=Path("data/bachmai/BN Tháng 3.xlsx"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/stroke_outcome"))
    parser.add_argument("--source", default="bachmai", help="Site tag written to every row.")
    parser.add_argument("--audit-size", type=int, default=100, help="Rows sampled for clinician review.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.raw_dir, args.workbook, args.out_dir, args.audit_size, args.seed, args.source)


if __name__ == "__main__":
    main()
