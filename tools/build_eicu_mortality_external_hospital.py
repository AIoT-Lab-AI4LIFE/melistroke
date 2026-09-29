#!/usr/bin/env python3
"""Build a causal, hospital-disjoint eICU-CRD 2.0 mortality dataset for HACED.

One sample is one hospital stay at 24/48/96 hours after its FIRST ICU admission.
Targets are in-hospital death in (index, index + 6/12/24/48/72 hours]. Alive
hospital discharge is a competing endpoint and is negative at every horizon;
there is no claim about mortality after discharge or transfer to another hospital.
The original task's death-time proxy is hospitaldischargeoffset. An optional
earliest_recorded_death policy uses an earlier Expired ICU discharge when known.
Neither field is an independently verified, exact clinical time of death.

All clocks are minute offsets from hospital admission, never joined across
different hospital admissions. Feature availability is at least the owning ICU
admission, the clinical timestamp, AND the entry/revision timestamp where one
exists. Windows are [start, end), including the last window ending at index.
Visits are timestamped at window END, so HACED's most recent recency is zero.
History/diagnosis codes mean previously DOCUMENTED, not currently active.
Medication features mean orders, not administrations. Missing labs stay missing.

External sites are assigned using cohort sizes and a seed, without outcomes.
People seen at multiple hospitals anywhere in patient.csv are excluded BEFORE
splitting. All hospital stays of a retained person remain in one partition.
The vocabulary is fitted on emitted TRAIN samples only. No artificial 30-day
history visit, untimed apacheAdmissionDx, mortality scores, discharge features,
or microbiology results with unknown result-availability times are used.

Dependencies: Python >= 3.10, numpy, pandas. SQLite bounds feature-staging RAM.
Only dataset artifacts are written, atomically, into a NEW output directory.
Embedded regression tests: python <this-script> --self-test
Small real-data smoke: ... --max-stays 120 --output-dir /tmp/eicu_smoke --verify
Full build: omit --max-stays. --verify additionally exercises the repo's CPU
HACED loader (torch and its existing dependencies required), without training.

Primary references:
https://eicu.mit.edu/eicutables/patient/
https://eicu.mit.edu/eicutables/lab/
https://eicu.mit.edu/eicutables/medication/
https://eicu.mit.edu/eicutables/diagnosis/
https://eicu.mit.edu/eicutables/note/
https://eicu.mit.edu/eicutables/pasthistory/
https://eicu.mit.edu/eicutables/admissiondx/
https://arxiv.org/abs/1910.00964  (benchmark context, not the same horizon task)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sqlite3
import sys
import tempfile
import unittest
from itertools import groupby
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("eicu_external_builder")
SCHEMA = "eicu_mortality_external_hospital_v2"
ANCHOR = datetime(2100, 1, 1)
PARTITIONS = ("train", "val", "test")
SLOTS = (
    "target_icd_family", "prior_or_sequelae_icd",
    "traumatic_intracranial_hemorrhage", "note_target_mention",
    "note_ruleout_language", "focal_neuro_symptom",
)
SLOT_MEANINGS = (
    "acute_life_threatening_condition_documented",
    "severe_chronic_burden_documented",
    "care_limitation_documented", "organ_support_documented",
    "severe_lab_derangement", "new_acute_or_support_documentation",
)
# Broad plausibility bounds reject impossible values, without clipping or
# imputing. They are dataset rules, not clinical thresholds for diagnosis.
LAB_PANEL = (
    ("creatinine", ("creatinine",), "mg/dL", 0.1, 25.),
    ("blood_urea_nitrogen", ("BUN",), "mg/dL", 1., 250.),
    ("sodium", ("sodium",), "mmol/L", 90., 190.),
    ("potassium", ("potassium",), "mmol/L", 1., 12.),
    ("chloride", ("chloride",), "mmol/L", 50., 160.),
    ("bicarbonate", ("bicarbonate", "HCO3"), "mmol/L", 3., 60.),
    ("anion_gap", ("anion gap",), "mmol/L", -10., 60.),
    ("glucose", ("glucose", "bedside glucose"), "mg/dL", 10., 1500.),
    ("white_blood_cells", ("WBC x 1000",), "K/mcL", 0.1, 200.),
    ("hemoglobin", ("Hgb",), "g/dL", 2., 25.),
    ("platelet_count", ("platelets x 1000",), "K/mcL", 1., 2000.),
    ("albumin", ("albumin",), "g/dL", 0.5, 7.),
    ("total_bilirubin", ("total bilirubin",), "mg/dL", 0.05, 60.),
    ("lactate", ("lactate",), "mmol/L", 0.1, 30.),
    ("ph", ("pH",), "dimensionless", 6.5, 7.9),
)
LAB_NAMES = [x[0] for x in LAB_PANEL]
LAB_ALIASES = {a.casefold(): i for i, x in enumerate(LAB_PANEL) for a in x[1]}
RACES = {"Caucasian": "WHITE", "African American": "BLACK", "Asian": "ASIAN",
         "Hispanic": "HISPANIC", "Native American": "OTHER", "Other/Unknown": "OTHER"}
CARE_GROUPS = {"Care Limitation", "Ventilation", "Airway", "Sedation", "Analgesia",
               "Volume Status", "Acuity", "Prognosis", "Infectious Disease", "Ordered Protocols"}
DROP_VALUES = {"performed", "not performed", "not obtainable", "unable to obtain", "unknown", ""}
KINDS = ("diagnosis", "admissionDx", "pastHistory", "treatment", "carePlanGeneral",
         "physicalExam", "medication", "allergy", "note")
KIND_PRIORITY = {k: i for i, k in enumerate(KINDS)}
ACUTE_RE = re.compile(r"cardiac arrest|cardiopulmonary arrest|\bshock\b|respiratory failure|"
                      r"\bsepsis\b|septic|cardiogenic|anoxic|\bcode blue\b", re.I)
CHRONIC_RE = re.compile(r"metasta|malignan|\bcancer\b|leukemia|lymphoma|cirrhosis|"
                        r"end[- ]stage|\besrd\b|congestive heart failure|\bchf\b|"
                        r"\bcopd\b|dementia|immunosuppress|hepatic failure|\baids\b", re.I)
SUPPORT_RE = re.compile(r"vasopressor|inotrop|mechanical ventilation|non[- ]?invasive ventilation|"
                        r"intubat|dialysis|\bcrrt\b|\becmo\b|norepinephrine|epinephrine|"
                        r"vasopressin|dobutamine", re.I)
LIMIT_RE = re.compile(r"\bdnr\b|do not resuscitate|no resuscitation|comfort (?:care|measures)|"
                      r"withdraw(?:al)? (?:of )?(?:care|support)|hospice|\bdni\b|do not intubate", re.I)
NEGATED_RE = re.compile(r"^(?:no |denies |without |negative for |not |rule out |ruled out |r/o )", re.I)
CV_RE = re.compile(r"atrial fibrillation|heart failure|myocardial infarct|coronary|cardiomyopathy", re.I)
RENAL_RE = re.compile(r"renal failure|kidney failure|\besrd\b|dialysis|\bckd\b", re.I)

# table -> (row id, clinical offset, entry offset or None, text columns).
# No discharge-time state, cancellation state, stop time, or untimed scores.
TEXT_TABLES = {
    "diagnosis": ("diagnosisid", "diagnosisoffset", None, ("diagnosisstring", "icd9code")),
    "admissionDx": ("admissiondxid", "admitdxenteredoffset", None,
                    ("admitdxpath", "admitdxname", "admitdxtext")),
    "pastHistory": ("pasthistoryid", "pasthistoryoffset", "pasthistoryenteredoffset",
                    ("pasthistorypath", "pasthistoryvalue", "pasthistoryvaluetext")),
    "treatment": ("treatmentid", "treatmentoffset", None, ("treatmentstring",)),
    "carePlanGeneral": ("cplgeneralid", "cplitemoffset", None, ("cplgroup", "cplitemvalue")),
    "physicalExam": ("physicalexamid", "physicalexamoffset", None,
                     ("physicalexampath", "physicalexamvalue", "physicalexamtext")),
    "medication": ("medicationid", "drugorderoffset", None, ("drugname", "routeadmin")),
    "allergy": ("allergyid", "allergyoffset", "allergyenteredoffset", ("allergyname", "drugname")),
    "note": ("noteid", "noteoffset", "noteenteredoffset", ("notepath", "notevalue", "notetext")),
}
PATIENT_COLS = ["patientunitstayid", "patienthealthsystemstayid", "uniquepid", "hospitalid",
                "hospitaladmitoffset", "hospitaldischargeoffset", "hospitaldischargestatus",
                "unitdischargeoffset", "unitdischargestatus", "age", "gender", "ethnicity"]


@dataclass(frozen=True)
class Protocol:
    index_hours: tuple[int, ...] = (24, 48, 96)
    horizons: tuple[int, ...] = (6, 12, 24, 48, 72)
    window_hours: int = 4
    max_visits: int = 50
    note_chars: int = 2000
    text_context_hours: int = 24
    min_age: int = 18
    cohort_scope: str = "hospital"
    death_time_source: str = "hospital_discharge"

    @property
    def label_keys(self):
        return [f"mortality_{h}h" for h in self.horizons]


@dataclass(frozen=True)
class Stay:
    stay_id: int
    person: str
    patient_id: int
    hospital_id: int
    first_icu: int
    end: int
    death: int | None
    unit_death: int | None
    death_source: str | None
    age: int
    sex: str
    race: str
    units: tuple[tuple[int, int, int], ...]  # unit id, hospital-clock start, end
    indexes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Event:
    available: int
    clinical: int
    unit: int
    row_id: int
    kind: str
    text: str = ""
    code: str = ""
    lab_idx: int = -1
    value: float = 0.

    def provenance(self):
        return {"source": self.kind, "row_id": self.row_id, "unit_stay_id": self.unit,
                "clinical_offset_min": self.clinical, "available_offset_min": self.available}


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def clean(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def integer(value) -> int | None:
    try:
        n = float(value)
        return int(n) if math.isfinite(n) and n.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None


def age_value(value) -> int | None:
    s = clean(value)
    if re.fullmatch(r">\s*89", s):
        return 90
    n = integer(s)
    return n if n is not None and 0 <= n <= 120 else None


def stamp(minutes: int) -> str:
    return (ANCHOR + timedelta(minutes=int(minutes))).isoformat(sep=" ")


def csv_path(root: Path, table: str) -> Path:
    for suffix in (".csv.gz", ".csv"):
        p = root / (table + suffix)
        if p.is_file():
            return p
    raise FileNotFoundError(f"Required raw table missing: {root / (table + '.csv[.gz]')}")


def digest_order(seed: int, value) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def read_cohort(root: Path, protocol: Protocol):
    frame = pd.read_csv(csv_path(root, "patient"), usecols=PATIENT_COLS,
                        dtype=str, keep_default_na=False)
    counts = Counter(raw_unit_stays=len(frame))
    for col in ("patientunitstayid", "patienthealthsystemstayid", "hospitalid"):
        converted = frame[col].map(integer)
        require(converted.notna().all() and converted.gt(0).all(), f"Invalid identity in patient.{col}")
        frame[col] = converted.astype(np.int64)
    require(not frame.patientunitstayid.duplicated().any(), "Duplicate patientunitstayid in raw patient")
    require(frame.uniquepid.str.strip().ne("").all(), "Missing raw uniquepid: cannot ensure patient separation")
    frame["uniquepid"] = frame.uniquepid.str.strip()
    counts["raw_people"] = int(frame.uniquepid.nunique())
    counts["raw_hospital_stays"] = int(frame.patienthealthsystemstayid.nunique())
    counts["raw_hospitals"] = int(frame.hospitalid.nunique())
    multi = frame.groupby("uniquepid").hospitalid.nunique()
    excluded_people = set(multi.index[multi > 1])
    counts["excluded_people_seen_at_multiple_hospitals"] = len(excluded_people)
    person_ids = {person: i + 1 for i, person in enumerate(sorted(frame.uniquepid.unique()))}
    for col in ("hospitaladmitoffset", "hospitaldischargeoffset", "unitdischargeoffset"):
        frame[col] = frame[col].map(integer)
    stays = []
    ordered = frame.sort_values(["patienthealthsystemstayid", "hospitaladmitoffset", "patientunitstayid"],
                                ascending=[True, False, True])
    # Iterate typed rows, rather than constructing ~166,000 tiny pandas frames.
    for sid, grouped_rows in groupby(ordered.itertuples(index=False), key=lambda r: r.patienthealthsystemstayid):
        g = list(grouped_rows)
        first = g[0]
        reason = None
        if len({r.uniquepid for r in g}) != 1 or len({r.hospitalid for r in g}) != 1:
            reason = "identity_conflict"
        elif first.uniquepid in excluded_people:
            reason = "cross_hospital_person"
        elif any(integer(getattr(r, c)) is None for r in g for c in
                 ("hospitaladmitoffset", "hospitaldischargeoffset", "unitdischargeoffset")):
            reason = "missing_or_noninteger_clock"
        if reason:
            counts[f"excluded_stays_{reason}"] += 1
            continue
        units = tuple((int(r.patientunitstayid), -int(r.hospitaladmitoffset),
                       int(r.unitdischargeoffset) - int(r.hospitaladmitoffset)) for r in g)
        hospital_ends = {int(r.hospitaldischargeoffset) - int(r.hospitaladmitoffset) for r in g}
        status = clean(first.hospitaldischargestatus)
        expired = {int(r.unitdischargeoffset) - int(r.hospitaladmitoffset)
                   for r in g if clean(r.unitdischargestatus) == "Expired"}
        unit_death = min(expired) if expired else None
        age = age_value(first.age)
        start = -int(first.hospitaladmitoffset)
        end = int(first.hospitaldischargeoffset) + start
        if len({clean(r.hospitaldischargestatus) for r in g}) != 1 or len(hospital_ends) != 1:
            reason = "conflicting_hospital_outcome_or_clock"
        elif status not in {"Alive", "Expired"}:
            reason = "unknown_hospital_outcome"
        elif start < 0 or end <= start or any(b <= a for _, a, b in units):
            reason = "invalid_admission_or_discharge_order"
        elif any(b > end for _, _, b in units):
            reason = "icu_discharge_after_hospital_discharge"
        elif unit_death is not None and status != "Expired":
            reason = "expired_icu_but_not_expired_hospital"
        elif len(expired) > 1 or (unit_death is not None and any(a >= unit_death for _, a, _ in units)):
            reason = "inconsistent_death_chronology"
        elif age is None or age < protocol.min_age:
            reason = "unknown_age_or_below_min_age"
        if reason:
            counts[f"excluded_stays_{reason}"] += 1
            continue
        death = end if status == "Expired" else None
        source = "hospitaldischargeoffset" if death is not None else None
        if death is not None and protocol.death_time_source == "earliest_recorded_death" and unit_death is not None:
            death, source = unit_death, "unitdischargeoffset_expired"
        indexes = []
        for hours in protocol.index_hours:
            t = start + hours * 60
            if t >= end:
                counts[f"excluded_landmarks_{hours}h_hospital_endpoint_reached"] += 1
            elif unit_death is not None and t >= unit_death:
                counts[f"excluded_landmarks_{hours}h_already_expired_in_icu"] += 1
            elif protocol.cohort_scope == "icu" and not any(a <= t < b for _, a, b in units):
                counts[f"excluded_landmarks_{hours}h_outside_icu"] += 1
            else:
                indexes.append(t)
        if not indexes:
            counts["excluded_stays_no_eligible_landmark"] += 1
            continue
        stays.append(Stay(int(sid), first.uniquepid, person_ids[first.uniquepid], int(first.hospitalid),
                          start, end, death, unit_death, source, age,
                          {"Male": "M", "Female": "F"}.get(clean(first.gender), ""),
                          RACES.get(clean(first.ethnicity), "OTHER"), units, tuple(indexes)))
    counts["eligible_stays_before_smoke_subset"] = len(stays)
    counts["eligible_people_before_smoke_subset"] = len({s.person for s in stays})
    require(bool(stays), "No eligible hospital stays under this protocol")
    return stays, counts


def assign_hospitals(stays: list[Stay], seed: int, fractions: tuple[float, ...]):
    weights = Counter(s.hospital_id for s in stays)
    require(len(weights) >= 3, "At least three eligible hospitals are needed for external train/val/test")
    total = sum(weights.values())
    targets = {p: total * f for p, f in zip(PARTITIONS, fractions)}
    loads = Counter()
    result = {}
    # Size balancing only; hash tie-breaking is seeded and independent of labels.
    sites = sorted(weights, key=lambda h: (-weights[h], digest_order(seed, h)))
    for site in sites:
        partition = min(PARTITIONS, key=lambda p: (loads[p] / targets[p], PARTITIONS.index(p)))
        result[site] = partition
        loads[partition] += weights[site]
    require(set(result.values()) == set(PARTITIONS), "Hospital assignment left an empty partition")
    return result


def smoke_subset(stays: list[Stay], mapping: dict[int, str], limit: int, seed: int):
    if not limit or limit >= len(stays):
        return stays
    require(limit >= 3, "--max-stays must be >= 3 to keep each partition nonempty")
    # Round-robin across partitions AND sites: a small smoke exercises many
    # source interfaces, without selecting by mortality, length, or lab values.
    buckets = defaultdict(list)
    for s in stays:
        buckets[(mapping[s.hospital_id], s.hospital_id)].append(s)
    for bucket in buckets.values():
        bucket.sort(key=lambda s: digest_order(seed, s.stay_id), reverse=True)
    sites = {p: sorted([h for pp, h in buckets if pp == p], key=lambda h: digest_order(seed, h))
             for p in PARTITIONS}
    chosen = []
    while len(chosen) < limit:
        for p in PARTITIONS:
            for h in list(sites[p]):
                chosen.append(buckets[(p, h)].pop())
                if not buckets[(p, h)]:
                    sites[p].remove(h)
                if len(chosen) == limit:
                    return sorted(chosen, key=lambda s: s.stay_id)
                break
            # Rotate so a large hospital cannot monopolise the smoke cohort.
            if sites[p]:
                sites[p].append(sites[p].pop(0))
    return sorted(chosen, key=lambda s: s.stay_id)


def primary_icd(value: str) -> str:
    # eICU's historical icd9code column can contain "ICD-9, ICD-10" pairs.
    s = clean(value).split(",")[0].strip().upper()
    if re.fullmatch(r"\d{3}(?:\.\d{1,2})?|E\d{3}(?:\.\d)?|V\d{2}(?:\.\d{1,2})?", s):
        return "9:" + s.replace(".", "")
    if re.fullmatch(r"[A-Z]\d{2}(?:\.[A-Z0-9]{1,4})?", s):
        return "10:" + s.replace(".", "")
    return ""


def semantic_text(kind: str, row: dict) -> tuple[str, str]:
    """Keep context needed to interpret structured values, without outcome fields."""
    if kind == "diagnosis":
        text = clean(row["diagnosisstring"]).replace("|", " / ")
        code = primary_icd(row["icd9code"])
        return text, code or ("D:" + text if text else "")
    if kind == "admissionDx":
        path = clean(row["admitdxpath"])
        if "|All Diagnosis|" not in path and "|Admission Diagnosis|" not in path:
            return "", ""
        text = clean(row["admitdxname"]) or clean(row["admitdxtext"])
        return text, "A:" + text if text else ""
    if kind == "pastHistory":
        val = clean(row["pasthistoryvaluetext"]) or clean(row["pasthistoryvalue"])
        if val.casefold() in DROP_VALUES:
            return "", ""
        path = clean(row["pasthistorypath"]).split("/Organ Systems/")[-1]
        text = path.replace("/", " / ")
        if val.casefold() not in text.casefold():
            text += " = " + val
        return text, "H:" + text
    if kind == "treatment":
        return clean(row["treatmentstring"]).replace("|", " / "), ""
    if kind == "medication":
        name = clean(row["drugname"])
        return (f"order: {name}; route: {clean(row['routeadmin'])}" if name else ""), ""
    if kind == "carePlanGeneral":
        group, val = clean(row["cplgroup"]), clean(row["cplitemvalue"])
        return (f"{group}: {val}" if group in CARE_GROUPS and val else ""), ""
    if kind == "physicalExam":
        path = clean(row["physicalexampath"])
        if any(x in path for x in ("Vital Sign and Physiological Data", "Weight and I&O", "Obtain Options")):
            return "", ""
        path = path.removeprefix("notes/Progress Notes/Physical Exam/Physical Exam/")
        val = clean(row["physicalexamtext"]) or clean(row["physicalexamvalue"])
        if not val or val.casefold() in DROP_VALUES or val.casefold() in {"scored", "performed - structured"}:
            return "", ""
        return path.replace("/", " / ") + " = " + val, ""
    if kind == "allergy":
        val = clean(row["allergyname"]) or clean(row["drugname"])
        return ("allergy: " + val if val else ""), ""
    if kind == "note":
        path = clean(row["notepath"])
        if not any(x in path for x in ("Social History", "Family History", "Allergies", "Pre-Admission Medications", "Surgery")):
            return "", ""
        if any(x in path for x in ("View and Save", "Skip Screen", "View Options", "Include Rx", "Source of Patient")):
            return "", ""
        val = clean(row["notevalue"]) or clean(row["notetext"])
        if val.casefold() in DROP_VALUES:
            return "", ""
        return " / ".join(path.split("/")[-3:]) + " = " + val, ""
    raise ValueError(f"Unexpected text source {kind}")


def unit_key(unit: str) -> str:
    return re.sub(r"\s+", "", clean(unit).casefold().replace("μ", "u").replace("µ", "u"))


def lab_value(idx: int, value, system: str, interface: str):
    """Use standardized system units, falling back only to a recognized interface.

    Unknown/incompatible units are rejected, never guessed from value range.
    eICU's system units already standardize this panel, so no speculative unit
    conversions are made. pH is dimensionless and commonly has no system unit.
    """
    try:
        val = float(value)
    except (ValueError, TypeError):
        return None, "nonnumeric"
    if not math.isfinite(val):
        return None, "nonfinite"
    name, _, canonical, lo, hi = LAB_PANEL[idx]
    u = unit_key(system) or unit_key(interface)
    accepted = {
        "mg/dL": {"mg/dl", "mg/dl."},
        "g/dL": {"g/dl", "gm/dl"},
        "mmol/L": {"mmol/l", "meq/l", "mmol", "meq"},
        "K/mcL": {"k/mcl", "k/ul", "10^3/ul", "x10^3/ul", "10*3/ul", "thou/ul", "k/cumm", "1000/ul"},
        "dimensionless": {"", "units", "unit", "unit(s)", "ph", "[ph]", "phunits", "none", "dimensionless"},
    }
    if name == "anion_gap" and not u:
        # It is a derived mmol/L difference; raw eICU routinely omits its units.
        u = "mmol/l"
    if u not in accepted[canonical]:
        return None, "unknown_or_incompatible_unit"
    if not lo <= val <= hi:
        return None, "outside_plausibility_bounds"
    return val, None


def stage_events(root: Path, db: sqlite3.Connection, stays: list[Stay], chunksize: int, counts: Counter):
    unit_map = {}
    for s in stays:
        for uid, start, _ in s.units:
            if start < max(s.indexes):
                unit_map[uid] = (s.stay_id, start, max(s.indexes))
    db.execute("CREATE TABLE events (stay INTEGER, available INTEGER, clinical INTEGER, unit INTEGER, "
               "row_id INTEGER, kind TEXT, text TEXT, code TEXT, lab_idx INTEGER, value REAL, "
               "PRIMARY KEY (kind, row_id)) WITHOUT ROWID")
    insert = "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)"
    sources = list(TEXT_TABLES.items()) + [("lab", ("labid", "labresultoffset", "labresultrevisedoffset",
                 ("labname", "labresult", "labmeasurenamesystem", "labmeasurenameinterface")))]
    for table, (row_col, clinical_col, entry_col, text_cols) in sources:
        cols = list(dict.fromkeys(["patientunitstayid", row_col, clinical_col] + ([entry_col] if entry_col else []) + list(text_cols)))
        LOG.info("Scanning %s (selected cohort: %d stays)", table, len(stays))
        for chunk in pd.read_csv(csv_path(root, table), usecols=cols, chunksize=chunksize,
                                 dtype=str, keep_default_na=False):
            counts[f"{table}.rows_scanned"] += len(chunk)
            uids = pd.to_numeric(chunk.patientunitstayid, errors="coerce")
            chunk = chunk.loc[uids.isin(unit_map)].copy()
            if chunk.empty:
                continue
            chunk["patientunitstayid"] = uids.loc[chunk.index].astype(np.int64)
            payload = []
            for values in chunk.itertuples(index=False, name=None):
                row = dict(zip(chunk.columns, values))
                uid = int(row["patientunitstayid"])
                sid, unit_start, last_index = unit_map[uid]
                clinical, entered, rid = integer(row[clinical_col]), integer(row[entry_col]) if entry_col else None, integer(row[row_col])
                if clinical is None or (entry_col and entered is None) or rid is None or rid <= 0:
                    counts[f"{table}.dropped_missing_clock_or_id"] += 1
                    continue
                clinical += unit_start
                entered = entered + unit_start if entered is not None else clinical
                available = max(clinical, entered, unit_start)
                # No timestamp rounding; later-unit imports cannot appear before
                # that unit existed. Future events need not be staged at all.
                if available >= last_index:
                    counts[f"{table}.dropped_not_available_before_last_index"] += 1
                    continue
                if table == "lab":
                    idx = LAB_ALIASES.get(clean(row["labname"]).casefold())
                    if idx is None:
                        counts["lab.dropped_outside_panel"] += 1
                        continue
                    val, reason = lab_value(idx, row["labresult"], row["labmeasurenamesystem"], row["labmeasurenameinterface"])
                    if reason:
                        counts[f"lab.dropped_{reason}"] += 1
                        counts[f"lab.{LAB_NAMES[idx]}.dropped_{reason}"] += 1
                        if reason == "unknown_or_incompatible_unit":
                            counts[f"lab.rejected_unit.{LAB_NAMES[idx]}.{unit_key(row['labmeasurenamesystem']) or unit_key(row['labmeasurenameinterface'])}"] += 1
                        continue
                    text, code = "", ""
                else:
                    text, code = semantic_text(table, row)
                    if not text and not code:
                        counts[f"{table}.dropped_nonsemantic_item"] += 1
                        continue
                    idx, val = -1, 0.
                counts[f"{table}.staged"] += 1
                if entered > clinical:
                    counts[f"{table}.staged_delayed_entry"] += 1
                payload.append((sid, available, clinical, uid, rid, table, text, code, idx, val))
            if payload:
                db.executemany(insert, payload)
                db.commit()
        LOG.info("%s: scanned=%d staged=%d", table, counts[f"{table}.rows_scanned"], counts[f"{table}.staged"])
    LOG.info("Indexing staged events by hospital stay")
    db.execute("CREATE INDEX events_stay_time ON events(stay, available, clinical, unit, row_id)")
    db.commit()


def severe_labs(labs: list[dict]) -> bool:
    thresholds = {"lactate": lambda v: v >= 4., "ph": lambda v: v < 7.2 or v > 7.6,
                  "potassium": lambda v: v < 2.5 or v >= 6.,
                  "sodium": lambda v: v < 120. or v > 160.,
                  "hemoglobin": lambda v: v < 7., "platelet_count": lambda v: v < 50.,
                  "creatinine": lambda v: v >= 4., "total_bilirubin": lambda v: v >= 5.,
                  "glucose": lambda v: v < 40. or v >= 600.}
    return any(item["name"] in thresholds and thresholds[item["name"]](item["value"]) for item in labs)


def mentioned(regex: re.Pattern, events: list[Event]) -> bool:
    for e in events:
        # These are documentation heuristics, not adjudicated diagnoses. Avoid
        # obvious clause-level negation; retain explicit treatment/diagnosis paths.
        for clause in re.split(r" / |;| = |: ", e.text):
            if not NEGATED_RE.search(clause.strip()) and regex.search(clause):
                return True
    return False


def note_for_window(events: list[Event], start: int, end: int, protocol: Protocol):
    eligible = [e for e in events if e.text and (e.kind in {"pastHistory", "diagnosis", "admissionDx"}
                 or e.available >= end - protocol.text_context_hours * 60)]
    # New events precede contextual ones; source priority then newest first.
    # Deduplication never consults future events or final discharge state.
    eligible.sort(key=lambda e: (e.available < start, KIND_PRIORITY[e.kind], -e.available,
                                 -e.clinical, e.text, e.unit, e.row_id))
    used, lines, emitted, remaining = set(), [], [], protocol.note_chars
    for e in eligible:
        key = (e.kind, e.text)
        if key in used:
            continue
        used.add(key)
        tag = "new" if e.available >= start else "previously documented"
        line = f"[{e.kind}; {tag}] {e.text}"
        need = len(line) + (1 if lines else 0)
        if need > remaining:
            continue  # a long early item must not suppress later shorter items
        lines.append(line)
        emitted.append(e)
        remaining -= need
    return "\n".join(lines), emitted


def make_sample(stay: Stay, index: int, all_events: list[Event], protocol: Protocol):
    require(index in stay.indexes, "Prediction index is not eligible")
    require(index < stay.end and (stay.unit_death is None or index < stay.unit_death), "Sample is not alive/in hospital at index")
    events = sorted((e for e in all_events if e.available < index),
                    key=lambda e: (e.available, e.clinical, e.unit, e.row_id, e.kind))
    width = protocol.window_hours * 60
    # Hospital admission is a real origin, not a fabricated history timestamp.
    n = min(protocol.max_visits, math.ceil(index / width))
    starts = [max(0, index - (n - i) * width) for i in range(n)]
    visits, known, codes, position = [], [], {}, 0
    acute_kinds = {"diagnosis", "admissionDx", "treatment", "carePlanGeneral", "physicalExam", "medication"}
    baseline = [e for e in events if e.kind in acute_kinds and
                starts[0] - protocol.text_context_hours * 60 <= e.available < starts[0]]
    previous_acute_support = (mentioned(ACUTE_RE, baseline), mentioned(SUPPORT_RE, baseline))
    for i, start in enumerate(starts):
        end = index - (n - i - 1) * width
        fresh = []
        while position < len(events) and events[position].available < end:
            e = events[position]
            known.append(e)
            if e.available >= start:
                fresh.append(e)
            if e.code and e.code not in codes:
                codes[e.code] = e
            position += 1
        candidates = {}
        for e in fresh:
            if e.lab_idx < 0:
                continue
            old = candidates.get(e.lab_idx)
            if old is None or (e.clinical, e.available, e.unit, e.row_id) > (old.clinical, old.available, old.unit, old.row_id):
                candidates[e.lab_idx] = e
        labs = [{"name": LAB_NAMES[j], "value": e.value, "unit": LAB_PANEL[j][2], **e.provenance()}
                for j, e in sorted(candidates.items())]
        text_known = [e for e in known if e.lab_idx < 0]
        note, emitted = note_for_window(text_known, start, end, protocol)
        # Rules use all pre-window-end documented semantics, not the arbitrary
        # note character budget. Acute/support rules have the same 24h context.
        recent = [e for e in text_known if e.kind in acute_kinds and
                  e.available >= end - protocol.text_context_hours * 60]
        history = [e for e in text_known if e.kind in {"pastHistory", "diagnosis", "admissionDx"}]
        acute, support = mentioned(ACUTE_RE, recent), mentioned(SUPPORT_RE, recent)
        features = (acute, mentioned(CHRONIC_RE, history), mentioned(LIMIT_RE, recent),
                    support, severe_labs(labs), (acute and not previous_acute_support[0]) or
                    (support and not previous_acute_support[1]))
        # Preserve clocks of rule inputs as well as text/code/lab inputs, so the
        # verifier checks availability even when note truncation hides a concept.
        rule_inputs = {(e.kind, e.row_id): e for e in recent + history + (baseline if i == 0 else [])}
        visit = {"visit_id": f"{stay.stay_id}:{start}:{end}", "admit_time": stamp(end),
                 "discharge_time": stamp(end), "window_kind": "window",
                 "window_start_time": stamp(start), "window_end_time": stamp(end),
                 "window_start_offset_min": start, "window_end_offset_min": end,
                 "demographics": {"age": stay.age, "sex": stay.sex, "race": stay.race},
                 "diagnoses_icd": [{"code": c, **codes[c].provenance()} for c in sorted(codes)],
                 "labs": labs, "clinical_notes": note,
                 "text_provenance": [e.provenance() for e in emitted],
                 "rule_input_max_available_offset_min": max((e.available for e in rule_inputs.values()), default=None),
                 "target_like_features": dict(zip(SLOTS, map(int, features)))}
        visits.append(visit)
        previous_acute_support = (acute, support)
    labels = {k: int(stay.death is not None and index < stay.death <= index + h * 60)
              for k, h in zip(protocol.label_keys, protocol.horizons)}
    last = visits[-1]["target_like_features"]
    history_at_index = [e for e in events if e.kind in {"pastHistory", "diagnosis", "admissionDx"}]
    hours = (index - stay.first_icu) // 60
    record = {"patient_id": stay.patient_id, "subject_id": stay.patient_id,
              "sample_id": f"{stay.person}_{stay.stay_id}_{hours}h",
              "hospital_id": stay.hospital_id, "hospital_stay_id": stay.stay_id,
              "index_visit_id": stay.stay_id, "index_hours": hours,
              "index_time": stamp(index), "index_offset_min": index,
              "source_unit_admission_offsets_min": {str(uid): a for uid, a, _ in stay.units if a < index},
              "index_visit": {"visit_id": stay.stay_id, "admit_time": stamp(index)},
              "history_length": len(visits), "input_visits": visits,
              "labels": labels, "label_masks": dict.fromkeys(protocol.label_keys, 1),
              "hard_negative_tags": {
                  "prior_target_event": False,
                  "prior_related_event": bool(last[SLOTS[1]]),
                  "target_ruleout_language": False,
                  "target_symptom_or_lab_signal": bool(last[SLOTS[0]] or last[SLOTS[4]]),
                  "high_chronic_risk_burden": bool(last[SLOTS[1]]),
                  "cardiovascular_burden": mentioned(CV_RE, history_at_index),
                  "renal_burden": mentioned(RENAL_RE, history_at_index),
                  "hard_negative_candidate": bool(last[SLOTS[2]] or (last[SLOTS[0]] and last[SLOTS[4]])),
              },
              # Metadata only: NEVER placed in input_visits or a pseudo-note.
              "outcome_metadata": {"hospital_discharge_offset_min": stay.end,
                  "hospital_discharge_status": "Expired" if stay.death is not None else "Alive",
                  "death_proxy_offset_min": stay.death, "death_proxy_source": stay.death_source,
                  "earliest_expired_icu_offset_min": stay.unit_death,
                  "in_icu_at_index": any(a <= index < b for _, a, b in stay.units)}}
    check_sample(record, protocol)
    return record


def check_sample(record: dict, protocol: Protocol):
    index, visits = record["index_offset_min"], record["input_visits"]
    require(0 < len(visits) <= protocol.max_visits, "Invalid visit count")
    require(len(visits) == record["history_length"], "history_length mismatch")
    require(visits[-1]["admit_time"] == record["index_time"], "Newest visit is not anchored at index")
    previous_end = None
    for v in visits:
        a, b = v["window_start_offset_min"], v["window_end_offset_min"]
        require(a < b <= index and (previous_end is None or a == previous_end), "Invalid/noncontiguous visit windows")
        require(v["admit_time"] == stamp(b), "Visit timestamp must equal window end")
        require(set(v["target_like_features"]) == set(SLOTS), "Missing explicit HACED rule slots")
        require(all(x in (0, 1) for x in v["target_like_features"].values()), "Invalid rule feature")
        require(len(v["clinical_notes"]) <= protocol.note_chars, "Note exceeds character budget")
        lab_names = [x["name"] for x in v["labs"]]
        require(len(lab_names) == len(set(lab_names)), "Duplicate lab channel in a window")
        for item in v["diagnoses_icd"] + v["labs"] + v["text_provenance"]:
            require(item["clinical_offset_min"] <= item["available_offset_min"] < b,
                    "Feature was not available strictly before its window end")
            source_admit = record["source_unit_admission_offsets_min"].get(str(item["unit_stay_id"]))
            require(source_admit is not None and source_admit <= item["available_offset_min"],
                    "Feature was imported from an ICU stay that had not started")
        for item in v["labs"]:
            require(item["name"] in LAB_NAMES and math.isfinite(item["value"]), "Invalid numeric lab")
            require(a <= item["available_offset_min"], "Lab carried forward outside its availability window")
        rule_time = v["rule_input_max_available_offset_min"]
        require(rule_time is None or rule_time < b, "Rule features use future information")
        previous_end = b
    require(set(record["labels"]) == set(protocol.label_keys), "Wrong label shape")
    require(set(record["label_masks"]) == set(protocol.label_keys), "Wrong mask shape")
    ys = [record["labels"][k] for k in protocol.label_keys]
    require(all(y in (0, 1) for y in ys) and ys == sorted(ys), "Nonmonotone/invalid mortality horizons")
    require(all(record["label_masks"][k] == 1 for k in protocol.label_keys), "Known in-hospital endpoints must be observed")
    outcome = record["outcome_metadata"]
    require(index < outcome["hospital_discharge_offset_min"], "Index at/after hospital discharge")
    unit_death = outcome["earliest_expired_icu_offset_min"]
    require(unit_death is None or index < unit_death, "Prediction after known ICU death")
    death = outcome["death_proxy_offset_min"]
    expected = [int(death is not None and index < death <= index + h * 60) for h in protocol.horizons]
    require(ys == expected, "Labels disagree with endpoint and horizon boundaries")


def write_json(path: Path, payload):
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def loader_smoke(records: list[dict], vocab: dict[str, int], protocol: Protocol):
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.haced.benchmark import HACEDDataset, load_haced_bundle
    from src.haced.cv import iter_grouped_cv_splits
    labels = np.asarray([[r["labels"][k] for k in protocol.label_keys] for r in records], dtype=np.float32)
    masks = np.ones_like(labels)
    # Exercise JSONL/vocabulary parsing and lazy-record access as well as tensor
    # construction. This is a temporary in-memory config, not a repo config file.
    with tempfile.TemporaryDirectory(prefix="eicu-bundle-") as tmp:
        tmp = Path(tmp)
        with (tmp / "patients_multihorizon.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(tmp / "icd_vocab.json", vocab)
        bundle = load_haced_bundle({"data": {"patients_jsonl": str(tmp / "patients_multihorizon.jsonl"),
                    "label_keys": protocol.label_keys, "lab_names": LAB_NAMES,
                    "max_visits": protocol.max_visits, "max_icd_codes": 0}})
        require(len(bundle.records) == len(records) and np.array_equal(bundle.y_raw, labels), "HACED JSONL loader changed labels or dropped records")
        require(np.array_equal(bundle.y_masks, masks), "HACED JSONL loader changed masks")
        require(list(bundle.icd_codes) == list(vocab), "HACED vocabulary order mismatch")
        records = [bundle.records[i] for i in range(len(records))]
    ds = HACEDDataset(records=records, labels=labels, meta_idx=np.arange(len(records)),
                      icd_codes=list(vocab), include_icd_other_bucket=True, lab_names=LAB_NAMES,
                      rationale_map={}, max_visits=protocol.max_visits, use_rationale=False,
                      label_masks=masks, normalize_labs=False, use_notes=True, note_mode="visit",
                      note_char_per_visit=protocol.note_chars, time_unit="hours", horizon_days=list(protocol.horizons))
    shapes = {}
    for i in range(len(ds)):
        item = ds[i]
        for name, value in item.items():
            if hasattr(value, "shape"):
                require(np.isfinite(value.numpy()).all(), f"Nonfinite HACED tensor {name}")
                shapes[name] = list(value.shape)
        require(tuple(item["targets"].shape) == (len(protocol.horizons),), "HACED target shape mismatch")
        require(tuple(item["lab_seq"].shape) == (protocol.max_visits, len(LAB_NAMES)), "HACED lab shape mismatch")
        require(tuple(item["icd_seq"].shape) == (protocol.max_visits, len(vocab) + 1), "HACED vocabulary shape mismatch")
        require(tuple(item["target_like_features"].shape) == (protocol.max_visits, len(SLOTS)), "HACED rule shape mismatch")
        require(tuple(item["demo"].shape) == (8,), "HACED demographics shape mismatch")
        require(np.array_equal(item["targets"].numpy(), labels[i]), "HACED target values changed")
        require(np.array_equal(item["target_masks"].numpy(), masks[i]), "HACED label masks changed")
        nv = len(records[i]["input_visits"])
        require(float(item["time_intervals"][nv - 1, 0]) == 0., "Latest HACED visit recency is not zero")
        for j, v in enumerate(records[i]["input_visits"]):
            require(float(item["time_intervals"][j, 0]) ==
                    (records[i]["index_offset_min"] - v["window_end_offset_min"]) / 60., "HACED visit recency mismatch")
            require(np.array_equal(item["target_like_features"][j].numpy(),
                                   np.asarray([v["target_like_features"][name] for name in SLOTS])), "HACED rule values changed")
            require(int(item["lab_mask"][j].sum()) == len(v["labs"]), "HACED lab missingness mask mismatch")
            for lab in v["labs"]:
                col = LAB_NAMES.index(lab["name"])
                require(np.isclose(float(item["lab_seq"][j, col]), lab["value"]), "HACED numeric lab value mismatch")
        if nv > 1:
            gaps = item["elapsed_time"][1:nv, 0].numpy()
            require(np.allclose(gaps, protocol.window_hours), "HACED has lost hour-scale gaps")
    # Check fixed split resolution through the actual implementation too.
    with tempfile.TemporaryDirectory(prefix="eicu-loader-") as tmp:
        split_path = Path(tmp) / "split.json"
        partition_ids = {p: sorted({r["patient_id"] for r in records if r["partition"] == p}) for p in PARTITIONS}
        write_json(split_path, partition_ids)
        fold = next(iter_grouped_cv_splits(labels, np.asarray([r["patient_id"] for r in records]),
                    n_folds=1, val_ratio=.1, random_state=42, strategy="fixed_split",
                    split_path=str(split_path), masks=masks))
        require(len(fold.train_idx) + len(fold.val_idx) + len(fold.test_idx) == len(records), "HACED fixed split lost samples")
    return shapes


def build(root: Path, output: Path, protocol: Protocol, *, seed: int = 42,
          fractions=(.7, .1, .2), max_stays: int = 0, chunksize: int = 250_000,
          max_vocab: int = 4096, verify: bool = False):
    output = output.resolve()
    require(not output.exists(), f"Output already exists: {output}. Choose a NEW directory; this builder does not overwrite data.")
    required_sources = {t: csv_path(root, t) for t in ["patient", *TEXT_TABLES, "lab"]}
    stays, counts = read_cohort(root, protocol)
    sites = assign_hospitals(stays, seed, fractions)
    stays = smoke_subset(stays, sites, max_stays, seed)
    active_sites = {s.hospital_id: sites[s.hospital_id] for s in stays}
    counts["selected_stays"] = len(stays)
    counts["selected_people"] = len({s.person for s in stays})
    LOG.info("Selected %d stays, %d people, %d hospitals%s", len(stays), counts["selected_people"],
             len(active_sites), " (SMOKE SUBSET ONLY)" if max_stays else "")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.building-", dir=output.parent) as temp:
        temp = Path(temp)
        db = sqlite3.connect(temp / "features.sqlite")
        try:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-65536")
            stage_events(root, db, stays, chunksize, counts)
            emitted_ids, patients, samples = set(), {p: set() for p in PARTITIONS}, {p: [] for p in PARTITIONS}
            vocab_counts, label_counts, quality = Counter(), defaultdict(Counter), Counter()
            representatives = {p: [] for p in PARTITIONS}
            people_partitions = {}
            with (temp / "patients_multihorizon.jsonl").open("w", encoding="utf-8") as f:
                for number, stay in enumerate(stays, 1):
                    partition = sites[stay.hospital_id]
                    require(stay.patient_id not in people_partitions or people_partitions[stay.patient_id] == partition,
                            "Person crosses hospital partitions")
                    people_partitions[stay.patient_id] = partition
                    rows = db.execute("SELECT available,clinical,unit,row_id,kind,text,code,lab_idx,value "
                                      "FROM events WHERE stay=? ORDER BY available,clinical,unit,row_id", (stay.stay_id,))
                    events = [Event(*row) for row in rows]
                    for t in stay.indexes:
                        record = make_sample(stay, t, events, protocol)
                        record["partition"] = partition
                        record["subset_split"] = partition
                        require(record["sample_id"] not in emitted_ids, "Duplicate sample id")
                        emitted_ids.add(record["sample_id"])
                        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                        patients[partition].add(stay.patient_id)
                        samples[partition].append(record["sample_id"])
                        if partition == "train":
                            vocab_counts.update({x["code"] for v in record["input_visits"] for x in v["diagnoses_icd"]})
                        for group in ("overall", partition, f"index_{record['index_hours']}h", f"hospital_{stay.hospital_id}"):
                            label_counts[group]["samples"] += 1
                            for key, value in record["labels"].items():
                                label_counts[group][key] += value
                        quality["samples"] += 1
                        quality["samples_outside_icu"] += int(not record["outcome_metadata"]["in_icu_at_index"])
                        quality["samples_without_any_lab"] += int(not any(v["labs"] for v in record["input_visits"]))
                        quality["samples_without_any_note"] += int(not any(v["clinical_notes"] for v in record["input_visits"]))
                        quality["samples_without_last_window_lab"] += int(not record["input_visits"][-1]["labs"])
                        for v in record["input_visits"]:
                            quality["windows"] += 1
                            quality["windows_without_lab"] += int(not v["labs"])
                            for x in v["labs"]:
                                quality[f"lab_windows_observed.{x['name']}"] += 1
                        if len(representatives[partition]) < 12:
                            representatives[partition].append(record)
                    if number % 5000 == 0:
                        LOG.info("Emitted %d/%d stays (%d samples)", number, len(stays), quality["samples"])
        finally:
            db.close()
        (temp / "features.sqlite").unlink()
        require(all(patients[p] for p in PARTITIONS), "An output partition is empty")
        for i, p in enumerate(PARTITIONS):
            for q in PARTITIONS[i + 1:]:
                require(not patients[p] & patients[q], "Patient overlap in output split")
        vocabulary = {c: i for i, (c, _) in enumerate(sorted(vocab_counts.items(), key=lambda x: (-x[1], x[0]))[:max_vocab])}
        split = {p: sorted(patients[p]) for p in PARTITIONS}
        split.update({"strategy": "hospital_disjoint_and_patient_disjoint", "seed": seed,
                      "hospitals": {p: sorted(h for h, pp in active_sites.items() if pp == p) for p in PARTITIONS},
                      "patients": {p: sorted(patients[p]) for p in PARTITIONS}, "samples": samples})
        for name in ("split.json", "split_hospital.json"):
            write_json(temp / name, split)
        write_json(temp / "icd_vocab.json", vocabulary)
        write_json(temp / "patient_id_map.json", {s.person: s.patient_id for s in stays})
        write_json(temp / "label_stats.json", {g: {"samples": c["samples"], "horizons": {
                   k: {"positive": c[k], "negative": c["samples"] - c[k], "observed": c["samples"],
                       "prevalence": c[k] / c["samples"]} for k in protocol.label_keys}} for g, c in label_counts.items()})
        loader_shapes = loader_smoke([r for p in PARTITIONS for r in representatives[p]], vocabulary, protocol) if verify else None
        manifest = {
            "schema_version": SCHEMA, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "raw_dataset": "eICU-CRD 2.0", "raw_dir": str(root.resolve()),
            "source_files": {t: {"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                             for t, p in required_sources.items()},
            "protocol": {**vars(protocol), "label_keys": protocol.label_keys,
                         "endpoint": "death in this hospital admission; Alive discharge is a known negative",
                         "risk_set": "alive and still in hospital at each exact landmark after first ICU admission",
                         "labels_interval": "(index, index + horizon]", "feature_interval": "[window_start, window_end)",
                         "availability": "max(clinical_offset, entry/revision_offset, owning ICU admission) on hospital clock",
                         "death_time_limitation": "discharge offsets are recorded endpoint proxies, not verified exact death times",
                         "timestamp_anchor": str(ANCHOR), "timestamp_anchor_has_calendar_meaning": False,
                         "visit_timestamp_means": "window END; latest visit equals exact index",
                         "cross_admission_history": "excluded; eICU cannot order all hospital stays chronologically",
                         "history_and_diagnosis_state": "previously documented; not asserted currently active",
                         "drug_features": "order events only; no inference of administration or active treatment",
                         "text": "structured eICU concepts serialized as pseudo-notes; not narrative notes",
                         "missing_values": "unimputed; masks inferred by HACED from missing lab channels"},
            "split_policy": {"seed": seed, "target_stay_fractions": dict(zip(PARTITIONS, fractions)),
                             "assignment_inputs": "eligible stay counts and hospital IDs only; no labels",
                             "cross_hospital_patients": "excluded using ALL raw patient rows before outcome/cohort filtering",
                             "assigned_hospitals_before_smoke_subset": {str(h): p for h, p in sorted(sites.items())},
                             "realized_samples": {p: len(samples[p]) for p in PARTITIONS},
                             "realized_people": {p: len(patients[p]) for p in PARTITIONS}},
            "vocabulary": {"fit_partition": "train", "counts": "at most once per code per emitted training sample",
                           "max_size": max_vocab, "actual_size": len(vocabulary), "test_only_codes": "HACED OTHER bucket"},
            "lab_panel": [{"name": n, "raw_aliases": a, "unit": u, "plausibility_bounds": [lo, hi]} for n, a, u, lo, hi in LAB_PANEL],
            "lab_aggregation": "within availability window: latest clinical measurement, then latest revision and stable row-ID tie-break",
            "target_like_feature_mapping": dict(zip(SLOTS, SLOT_MEANINGS)),
            "required_loader_settings": {"time_unit": "hours", "visit_time_key": "admit_time", "max_visits": protocol.max_visits,
                                         "lab_names": LAB_NAMES, "label_keys": protocol.label_keys, "split_strategy": "fixed_split"},
            "excluded_input_sources": ["untimed patient.apacheadmissiondx", "apachePatientResult", "discharge status/location/weight",
                                       "activeupondischarge", "drugordercancelled", "drugstopoffset", "microLab organism results"],
            "cohort_and_source_counts": dict(sorted(counts.items())), "feature_coverage": dict(sorted(quality.items())),
            "validation": {"every_sample_checked": True, "patient_overlap": 0, "hospital_overlap": 0,
                           "nonfinite_output_values": 0, "out_of_time_feature_provenance": 0,
                           "haced_cpu_loader_shapes": loader_shapes},
            "smoke_subset_only": bool(max_stays), "max_stays": max_stays,
            "references": ["https://eicu.mit.edu/eicutables/" + t.lower() + "/" for t in required_sources]
                          + ["https://arxiv.org/abs/1910.00964"],
        }
        write_json(temp / "dataset_manifest.json", manifest)
        # No partial final dataset survives failed validation. Refuse replacement
        # again at publication in case another process created the destination.
        require(not output.exists(), f"Output was created by another process: {output}")
        temp.rename(output)
    LOG.info("Built %d samples into %s", quality["samples"], output)
    LOG.info("Partitions: %s", {p: len(samples[p]) for p in PARTITIONS})
    return manifest


def parse_ints(value: str):
    result = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    require(bool(result) and result == tuple(sorted(set(result))) and min(result) > 0,
            "Hours must be positive, unique, ascending comma-separated integers")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eicu-dir", type=Path, default=Path("data/raw/physionet.org/files/eicu-crd/2.0"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/eicu_mortality_external_hospital"))
    parser.add_argument("--index-hours", type=parse_ints, default=(24, 48, 96))
    parser.add_argument("--horizons-hours", type=parse_ints, default=(6, 12, 24, 48, 72))
    parser.add_argument("--window-hours", type=int, default=4)
    parser.add_argument("--max-visits", type=int, default=50)
    parser.add_argument("--note-char-limit", type=int, default=2000)
    parser.add_argument("--text-context-hours", type=int, default=24)
    parser.add_argument("--min-age", type=int, default=18, help="Adult cohort by default; >89 is encoded as 90")
    parser.add_argument("--cohort-scope", choices=("hospital", "icu"), default="hospital",
                        help="hospital preserves original risk set; icu additionally requires ICU presence at index")
    parser.add_argument("--death-time-source", choices=("hospital_discharge", "earliest_recorded_death"), default="hospital_discharge")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-fractions", default="0.7,0.1,0.2", help="Target stay proportions train,val,test; sites remain whole")
    parser.add_argument("--max-stays", type=int, default=0, help="0=full cohort; positive=outcome-blind smoke subset ONLY")
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--max-icd-vocab", type=int, default=4096)
    parser.add_argument("--verify", action="store_true", help="Also smoke-test the existing HACED CPU dataset loader, without training")
    parser.add_argument("--self-test", action="store_true", help="Run embedded edge-case tests without reading raw data")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BuilderTests))
        return 0 if result.wasSuccessful() else 1
    fractions = tuple(float(x) for x in args.split_fractions.split(","))
    require(len(fractions) == 3 and all(math.isfinite(f) and f > 0 for f in fractions) and math.isclose(sum(fractions), 1., abs_tol=1e-9),
            "--split-fractions needs three positive numbers summing to one")
    for name in ("window_hours", "max_visits", "note_char_limit", "text_context_hours", "chunksize", "max_icd_vocab"):
        require(getattr(args, name) > 0, f"--{name.replace('_', '-')} must be positive")
    require(0 <= args.min_age <= 120 and args.max_stays >= 0, "Invalid --min-age or --max-stays")
    protocol = Protocol(args.index_hours, args.horizons_hours, args.window_hours, args.max_visits,
                        args.note_char_limit, args.text_context_hours, args.min_age, args.cohort_scope, args.death_time_source)
    build(args.eicu_dir, args.output_dir, protocol, seed=args.seed, fractions=fractions,
          max_stays=args.max_stays, chunksize=args.chunksize, max_vocab=args.max_icd_vocab, verify=args.verify)
    return 0


class BuilderTests(unittest.TestCase):
    """Regression tests live here deliberately: no extra repository files."""

    def setUp(self):
        self.protocol = Protocol()
        self.stay = Stay(11, "person", 1, 10, 17, 12017, None, None, None, 60, "F", "WHITE",
                         ((101, 17, 12017),), (1457, 2897, 5777))

    def ev(self, t, kind="diagnosis", text="sepsis", code="9:99591", *, clinical=None, row_id=1, lab_idx=-1, value=0.):
        return Event(t, t if clinical is None else clinical, 101, row_id, kind, text, code, lab_idx, value)

    def test_exact_landmark_and_cutoff(self):
        before, at, after = self.ev(1456), self.ev(1457, row_id=2, code="AT"), self.ev(1458, row_id=3, code="FUTURE")
        r = make_sample(self.stay, 1457, [before, at, after], self.protocol)
        self.assertEqual(r["index_time"], stamp(1457))
        self.assertEqual(r["input_visits"][-1]["admit_time"], stamp(1457))
        self.assertEqual({x["code"] for x in r["input_visits"][-1]["diagnoses_icd"]}, {"9:99591"})

    def test_delayed_revision_is_not_backdated(self):
        lab = self.ev(1460, "lab", "", "", clinical=1300, lab_idx=0, value=2.)
        early = make_sample(self.stay, 1457, [lab], self.protocol)
        later = make_sample(self.stay, 2897, [lab], self.protocol)
        self.assertFalse(any(v["labs"] for v in early["input_visits"]))
        found = [(v, x) for v in later["input_visits"] for x in v["labs"]]
        self.assertEqual(len(found), 1)
        self.assertGreater(found[0][0]["window_end_offset_min"], 1460)

    def test_alive_discharge_before_horizon_is_known_negative(self):
        from dataclasses import replace
        s = replace(self.stay, end=1500)
        r = make_sample(s, 1457, [], self.protocol)
        self.assertEqual(list(r["labels"].values()), [0] * 5)
        self.assertEqual(list(r["label_masks"].values()), [1] * 5)

    def test_death_horizon_right_boundary(self):
        from dataclasses import replace
        s = replace(self.stay, death=1457 + 12 * 60, death_source="hospitaldischargeoffset", end=1457 + 12 * 60)
        r = make_sample(s, 1457, [], self.protocol)
        self.assertEqual(list(r["labels"].values()), [0, 1, 1, 1, 1])

    def test_already_dead_sample_rejected(self):
        from dataclasses import replace
        with self.assertRaises(ValueError):
            make_sample(replace(self.stay, unit_death=1457), 1457, [], self.protocol)

    def test_future_prefix_invariance(self):
        events = [self.ev(100), self.ev(1500, row_id=2, text="comfort care", code="future"),
                  self.ev(2800, "medication", "order: norepinephrine", "", row_id=3)]
        full = make_sample(self.stay, 1457, events, self.protocol)
        cut = make_sample(self.stay, 1457, events[:1], self.protocol)
        self.assertEqual(full, cut)

    def test_note_budget_does_not_stop_after_long_item(self):
        from dataclasses import replace
        p = replace(self.protocol, note_chars=100)
        text, emitted = note_for_window([self.ev(100, text="x" * 200), self.ev(101, "medication", "aspirin", "", row_id=2)], 0, 240, p)
        self.assertIn("aspirin", text)
        self.assertEqual(len(emitted), 1)

    def test_latest_clinical_lab_wins_not_late_old_draw(self):
        events = [self.ev(1400, "lab", "", "", clinical=1390, lab_idx=0, value=1.),
                  self.ev(1450, "lab", "", "", clinical=1200, row_id=2, lab_idx=0, value=9.)]
        r = make_sample(self.stay, 1457, events, self.protocol)
        self.assertEqual(r["input_visits"][-1]["labs"][0]["value"], 1.)

    def test_no_fake_chronic_timestamp(self):
        e = self.ev(1000, "pastHistory", "renal failure", "H:renal failure")
        r = make_sample(self.stay, 1457, [e], self.protocol)
        prior = [v for v in r["input_visits"] if v["window_end_offset_min"] <= 1000]
        self.assertTrue(all(not v["diagnoses_icd"] for v in prior))
        self.assertTrue(all(v["window_start_offset_min"] >= 0 for v in r["input_visits"]))

    def test_truncation_does_not_create_false_innovation(self):
        from dataclasses import replace
        p = replace(self.protocol, max_visits=1)
        r = make_sample(self.stay, 1457, [self.ev(1100)], p)
        self.assertEqual(r["input_visits"][0]["target_like_features"][SLOTS[0]], 1)
        self.assertEqual(r["input_visits"][0]["target_like_features"][SLOTS[5]], 0)

    def test_history_and_family_history_are_not_acute(self):
        events = [self.ev(1400, "pastHistory", "history of cardiac arrest", "H:cardiac arrest"),
                  self.ev(1401, "note", "Family History = father had cardiac arrest", "", row_id=2)]
        r = make_sample(self.stay, 1457, events, self.protocol)
        self.assertEqual(r["input_visits"][-1]["target_like_features"][SLOTS[0]], 0)

    def test_units_and_nonfinite_labs(self):
        self.assertEqual(lab_value(0, 2., "mg/dL", "wrong"), (2., None))
        self.assertIsNone(lab_value(0, 200., "umol/L", "")[0])
        self.assertIsNone(lab_value(0, float("nan"), "mg/dL", "")[0])
        self.assertIsNone(lab_value(0, 999., "mg/dL", "")[0])
        self.assertEqual(lab_value(14, 7.3, "", "Units"), (7.3, None))

    def test_icd_primary_system(self):
        self.assertEqual(primary_icd("428.0, I50.9"), "9:4280")
        self.assertEqual(primary_icd("E11.9"), "10:E119")
        self.assertEqual(primary_icd("E878.8"), "9:E8788")
        self.assertEqual(primary_icd("V58.69"), "9:V5869")

    def test_hospital_assignment_ignores_outcomes(self):
        from dataclasses import replace
        stays = [replace(self.stay, stay_id=i, patient_id=i, person=str(i), hospital_id=i % 7) for i in range(50)]
        changed = [replace(s, death=s.end) for s in stays]
        a = assign_hospitals(stays, 42, (.7, .1, .2))
        self.assertEqual(a, assign_hospitals(changed, 42, (.7, .1, .2)))
        self.assertEqual(set(a.values()), set(PARTITIONS))

    def test_smoke_subset_keeps_partitions(self):
        from dataclasses import replace
        stays = [replace(self.stay, stay_id=i, patient_id=i, person=str(i), hospital_id=i % 7) for i in range(50)]
        a = assign_hospitals(stays, 42, (.7, .1, .2))
        subset = smoke_subset(stays, a, 9, 42)
        self.assertEqual(len(subset), 9)
        self.assertEqual({a[s.hospital_id] for s in subset}, set(PARTITIONS))

    @staticmethod
    def fixture(root: Path):
        """Raw-shaped fixture covering transfers, delayed entries and exclusions."""
        rows = []
        for site in range(10, 16):
            for j in range(4):
                uid = site * 100 + j
                rows.append(dict(patientunitstayid=uid, patienthealthsystemstayid=uid,
                    uniquepid=f"p{uid}", hospitalid=site, hospitaladmitoffset=-17,
                    hospitaldischargeoffset=12000, hospitaldischargestatus="Alive",
                    unitdischargeoffset=10000, unitdischargestatus="Alive", age=60,
                    gender="Female", ethnicity="Caucasian"))
        rows[0]["unitdischargeoffset"] = 1800
        # Same hospital stay, later ICU. Negative historical offsets in this
        # later unit must not make its imported data visible before admission.
        later = dict(rows[0], patientunitstayid=99901, hospitaladmitoffset=-1817,
                     hospitaldischargeoffset=10200, unitdischargeoffset=8200)
        rows.append(later)
        # These two people are seen at different raw hospitals and must be
        # removed even if a row fails the mortality cohort selection.
        rows.extend([dict(rows[1], patientunitstayid=99902, patienthealthsystemstayid=99902,
                          hospitalid=11, hospitaldischargestatus=""),
                     dict(rows[2], patientunitstayid=99903, patienthealthsystemstayid=99903, hospitalid=12)])
        rows[3].update(hospitaldischargestatus="Expired", hospitaldischargeoffset=1800,
                       unitdischargeoffset=1700)  # death at exact 6h right boundary
        rows[4].update(hospitaldischargeoffset=1500, unitdischargeoffset=1490)  # early Alive discharge
        rows[5].update(hospitaldischargestatus="Expired", unitdischargestatus="Expired",
                       unitdischargeoffset=1200)  # dead before the first landmark
        rows[6].update(hospitaldischargestatus="Alive", unitdischargestatus="Expired")  # conflict
        rows[7].update(hospitaldischargeoffset=1000, unitdischargeoffset=1100)  # impossible clock
        rows[8].update(age="")
        rows[9].update(age=17)
        pd.DataFrame(rows, columns=PATIENT_COLS).to_csv(root / "patient.csv", index=False)
        for table, (rid, clinical, entry, text_cols) in TEXT_TABLES.items():
            cols = list(dict.fromkeys(["patientunitstayid", rid, clinical] + ([entry] if entry else []) + list(text_cols)))
            items = []
            if table == "diagnosis":
                for row in rows[:24]:
                    # Unique tokens in each site test train-only vocabulary.
                    items.append(dict(patientunitstayid=row["patientunitstayid"], diagnosisid=row["patientunitstayid"],
                                      diagnosisoffset=100, diagnosisstring=f"site_{row['hospitalid']}_unique_condition", icd9code=""))
                items.append(dict(patientunitstayid=99901, diagnosisid=99901,
                                  diagnosisoffset=-1800, diagnosisstring="later_unit_import", icd9code=""))
            elif table == "pastHistory":
                items.append(dict(patientunitstayid=1000, pasthistoryid=1, pasthistoryoffset=100,
                    pasthistoryenteredoffset=1500, pasthistorypath="notes/Organ Systems/Renal/renal failure",
                    pasthistoryvalue="renal failure", pasthistoryvaluetext="renal failure"))
            elif table == "medication":
                items.append(dict(patientunitstayid=1000, medicationid=1, drugorderoffset=1500,
                    drugname="norepinephrine", routeadmin="IV", drugstartoffset=100, drugordercancelled="Yes"))
                cols += ["drugstartoffset", "drugordercancelled"]
            pd.DataFrame(items, columns=cols).to_csv(root / (table + ".csv"), index=False)
        cols = ["patientunitstayid", "labid", "labresultoffset", "labresultrevisedoffset", "labname",
                "labresult", "labmeasurenamesystem", "labmeasurenameinterface"]
        pd.DataFrame([
            dict(patientunitstayid=1000, labid=1, labresultoffset=1000, labresultrevisedoffset=1500,
                 labname="creatinine", labresult=2., labmeasurenamesystem="mg/dL", labmeasurenameinterface="mg/dL"),
            dict(patientunitstayid=99901, labid=2, labresultoffset=-1800, labresultrevisedoffset=-1800,
                 labname="potassium", labresult=6., labmeasurenamesystem="mmol/L", labmeasurenameinterface="mmol/L"),
        ], columns=cols).to_csv(root / "lab.csv", index=False)

    def test_raw_shaped_build_and_temporal_provenance(self):
        with tempfile.TemporaryDirectory(prefix="eicu-fixture-") as tmp:
            root = Path(tmp)
            self.fixture(root)
            stays, counts = read_cohort(root, self.protocol)
            self.assertNotIn("p1001", {s.person for s in stays})
            self.assertNotIn("p1002", {s.person for s in stays})
            self.assertEqual(counts["excluded_people_seen_at_multiple_hospitals"], 2)
            self.assertEqual(counts["excluded_stays_expired_icu_but_not_expired_hospital"], 1)
            self.assertEqual(counts["excluded_stays_unknown_age_or_below_min_age"], 2)
            output = root / "built"
            manifest = build(root, output, self.protocol, chunksize=3)
            records = [json.loads(x) for x in (output / "patients_multihorizon.jsonl").read_text().splitlines()]
            vocabulary = json.loads((output / "icd_vocab.json").read_text())
            split = json.loads((output / "split.json").read_text())
            with self.assertRaises(ValueError):
                build(root, output, self.protocol)
            a = next(r for r in records if r["hospital_stay_id"] == 1000 and r["index_hours"] == 24)
            b = next(r for r in records if r["hospital_stay_id"] == 1000 and r["index_hours"] == 48)
            self.assertFalse(any(v["labs"] for v in a["input_visits"]))
            self.assertNotIn("norepinephrine", json.dumps(a["input_visits"]))
            self.assertNotIn("later_unit_import", json.dumps(a["input_visits"]))
            self.assertNotIn("renal failure", json.dumps(a["input_visits"]))
            self.assertIn("norepinephrine", json.dumps(b["input_visits"]))
            self.assertIn("later_unit_import", json.dumps(b["input_visits"]))
            self.assertIn("renal failure", json.dumps(b["input_visits"]))
            self.assertEqual(len([x for v in b["input_visits"] for x in v["labs"]]), 2)
            positive = next(r for r in records if r["hospital_stay_id"] == 1003)
            self.assertEqual(list(positive["labels"].values()), [1] * 5)
            for p in PARTITIONS:
                for q in PARTITIONS:
                    if p != q:
                        self.assertFalse(set(split[p]) & set(split[q]))
                        self.assertFalse(set(split["hospitals"][p]) & set(split["hospitals"][q]))
            train_codes = {x["code"] for r in records if r["partition"] == "train" for v in r["input_visits"] for x in v["diagnoses_icd"]}
            self.assertEqual(set(vocabulary), train_codes)
            held_codes = {x["code"] for r in records if r["partition"] != "train" for v in r["input_visits"] for x in v["diagnoses_icd"]}
            self.assertTrue(held_codes - set(vocabulary))
            self.assertEqual(manifest["feature_coverage"]["samples"], len(records))
            self.assertFalse(any(x.name.startswith("features.sqlite") for x in output.iterdir()))

    def test_build_failure_leaves_no_partial_output(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(prefix="eicu-failure-") as tmp:
            root = Path(tmp)
            self.fixture(root)
            with patch(__name__ + ".stage_events", side_effect=RuntimeError("injected staging failure")):
                with self.assertRaises(RuntimeError):
                    build(root, root / "built", self.protocol)
            self.assertFalse((root / "built").exists())
            self.assertFalse(list(root.glob(".built.building-*")))

    def test_future_discharge_flags_and_medication_state_are_ignored(self):
        with tempfile.TemporaryDirectory(prefix="eicu-final-state-") as tmp:
            root = Path(tmp)
            self.fixture(root)
            stays, _ = read_cohort(root, self.protocol)
            s = next(s for s in stays if s.stay_id == 1000)
            def staged_sample():
                with sqlite3.connect(":memory:") as db:
                    stage_events(root, db, [s], 100, Counter())
                    rows = db.execute("SELECT available,clinical,unit,row_id,kind,text,code,lab_idx,value FROM events")
                    return make_sample(s, 2897, [Event(*r) for r in rows], self.protocol)
            before = staged_sample()
            meds = pd.read_csv(root / "medication.csv", keep_default_na=False)
            meds["drugordercancelled"], meds["drugstartoffset"], meds["drugstopoffset"] = "No", -9999, 999999
            meds.to_csv(root / "medication.csv", index=False)
            for table in ("diagnosis", "treatment", "carePlanGeneral"):
                df = pd.read_csv(root / (table + ".csv"), keep_default_na=False)
                df["activeupondischarge"] = "True"
                df.to_csv(root / (table + ".csv"), index=False)
            self.assertEqual(before, staged_sample())

    def test_cohort_scope_and_death_time_policies(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory(prefix="eicu-policies-") as tmp:
            root = Path(tmp)
            self.fixture(root)
            frame = pd.read_csv(root / "patient.csv", dtype=str, keep_default_na=False)
            row = frame.index[frame.patientunitstayid == "1202"][0]
            frame.loc[row, "hospitaldischargestatus"] = "Expired"
            frame.loc[row, "unitdischargestatus"] = "Expired"
            frame.loc[row, "unitdischargeoffset"] = "1900"
            frame.to_csv(root / "patient.csv", index=False)
            hospital, _ = read_cohort(root, self.protocol)
            earliest, _ = read_cohort(root, replace(self.protocol, death_time_source="earliest_recorded_death"))
            x = next(s for s in hospital if s.stay_id == 1202)
            y = next(s for s in earliest if s.stay_id == 1202)
            self.assertEqual(x.death, 12017)
            self.assertEqual(y.death, 1917)
            self.assertEqual(x.indexes, (1457,))  # known unit death excludes later predictions
            icu, _ = read_cohort(root, replace(self.protocol, cohort_scope="icu"))
            self.assertTrue(all(any(a <= t < b for _, a, b in s.units) for s in icu for t in s.indexes))


if __name__ == "__main__":
    raise SystemExit(main())
