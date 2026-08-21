#!/usr/bin/env python3
"""Build HACED-compatible datasets from eICU-CRD v2.0.

eICU has no cross-admission clock (only ``hospitaldischargeyear``), so the
MIMIC-IV design -- a sequence of hospital admissions spanning years, scored at
7/30/90/180/365 days -- cannot be reproduced.  What eICU does have is a
minute-resolution intra-stay timeline across 208 hospitals.  This builder
re-instantiates the same HACED sample contract one time scale down:

    "visit"   := a fixed-width time window of the hospital stay
    horizons  := hours after the prediction index (default 6/12/24/48/72)
    chronic   := burden accumulated along the stay + pre-admission history
    acute     := innovation relative to the patient's own preceding baseline

Two tasks are produced, both with labels that need no diagnosis coding:

    mortality  in-hospital death; label and event time come from
               ``patient.hospitaldischargestatus`` / ``hospitaldischargeoffset``
               (100% coverage, no documentation bias).
    aki        KDIGO creatinine-defined acute kidney injury onset; a direct
               cross-database counterpart of the MIMIC-IV AKI task.

Windows are laid out *backwards* from the index so the most recent window always
ends exactly at the index -- nothing at or after the index can enter a sample.

Output per task mirrors ``tools/build_haced_dataset.py``::

    patients_multihorizon.jsonl   split.json          split_hospital.json
    icd_vocab.json                label_stats.json    leakage_audit.json
    dataset_manifest.json         cohort_manifest.md  hard_negative_tags.csv
    patient_id_map.json           haced_eicu_<task>.suggested.yaml

NOTE ON TIME UNITS: records carry real hour-scale timestamps.  ``HACEDDataset``
currently derives its Δt features with ``Timestamp.days`` (benchmark.py:655,662),
which truncates every hour-scale gap to 0.  Training on this data therefore
requires a ``data.time_unit: hours`` branch there.  ``--verify`` reports this.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "eicu_haced_v1"
LOGGER = logging.getLogger("build_eicu_haced")

# Arbitrary but fixed wall-clock anchor.  eICU is de-identified to offsets only;
# every emitted timestamp is ANCHOR + (minutes on the hospital clock), so
# differences between visits are exact and absolute values are meaningless.
TIME_ANCHOR = pd.Timestamp("2100-01-01 00:00:00")

TASKS = ("mortality", "aki")
DEFAULT_HORIZONS_HOURS = (6, 12, 24, 48, 72)
DEFAULT_INDEX_HOURS = (24, 48, 96)

# HACED expects exactly six per-visit "target-like" features.  The slot *names*
# in src/haced/benchmark.py are stroke-flavoured; they are read positionally, so
# each task maps its own six semantics onto them.  The mapping is recorded in
# dataset_manifest.json rather than being implied by the field names.
TARGET_LIKE_SLOTS = (
    "target_icd_family",
    "prior_or_sequelae_icd",
    "traumatic_intracranial_hemorrhage",
    "note_target_mention",
    "note_ruleout_language",
    "focal_neuro_symptom",
)

# --------------------------------------------------------------------------- #
# Feature panels
# --------------------------------------------------------------------------- #

# (canonical name, eICU labname aliases, low, high).  Coverage measured on the
# full 200,859 ICU stays; every entry except lactate/pH clears 65%.
LAB_PANEL: tuple[tuple[str, tuple[str, ...], float, float], ...] = (
    ("creatinine", ("creatinine",), 0.1, 25.0),
    ("blood_urea_nitrogen", ("BUN",), 1.0, 250.0),
    ("sodium", ("sodium",), 90.0, 190.0),
    ("potassium", ("potassium",), 1.0, 12.0),
    ("chloride", ("chloride",), 50.0, 160.0),
    ("bicarbonate", ("bicarbonate", "HCO3"), 3.0, 60.0),
    ("anion_gap", ("anion gap",), -10.0, 60.0),
    ("glucose", ("glucose", "bedside glucose"), 10.0, 1500.0),
    ("white_blood_cells", ("WBC x 1000",), 0.1, 200.0),
    ("hemoglobin", ("Hgb",), 2.0, 25.0),
    ("platelet_count", ("platelets x 1000",), 1.0, 2000.0),
    ("albumin", ("albumin",), 0.5, 7.0),
    ("total_bilirubin", ("total bilirubin",), 0.05, 60.0),
    ("lactate", ("lactate",), 0.1, 30.0),
    ("ph", ("pH",), 6.5, 7.9),
)
LAB_NAMES: tuple[str, ...] = tuple(name for name, _, _, _ in LAB_PANEL)
LAB_ALIAS_TO_IDX: dict[str, int] = {
    alias: idx for idx, (_, aliases, _, _) in enumerate(LAB_PANEL) for alias in aliases
}
LAB_RANGE = np.array([[lo, hi] for _, _, lo, hi in LAB_PANEL], dtype=np.float64)
CREATININE_IDX = LAB_NAMES.index("creatinine")

# Optional vitals, folded into the same numeric slot as labs (the model takes
# ``num_lab_items`` dynamically, so this needs no code change).  "src" names the
# raw eICU column(s); coalesced pairs prefer the invasive arterial reading.
VITAL_PANEL: tuple[tuple[str, tuple[str, ...], str, float, float], ...] = (
    ("heart_rate", ("heartrate",), "mean", 20.0, 300.0),
    ("heart_rate_max", ("heartrate",), "max", 20.0, 300.0),
    ("resp_rate", ("respiration",), "mean", 3.0, 80.0),
    ("spo2", ("sao2",), "mean", 30.0, 100.0),
    ("spo2_min", ("sao2",), "min", 30.0, 100.0),
    ("map", ("systemicmean", "noninvasivemean"), "mean", 20.0, 200.0),
    ("map_min", ("systemicmean", "noninvasivemean"), "min", 20.0, 200.0),
    ("sbp", ("systemicsystolic", "noninvasivesystolic"), "mean", 30.0, 300.0),
    ("dbp", ("systemicdiastolic", "noninvasivediastolic"), "mean", 10.0, 200.0),
)
VITAL_NAMES: tuple[str, ...] = tuple(name for name, _, _, _, _ in VITAL_PANEL)
# Distinct physiological channels that must be pre-binned hourly.
VITAL_CHANNELS: tuple[tuple[str, tuple[str, ...], float, float], ...] = (
    ("heartrate", ("heartrate",), 20.0, 300.0),
    ("respiration", ("respiration",), 3.0, 80.0),
    ("sao2", ("sao2",), 30.0, 100.0),
    ("map", ("systemicmean", "noninvasivemean"), 20.0, 200.0),
    ("sbp", ("systemicsystolic", "noninvasivesystolic"), 30.0, 300.0),
    ("dbp", ("systemicdiastolic", "noninvasivediastolic"), 10.0, 200.0),
)
VITAL_CHANNEL_IDX = {name: i for i, (name, _, _, _) in enumerate(VITAL_CHANNELS)}
# (vital feature) -> (channel index, statistic)
VITAL_FEATURE_SPEC: tuple[tuple[int, str], ...] = (
    (VITAL_CHANNEL_IDX["heartrate"], "mean"),
    (VITAL_CHANNEL_IDX["heartrate"], "max"),
    (VITAL_CHANNEL_IDX["respiration"], "mean"),
    (VITAL_CHANNEL_IDX["sao2"], "mean"),
    (VITAL_CHANNEL_IDX["sao2"], "min"),
    (VITAL_CHANNEL_IDX["map"], "mean"),
    (VITAL_CHANNEL_IDX["map"], "min"),
    (VITAL_CHANNEL_IDX["sbp"], "mean"),
    (VITAL_CHANNEL_IDX["dbp"], "mean"),
)

RACE_MAP = {
    "Caucasian": "WHITE",
    "African American": "BLACK",
    "Asian": "ASIAN",
    "Hispanic": "HISPANIC",
    "Native American": "OTHER",
    "Other/Unknown": "OTHER",
}

# Text streams serialised into the per-window pseudo-note, in emission order.
# eICU has no narrative notes (``note.notetext`` averages 11 characters), so the
# note branch is fed a serialisation of the semantic text eICU *does* carry.
TEXT_KINDS = ("dx", "tx", "med", "exam", "micro", "care", "note")

PHYSICAL_EXAM_DROP = ("Vital Sign and Physiological Data", "Weight and I&O")
PHYSICAL_EXAM_PREFIX = "notes/Progress Notes/Physical Exam/Physical Exam/"
NOTE_PATH_DROP = (
    "View and Save",
    "Skip Screen Options",
    "View Options",
    "Source of Patient Information",
    "Include Rx",
)
NOTE_PATH_KEEP = (
    "Social History",
    "Family History",
    "Allergies",
    "Pre-Admission Medications",
    "Surgery",
)
CAREPLAN_KEEP_GROUPS = frozenset(
    {
        "Care Limitation",
        "Ventilation",
        "Airway",
        "Sedation",
        "Analgesia",
        "Volume Status",
        "Acuity",
        "Prognosis",
        "Infectious Disease",
        "Ordered Protocols",
    }
)
PASTHISTORY_DROP_VALUES = frozenset(
    {"Performed", "Not Performed", "Not Obtainable", "Unable to Obtain", "Unknown"}
)
ADMISSIONDX_KEEP = ("All Diagnosis", "Admission Diagnosis")

# --------------------------------------------------------------------------- #
# Keyword rules for target-like features and hard-negative tags
# --------------------------------------------------------------------------- #


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(parts), re.IGNORECASE)


RE_ACUTE_LIFE_THREAT = _rx(
    r"cardiac arrest", r"cardiopulmonary arrest", r"\bshock\b", r"respiratory failure",
    r"\bsepsis\b", r"septic", r"cardiogenic", r"anoxic", r"\bcode blue\b",
)
RE_ENDSTAGE_BURDEN = _rx(
    r"metasta", r"malignan", r"\bcancer\b", r"leukemia", r"lymphoma", r"cirrhosis",
    r"end-?stage", r"\besrd\b", r"congestive heart failure", r"\bchf\b", r"\bcopd\b",
    r"dementia", r"immunosuppress", r"hepatic failure", r"\baids\b",
)
RE_ORGAN_SUPPORT = _rx(
    r"vasopressor", r"inotrop", r"mechanical ventilation", r"non-?invasive ventilation",
    r"intubat", r"dialysis", r"\bcrrt\b", r"transfusion", r"\becmo\b",
)
RE_CARE_LIMITATION = _rx(
    r"do not resuscitate", r"\bno cpr\b", r"no intubation", r"comfort measures",
    r"no vasopressors", r"no augmentation of care", r"advance directives",
    r"no blood products", r"no cardioversion",
)
RE_RENAL_TARGET = _rx(
    r"acute renal failure", r"acute kidney", r"\batn\b", r"acute tubular necrosis",
    r"renal failure", r"oliguri", r"anuri",
)
RE_CHRONIC_KIDNEY = _rx(
    r"chronic kidney", r"\bckd\b", r"renal insufficiency", r"creatinine 2-3",
    r"creatinine > 3", r"nephropathy", r"nephrectomy",
)
RE_RRT = _rx(r"dialysis", r"\bcrrt\b", r"hemofiltration", r"ultrafiltration", r"\bcvvh")
RE_NEPHROTOXIN = _rx(
    r"vancomycin", r"gentamicin", r"tobramycin", r"amikacin", r"colistin",
    r"amphotericin", r"acyclovir", r"cisplatin", r"contrast", r"\bnsaid",
    r"ibuprofen", r"ketorolac", r"naproxen", r"lisinopril", r"enalapril", r"captopril",
    r"losartan", r"valsartan", r"furosemide", r"\blasix\b", r"bumetanide",
)
RE_HEMODYNAMIC_INSULT = _rx(
    r"\bshock\b", r"hypotension", r"\bsepsis\b", r"septic", r"vasopressor",
    r"hemorrhage", r"\bbleeding\b", r"hypovolem",
)
RE_CARDIOVASCULAR_BURDEN = _rx(
    r"hypertension", r"coronary", r"myocardial infarction", r"\bMI - ",
    r"atrial fibrillation", r"congestive heart failure", r"\bchf\b", r"cardiomyopathy",
    r"peripheral vascular", r"\bstroke\b",
)
RE_ESRD_EXCLUSION = _rx(
    r"end-?stage renal", r"\besrd\b", r"renal failure - on dialysis",
    r"dialysis - on", r"chronic renal failure.*dialysis", r"on hemodialysis",
    r"peritoneal dialysis", r"renal transplant",
)

# Per-task lab-derangement rules: (lab name, comparison, threshold).
SEVERE_LAB_RULES: tuple[tuple[str, str, float], ...] = (
    ("lactate", ">=", 4.0),
    ("ph", "<=", 7.25),
    ("platelet_count", "<=", 50.0),
    ("total_bilirubin", ">=", 4.0),
    ("creatinine", ">=", 3.0),
)
RENAL_LAB_RULES: tuple[tuple[str, str, float], ...] = (
    ("blood_urea_nitrogen", ">=", 40.0),
    ("potassium", ">=", 5.5),
    ("bicarbonate", "<=", 18.0),
    ("creatinine", ">=", 1.5),
)

TARGET_LIKE_SEMANTICS = {
    "mortality": (
        "acute_life_threatening_condition",
        "endstage_chronic_burden",
        "care_limitation_documented",
        "organ_support_active",
        "severe_lab_derangement",
        "new_deterioration_marker",
    ),
    "aki": (
        "renal_dx_family",
        "chronic_kidney_burden",
        "rrt_documented",
        "nephrotoxic_exposure",
        "renal_lab_signal",
        "hemodynamic_insult",
    ),
}

# Composite hard-negative rule. Measured on the v1 build (lift = prevalence
# inside the flagged group over cohort prevalence, both at 72h, denominators
# restricted to records OBSERVED at that horizon):
#
#   rule                                   flagged   mortality   aki
#   ruleout | symptom | prior_target       56/39%      1.43x    1.22x
#   ruleout | symptom                      32/38%      2.03x    1.23x
#   >=2 of the three                       20/10%      2.48x    1.41x
#   ruleout | (symptom & prior_target)     23/10%      2.48x    1.42x   <- chosen
#
# The paper's L_rank needs negatives that are clinically *confusable* with
# positives, so contrast matters more than coverage: a rule covering half the
# cohort at 1.2x is barely different from sampling negatives at random. The
# binding constraint is the positive count per minibatch, not the negative pool.
# On AKI the ceiling is lower because the renal lab rule keys off creatinine
# level, which cannot separate chronic elevation from an acute rise.
def _is_hard_negative(tags: dict[str, bool]) -> bool:
    return bool(
        tags["target_ruleout_language"]
        or (tags["target_symptom_or_lab_signal"] and tags["prior_target_event"])
    )


HARD_NEGATIVE_TAGS = (
    "prior_target_event",
    "prior_related_event",
    "target_ruleout_language",
    "target_symptom_or_lab_signal",
    "high_chronic_risk_burden",
    "cardiovascular_burden",
    "renal_burden",
    "hard_negative_candidate",
)

# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #


def parse_int_list(text: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in str(text).replace(" ", "").split(",") if part)
    if not values:
        raise argparse.ArgumentTypeError(f"expected a comma-separated int list, got {text!r}")
    return values


def timestamp_for(minutes: float) -> str:
    """Hospital-clock minutes -> ISO timestamp on the fixed anchor."""
    return (TIME_ANCHOR + pd.Timedelta(minutes=float(minutes))).strftime("%Y-%m-%d %H:%M:%S")


def stable_patient_ids(unique_pids: list[str]) -> dict[str, int]:
    """``uniquepid`` is a string ("002-34851"); the loader groups on int ids."""
    return {pid: idx for idx, pid in enumerate(sorted(unique_pids), start=1)}


def parse_age(value: object) -> float:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return 0.0
    if text.startswith(">"):
        return 90.0
    try:
        return float(text)
    except ValueError:
        return 0.0


ICD9_SHAPE = re.compile(r"^(\d{2,3}|[VE]\d{2,3})")


def primary_icd_code(raw: object) -> list[str]:
    """Normalise ``diagnosis.icd9code`` to a single stable code token.

    The field lists a row's codes comma-separated with eICU's primary coding
    first ("414.00, I25.10"); 165 of the 1,208 distinct strings are ICD-10 only.
    Only the first token is kept -- taking both would put the ICD-9 and ICD-10
    spelling of one diagnosis into the vocabulary as separate features.

    The version prefix follows the MIMIC builder's ``9:5723`` convention.  ICD-9
    V- and E-codes (``V15.82``, ``E980.1``) share a leading letter with ICD-10,
    so shape alone cannot separate them; eICU covers 2014-2015, when ICD-9 was
    still mandatory, and the prefix is only an identifier namespace, so a
    misfiled code still yields a stable, unique feature slot.
    """
    if not isinstance(raw, str) or not raw.strip():
        return []
    token = raw.split(",")[0].strip()
    if not token:
        return []
    prefix = "9:" if ICD9_SHAPE.match(token) else "10:"
    return [prefix + token.replace(".", "")]


def diagnosis_level3(text: object) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    return "|".join(text.split("|")[:3])


def read_filtered(
    path: Path,
    usecols: list[str],
    keep_units: pd.Index,
    chunksize: int,
    transform=None,
) -> pd.DataFrame:
    """Chunked read of a large eICU table, restricted to the cohort's ICU stays."""
    frames: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        chunk = chunk[chunk["patientunitstayid"].isin(keep_units)]
        if chunk.empty:
            continue
        if transform is not None:
            chunk = transform(chunk)
            if chunk is None or chunk.empty:
                continue
        frames.append(chunk)
    if not frames:
        return pd.DataFrame(columns=usecols)
    return pd.concat(frames, ignore_index=True)


class GroupedEvents:
    """Row-sorted event table with O(1) per-stay slicing.

    Keeping a sorted numpy view plus group boundaries avoids both a giant
    dict-of-lists and a per-stay DataFrame filter during record assembly.
    """

    def __init__(self, frame: pd.DataFrame, columns: list[str]):
        if frame.empty:
            self.bounds: dict[int, tuple[int, int]] = {}
            self.cols = {name: np.empty(0) for name in columns}
            self.t = np.empty(0, dtype=np.int64)
            return
        frame = frame.sort_values(["hosp_id", "t"], kind="mergesort").reset_index(drop=True)
        keys = frame["hosp_id"].to_numpy(dtype=np.int64)
        uniq, start = np.unique(keys, return_index=True)
        end = np.append(start[1:], len(keys))
        self.bounds = {int(k): (int(s), int(e)) for k, s, e in zip(uniq, start, end)}
        self.t = frame["t"].to_numpy(dtype=np.int64)
        self.cols = {name: frame[name].to_numpy() for name in columns}

    def span(self, hosp_id: int) -> tuple[int, int]:
        return self.bounds.get(int(hosp_id), (0, 0))


# --------------------------------------------------------------------------- #
# Stage 1 -- cohort
# --------------------------------------------------------------------------- #


@dataclass
class Cohort:
    stays: pd.DataFrame          # one row per hospital stay (the index ICU stay)
    unit_meta: pd.DataFrame      # patientunitstayid -> hosp_id, hadm_t0
    patient_ids: dict[str, int]


def build_cohort(eicu_dir: Path, index_hours: tuple[int, ...], max_stays: int | None) -> Cohort:
    LOGGER.info("Reading patient.csv.gz ...")
    patient = pd.read_csv(eicu_dir / "patient.csv.gz", low_memory=False)

    # Every eICU offset is relative to *its own* ICU stay's unit admit.  Shifting
    # by -hospitaladmitoffset puts all ICU stays of one hospital stay on a single
    # hospital-admission clock, which is the sequence axis for this dataset.
    patient["hadm_t0"] = -patient["hospitaladmitoffset"]
    patient["hosp_disch_t"] = patient["hospitaldischargeoffset"] - patient["hospitaladmitoffset"]

    unit_meta = patient[["patientunitstayid", "patienthealthsystemstayid", "hadm_t0"]].copy()
    unit_meta = unit_meta.rename(columns={"patienthealthsystemstayid": "hosp_id"})
    unit_meta = unit_meta.dropna(subset=["patientunitstayid", "hosp_id", "hadm_t0"])
    unit_meta = unit_meta.astype({"patientunitstayid": np.int64, "hosp_id": np.int64, "hadm_t0": np.int64})
    unit_meta = unit_meta.set_index("patientunitstayid")

    # The index ICU stay is the earliest one on the hospital clock.
    valid = patient.dropna(subset=["patienthealthsystemstayid", "hadm_t0"])
    stays = valid.loc[valid.groupby("patienthealthsystemstayid")["hadm_t0"].idxmin()].copy()
    n_raw = len(stays)

    stays = stays[stays["hosp_disch_t"].notna() & (stays["hosp_disch_t"] > 0)]
    stays = stays[stays["hospitaldischargestatus"].isin(["Alive", "Expired"])]
    n_after_discharge = len(stays)

    stays = stays.rename(columns={"patienthealthsystemstayid": "hosp_id"})
    stays["hosp_id"] = stays["hosp_id"].astype(np.int64)
    stays["hadm_t0"] = stays["hadm_t0"].astype(np.int64)
    stays["hosp_disch_t"] = stays["hosp_disch_t"].astype(np.int64)
    stays["expired"] = (stays["hospitaldischargestatus"] == "Expired").astype(np.int8)
    stays["death_t"] = np.where(stays["expired"] == 1, stays["hosp_disch_t"], np.inf)

    # Index times are floored to a whole hour so that backward windows of an
    # integral number of hours align exactly with the hourly vitals pre-bins.
    hour_floor = np.floor(stays["hadm_t0"] / 60.0).astype(np.int64) * 60
    for hours in index_hours:
        stays[f"T0_{hours}"] = hour_floor + int(hours) * 60

    stays = stays.sort_values("hosp_id").reset_index(drop=True)
    if max_stays is not None and max_stays > 0 and len(stays) > max_stays:
        rng = np.random.default_rng(0)
        pick = np.sort(rng.choice(len(stays), size=max_stays, replace=False))
        stays = stays.iloc[pick].reset_index(drop=True)
        LOGGER.info("Cohort down-sampled to %d hospital stays (--max-stays)", len(stays))

    patient_ids = stable_patient_ids(sorted(stays["uniquepid"].astype(str).unique().tolist()))
    stays["patient_id"] = stays["uniquepid"].astype(str).map(patient_ids).astype(np.int64)

    unit_meta = unit_meta[unit_meta["hosp_id"].isin(pd.Index(stays["hosp_id"]))]

    LOGGER.info(
        "Cohort: %d hospital stays (from %d; %d after discharge-status filter) | "
        "%d patients | %d hospitals | %d ICU stays on the clock",
        len(stays), n_raw, n_after_discharge,
        stays["patient_id"].nunique(), stays["hospitalid"].nunique(), len(unit_meta),
    )
    return Cohort(stays=stays, unit_meta=unit_meta, patient_ids=patient_ids)


# --------------------------------------------------------------------------- #
# Stage 2 -- event loading (shared by both tasks)
# --------------------------------------------------------------------------- #


@dataclass
class EventStore:
    labs: GroupedEvents
    icd: GroupedEvents
    text: GroupedEvents
    text_vocab: np.ndarray
    vitals: GroupedEvents | None
    preadmission: dict[int, dict]


def _attach_clock(chunk: pd.DataFrame, unit_meta: pd.DataFrame, offset_col: str) -> pd.DataFrame:
    """Map ICU-stay offsets onto the shared hospital clock.

    Offsets before hospital admission are clamped to 0 rather than dropped:
    ``pastHistory`` and a slice of ``diagnosis`` carry large negative offsets,
    and that content is genuine pre-admission history.  Clamping only ever moves
    an event earlier, so it cannot create leakage past the index.
    """
    base = chunk["patientunitstayid"].map(unit_meta["hadm_t0"])
    out = chunk.copy()
    out["hosp_id"] = chunk["patientunitstayid"].map(unit_meta["hosp_id"])
    out["t"] = chunk[offset_col] + base
    out = out.dropna(subset=["hosp_id", "t"])
    if out.empty:
        return out
    out["hosp_id"] = out["hosp_id"].astype(np.int64)
    out["t"] = out["t"].clip(lower=0).astype(np.int64)
    return out.reset_index(drop=True)


def _cap_to_index(frame: pd.DataFrame, max_t: pd.Series) -> pd.DataFrame:
    """Drop everything after the last index a stay can contribute to."""
    if frame.empty:
        return frame
    limit = frame["hosp_id"].map(max_t)
    return frame[frame["t"] <= limit]


def load_labs(
    eicu_dir: Path, unit_meta: pd.DataFrame, max_t: pd.Series, chunksize: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (panel labs capped at the index, full creatinine series).

    The creatinine series is kept uncapped because AKI labels need post-index
    measurements; it is never turned into a model feature.
    """
    LOGGER.info("Reading lab.csv.gz (39M rows, chunked) ...")
    keep_units = unit_meta.index

    def transform(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk[chunk["labname"].isin(LAB_ALIAS_TO_IDX)]
        if chunk.empty:
            return chunk
        chunk = chunk.dropna(subset=["labresult"])
        if chunk.empty:
            return chunk
        chunk = _attach_clock(chunk, unit_meta, "labresultoffset")
        if chunk.empty:
            return chunk
        chunk["lab_idx"] = chunk["labname"].map(LAB_ALIAS_TO_IDX).astype(np.int8)
        value = chunk["labresult"].to_numpy(dtype=np.float64)
        lo = LAB_RANGE[chunk["lab_idx"].to_numpy(), 0]
        hi = LAB_RANGE[chunk["lab_idx"].to_numpy(), 1]
        chunk = chunk[(value >= lo) & (value <= hi)]
        if chunk.empty:
            return chunk
        chunk["value"] = chunk["labresult"].astype(np.float32)
        return chunk[["hosp_id", "t", "lab_idx", "value"]]

    labs = read_filtered(
        eicu_dir / "lab.csv.gz",
        ["patientunitstayid", "labresultoffset", "labname", "labresult"],
        keep_units,
        chunksize,
        transform,
    )
    if labs.empty:
        empty = pd.DataFrame(columns=["hosp_id", "t", "lab_idx", "value"])
        return empty, empty
    creatinine = labs[labs["lab_idx"] == CREATININE_IDX][["hosp_id", "t", "value"]].copy()
    labs = _cap_to_index(labs, max_t)
    LOGGER.info("  labs kept: %d rows | creatinine series: %d rows", len(labs), len(creatinine))
    return labs.reset_index(drop=True), creatinine.reset_index(drop=True)


def load_diagnoses(
    eicu_dir: Path, unit_meta: pd.DataFrame, max_t: pd.Series, chunksize: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (icd code events, diagnosis text events).

    ``diagnosisoffset`` is the *charting* time, not onset.  Nothing here defines
    a label; these rows are strictly time-gated inputs.
    """
    LOGGER.info("Reading diagnosis.csv.gz ...")

    def transform(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = _attach_clock(chunk, unit_meta, "diagnosisoffset")
        return chunk[["hosp_id", "t", "diagnosisstring", "icd9code"]] if not chunk.empty else chunk

    frame = read_filtered(
        eicu_dir / "diagnosis.csv.gz",
        ["patientunitstayid", "diagnosisoffset", "diagnosisstring", "icd9code"],
        unit_meta.index,
        chunksize,
        transform,
    )
    frame = _cap_to_index(frame, max_t)
    if frame.empty:
        empty_icd = pd.DataFrame(columns=["hosp_id", "t", "code"])
        empty_txt = pd.DataFrame(columns=["hosp_id", "t", "text"])
        return empty_icd, empty_txt

    codes: list[str] = []
    hosp: list[int] = []
    times: list[int] = []
    for h, t, dx, icd in zip(
        frame["hosp_id"].to_numpy(),
        frame["t"].to_numpy(),
        frame["diagnosisstring"].to_numpy(),
        frame["icd9code"].to_numpy(),
    ):
        tokens = primary_icd_code(icd)
        if not tokens:
            level3 = diagnosis_level3(dx)
            tokens = ["D:" + level3] if level3 else []
        for token in tokens:
            codes.append(token)
            hosp.append(int(h))
            times.append(int(t))
    icd_events = pd.DataFrame({"hosp_id": hosp, "t": times, "code": codes})

    text = frame[["hosp_id", "t"]].copy()
    text["text"] = frame["diagnosisstring"].fillna("").astype(str)
    text = text[text["text"] != ""]
    text["t"] = (text["t"] // 60) * 60
    text = text.drop_duplicates(subset=["hosp_id", "t", "text"])
    text["kind"] = "dx"
    LOGGER.info("  icd events: %d | dx text: %d", len(icd_events), len(text))
    return icd_events.reset_index(drop=True), text.reset_index(drop=True)


def _simple_text_source(
    eicu_dir: Path,
    filename: str,
    offset_col: str,
    text_col: str,
    kind: str,
    unit_meta: pd.DataFrame,
    max_t: pd.Series,
    chunksize: int,
    row_filter=None,
    text_builder=None,
    extra_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    path = eicu_dir / filename
    if not path.exists():
        LOGGER.warning("  missing %s -- skipping the %r text stream", filename, kind)
        return pd.DataFrame(columns=["hosp_id", "t", "text", "kind"])
    LOGGER.info("Reading %s (%s) ...", filename, kind)
    usecols = ["patientunitstayid", offset_col, text_col, *extra_cols]

    def transform(chunk: pd.DataFrame) -> pd.DataFrame:
        if row_filter is not None:
            chunk = row_filter(chunk)
            if chunk.empty:
                return chunk
        chunk = chunk.dropna(subset=[offset_col])
        if chunk.empty:
            return chunk
        chunk = _attach_clock(chunk, unit_meta, offset_col)
        if chunk.empty:
            return chunk
        text = text_builder(chunk) if text_builder is not None else chunk[text_col]
        out = chunk[["hosp_id", "t"]].copy()
        # astype(str) on a float column turns NaN into the literal "nan"; the
        # nullable string dtype keeps it missing so fillna can drop it. Composite
        # builders can also leave a dangling separator when one part was null.
        values = text.astype("string").fillna("").str.strip()
        values = values.str.replace(r"(?i)^(nan|none|null)$", "", regex=True)
        values = values.str.replace(r"\s*\|\s*(?i:nan|none|null)\s*$", "", regex=True)
        values = values.str.replace(r"\s*\|\s*$", "", regex=True)
        out["text"] = values
        return out[out["text"] != ""]

    frame = read_filtered(path, usecols, unit_meta.index, chunksize, transform)
    frame = _cap_to_index(frame, max_t)
    if frame.empty:
        return pd.DataFrame(columns=["hosp_id", "t", "text", "kind"])
    # Text events carry no useful sub-hour precision. Flooring to the hour and
    # de-duplicating here -- rather than after every source is concatenated --
    # is what keeps peak memory in the low GBs on the full cohort.
    frame["t"] = (frame["t"] // 60) * 60
    frame = frame.drop_duplicates(subset=["hosp_id", "t", "text"])
    frame["kind"] = kind
    LOGGER.info("  %s rows: %d (hourly, de-duplicated)", kind, len(frame))
    return frame.reset_index(drop=True)


def load_text_events(
    eicu_dir: Path, unit_meta: pd.DataFrame, max_t: pd.Series, chunksize: int
) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []

    frames.append(
        _simple_text_source(
            eicu_dir, "treatment.csv.gz", "treatmentoffset", "treatmentstring", "tx",
            unit_meta, max_t, chunksize,
        )
    )
    frames.append(
        _simple_text_source(
            eicu_dir, "medication.csv.gz", "drugstartoffset", "drugname", "med",
            unit_meta, max_t, chunksize,
            row_filter=lambda c: c[c["drugordercancelled"].fillna("No") != "Yes"],
            extra_cols=("drugordercancelled",),
        )
    )
    frames.append(
        _simple_text_source(
            eicu_dir, "physicalExam.csv.gz", "physicalexamoffset", "physicalexampath", "exam",
            unit_meta, max_t, chunksize,
            row_filter=lambda c: c[
                ~c["physicalexampath"].fillna("").str.contains("|".join(map(re.escape, PHYSICAL_EXAM_DROP)))
            ],
            text_builder=lambda c: c["physicalexampath"].astype(str).str.replace(
                PHYSICAL_EXAM_PREFIX, "", regex=False
            ),
        )
    )
    frames.append(
        _simple_text_source(
            eicu_dir, "microLab.csv.gz", "culturetakenoffset", "organism", "micro",
            unit_meta, max_t, chunksize,
            text_builder=lambda c: c["culturesite"].fillna("").astype(str)
            + " culture|"
            + c["organism"].fillna("").astype(str),
            extra_cols=("culturesite",),
        )
    )
    frames.append(
        _simple_text_source(
            eicu_dir, "carePlanGeneral.csv.gz", "cplitemoffset", "cplitemvalue", "care",
            unit_meta, max_t, chunksize,
            row_filter=lambda c: c[c["cplgroup"].isin(CAREPLAN_KEEP_GROUPS)],
            text_builder=lambda c: c["cplgroup"].astype(str) + "|" + c["cplitemvalue"].astype(str),
            extra_cols=("cplgroup",),
        )
    )
    frames.append(
        _simple_text_source(
            eicu_dir, "note.csv.gz", "noteoffset", "notevalue", "note",
            unit_meta, max_t, chunksize,
            row_filter=lambda c: c[
                c["notepath"].fillna("").str.contains("|".join(map(re.escape, NOTE_PATH_KEEP)))
                & ~c["notepath"].fillna("").str.contains("|".join(map(re.escape, NOTE_PATH_DROP)))
            ],
            text_builder=lambda c: c["notepath"].astype(str).str.split("/").str[-2:].str.join("|")
            + ": "
            + c["notevalue"].fillna("").astype(str),
            extra_cols=("notepath",),
        )
    )
    return [f for f in frames if not f.empty]


def load_preadmission(
    eicu_dir: Path, cohort: Cohort, unit_meta: pd.DataFrame, chunksize: int
) -> dict[int, dict]:
    """Pre-admission chronic snapshot: pastHistory + admissionDx + allergies.

    The block is built once per stay but reused by every prediction index, so it
    is gated at the *earliest* index rather than the latest: gating at the latest
    would let content charted at, say, 80h into the stay reach the 24h sample.
    ``apacheadmissiondx`` carries no offset and is known at ICU admission, so it
    is always in scope.
    """
    LOGGER.info("Reading pre-admission tables (pastHistory / admissionDx / allergy) ...")
    max_t = cohort.stays.set_index("hosp_id")["min_T0"]
    out: dict[int, dict] = {}

    def add(hosp_id: int, key: str, value: str) -> None:
        entry = out.setdefault(int(hosp_id), {"codes": [], "texts": []})
        entry[key].append(value)

    ph = _simple_text_source(
        eicu_dir, "pastHistory.csv.gz", "pasthistoryoffset", "pasthistoryvalue", "hx",
        unit_meta, max_t, chunksize,
        row_filter=lambda c: c[~c["pasthistoryvalue"].isin(PASTHISTORY_DROP_VALUES)],
    )
    for h, text in zip(ph.get("hosp_id", []), ph.get("text", [])):
        add(h, "codes", "H:" + str(text))
        add(h, "texts", "[hx] " + str(text))

    adx = _simple_text_source(
        eicu_dir, "admissionDx.csv.gz", "admitdxenteredoffset", "admitdxpath", "adx",
        unit_meta, max_t, chunksize,
        row_filter=lambda c: c[
            c["admitdxpath"].fillna("").str.contains("|".join(map(re.escape, ADMISSIONDX_KEEP)))
        ],
        text_builder=lambda c: c["admitdxpath"].astype(str).str.split("|").str[-1],
    )
    for h, text in zip(adx.get("hosp_id", []), adx.get("text", [])):
        add(h, "codes", "A:" + str(text))
        add(h, "texts", "[adx] " + str(text))

    allergy = _simple_text_source(
        eicu_dir, "allergy.csv.gz", "allergyoffset", "allergyname", "alg",
        unit_meta, max_t, chunksize,
    )
    for h, text in zip(allergy.get("hosp_id", []), allergy.get("text", [])):
        add(h, "texts", "[allergy] " + str(text))

    # apacheadmissiondx is known at ICU admission and carries no offset.
    for hosp_id, dx in zip(cohort.stays["hosp_id"], cohort.stays["apacheadmissiondx"]):
        if isinstance(dx, str) and dx.strip():
            add(hosp_id, "codes", "A:" + dx.strip())
            add(hosp_id, "texts", "[apache_admit_dx] " + dx.strip())

    for entry in out.values():
        entry["codes"] = sorted(set(entry["codes"]))
        entry["texts"] = list(dict.fromkeys(entry["texts"]))
    LOGGER.info("  pre-admission blocks: %d stays", len(out))
    return out


def load_vitals(
    eicu_dir: Path, unit_meta: pd.DataFrame, max_t: pd.Series, chunksize: int
) -> pd.DataFrame:
    """Hourly pre-bins of the vitals channels.

    Windows are whole hours anchored on the index, so hourly ``sum``/``count``/
    ``min``/``max`` recompose into window statistics exactly -- no median, which
    would not compose.
    """
    LOGGER.info("Reading vitalPeriodic + vitalAperiodic (146M rows, chunked) ...")
    frames: list[pd.DataFrame] = []

    def accumulate(chunk: pd.DataFrame, offset_col: str, mapping: dict[str, str]) -> None:
        chunk = _attach_clock(chunk, unit_meta, offset_col)
        if chunk.empty:
            return
        limit = chunk["hosp_id"].map(max_t)
        chunk = chunk[chunk["t"] <= limit]
        if chunk.empty:
            return
        chunk["hour"] = (chunk["t"] // 60).astype(np.int64)
        agg: dict[str, list[str]] = {}
        for channel, sources, lo, hi in VITAL_CHANNELS:
            cols = [mapping[s] for s in sources if s in mapping]
            if not cols:
                continue
            series = chunk[cols[0]]
            for extra in cols[1:]:
                series = series.combine_first(chunk[extra])
            series = series.where((series >= lo) & (series <= hi))
            chunk[channel] = series.astype(np.float32)
            agg[channel] = ["sum", "count", "min", "max"]
        if not agg:
            return
        grouped = chunk.groupby(["hosp_id", "hour"], sort=False).agg(agg)
        grouped.columns = [f"{a}__{b}" for a, b in grouped.columns]
        frames.append(grouped.reset_index())

    periodic_cols = ["heartrate", "respiration", "sao2", "systemicmean", "systemicsystolic", "systemicdiastolic"]
    for chunk in pd.read_csv(
        eicu_dir / "vitalPeriodic.csv.gz",
        usecols=["patientunitstayid", "observationoffset", *periodic_cols],
        chunksize=chunksize,
        low_memory=False,
    ):
        chunk = chunk[chunk["patientunitstayid"].isin(unit_meta.index)]
        if chunk.empty:
            continue
        accumulate(chunk, "observationoffset", {c: c for c in periodic_cols})

    aperiodic_cols = ["noninvasivemean", "noninvasivesystolic", "noninvasivediastolic"]
    for chunk in pd.read_csv(
        eicu_dir / "vitalAperiodic.csv.gz",
        usecols=["patientunitstayid", "observationoffset", *aperiodic_cols],
        chunksize=chunksize,
        low_memory=False,
    ):
        chunk = chunk[chunk["patientunitstayid"].isin(unit_meta.index)]
        if chunk.empty:
            continue
        accumulate(chunk, "observationoffset", {c: c for c in aperiodic_cols})

    if not frames:
        return pd.DataFrame(columns=["hosp_id", "t"])

    merged = pd.concat(frames, ignore_index=True)
    how = {}
    for column in merged.columns:
        if column in {"hosp_id", "hour"}:
            continue
        stat = column.split("__")[1]
        how[column] = "sum" if stat in {"sum", "count"} else stat
    merged = merged.groupby(["hosp_id", "hour"], sort=False).agg(how).reset_index()
    merged["t"] = merged["hour"] * 60
    LOGGER.info("  hourly vital cells: %d", len(merged))
    return merged


# --------------------------------------------------------------------------- #
# Stage 3 -- window assembly
# --------------------------------------------------------------------------- #


def _fit_lines(lines: list[str], budget: int) -> str:
    """Join lines while they fit, so the result never ends in a fragment."""
    if budget <= 0:
        return "\n".join(lines)
    kept: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept)


def build_windows(
    hosp_id: int,
    stay: pd.Series,
    store: EventStore,
    bin_minutes: int,
    max_visits: int,
    note_char_per_visit: int,
    task: str,
) -> list[dict]:
    """Windows for one hospital stay, backwards from its latest index.

    Index times for one stay differ by whole multiples of the bin width (the CLI
    enforces this), so a single backward grid anchored on the latest index also
    serves every earlier index as a prefix.
    """
    end_t = int(stay["max_T0"])
    # One slot is reserved for the pre-admission visit; the loader truncates with
    # mode "tail", which would otherwise drop exactly that visit.
    span = max(1, max_visits - 1) * bin_minutes
    start_t = max(0, end_t - span)
    n_windows = int(math.ceil((end_t - start_t) / bin_minutes))
    if n_windows <= 0:
        return []
    # Align grid so the final window ends exactly at end_t.
    edges = [end_t - (n_windows - k) * bin_minutes for k in range(n_windows + 1)]

    lo, hi = store.labs.span(hosp_id)
    lab_t = store.labs.t[lo:hi]
    lab_idx = store.labs.cols["lab_idx"][lo:hi]
    lab_val = store.labs.cols["value"][lo:hi]

    ilo, ihi = store.icd.span(hosp_id)
    icd_t = store.icd.t[ilo:ihi]
    icd_code = store.icd.cols["code"][ilo:ihi]

    tlo, thi = store.text.span(hosp_id)
    text_t = store.text.t[tlo:thi]
    text_kind = store.text.cols["kind"][tlo:thi]
    text_code = store.text.cols["text_id"][tlo:thi]

    if store.vitals is not None:
        vlo, vhi = store.vitals.span(hosp_id)
        vit_t = store.vitals.t[vlo:vhi]
        vit_cols = {name: arr[vlo:vhi] for name, arr in store.vitals.cols.items()}
    else:
        vit_t = np.empty(0, dtype=np.int64)
        vit_cols = {}

    preadm = store.preadmission.get(hosp_id, {"codes": [], "texts": []})
    demo = demographics_of(stay)

    windows: list[dict] = []

    # Window 0: the pre-admission chronic anchor.  Placed 30 days before the
    # index so the chronic stream gets a long-range anchor; eICU has no real
    # pre-admission timestamps, and this offset is a declared convention.
    # Its target-like slots are filled explicitly: with the key absent the loader
    # falls back to MIMIC's stroke regexes (benchmark.py:224), which would score
    # this visit against the wrong task.
    preadm_full = "\n".join(preadm["texts"])
    prior_slot_hits = np.zeros(len(TARGET_LIKE_SLOTS), dtype=bool)
    preadm_slots, prior_slot_hits = target_like_slots(
        task, preadm_full, list(preadm["codes"]), {}, prior_slot_hits
    )
    preadm_text = _fit_lines(preadm["texts"], note_char_per_visit)
    windows.append(
        {
            "window_index": -1,
            "start_t": end_t - 30 * 24 * 60,
            "end_t": end_t - 30 * 24 * 60,
            "codes": list(preadm["codes"]),
            "labs": {},
            "note": preadm_text,
            "demographics": demo,
            "kind": "pre_admission",
            "target_like": preadm_slots,
        }
    )

    active: dict[tuple[str, int], int] = {}
    for w in range(n_windows):
        w_start, w_end = edges[w], edges[w + 1]

        # Cumulative diagnosis burden: everything charted at or before this
        # window's end, including rows older than the retained grid.
        cut = int(np.searchsorted(icd_t, w_end, side="right"))
        charted = set(icd_code[:cut].tolist()) if cut else set()
        codes = sorted(charted | set(preadm["codes"]))

        # Window-local labs: last observation of each panel item.
        a = int(np.searchsorted(lab_t, w_start, side="right"))
        b = int(np.searchsorted(lab_t, w_end, side="right"))
        labs: dict[str, float] = {}
        if b > a:
            for j in range(a, b):
                # Values are stored float32; widening to a Python float without
                # rounding writes 2.4 as 2.4000000953674316 into every record.
                labs[LAB_NAMES[int(lab_idx[j])]] = round(float(lab_val[j]), 4)

        if store.vitals is not None and vit_t.size:
            # Vital cells are stamped at the START of their hour, so the window
            # covers [w_start, w_end) here rather than (w_start, w_end].
            va = int(np.searchsorted(vit_t, w_start, side="left"))
            vb = int(np.searchsorted(vit_t, w_end, side="left"))
            if vb > va:
                labs.update(_vital_window_stats(vit_cols, va, vb))

        # Window-local text first: what is NEW in this window, so the note
        # channel describes change while the ICD channel carries burden.
        ta = int(np.searchsorted(text_t, w_start, side="right"))
        tb = int(np.searchsorted(text_t, w_end, side="right"))
        # The budget is spent line by line so every emitted line is a complete
        # clinical concept. Cutting the joined string at a character count
        # instead leaves fragments like "[tx] cardiovascular|", which are
        # meaningless tokens for the note encoder.
        budget = note_char_per_visit if note_char_per_visit > 0 else 4000
        note_lines: list[str] = []
        used = 0
        fresh: set[tuple[str, int]] = set()
        for j in range(ta, tb):
            key = (str(text_kind[j]), int(text_code[j]))
            if key in fresh:
                continue
            fresh.add(key)
            active[key] = w_end
            line = f"[{key[0]}] {store.text_vocab[key[1]]}"
            if used + len(line) + 1 <= budget:
                note_lines.append(line)
                used += len(line) + 1

        # Documentation in eICU is bursty: on new items alone ~40% of 4h windows
        # carry no text at all, starving the note encoder. Spend what is left of
        # the budget on the most recently seen still-active items, tagged so the
        # encoder can still tell change from standing context.
        if used < budget and active:
            for key, _seen_t in sorted(active.items(), key=lambda kv: -kv[1]):
                if key in fresh:
                    continue
                line = f"[ctx:{key[0]}] {store.text_vocab[key[1]]}"
                if used + len(line) + 1 > budget:
                    break
                note_lines.append(line)
                used += len(line) + 1
        note = "\n".join(note_lines)

        slots, prior_slot_hits = target_like_slots(task, note, codes, labs, prior_slot_hits)
        windows.append(
            {
                "window_index": w,
                "start_t": w_start,
                "end_t": w_end,
                "codes": codes,
                "labs": labs,
                "note": note,
                "demographics": demo,
                "kind": "window",
                "target_like": slots,
            }
        )
    return windows


def _vital_window_stats(cols: dict[str, np.ndarray], a: int, b: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for feature_idx, (channel_idx, stat) in enumerate(VITAL_FEATURE_SPEC):
        channel = VITAL_CHANNELS[channel_idx][0]
        name = VITAL_NAMES[feature_idx]
        count_col = cols.get(f"{channel}__count")
        if count_col is None:
            continue
        counts = count_col[a:b]
        total = float(np.nansum(counts))
        if total <= 0:
            continue
        if stat == "mean":
            out[name] = round(float(np.nansum(cols[f"{channel}__sum"][a:b]) / total), 4)
        elif stat == "min":
            values = cols[f"{channel}__min"][a:b]
            values = values[np.isfinite(values)]
            if values.size:
                out[name] = round(float(values.min()), 4)
        elif stat == "max":
            values = cols[f"{channel}__max"][a:b]
            values = values[np.isfinite(values)]
            if values.size:
                out[name] = round(float(values.max()), 4)
    return out


def demographics_of(stay: pd.Series) -> dict:
    gender = str(stay.get("gender", "")).strip()
    sex = "M" if gender == "Male" else "F" if gender == "Female" else ""
    race = RACE_MAP.get(str(stay.get("ethnicity", "")).strip(), "OTHER")
    return {"age": parse_age(stay.get("age")), "sex": sex, "race": race}


def _lab_rule_hit(labs: dict[str, float], rules: tuple[tuple[str, str, float], ...]) -> bool:
    for name, op, threshold in rules:
        value = labs.get(name)
        if value is None:
            continue
        if op == ">=" and value >= threshold:
            return True
        if op == "<=" and value <= threshold:
            return True
    return False


def target_like_slots(
    task: str,
    note: str,
    codes: list[str],
    labs: dict[str, float],
    prior_hits: np.ndarray,
) -> tuple[list[float], np.ndarray]:
    """Six per-window target-like indicators, computed from pre-index data only."""
    blob = note + "\n" + "\n".join(codes)
    if task == "mortality":
        slots = [
            float(bool(RE_ACUTE_LIFE_THREAT.search(blob))),
            float(bool(RE_ENDSTAGE_BURDEN.search(blob))),
            float(bool(RE_CARE_LIMITATION.search(blob))),
            float(bool(RE_ORGAN_SUPPORT.search(blob))),
            float(_lab_rule_hit(labs, SEVERE_LAB_RULES)),
            0.0,
        ]
        # Slot 6 fires only when an acute/organ-support marker is new here.
        fresh = (slots[0] > 0 and not prior_hits[0]) or (slots[3] > 0 and not prior_hits[3])
        slots[5] = float(fresh)
    else:
        slots = [
            float(bool(RE_RENAL_TARGET.search(blob))),
            float(bool(RE_CHRONIC_KIDNEY.search(blob))),
            float(bool(RE_RRT.search(blob))),
            float(bool(RE_NEPHROTOXIN.search(blob))),
            float(_lab_rule_hit(labs, RENAL_LAB_RULES)),
            float(bool(RE_HEMODYNAMIC_INSULT.search(blob))),
        ]
    updated = prior_hits | (np.asarray(slots) > 0)
    return slots, updated


def hard_negative_tags(
    task: str, windows: list[dict], preadm_codes: list[str]
) -> dict[str, bool]:
    """Sample-level ranking metadata.  Pre-index evidence only -- never the label."""
    hits = np.zeros(len(TARGET_LIKE_SLOTS), dtype=bool)
    for window in windows:
        slots = window.get("target_like")
        if slots:
            hits |= np.asarray(slots) > 0
    blob = "\n".join(preadm_codes)
    n_comorbid = sum(1 for code in preadm_codes if code.startswith("H:"))

    tags = {
        "prior_target_event": bool(hits[0]),
        "prior_related_event": bool(hits[1]),
        "target_ruleout_language": bool(hits[2]),
        "target_symptom_or_lab_signal": bool(hits[4]),
        "high_chronic_risk_burden": bool(n_comorbid >= 5),
        "cardiovascular_burden": bool(RE_CARDIOVASCULAR_BURDEN.search(blob)),
        "renal_burden": bool(RE_CHRONIC_KIDNEY.search(blob) or RE_RRT.search(blob)),
    }
    tags["hard_negative_candidate"] = _is_hard_negative(tags)
    return tags


# --------------------------------------------------------------------------- #
# Stage 4 -- labels
# --------------------------------------------------------------------------- #


@dataclass
class LabelSpec:
    task: str
    horizons: tuple[int, ...]

    @property
    def keys(self) -> list[str]:
        return [f"{self.task}_{h}h" for h in self.horizons]


def horizon_labels(tau_hours: float, follow_up_hours: float, horizons: tuple[int, ...]):
    """y_ik = 1{tau <= h_k}; m_ik = 1{tau <= h_k or f_i >= h_k} (paper Eq. 1-2)."""
    labels, masks = [], []
    for h in horizons:
        positive = tau_hours <= h
        labels.append(int(positive))
        masks.append(int(positive or follow_up_hours >= h))
    return labels, masks


def kdigo_creatinine_onsets(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Times at which a creatinine value first meets a KDIGO stage-1 criterion.

    Criterion A: SCr >= 1.5x the lowest value in the preceding 7 days.
    Criterion B: SCr >= 0.3 mg/dL above the lowest value in the preceding 48h.
    Both require at least one earlier measurement inside the lookback window.
    """
    if times.size < 2:
        return np.empty(0, dtype=np.int64)
    window_7d = 7 * 24 * 60
    window_48h = 48 * 60
    lo_7d = np.searchsorted(times, times - window_7d, side="left")
    lo_48h = np.searchsorted(times, times - window_48h, side="left")

    hits: list[int] = []
    for i in range(1, times.size):
        a = int(lo_7d[i])
        if a < i:
            if values[i] >= 1.5 * float(values[a:i].min()):
                hits.append(int(times[i]))
                continue
        b = int(lo_48h[i])
        if b < i and values[i] >= float(values[b:i].min()) + 0.3:
            hits.append(int(times[i]))
    return np.asarray(hits, dtype=np.int64)


@dataclass
class AKIStayState:
    onsets: np.ndarray
    times: np.ndarray
    excluded: bool = False


def prepare_aki_state(
    creatinine: pd.DataFrame, excluded_stays: set[int]
) -> dict[int, AKIStayState]:
    LOGGER.info("Deriving KDIGO creatinine onsets ...")
    state: dict[int, AKIStayState] = {}
    if creatinine.empty:
        return state
    ordered = creatinine.sort_values(["hosp_id", "t"], kind="mergesort")
    for hosp_id, group in ordered.groupby("hosp_id", sort=False):
        times = group["t"].to_numpy(dtype=np.int64)
        values = group["value"].to_numpy(dtype=np.float64)
        state[int(hosp_id)] = AKIStayState(
            onsets=kdigo_creatinine_onsets(times, values),
            times=times,
            excluded=int(hosp_id) in excluded_stays,
        )
    LOGGER.info("  stays with a creatinine series: %d", len(state))
    return state


def aki_excluded_stays(store: EventStore, text_frame: pd.DataFrame) -> set[int]:
    """Chronic dialysis / ESRD / transplant -- AKI is not definable for them."""
    excluded: set[int] = set()
    for hosp_id, entry in store.preadmission.items():
        if RE_ESRD_EXCLUSION.search("\n".join(entry["texts"])):
            excluded.add(int(hosp_id))
    if not text_frame.empty:
        mask = text_frame["text"].str.contains(RE_ESRD_EXCLUSION)
        excluded.update(text_frame.loc[mask, "hosp_id"].astype(int).tolist())
    LOGGER.info("  AKI exclusions (ESRD / chronic RRT): %d stays", len(excluded))
    return excluded


# --------------------------------------------------------------------------- #
# Stage 5 -- splits
# --------------------------------------------------------------------------- #


def patient_split(
    patient_ids: np.ndarray, ratios: tuple[float, float, float], seed: int
) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    ids = np.sort(np.unique(patient_ids))
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return {
        "train": sorted(int(x) for x in ids[:n_train]),
        "val": sorted(int(x) for x in ids[n_train : n_train + n_val]),
        "test": sorted(int(x) for x in ids[n_train + n_val :]),
    }


def hospital_split(
    frame: pd.DataFrame, ratios: tuple[float, float, float], seed: int
) -> dict[str, list[int]]:
    """Leave-hospitals-out split -- the external-validation protocol.

    Only 2.9% of eICU patients appear in more than one hospital; each patient is
    assigned to their most frequent hospital so the partition stays
    patient-disjoint as ``cv.fixed_split`` requires.
    """
    primary = (
        frame.groupby(["patient_id", "hospitalid"]).size().rename("n").reset_index()
        .sort_values(["patient_id", "n"], ascending=[True, False])
        .drop_duplicates("patient_id")
    )
    per_hospital = primary.groupby("hospitalid")["patient_id"].apply(list).to_dict()
    sizes = {h: len(v) for h, v in per_hospital.items()}

    rng = np.random.default_rng(seed)
    hospitals = sorted(per_hospital)
    rng.shuffle(hospitals)
    total = sum(sizes.values())
    targets = {"train": ratios[0] * total, "val": ratios[1] * total, "test": ratios[2] * total}
    filled = {"train": 0, "val": 0, "test": 0}
    assignment: dict[str, list[int]] = {"train": [], "val": [], "test": []}

    # Greedy: give each hospital to whichever split is furthest below quota, so
    # a handful of very large hospitals cannot swamp val/test.
    for hospital in sorted(hospitals, key=lambda h: -sizes[h]):
        name = max(targets, key=lambda k: targets[k] - filled[k])
        assignment[name].extend(int(p) for p in per_hospital[hospital])
        filled[name] += sizes[hospital]
    return {k: sorted(v) for k, v in assignment.items()}


def write_split(path: Path, patients: dict[str, list[int]], sample_ids: dict[str, list[str]], mode: str) -> None:
    payload = {
        "mode": mode,
        "train": patients["train"],
        "val": patients["val"],
        "test": patients["test"],
        "patients": patients,
        "samples": sample_ids,
    }
    path.write_text(json.dumps(payload))


# --------------------------------------------------------------------------- #
# Stage 6 -- record writing
# --------------------------------------------------------------------------- #


@dataclass
class BuildStats:
    candidates: int = 0
    written: int = 0
    skipped_no_windows: int = 0
    skipped_all_masked: int = 0
    skipped_excluded: int = 0
    skipped_no_baseline: int = 0
    skipped_prevalent: int = 0
    history_lengths: list[int] = field(default_factory=list)
    label_totals: Counter = field(default_factory=Counter)
    leakage: Counter = field(default_factory=Counter)


def record_for(
    stay: pd.Series,
    windows: list[dict],
    index_hours: int,
    index_t: int,
    labels: list[int],
    masks: list[int],
    label_keys: list[str],
    tags: dict[str, bool],
    task: str,
) -> dict:
    input_visits = []
    for window in windows:
        admit_t = window["start_t"] if window["kind"] == "window" else window["end_t"]
        visit = {
            "visit_id": int(window["window_index"]),
            "admit_time": timestamp_for(admit_t),
            "window_start_hours_before_index": round((index_t - admit_t) / 60.0, 3),
            "window_end_hours_before_index": round((index_t - window["end_t"]) / 60.0, 3),
            "window_kind": window["kind"],
            "demographics": window["demographics"],
            "diagnoses_icd": [{"code": code} for code in window["codes"]],
            # float32 renders as 2.4000000953674316; rounding keeps the JSONL
            # readable and strips hundreds of MB of noise from the full build.
            "labs": [
                {"name": name, "value": round(value, 4)}
                for name, value in sorted(window["labs"].items())
            ],
            "clinical_notes": window["note"],
        }
        slots = window.get("target_like")
        if slots is not None:
            visit["target_like_features"] = dict(zip(TARGET_LIKE_SLOTS, slots))
        input_visits.append(visit)

    return {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "sample_id": f"{stay['uniquepid']}_{int(stay['hosp_id'])}_{index_hours}h",
        "patient_id": int(stay["patient_id"]),
        "subject_id": int(stay["patient_id"]),
        "uniquepid": str(stay["uniquepid"]),
        "hospital_id": int(stay["hospitalid"]),
        "hospital_stay_id": int(stay["hosp_id"]),
        "index_visit_id": int(stay["hosp_id"]),
        "index_hours_after_icu_admit": int(index_hours),
        "index_time": timestamp_for(index_t),
        "history_length": len(input_visits),
        "input_visits": input_visits,
        "index_visit": {"visit_id": int(stay["hosp_id"]), "admit_time": timestamp_for(index_t)},
        "labels": dict(zip(label_keys, (int(v) for v in labels))),
        "label_masks": dict(zip(label_keys, (int(v) for v in masks))),
        "hard_negative_tags": tags,
    }


def audit_record(record: dict, stats: BuildStats) -> None:
    """Cheap per-record leakage check on the numeric offsets already computed."""
    for visit in record["input_visits"]:
        if visit["window_start_hours_before_index"] < -1e-9:
            stats.leakage["visit_after_index"] += 1
        if visit["window_end_hours_before_index"] < -1e-9:
            stats.leakage["window_end_after_index"] += 1


def build_task(
    task: str,
    cohort: Cohort,
    store: EventStore,
    aki_state: dict[int, AKIStayState],
    args: argparse.Namespace,
    output_dir: Path,
    lab_slot_names: tuple[str, ...],
) -> BuildStats:
    horizons = tuple(args.horizons_hours)
    spec = LabelSpec(task=task, horizons=horizons)
    label_keys = spec.keys
    bin_minutes = args.bin_hours * 60
    stats = BuildStats()

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "patients_multihorizon.jsonl"

    # Splits depend only on patient / hospital identity, so they are drawn from
    # the cohort before writing.  That lets the ICD vocabulary be counted on
    # training patients only, in the same single pass that writes the records.
    ratios = (args.train_ratio, args.val_ratio, 1.0 - args.train_ratio - args.val_ratio)
    by_patient = patient_split(cohort.stays["patient_id"].to_numpy(), ratios, args.seed)
    by_hospital = hospital_split(cohort.stays, ratios, args.seed)
    patient_partition = {p: name for name, ids in by_patient.items() for p in ids}
    hospital_partition = {p: name for name, ids in by_hospital.items() for p in ids}
    train_patients = set(by_patient["train"])

    patient_samples: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    hospital_samples: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    icd_counts: Counter = Counter()

    sample_rows: list[dict] = []
    tag_rows: list[dict] = []
    label_matrix: list[tuple[list[int], list[int]]] = []

    LOGGER.info("[%s] assembling records ...", task)
    with jsonl_path.open("w") as handle:
        for position, (_, stay) in enumerate(cohort.stays.iterrows()):
            if position and position % 20000 == 0:
                LOGGER.info("  [%s] %d/%d stays | %d samples written",
                            task, position, len(cohort.stays), stats.written)
            hosp_id = int(stay["hosp_id"])

            if task == "aki":
                state = aki_state.get(hosp_id)
                if state is None or state.excluded:
                    stats.skipped_excluded += 1
                    continue

            windows_full = build_windows(
                hosp_id, stay, store, bin_minutes, args.max_visits,
                args.note_char_per_visit, task,
            )
            if len(windows_full) <= 1:
                stats.skipped_no_windows += 1
                continue

            preadm_codes = store.preadmission.get(hosp_id, {"codes": []})["codes"]
            for index_hours in args.index_hours:
                index_t = int(stay[f"T0_{index_hours}"])
                stats.candidates += 1
                if stay["hosp_disch_t"] <= index_t:
                    continue

                # Prefix of the shared backward grid that ends at this index.
                windows = [windows_full[0]] + [
                    w for w in windows_full[1:] if w["end_t"] <= index_t
                ]
                if len(windows) <= 1:
                    continue
                anchor = index_t - 30 * 24 * 60
                windows[0] = dict(windows[0], start_t=anchor, end_t=anchor)

                if task == "mortality":
                    tau = (float(stay["death_t"]) - index_t) / 60.0
                    follow_up = (float(stay["hosp_disch_t"]) - index_t) / 60.0
                else:
                    state = aki_state[hosp_id]
                    pre = state.times[state.times <= index_t]
                    if pre.size == 0:
                        stats.skipped_no_baseline += 1
                        continue
                    if state.onsets.size and state.onsets.min() <= index_t:
                        stats.skipped_prevalent += 1
                        continue
                    future = state.onsets[state.onsets > index_t]
                    tau = (float(future.min()) - index_t) / 60.0 if future.size else math.inf
                    post = state.times[state.times > index_t]
                    if post.size == 0:
                        stats.skipped_all_masked += 1
                        continue
                    last_observable = min(float(stay["hosp_disch_t"]),
                                          float(post.max()) + args.aki_obs_grace_hours * 60)
                    follow_up = (last_observable - index_t) / 60.0

                labels, masks = horizon_labels(tau, follow_up, horizons)
                if sum(masks) == 0:
                    stats.skipped_all_masked += 1
                    continue

                tags = hard_negative_tags(task, windows[1:], preadm_codes)
                record = record_for(stay, windows, index_hours, index_t,
                                    labels, masks, label_keys, tags, task)
                audit_record(record, stats)
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")

                sample_id = record["sample_id"]
                patient_id = record["patient_id"]
                stats.written += 1
                stats.history_lengths.append(len(windows))
                label_matrix.append((labels, masks))
                sample_rows.append(
                    {
                        "sample_id": sample_id,
                        "patient_id": patient_id,
                        "hospitalid": int(stay["hospitalid"]),
                    }
                )
                tag_rows.append({"sample_id": sample_id, **{k: int(v) for k, v in tags.items()}})
                patient_samples[patient_partition[patient_id]].append(sample_id)
                hospital_samples[hospital_partition[patient_id]].append(sample_id)
                if patient_id in train_patients:
                    # Document frequency: one vote per sample, not per window.
                    # The ICD channel is cumulative, so counting per window would
                    # rank admission-time diagnoses above later ones purely
                    # because they sit inside more windows.
                    icd_counts.update({c for w in windows for c in w["codes"]})

    LOGGER.info("[%s] wrote %d samples", task, stats.written)
    if stats.written == 0:
        raise RuntimeError(f"[{task}] no samples written; check the cohort filters")

    splits = {
        "patient": (by_patient, patient_samples),
        "hospital": (by_hospital, hospital_samples),
    }
    write_artifacts(
        task, output_dir, args, cohort, pd.DataFrame(sample_rows), tag_rows,
        np.asarray([row[0] for row in label_matrix], dtype=np.int64),
        np.asarray([row[1] for row in label_matrix], dtype=np.int64),
        label_keys, stats, lab_slot_names, splits, icd_counts,
    )
    return stats


def write_artifacts(
    task: str,
    output_dir: Path,
    args: argparse.Namespace,
    cohort: Cohort,
    sample_frame: pd.DataFrame,
    tag_rows: list[dict],
    labels: np.ndarray,
    masks: np.ndarray,
    label_keys: list[str],
    stats: BuildStats,
    lab_slot_names: tuple[str, ...],
    splits: dict[str, tuple[dict[str, list[int]], dict[str, list[str]]]],
    icd_counts: Counter,
) -> None:
    by_patient, patient_samples = splits["patient"]
    by_hospital, hospital_samples = splits["hospital"]

    # Only patients that actually produced a sample belong in the split file;
    # cv.fixed_split resolves ids against the loaded records.
    written = set(sample_frame["patient_id"].tolist())
    by_patient = {k: [p for p in v if p in written] for k, v in by_patient.items()}
    by_hospital = {k: [p for p in v if p in written] for k, v in by_hospital.items()}

    write_split(output_dir / "split.json", by_patient, patient_samples, "patient_grouped")
    write_split(output_dir / "split_hospital.json", by_hospital, hospital_samples, "hospital_grouped")

    # Vocabulary is ranked on the training partition only, so held-out patients
    # never influence which codes get a dedicated feature slot.
    ranked = sorted(icd_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vocab = {code: idx for idx, (code, _) in enumerate(ranked)}
    (output_dir / "icd_vocab.json").write_text(json.dumps(vocab, indent=2))

    pd.DataFrame(tag_rows).to_csv(output_dir / "hard_negative_tags.csv", index=False)
    (output_dir / "patient_id_map.json").write_text(json.dumps(cohort.patient_ids))

    label_stats = {}
    for k, key in enumerate(label_keys):
        observed = int(masks[:, k].sum())
        positive = int((labels[:, k] * masks[:, k]).sum())
        label_stats[key] = {
            "total": int(len(labels)),
            "observed": observed,
            "observed_fraction": round(observed / max(len(labels), 1), 6),
            "positive": positive,
            "prevalence_observed": round(positive / max(observed, 1), 6),
        }
    complete_case = int((masks.sum(axis=1) == masks.shape[1]).sum())
    label_stats["_complete_case_samples"] = complete_case
    (output_dir / "label_stats.json").write_text(json.dumps(label_stats, indent=2))

    (output_dir / "leakage_audit.json").write_text(
        json.dumps(
            {
                "visit_admit_after_index": stats.leakage.get("visit_after_index", 0),
                "window_end_after_index": stats.leakage.get("window_end_after_index", 0),
                "rule": "windows are laid out backwards from the index; the newest window "
                        "ends exactly at the index and no event with t > index is read",
            },
            indent=2,
        )
    )

    history = np.asarray(stats.history_lengths)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": "eICU-CRD v2.0",
        "task": {
            "name": task,
            "type": "multi_horizon",
            "horizons_hours": list(args.horizons_hours),
            "label_keys": label_keys,
            "sample_unit": "hospital_stay x prediction_index",
            "index_rule": f"ICU admission + {list(args.index_hours)} hours, floored to the hour",
            "label_rule": (
                "in-hospital death; tau from hospitaldischargeoffset when "
                "hospitaldischargestatus == 'Expired'"
                if task == "mortality"
                else "KDIGO stage-1 creatinine: >=1.5x the 7-day nadir or >=+0.3 mg/dL over the 48h nadir"
            ),
            "follow_up_rule": (
                "hospital discharge"
                if task == "mortality"
                else f"min(hospital discharge, last creatinine + {args.aki_obs_grace_hours}h)"
            ),
            "censoring_policy": "observed_only",
        },
        "time": {
            "unit": "hours",
            "anchor": str(TIME_ANCHOR),
            "bin_hours": args.bin_hours,
            "window_layout": "backward from the index",
            "pre_admission_visit_offset_hours": 720,
            "REQUIRED_LOADER_CHANGE": (
                "HACEDDataset derives dt from Timestamp.days (benchmark.py:655,662), "
                "which truncates hour-scale gaps to 0; a data.time_unit: hours branch "
                "is required before training on this dataset"
            ),
        },
        "features": {
            "lab_names": list(lab_slot_names),
            "labs_included": list(LAB_NAMES),
            "vitals_included": list(VITAL_NAMES) if args.include_vitals else [],
            "lab_aggregation": "last observation inside the window",
            "vital_aggregation": "exact recomposition of hourly sum/count/min/max",
            "icd_channel": "cumulative to the window end (ICD-9, 'D:' diagnosisstring "
                           "fallback, 'H:' pastHistory, 'A:' admission diagnosis)",
            "note_channel": "serialised structured clinical text; new items in the window are "
                            "listed first, then the most recently seen still-active items are "
                            "carried forward under a 'ctx:' tag until the character budget is "
                            "spent. eICU has no narrative notes (note.notetext averages 11 "
                            "characters), so this replaces the discharge/radiology branch",
            "note_char_per_visit": args.note_char_per_visit,
            "text_streams": list(TEXT_KINDS),
        },
        "target_like_feature_map": dict(zip(TARGET_LIKE_SLOTS, TARGET_LIKE_SEMANTICS[task])),
        "hard_negative_rule": "derived from pre-index evidence only; used as ranking "
                              "supervision and analysis metadata, never as model input",
        "counts": {
            "candidate_samples": stats.candidates,
            "samples_written": stats.written,
            "patients": int(sample_frame["patient_id"].nunique()),
            "hospitals": int(sample_frame["hospitalid"].nunique()),
            "skipped_no_windows": stats.skipped_no_windows,
            "skipped_all_masked": stats.skipped_all_masked,
            "skipped_excluded": stats.skipped_excluded,
            "skipped_no_baseline": stats.skipped_no_baseline,
            "skipped_prevalent_at_index": stats.skipped_prevalent,
            "history_length": {
                "min": int(history.min()),
                "median": float(np.median(history)),
                "p75": float(np.percentile(history, 75)),
                "p95": float(np.percentile(history, 95)),
                "max": int(history.max()),
            },
        },
        "splits": {
            "patient_grouped": {k: len(v) for k, v in by_patient.items()},
            "hospital_grouped": {k: len(v) for k, v in by_hospital.items()},
        },
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    write_cohort_manifest(output_dir, manifest, label_stats, label_keys)
    write_suggested_config(output_dir, task, args, label_keys, lab_slot_names)


def write_cohort_manifest(output_dir: Path, manifest: dict, label_stats: dict, label_keys: list[str]) -> None:
    task = manifest["task"]["name"]
    lines = [
        f"# eICU HACED cohort: {task}",
        "",
        "## Task",
        "",
        f"- Source: {manifest['source']}",
        f"- Horizons (hours): {manifest['task']['horizons_hours']}",
        f"- Index rule: {manifest['task']['index_rule']}",
        f"- Label rule: {manifest['task']['label_rule']}",
        f"- Follow-up rule: {manifest['task']['follow_up_rule']}",
        f"- Window layout: {manifest['time']['window_layout']}, {manifest['time']['bin_hours']}h bins",
        "",
        "## Counts",
        "",
    ]
    for key, value in manifest["counts"].items():
        if key != "history_length":
            lines.append(f"- {key}: {value}")
    lines += [f"- history_length: {manifest['counts']['history_length']}", "", "## Label statistics", ""]
    lines += ["| Horizon | Total | Observed | Obs. fraction | Positive | Prevalence (observed) |",
              "|---|---:|---:|---:|---:|---:|"]
    for key in label_keys:
        s = label_stats[key]
        lines.append(
            f"| {key} | {s['total']} | {s['observed']} | {s['observed_fraction']:.4f} "
            f"| {s['positive']} | {s['prevalence_observed']:.6f} |"
        )
    lines += [
        "",
        f"Samples observed at every horizon (complete case): {label_stats['_complete_case_samples']}",
        "",
        "## Splits",
        "",
        f"- Patient-grouped (split.json): {manifest['splits']['patient_grouped']}",
        f"- Hospital-grouped (split_hospital.json): {manifest['splits']['hospital_grouped']}",
        "",
        "## Known limitations",
        "",
        "- Discharge is informatively related to the outcome, so the observed "
        "population shrinks at longer horizons. Report the complete-case "
        "sensitivity analysis alongside the headline numbers.",
        "- eICU carries no narrative notes; the note branch consumes serialised "
        "structured clinical text. Report the notes on/off ablation.",
        "- `diagnosisoffset` is a charting time, not an onset time. No label is "
        "derived from the diagnosis table.",
        "",
        "## Required loader change",
        "",
        f"- {manifest['time']['REQUIRED_LOADER_CHANGE']}",
        "",
    ]
    (output_dir / "cohort_manifest.md").write_text("\n".join(lines))


def write_suggested_config(
    output_dir: Path, task: str, args: argparse.Namespace,
    label_keys: list[str], lab_slot_names: tuple[str, ...],
) -> None:
    try:
        rel = output_dir.relative_to(REPO_ROOT)
    except ValueError:
        # --output-root may point outside the repo (scratch builds, another
        # disk); emit the path as given rather than failing the whole build.
        rel = output_dir
    lab_yaml = ", ".join(lab_slot_names)
    text = f"""project_name: HACED_eICU_{task.upper()}
run_name: HACED

data:
  format: carer_jsonl_benchmark
  patients_jsonl: {rel}/patients_multihorizon.jsonl
  label_keys: [{", ".join(label_keys)}]
  drop_all_zero_mask: true
  time_unit: hours          # REQUIRED: see cohort_manifest.md
  max_visits: {args.max_visits}
  visit_truncation: tail
  note_char_per_visit: {args.note_char_per_visit}
  max_icd_codes: 256
  include_icd_other_bucket: true
  lab_names: [{lab_yaml}]

task:
  name: {task}
  type: multi_horizon
  horizons_days: {list(args.horizons_hours)}   # hours, with data.time_unit: hours
  num_horizons: {len(args.horizons_hours)}

paths:
  root_output_dir: results/haced/eicu_{task}
  output: {rel}

cv:
  strategy: fixed_split
  split_path: {rel}/split.json     # swap for split_hospital.json for the cross-site protocol
  n_folds: 1
  random_state: 42
  val_ratio: 0.125

rationale:
  enabled: false

model:
  type: haced
  icd_embed_dim: 64
  hidden_dim: 256
  dropout: 0.3
  clinical_longformer: yikuan8/Clinical-Longformer
  freeze_reason_layers: 9
  use_notes: true
  note_mode: visit
  time_attn_dim: 64
  transformer_heads: 4
  transformer_layers: 1
  prediction_head: bce
  hist_feature_dim: 6
  use_evidence_decomposition: true
  use_chronic_stream: true
  use_acute_stream: true
  use_historical_stream: false

training:
  epochs: 50
  batch_size: 4
  learning_rate: 0.0001
  weight_decay: 0.00001
  early_stopping_patience: 5
  gamma: 0.0
  grad_clip: 1.0
  device: cuda
  num_workers: 4
  max_reason_tokens: 8
  max_note_tokens: 256
  pos_weight: auto
  selection_metric: macro_AUPRC
  pair_ranking_weight: 0.05
  pair_ranking_horizons: all
  gate_prior_weight: 0.01
  pair_margin: 0.02

loss:
  objective: bce
  monotonic_weight: 0.01
"""
    (output_dir / f"haced_eicu_{task}.suggested.yaml").write_text(text)


def retag_dataset(output_dir: Path, task: str) -> None:
    """Recompute hard_negative_candidate in place from the stored component tags.

    Every component flag is already persisted per record, so redefining the
    composite needs no eICU table scan -- one streaming pass over the JSONL is
    enough. Nothing else in the record is touched.
    """
    jsonl = output_dir / "patients_multihorizon.jsonl"
    tmp = jsonl.with_suffix(".jsonl.retag")
    key72 = f"{task}_72h"
    n = before = after = 0
    obs = pos_before = pos_after = 0
    obs_before = obs_after = 0
    rows: list[dict] = []

    LOGGER.info("[%s] retagging %s ...", task, jsonl)
    with jsonl.open() as src, tmp.open("w") as dst:
        for line in src:
            record = json.loads(line)
            tags = record.get("hard_negative_tags") or {}
            old_flag = bool(tags.get("hard_negative_candidate"))
            new_flag = _is_hard_negative({k: bool(tags.get(k)) for k in HARD_NEGATIVE_TAGS})
            tags["hard_negative_candidate"] = new_flag
            record["hard_negative_tags"] = tags
            dst.write(json.dumps(record, separators=(",", ":")) + "\n")

            n += 1
            before += int(old_flag)
            after += int(new_flag)
            mask = int(record["label_masks"][key72])
            label = int(record["labels"][key72])
            obs += mask
            # Enrichment must be measured over records OBSERVED at the horizon;
            # dividing by every flagged record understates it.
            obs_before += mask * int(old_flag)
            obs_after += mask * int(new_flag)
            pos_before += label * mask * int(old_flag)
            pos_after += label * mask * int(new_flag)
            rows.append({"sample_id": record["sample_id"],
                         **{k: int(bool(v)) for k, v in tags.items()}})

    tmp.replace(jsonl)
    pd.DataFrame(rows).to_csv(output_dir / "hard_negative_tags.csv", index=False)

    cohort_prev = None
    stats_path = output_dir / "label_stats.json"
    if stats_path.exists():
        cohort_prev = json.loads(stats_path.read_text())[key72]["prevalence_observed"]

    def _lift(pos: int, observed_flagged: int) -> str:
        if not observed_flagged or not cohort_prev:
            return "n/a"
        return f"{(pos / observed_flagged) / cohort_prev:.2f}x"

    LOGGER.info("[%s] retagged %d records: flagged %d (%.1f%%) -> %d (%.1f%%)",
                task, n, before, before / n * 100, after, after / n * 100)
    LOGGER.info("[%s] enrichment at %s: %s -> %s", task, key72,
                _lift(pos_before, obs_before), _lift(pos_after, obs_after))

    manifest_path = output_dir / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["hard_negative_rule"] = (
            "target_ruleout_language OR (target_symptom_or_lab_signal AND prior_target_event); "
            "derived from pre-index evidence only; used as ranking supervision and analysis "
            "metadata, never as model input. Retagged in place after the initial build."
        )
        manifest.setdefault("counts", {})["hard_negative_candidates"] = after
        manifest_path.write_text(json.dumps(manifest, indent=2))


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #


def verify_output(output_dir: Path, args: argparse.Namespace, task: str) -> bool:
    """Load the produced dataset through the real HACED loader and check it."""
    LOGGER.info("[%s] verifying %s ...", task, output_dir)
    ok = True
    man = json.loads((output_dir / "dataset_manifest.json").read_text())
    label_keys = man["task"]["label_keys"]
    lab_names = man["features"]["lab_names"]
    time_unit = man.get("time", {}).get("unit", "days")

    from src.haced.benchmark import HACEDDataset, load_haced_bundle  # noqa: PLC0415

    config = {
        "data": {
            "patients_jsonl": str(output_dir / "patients_multihorizon.jsonl"),
            "label_keys": label_keys,
            "drop_all_zero_mask": True,
            # load_haced_bundle holds every record in RAM. On a full build that
            # is ~360k records of parsed JSON, which the machine's OOM guard
            # kills. Verification only needs a prefix to check the contract.
            "max_samples": int(args.verify_max_samples),
            "max_visits": args.max_visits,
            "visit_truncation": "tail",
            "max_icd_codes": 256,
            "include_icd_other_bucket": True,
            "lab_names": lab_names,
            "icd_vocab_json": str(output_dir / "icd_vocab.json"),
            "time_unit": time_unit,
        },
        "task": {"type": "multi_horizon", "horizons_days": list(args.horizons_hours)},
    }
    bundle = load_haced_bundle(config)
    LOGGER.info("  bundle: %d records loaded (of the full file) | %d icd codes | labels %s",
                len(bundle.records), len(bundle.icd_codes), bundle.label_keys)

    dataset = HACEDDataset(
        records=bundle.records,
        labels=bundle.y_raw,
        meta_idx=np.arange(len(bundle.records)),
        icd_codes=bundle.icd_codes,
        include_icd_other_bucket=bundle.include_icd_other_bucket,
        lab_names=bundle.lab_names,
        rationale_map={},
        max_visits=bundle.max_visits,
        use_rationale=False,
        label_masks=bundle.y_masks,
        lab_value_key=bundle.lab_value_key,
        normalize_labs=False,
        use_notes=True,
        note_mode="visit",
        note_char_per_visit=args.note_char_per_visit,
        horizon_days=list(args.horizons_hours),
        # HACEDDataset is built with explicit kwargs here, so the config's
        # time_unit does not reach it; pass the manifest's unit directly.
        time_unit=time_unit,
    )
    sample = dataset[0]
    for key, expected in (
        ("icd_seq", (args.max_visits, len(bundle.icd_codes) + 1)),
        ("lab_seq", (args.max_visits, len(lab_names))),
        ("lab_mask", (args.max_visits, len(lab_names))),
        ("target_like_features", (args.max_visits, len(TARGET_LIKE_SLOTS))),
    ):
        got = tuple(sample[key].shape)
        if got != expected:
            LOGGER.error("  shape mismatch for %s: %s != %s", key, got, expected)
            ok = False
    if tuple(sample["targets"].shape) != (len(args.horizons_hours),):
        LOGGER.error("  targets shape %s", tuple(sample["targets"].shape))
        ok = False

    n_visits = int(sample["visit_mask"].sum())
    LOGGER.info("  sample 0: %d visits | %d icd hits | %d lab hits | note chars %d",
                n_visits, int(sample["icd_seq"].sum()), int(sample["lab_mask"].sum()),
                sum(len(t) for t in sample["visit_note_texts"]))

    dt_reverse = sample["time_intervals"].squeeze(-1).numpy()[:n_visits]
    LOGGER.info("  time_unit=%s", time_unit)
    if n_visits > 1 and float(np.abs(dt_reverse).max()) == 0.0:
        LOGGER.warning(
            "  ALL Δt FEATURES ARE ZERO -- HACEDDataset still truncates hour gaps with "
            "Timestamp.days. The data is correct; add the data.time_unit: hours branch "
            "at src/haced/benchmark.py:655,662 before training."
        )
    else:
        LOGGER.info("  dt_reverse (first 6): %s", np.round(dt_reverse[:6], 2).tolist())

    # Leakage: every visit must sit at or before the index.
    violations = 0
    with (output_dir / "patients_multihorizon.jsonl").open() as handle:
        for i, line in enumerate(handle):
            if i >= 2000:
                break
            record = json.loads(line)
            index_ts = pd.Timestamp(record["index_time"])
            for visit in record["input_visits"]:
                if pd.Timestamp(visit["admit_time"]) > index_ts:
                    violations += 1
    if violations:
        LOGGER.error("  %d visits after the index in the first 2000 records", violations)
        ok = False
    else:
        LOGGER.info("  leakage scan over the first 2000 records: clean")

    # Split integrity.
    for name in ("split.json", "split_hospital.json"):
        payload = json.loads((output_dir / name).read_text())
        parts = [set(payload[k]) for k in ("train", "val", "test")]
        if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
            LOGGER.error("  %s: patient partitions overlap", name)
            ok = False
        elif min(len(p) for p in parts) == 0:
            LOGGER.error("  %s: an empty partition", name)
            ok = False
        else:
            LOGGER.info("  %s: %s patients, disjoint", name, [len(p) for p in parts])

    LOGGER.info("[%s] verification %s", task, "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build HACED datasets from eICU-CRD v2.0 (mortality / AKI).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--eicu-dir", default="data/raw/physionet.org/files/eicu-crd/2.0")
    parser.add_argument("--task", choices=(*TASKS, "both"), default="both")
    parser.add_argument("--output-root", default="data")
    parser.add_argument("--version-tag", default="v1")
    parser.add_argument("--bin-hours", type=int, default=4)
    parser.add_argument("--index-hours", type=parse_int_list, default=DEFAULT_INDEX_HOURS)
    parser.add_argument("--horizons-hours", type=parse_int_list, default=DEFAULT_HORIZONS_HOURS)
    parser.add_argument("--max-visits", type=int, default=50)
    parser.add_argument("--note-char-per-visit", type=int, default=1000)
    parser.add_argument("--aki-obs-grace-hours", type=float, default=0.0,
                        help="extra follow-up credited past the last creatinine")
    parser.add_argument("--include-vitals", action="store_true",
                        help="add 9 vitals features to the numeric slot (adds a 146M-row scan)")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=4_000_000)
    parser.add_argument("--max-stays", type=int, default=None,
                        help="cap the cohort; use for smoke tests")
    parser.add_argument("--verify", action="store_true",
                        help="load the result through the HACED loader and check the contract")
    parser.add_argument("--verify-max-samples", type=int, default=2000,
                        help="records --verify loads into RAM (0 = all; a full build will OOM)")
    parser.add_argument("--verify-only", action="store_true",
                        help="check an existing build under --output-root and exit; "
                             "no table scan, nothing rewritten")
    parser.add_argument("--retag-only", action="store_true",
                        help="recompute hard_negative_candidate in an existing build from the "
                             "component tags already stored in each record, then exit; no table "
                             "scan and no other field is touched")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    if len(args.horizons_hours) != 5:
        LOGGER.warning(
            "num_horizons=%d != 5: the horizon-conditioned gate prior in "
            "HACEDModel._gate_prior_loss falls back to a uniform prior.",
            len(args.horizons_hours),
        )
    for a in args.index_hours:
        for b in args.index_hours:
            if (a - b) % args.bin_hours:
                parser.error(
                    f"index hours {a} and {b} differ by {abs(a - b)}h, which is not a "
                    f"multiple of --bin-hours {args.bin_hours}; the shared window grid "
                    "requires index times on a common grid"
                )
    if not 0 < args.train_ratio < 1 or not 0 < args.val_ratio < 1:
        parser.error("--train-ratio and --val-ratio must be in (0, 1)")
    if args.train_ratio + args.val_ratio >= 1.0:
        parser.error("--train-ratio + --val-ratio must leave room for a test split")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    eicu_dir = Path(args.eicu_dir)
    if not (eicu_dir / "patient.csv.gz").exists():
        LOGGER.error("patient.csv.gz not found under %s", eicu_dir)
        return 2
    tasks = list(TASKS) if args.task == "both" else [args.task]

    if args.retag_only:
        failed = []
        for task in tasks:
            output_dir = Path(args.output_root) / f"eicu_{task}_{args.version_tag}"
            if not (output_dir / "patients_multihorizon.jsonl").exists():
                LOGGER.error("[%s] no build found at %s", task, output_dir)
                failed.append(task)
                continue
            retag_dataset(output_dir, task)
        if failed:
            return 1
        return 0

    if args.verify_only:
        failed = []
        for task in tasks:
            output_dir = Path(args.output_root) / f"eicu_{task}_{args.version_tag}"
            if not (output_dir / "dataset_manifest.json").exists():
                LOGGER.error("[%s] no build found at %s", task, output_dir)
                failed.append(task)
                continue
            if not verify_output(output_dir, args, task):
                failed.append(task)
        if failed:
            LOGGER.error("verification failed for: %s", ", ".join(failed))
            return 1
        return 0

    cohort = build_cohort(eicu_dir, tuple(args.index_hours), args.max_stays)
    index_cols = [f"T0_{h}" for h in args.index_hours]
    cohort.stays["max_T0"] = cohort.stays[index_cols].max(axis=1)
    cohort.stays["min_T0"] = cohort.stays[index_cols].min(axis=1)
    max_t = cohort.stays.set_index("hosp_id")["max_T0"]

    labs, creatinine = load_labs(eicu_dir, cohort.unit_meta, max_t, args.chunksize)
    icd_events, dx_text = load_diagnoses(eicu_dir, cohort.unit_meta, max_t, args.chunksize)
    text_frames = [dx_text, *load_text_events(eicu_dir, cohort.unit_meta, max_t, args.chunksize)]
    preadmission = load_preadmission(eicu_dir, cohort, cohort.unit_meta, args.chunksize)

    non_empty = [f for f in text_frames if not f.empty]
    if non_empty:
        # Each source has already been floored to the hour and de-duplicated,
        # and every source owns a distinct `kind`, so no further dedup is needed.
        text = pd.concat(non_empty, ignore_index=True)
        categories = pd.Categorical(text["text"])
        text_vocab = np.asarray(categories.categories, dtype=object)
        text["text_id"] = categories.codes.astype(np.int32)
    else:
        text = pd.DataFrame(columns=["hosp_id", "t", "kind", "text", "text_id"])
        text_vocab = np.empty(0, dtype=object)
    LOGGER.info("Text events: %d rows | %d distinct strings", len(text), len(text_vocab))

    vitals_grouped = None
    lab_slot_names = LAB_NAMES
    if args.include_vitals:
        vitals = load_vitals(eicu_dir, cohort.unit_meta, max_t, args.chunksize)
        if not vitals.empty:
            value_cols = [c for c in vitals.columns if c not in {"hosp_id", "hour", "t"}]
            vitals_grouped = GroupedEvents(vitals, value_cols)
            lab_slot_names = LAB_NAMES + VITAL_NAMES

    store = EventStore(
        labs=GroupedEvents(labs, ["lab_idx", "value"]),
        icd=GroupedEvents(icd_events, ["code"]),
        text=GroupedEvents(text[["hosp_id", "t", "kind", "text_id"]], ["kind", "text_id"]),
        text_vocab=text_vocab,
        vitals=vitals_grouped,
        preadmission=preadmission,
    )

    aki_state: dict[int, AKIStayState] = {}
    if "aki" in tasks:
        excluded = aki_excluded_stays(store, text)
        aki_state = prepare_aki_state(creatinine, excluded)

    failures = []
    for task in tasks:
        output_dir = Path(args.output_root) / f"eicu_{task}_{args.version_tag}"
        stats = build_task(task, cohort, store, aki_state, args, output_dir, lab_slot_names)
        LOGGER.info(
            "[%s] done: %d samples from %d candidates -> %s",
            task, stats.written, stats.candidates, output_dir,
        )
        if args.verify:
            try:
                if not verify_output(output_dir, args, task):
                    failures.append(task)
            except Exception as exc:  # noqa: BLE001 - never lose a built dataset
                LOGGER.error("[%s] verification crashed (%s); the dataset itself is "
                             "already written and unaffected", task, exc)
                failures.append(task)

    LOGGER.warning(
        "REMINDER: this dataset is on an hour scale. Add the data.time_unit: hours "
        "branch to src/haced/benchmark.py:655,662 before training, otherwise every "
        "Δt feature collapses to 0."
    )
    if failures:
        LOGGER.error("verification failed for: %s", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
