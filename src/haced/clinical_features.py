"""Opt-in M1 features. No outcome/index-encounter fields enter this module.

Measurement times are unavailable in BN3. Discharge is an *availability proxy*,
never a claim that a vital/lab was measured at discharge. All clocks use days.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np
import pandas as pd

VERSION = "haced_m1_v1"
VITAL_RANGES = {
    "bloodPressureMax": (50., 300.), "bloodPressureMin": (20., 200.),
    "pulse": (20., 250.), "virBmi": (10., 70.),
}
TIME_NAMES = [
    "admission_age_log_days", "availability_age_log_days", "stay_log_days",
    "previous_discharge_gap_signed_log_days", "has_previous_discharge",
    "known_acute_admission_age_log_days", "has_known_acute_encounter",
]


def m1_mode(config: dict) -> str:
    mode = str(config.get("data", {}).get("m1_features", "off"))
    if mode not in {"off", "time", "time_struct"}:
        raise ValueError(f"Unknown data.m1_features={mode!r}")
    if mode != "off" and config.get("data", {}).get("time_unit", "days") != "days":
        raise ValueError("M1 features require time_unit=days.")
    return mode


def feature_names(mode: str, lab_names) -> list[str]:
    if mode == "off":
        return []
    if mode not in {"time", "time_struct"}:
        raise ValueError(f"Unknown M1 mode: {mode}")
    names = list(TIME_NAMES)
    if mode == "time_struct":
        for name in VITAL_RANGES:
            names += [f"vital_{name}_{suffix}" for suffix in
                      ("z", "observed", "available", "age_log_days", "delta_z", "has_delta")]
        for name in lab_names:
            names += [f"lab_{name}_{suffix}" for suffix in
                      ("available", "age_log_days", "delta_z", "has_delta")]
    return names


def number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", "."))
    except (ValueError, TypeError):
        return None
    return result if np.isfinite(result) else None


def vital_value(visit, name):
    value = number((visit.get("vitals") or {}).get(name))
    low, high = VITAL_RANGES[name]
    if value is None or not low <= value <= high:
        return None
    # Invalid systolic/diastolic ordering is not repaired by swapping values.
    sbp = number((visit.get("vitals") or {}).get("bloodPressureMax"))
    dbp = number((visit.get("vitals") or {}).get("bloodPressureMin"))
    if name in {"bloodPressureMax", "bloodPressureMin"} and sbp and dbp and dbp >= sbp:
        return None
    return value


def visits_of(record, max_visits):
    return list(record.get("__input_visits_truncated__", record.get("input_visits", [])))[:max_visits]


def timestamp(value):
    try:
        result = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    return None if pd.isna(result) else result


def days(later, earlier):
    return (later - earlier).total_seconds() / 86400.


def validate_history(record, visits):
    """Fail closed: M1 currently targets the admission-indexed benchmark only."""
    index = timestamp(record.get("index_time"))
    if index is None or not visits:
        raise ValueError("M1 requires index_time and nonempty completed history.")
    previous = None
    for visit in visits:
        admit, discharge = timestamp(visit.get("admit_time")), timestamp(visit.get("discharge_time"))
        if admit is None or discharge is None or discharge < admit or discharge >= index:
            raise ValueError("M1 admission history must have admit <= discharge < index.")
        if previous is not None and admit < previous:
            raise ValueError("M1 history must be chronologically ordered.")
        previous = admit
    return index


def fit_vital_stats(records, max_visits):
    """Fit on unique historical encounters from the train partition only."""
    values = defaultdict(list)
    seen = set()
    for record in records:
        visits = visits_of(record, max_visits)
        validate_history(record, visits)
        for visit in visits:
            key = (str(record["patient_id"]), str(visit.get("visit_id") or visit.get("admit_time")))
            if key in seen:
                continue
            seen.add(key)
            for name in VITAL_RANGES:
                value = vital_value(visit, name)
                if value is not None:
                    values[name].append(value)
    return {
        "version": VERSION, "fit_scope": "unique_train_history_encounters",
        "vital_names": list(VITAL_RANGES),
        "mean": [float(np.mean(values[n])) if values[n] else 0. for n in VITAL_RANGES],
        "std": [max(float(np.std(values[n])), 1.) if values[n] else 1. for n in VITAL_RANGES],
        "counts": [len(values[n]) for n in VITAL_RANGES],
    }


def validate_stats(stats):
    if stats.get("version") != VERSION or stats.get("vital_names") != list(VITAL_RANGES):
        raise ValueError("M1 vital-stat schema mismatch.")
    for key in ("mean", "std", "counts"):
        arr = np.asarray(stats.get(key), dtype=float)
        if arr.shape != (len(VITAL_RANGES),) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid M1 vital statistics: {key}")
    if np.any(np.asarray(stats["std"]) <= 0):
        raise ValueError("M1 scales must be positive.")


def dataset_kwargs(config, train_records, *, stats=None):
    mode = m1_mode(config)
    options = ({"pair_context_features": True}
               if config.get("training", {}).get("pair_ranking_mode") == "context_logit" else {})
    if config.get("model", {}).get("prediction_head") == "event_time":
        options["event_time_supervision"] = True
    if mode == "off":
        return options
    if stats is None:
        stats = fit_vital_stats(train_records, int(config["data"]["max_visits"]))
    validate_stats(stats)
    return {"m1_features": mode, "m1_stats": stats, **options}


def build_features(record, visits, mode, stats, lab_names, lab_std):
    index = validate_history(record, visits)
    if mode == "time_struct":
        validate_stats(stats)
    rows, previous_discharge, last_acute = [], None, None
    vitals, labs = {}, {}
    for visit in visits:
        admit, discharge = timestamp(visit["admit_time"]), timestamp(visit["discharge_time"])
        if visit.get("acute_stroke_admission") is True:
            last_acute = admit
        log_days = lambda value: np.log1p(max(float(value), 0.)) / 10.
        row = [log_days(days(index, admit)), log_days(days(index, discharge)),
               log_days(days(discharge, admit)),
               (np.sign(days(admit, previous_discharge)) * log_days(abs(days(admit, previous_discharge))))
               if previous_discharge is not None else 0.,
               float(previous_discharge is not None),
               log_days(days(index, last_acute)) if last_acute is not None else 0.,
               float(last_acute is not None)]
        if mode == "time_struct":
            for j, name in enumerate(VITAL_RANGES):
                value = vital_value(visit, name)
                old = vitals.get(name)
                delta = (value - old[0]) / stats["std"][j] if value is not None and old else 0.
                if value is not None:
                    vitals[name] = (value, discharge)
                current = vitals.get(name)
                row += [(current[0] - stats["mean"][j]) / stats["std"][j] if current else 0.,
                        float(value is not None), float(current is not None),
                        log_days(days(index, current[1])) if current else 0.,
                        delta, float(value is not None and old is not None)]
            current_labs = {str(x.get("name")): number(x.get("value")) for x in visit.get("labs", [])}
            for j, name in enumerate(lab_names):
                value, old = current_labs.get(name), labs.get(name)
                delta = (value - old[0]) / max(float(lab_std[j]), 1e-6) if value is not None and old else 0.
                if value is not None:
                    labs[name] = (value, discharge)
                current = labs.get(name)
                row += [float(current is not None), log_days(days(index, current[1])) if current else 0.,
                        delta, float(value is not None and old is not None)]
        rows.append(row)
        previous_discharge = discharge
    result = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(result).all() or result.shape[1] != len(feature_names(mode, lab_names)):
        raise ValueError("Nonfinite or malformed M1 features.")
    return result, index


def split_digest(y, groups, masks=None):
    digest = hashlib.sha256()
    for array in (np.asarray(y, dtype=np.float32), np.asarray(groups, dtype=np.int64),
                  np.asarray(masks if masks is not None else np.ones_like(y), dtype=np.float32)):
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def check_contract(saved, expected):
    """Compare input/fold contracts, not runtime flags such as --resume."""
    keys = ("version", "mode", "feature_names", "vital_stats", "lab_names", "lab_mean", "lab_std",
            "cohort_sha256", "train_idx", "val_idx", "test_idx", "icd_codes", "include_icd_other_bucket")
    if not saved or any(saved.get(k) != expected.get(k) for k in keys):
        raise ValueError("M1 checkpoint contract differs: data/folds/features/statistics.")
    for section in ("data", "model"):
        if saved["config"].get(section) != expected["config"].get(section):
            raise ValueError(f"M1 checkpoint {section} config differs.")
    for key in ("max_note_tokens", "max_note_chunks"):
        if saved["config"]["training"].get(key) != expected["config"]["training"].get(key):
            raise ValueError("M1 note tokenization contract differs.")


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, payload):
    import os
    import tempfile
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(content)
        temporary = handle.name
    os.replace(temporary, path)
