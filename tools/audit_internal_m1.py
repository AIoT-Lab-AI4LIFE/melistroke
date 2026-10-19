#!/usr/bin/env python3
"""Read-only source/cohort audit and frozen CV preparation for M1.

Writes audit artifacts, never edits the canonical cohort, labels or raw data.
Clinical candidates are review flags, not automated relabeling decisions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluate_multihorizon_checkpoint import _load_config
from tools import build_internal_admission_dataset as builder
from src.haced.benchmark import load_haced_bundle
from src.haced.clinical_features import (
    VITAL_RANGES, days, file_sha, save_json, split_digest, timestamp, validate_history, vital_value,
)
from src.haced.cv import iter_grouped_cv_splits


def audit(source_dir, output_dir, config_path):
    cfg, _ = _load_config(str(config_path), "scratch_phobert", None, None, "five_fold")
    bundle = load_haced_bundle(cfg)
    cohort = Path(cfg["data"]["patients_jsonl"])
    digest_before = file_sha(cohort)
    records = list(bundle.records)
    counters, raw_stats = Counter(), Counter()
    raw = builder.load_encounters(Path(source_dir), raw_stats)
    raw_by_id = {str(int(r["treatmentCode"])): r for r in raw}
    encounter_path = cohort.with_name("encounters.jsonl")
    encounters = [json.loads(line) for line in encounter_path.read_text().splitlines() if line.strip()]
    canonical_visits = {str(v["visit_id"]): v for v in encounters}
    flags, by_patient = [], {}
    for visit in encounters:
        ident = str(visit["visit_id"])
        if type(visit.get("acute_stroke_admission")) is not bool:
            raise ValueError("Encounter phenotype must be Boolean.")
        source = raw_by_id.get(ident)
        if source is None:
            raise ValueError(f"Encounter {ident} not found in raw source.")
        expected = builder.clean_vitals(source, Counter())
        for name in VITAL_RANGES:
            original = (visit.get("vitals") or {}).get(name)
            if original is not None and not np.isclose(original, expected.get(name, np.nan), atol=1e-4):
                raise ValueError(f"Raw/built vital mismatch: {ident}/{name}")
        counters["encounters_source_checked"] += 1
        if visit["acute_stroke_admission"]:
            codes = [d["code"].split(":")[-1].replace(".", "") for d in visit["diagnoses_icd"]]
            reason = visit.get("acute_stroke_admission_reason", "")
            if (any(c.startswith(("I620", "I621")) for c in codes)
                    or re.search(r"subdural|epidural", reason, re.I)):
                flags.append({"kind": "stroke_definition_review", "visit_id": ident,
                              "has_other_target_code": any(c.startswith(("I60", "I61", "I63", "I64")) for c in codes),
                              "reason": reason, "decision": "review_required_not_automatically_relabeled"})
            by_patient.setdefault(str(visit["patient_id"]), []).append(visit)
    for visits in by_patient.values():
        visits.sort(key=lambda v: v["admit_time"])
        for old, new in zip(visits, visits[1:]):
            gap = days(timestamp(new["admit_time"]), timestamp(old["discharge_time"]))
            if 0 <= gap <= 7:
                flags.append({"kind": "close_acute_encounters", "previous_visit_id": str(old["visit_id"]),
                              "visit_id": str(new["visit_id"]), "discharge_to_admission_days": gap,
                              "decision": "review_episode_continuation_vs_new_event_no_fixed_washout"})
    for record in records:
        visits = record.get("__input_visits_truncated__", record["input_visits"])
        validate_history(record, visits)
        for visit in visits:
            if str(visit["visit_id"]) == str(record["index_visit_id"]):
                raise ValueError("Index encounter leaked into admission history.")
            original = canonical_visits[str(visit["visit_id"])]
            for key in ("admit_time", "discharge_time", "demographics", "diagnoses_icd", "labs", "vitals", "notes_vi", "acute_stroke_admission"):
                if visit.get(key) != original.get(key):
                    raise ValueError(f"History differs from canonical encounter: {visit['visit_id']}/{key}")
        counters["samples_validated"] += 1
        counters["one_history_visit"] += len(visits) == 1
        for name in VITAL_RANGES:
            counters[f"latest_{name}_valid"] += vital_value(visits[-1], name) is not None
            counters[f"history_{name}_valid"] += any(vital_value(v, name) is not None for v in visits)
        if record.get("event", {}).get("days_to_event") == 0:
            counters["event_at_index"] += 1
    folds = list(iter_grouped_cv_splits(
        bundle.y_raw, bundle.groups, 5, cfg["cv"]["val_ratio"], cfg["cv"]["random_state"],
        strategy="stratified_grouped", masks=bundle.y_masks,
    ))
    archived = ROOT / "results/haced/stroke_internal_admission_v3/HACED_Internal_Admission_PhoBERT_Scratch_5Fold/predictions"
    verified = []
    for fold in folds:
        path = archived / f"preds_fold_{fold.fold_id}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            if set(frame["idx"]) != set(fold.test_idx):
                raise ValueError("Reconstructed fold does not match archived PhoBERT outer test.")
            expected = bundle.groups[frame["idx"].to_numpy(dtype=int)]
            if not np.array_equal(expected.astype(str), frame["patient_id"].astype(str).to_numpy()):
                raise ValueError("Archived patient/sample ordering mismatch.")
            for j, key in enumerate(bundle.label_keys):
                for prefix, arr in (("y_true", bundle.y_raw), ("mask", bundle.y_masks)):
                    if not np.array_equal(frame[f"{prefix}_{key}"], arr[frame["idx"].to_numpy(dtype=int), j]):
                        raise ValueError("Archived labels/masks no longer match cohort.")
            verified.append(fold.fold_id)
    payload = {"version": "m1_cv_v1", "cohort_sha256": digest_before,
               "split_digest": split_digest(bundle.y_raw, bundle.groups, bundle.y_masks),
               "folds": [{"fold_id": f.fold_id, **{f"{part}_idx": getattr(f, f"{part}_idx").tolist()
                          for part in ("train", "val", "test")}} for f in folds]}
    out = Path(output_dir)
    if (out / "folds.json").exists() and json.loads((out / "folds.json").read_text()) != payload:
        raise ValueError("Existing M1 frozen manifest differs. Do not overwrite an experiment's folds.")
    save_json(out / "folds.json", payload)
    result = {"version": "m1_audit_v1", "cohort_sha256": digest_before,
              "encounters_sha256": file_sha(encounter_path), "labels_changed": False,
              "cohort_changed": False, "llm_calls": 0, "raw_load_counts": dict(raw_stats),
              "counts": dict(counters), "archived_outer_folds_verified": verified,
              "clinical_review_counts": dict(Counter(f["kind"] for f in flags)),
              "clinical_adjudication_status": "not_physician_adjudicated_review_flags_are_not_confirmed_errors",
              "training_scope": "controlled_engineering_comparison_on_existing_admission_v3_labels"}
    if file_sha(cohort) != digest_before:
        raise RuntimeError("Canonical cohort changed during audit.")
    save_json(out / "audit.json", result)
    save_json(out / "clinical_review_private.json", flags)
    report = ["# M1 preflight — admission-v3", "", f"Validated {len(records)} samples; raw/source checked {len(encounters)} encounters.",
              f"Archived outer folds verified: {verified}.", "",
              "Canonical data/labels unchanged; no LLM calls. Clinical candidates below are not confirmed label errors.", "",
              "| Review type | Candidates |", "|---|---:|"]
    report += [f"| {kind} | {count} |" for kind, count in result["clinical_review_counts"].items()]
    report += ["", "Review stroke-definition candidates and close acute encounters before making stronger clinical claims.",
               "Do not merge by a fixed washout or relabel based on model predictions.",
               "Any later cohort correction requires rerunning REF and all comparisons on that same corrected cohort.", "",
               "TIME uses only completed history + index clock. TIME_STRUCT additionally uses audited numeric vitals, masks,",
               "carry-forward availability, source-discharge age proxy and observed-only deltas.",
               "No future/index clinical fields, no English notes and no invented measurement timestamps are added.", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(report))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Audit artifacts: {out}; clinical review candidates: {len(flags)} (not automated label changes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="data/raw/BachMai/BN3/benh-an-dot-3-by-code")
    parser.add_argument("--output-dir", default="results/haced/stroke_internal_admission_v3/m1_preflight")
    parser.add_argument("--config", default="configs/haced_stroke_internal_admission.yaml")
    args = parser.parse_args()
    audit(args.source_dir, args.output_dir, args.config)
