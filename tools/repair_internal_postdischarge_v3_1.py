#!/usr/bin/env python3
"""Create an audited, source-reviewed v3.1 copy of the post-discharge cohort.

This is a deterministic repair pass over v3. It does not call an LLM and never
edits v3. It corrects a small set of source-verified onset-time/transition
errors, masks outcome windows affected by uncertain transition adjudication or
potential stroke records with missing discharge time, then rechecks the full
cohort and writes a case-level audit trail.

Clinical uncertainty is represented by label_masks=0 for only the horizons
that could be affected; the required encounter phenotype remains boolean.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

try:
    from tools import build_internal_admission_dataset as admission
    from tools import build_internal_postdischarge_dataset as postdischarge
except ModuleNotFoundError:
    import build_internal_admission_dataset as admission
    import build_internal_postdischarge_dataset as postdischarge


HORIZONS = (7, 30, 90)
HORIZON_KEYS = {h: f"stroke_{h}d" for h in HORIZONS}
NEW_SCHEMA = "internal_stroke_postdischarge_v3_1"

# Every override below was checked against the Vietnamese raw record. Times
# are onset/recognition proxies, not a claim that the raw note supplied a
# precise clock time. ``event_time_precision`` records that distinction.
MANUAL_CASES: dict[str, dict[str, Any]] = {
    "6249958": {
        "action": "exclude_pre_index_onset",
        "reason": "The note says onset was 6 days before 2026-04-27 admission; the prior completed encounter was discharged 2026-04-25. This is continuation/onset before index discharge, not a post-discharge event.",
        "raw_quote": "Cách vào viện 6 ngày, bệnh nhân đột ngột xuất hiện yếu nửa người phải kèm nói khó",
    },
    "6205278": {
        "action": "uncertain_transition",
        "reason": "The note's reported 5-day symptom duration conflicts with the previous discharge on 2026-04-16 and the current admission on 2026-04-18; imaging supports infarction but chronology does not establish a new post-discharge onset.",
        "raw_quote": "cách 5 ngày nay",
    },
    "6226365": {
        "action": "uncertain_transition",
        "reason": "The note describes progressive symptoms beginning months earlier while MRI mentions a small acute infarct; the record does not establish when the acute lesion began relative to the index discharge.",
        "raw_quote": "Cách vào viện 4 tháng bệnh nhân có biểu hiện tê bì tứ chi",
    },
    "6197277": {
        "action": "uncertain_transition",
        "reason": "The record describes residual deficit from a prior large stroke and has a date typo; it does not document an independent new stroke episode after the prior discharge.",
        "raw_quote": "di chứng đột quị cũ",
    },
    "5975646": {
        "action": "exclude_current_followup_not_acute",
        "reason": "The current short encounter describes discharge one month earlier after hemorrhagic stroke with residual weakness/paresthesia; there is no new deficit, new imaging, or acute onset in this record. The prior LLM rationale invented a new brainstem hemorrhage.",
        "raw_quote": "beejunh nhân điều trị tại VTK ra viện cách 1 tháng , chẩn đoán XHN di chứng yếu người trái, tê rát nhiều",
    },
    "5883684": {
        "action": "uncertain_transition",
        "reason": "The same sensory symptoms began before the 2026-02-24 discharge under a TIA diagnosis; the 2026-02-25 note says symptoms worsened but NIHSS is 0 and no acute infarct imaging is supplied. The I63 code does not establish a distinct post-discharge stroke by itself.",
        "raw_quote": "Bệnh nhân cách 4 ngày xuất hiện tê bì nửa người trái, nói ngọng, vào viện chẩn đoán: Cơn TIA- ABCD2 2 điểm ra viện ngày 24/2. Ngày nay tê bì nửa người trái tăng lên -> vào trung tâm đột quy",
    },
    "6206862": {
        "action": "uncertain_transition",
        "reason": "MRI describes acute/subacute infarcts during a documented recheck, but the source does not give a new symptom onset or establish when the lesions arose relative to the 2026-04-14 discharge. Keep the acute imaging evidence but mask post-discharge outcome windows.",
        "raw_quote": "bênh nhân có tiền sử nhồi máu não đa ổ ngày nay tái khám",
    },
    "6359693": {
        "action": "uncertain_transition",
        "reason": "The record is labeled a stroke recheck and MRI shows acute infarcts, but the source does not document a new onset date. The prior acute stroke discharge was 2026-05-01; the LLM's '2 weeks before admission' chronology would place onset at or before that discharge.",
        "raw_quote": "nhồi máu não tái khám",
    },
    "6479132": {
        "action": "uncertain_transition",
        "reason": "The 2026-06-05 record is a recheck with residual left weakness; MRI spectroscopy describes an acute basal ganglia hematoma, but there is no new onset date and the prior hemorrhage admission ended 2026-05-22. The source cannot distinguish a new post-discharge hemorrhage from evolution of the recent bleed.",
        "raw_quote": "tái khám",
    },
    "6591318": {
        "action": "set_event_time",
        "event_time": "2026-06-18 00:00:00",
        "precision": "date_only",
        "reason": "The source documents new left hemiparesis onset on 2026-06-18. The encounter was admitted 2026-06-23; onset is 2.6 days after the 2026-06-15 index discharge, so the 7-day label changes from negative to positive.",
        "raw_quote": "khoảng ngày 18/6/2026 xuất hiện yếu nửa người trái",
    },
    "6462474": {
        "action": "set_event_time",
        "event_time": "2026-05-29 00:00:00",
        "precision": "date_only",
        "reason": "The source documents new stroke onset on 2026-05-29. This is within 90 days of the 2026-03-03 discharge even though encounter admission is 2026-06-02, just beyond 90 days.",
        "raw_quote": "Ngày 29/05/2026 bệnh nhân xuất hiện yếu 1/2 người trái, nói khó",
    },
    "6489868": {
        "action": "set_event_time_and_mask_boundary",
        "event_time": "2026-06-07 00:00:00",
        "precision": "date_only_boundary_uncertain",
        "mask_horizon": 30,
        "reason": "The note dates a new acute infarct to 2026-06-07 but supplies no onset time. The 30-day cutoff from the prior 2026-05-08 09:52 discharge falls on that same calendar date, so 30-day status is interval-uncertain; 90-day remains positive.",
        "raw_quote": "Ngày 7/6/2026, bệnh nhân thức dậy đột ngột liệt nửa người bên trái",
    },
    "6309998": {
        "action": "set_event_time",
        "event_time": "2026-05-11 00:00:00",
        "precision": "date_only_recognition_proxy",
        "reason": "The source documents new neurological deterioration and acute infarcts recognized on 2026-05-11 during the encounter; encounter admission 2026-05-08 is an early proxy. The onset/recognition date remains within 7 days of the preceding discharge.",
        "raw_quote": "ngày 11/5/2026 bệnh nhân tiếp xúc chậm, chụp MRI sọ não: Hình ảnh các ổ nhồi máu cấp",
    },
    "6399289": {
        "action": "repair_reason_only",
        "reason": "The note distinguishes an older deficit described as 21 days before admission from a new sudden right hemiparesis during current daily activity, with MRI-confirmed hemorrhage. The LLM rationale attached the old timing to the current event. Retain the confirmed event at encounter admission time.",
        "raw_quote": "Ngày nay, bệnh nhân đang sinh hoạt, đột ngột xuất hiện liệt 1/2 người bên phải, tăng dần",
    },
    "5858174": {
        "action": "retain_positive_date_typo",
        "reason": "The note's onset-year typo (2016) is contradicted by explicit last-known-well and focal onset on 2026-02-14 plus acute infarct/thrombectomy in the same encounter. Keep the acute event; do not use the erroneous year.",
        "raw_quote": "lần cuối cùng gặp bệnh nhân bình thường là 9h 14/2/2026",
    },
    "6509390": {
        "action": "retain_positive_date_typo",
        "reason": "The narrative has an inconsistent year, but describes a new focal deficit on June 10 and MRI-confirmed acute infarction in the current encounter. Retain encounter admission as the conservative event-time proxy.",
        "raw_quote": "người bệnh đột nhiên xuất hiện nói khó yếu 1/2 người phải từ khoảng 04 giờ sáng ngày 10/06/2024",
    },
}

FOLLOWUP_RE = re.compile(
    r"(tái\s*khám|khám\s*lại|theo\s*hẹn|follow[ -]?up|recheck|"
    r"phục\s*hồi\s*chức\s*năng|đang\s*điều\s*trị|điều\s*trị\s*tiếp|"
    r"di\s*chứng|residual|sequela|ra\s*viện\s*\d+\s*(?:ngày|tuần|tháng)|"
    r"(?:\d+\s*)?(?:tháng|tuần)\s*(?:trước|nay)|"
    r"(?:đột\s*quỵ|nhồi\s*máu\s*não|xuất\s*huyết\s*não)\s+từ\s+tháng\s+\d+)",
    re.IGNORECASE,
)
ACUTE_NEW_RE = re.compile(
    r"(đột\s*ngột|xuất\s*hiện|khởi\s*phát|"
    r"ngày\s*\d{1,2}[/-]\d{1,2}(?:[/-]\d{4})?.{0,80}(?:liệt|yếu|nói\s*khó|nhồi\s*máu|xuất\s*huyết)|"
    r"acute\s+(?:infarct|hemorrhage)|new\s+onset)", re.IGNORECASE,
)
STROKE_CONTEXT_RE = re.compile(
    r"(đột\s*quỵ|nhồi\s*máu\s*não|xuất\s*huyết\s*não|chảy\s*máu\s*não|"
    r"tai\s*biến\s*mạch|cerebral\s*infarct|intracranial\s*hemorrhage|stroke)",
    re.IGNORECASE,
)
FOCAL_RE = re.compile(
    r"(liệt|yếu\s*nửa\s*người|nói\s*khó|thất\s*ngôn|méo\s*miệng|"
    r"hemiparesis|hemiplegia|aphasia|dysarthria)", re.IGNORECASE,
)


def parse_dt(value: Any) -> datetime | None:
    return admission.parse_time(value)


def raw_id(record: dict) -> str:
    value = admission.nfc(record.get("treatmentCode"))
    return str(int(value)) if value.isdigit() else value


def dump_json(path: Path, payload: Any) -> None:
    admission.atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    admission.atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def source_note(record: dict) -> str:
    fields = [admission.nfc(record.get(k)) for k in admission.TEXT_FIELDS]
    fields += [admission.nfc(record.get(k)) for k in ("subclinicalResult", "icdName", "icdText", "inIcdName")]
    return "\n".join(x for x in fields if x)


def stats_for(samples: list[dict], minimum_class_count: int) -> dict:
    result = {}
    for h in HORIZONS:
        key = HORIZON_KEYS[h]
        observed = [s for s in samples if s["label_masks"][key]]
        positives = sum(int(s["labels"][key]) for s in observed)
        negatives = len(observed) - positives
        result[key] = {
            "observed": len(observed), "positive": positives, "negative": negatives,
            "prevalence": positives / len(observed) if observed else None,
            "recommended_for_5fold": min(positives, negatives) >= minimum_class_count,
            "minimum_class_count": minimum_class_count,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/raw/BachMai/BN3/benh-an-dot-3-by-code"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/internal_stroke_postdischarge_v3"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/internal_stroke_postdischarge_v3_1"))
    parser.add_argument("--minimum-5fold-class-count", type=int, default=20)
    args = parser.parse_args()

    source, original, output = args.source_dir.resolve(), args.input_dir.resolve(), args.output_dir.resolve()
    if not source.is_dir() or not (original / "encounters.jsonl").is_file():
        raise SystemExit("Raw source or v3 input directory is missing")
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output}")
    staging = output.with_name(output.name + ".staging")
    if staging.exists():
        raise SystemExit(f"Refusing to overwrite existing staging directory: {staging}")

    print("[1/6] loading canonical v3 and raw source", flush=True)
    encounters = [json.loads(line) for line in (original / "encounters.jsonl").read_text(encoding="utf-8").splitlines()]
    samples = [json.loads(line) for line in (original / "patients_multihorizon.jsonl").read_text(encoding="utf-8").splitlines()]
    enc_by_id = {str(int(row["visit_id"])): row for row in encounters}
    by_pid: dict[int, list[dict]] = defaultdict(list)
    for row in encounters:
        by_pid[int(row["patient_id"])].append(row)
    for values in by_pid.values():
        values.sort(key=lambda e: (parse_dt(e["admit_time"]), int(e["visit_id"])))
    sample_by_pid: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        sample_by_pid[int(sample["patient_id"])].append(sample)

    raw_records = admission.load_encounters(source, Counter())
    raw_by_id = {raw_id(row): row for row in raw_records}
    missing_discharge: list[dict] = []
    excluded_incomplete_review = [
        {
            "visit_id": "5965583", "decision": "exclude_not_new_stroke",
            "reason": "ICD I69.3 is sequela/history and the encounter is for dental bleeding; no new neurologic event is documented.",
            "raw_quote": "Cách đây 5 ngày , BN bị chảy máu chân răng . Bn chưa đt gì , khám RHM BM",
        },
        {
            "visit_id": "5965962", "decision": "exclude_pre_index_or_continuation",
            "reason": "The source explicitly says the stroke dates from February 2026 and the patient is continuing prescribed treatment; it does not support a new March event.",
            "raw_quote": "Người bệnh đột quỵ não từ tháng 2/2026 đang dùng thuốc theo đơn bệnh viện",
        },
        {
            "visit_id": "6502392", "decision": "exclude_history_only",
            "reason": "The only stroke-related source is past medical history; there is no current stroke diagnosis, acute syndrome, or imaging evidence.",
            "raw_quote": "nhồi máu não",
        },
    ]
    excluded_incomplete_ids = {item["visit_id"] for item in excluded_incomplete_review}
    for row in raw_records:
        if parse_dt(row.get("outTime")) or not parse_dt(row.get("inTime")):
            continue
        if raw_id(row) in excluded_incomplete_ids:
            continue
        _, neuro = admission.extract_imaging(row.get("subclinicalResult"))
        ev = admission.deterministic_event_evidence(row, neuro)
        broad_candidate = bool(ev["icd_target"] or ev["target_text"] or ev["focal_text"] or ev["positive_neuroimaging"])
        if not broad_candidate:
            continue
        note = source_note(row)
        has_stroke = bool(STROKE_CONTEXT_RE.search(note) or ev["icd_target"])
        has_focal = bool(FOCAL_RE.search(note) or ev["focal_text"])
        has_acute_new = bool(ACUTE_NEW_RE.search(note) or (ev["positive_neuroimaging"] and ev["acute_text"]))
        followup_without_new_onset = bool(FOLLOWUP_RE.search(note) and not has_acute_new)
        independently_supported_candidate = bool(
            ev["icd_target"]
            or ev["positive_neuroimaging"]
            or (ev["target_text"] and has_focal)
            or (has_acute_new and has_stroke)
        )
        if not has_stroke or not independently_supported_candidate or followup_without_new_onset:
            continue
        pid_text = admission.nfc(row.get("patientCode"))
        if not pid_text.isdigit():
            continue
        pid = int(pid_text)
        event_time = parse_dt(row.get("inTime"))
        if not by_pid.get(pid):
            continue
        # Record only unresolved candidates with at least one sample whose
        # observed-negative horizon intersects the possible event time.
        affected = []
        for sample in sample_by_pid.get(pid, []):
            index = parse_dt(sample["index_time"])
            if not index or event_time <= index:
                continue
            horizons = []
            for h in HORIZONS:
                key = HORIZON_KEYS[h]
                if index < event_time <= index + timedelta(days=h) and sample["label_masks"][key] and not sample["labels"][key]:
                    horizons.append(h)
            if horizons:
                affected.append({"sample_id": sample["sample_id"], "horizons": horizons})
        if affected:
            missing_discharge.append({
                "visit_id": raw_id(row), "patient_id": pid, "admit_time": admission.nfc(row.get("inTime")),
                "icd_codes": [raw for _, raw in admission.icd_codes_of(row)],
                "deterministic_evidence": ev, "acute_new_signal": has_acute_new,
                "followup_signal": bool(FOLLOWUP_RE.search(note)),
                "decision": "mask_as_unresolved_outcome_candidate",
                "affected_samples": affected,
                "rationale": "Raw record has no outTime and source does not establish a reliable new-vs-old event relation; ICD/text flags are used only to trigger review/masking, never as a positive label.",
            })

    print("[2/6] applying source-verified encounter corrections", flush=True)
    audit_cases = []
    event_time_overrides: dict[str, datetime] = {}
    unknown_transition_ids: set[str] = set()
    boundary_masks: dict[str, set[int]] = defaultdict(set)
    for ident, case in MANUAL_CASES.items():
        if ident not in raw_by_id or ident not in enc_by_id:
            raise SystemExit(f"Manual review case {ident} missing from raw or v3 artifacts")
        source = " ".join(source_note(raw_by_id[ident]).split()).casefold()
        quote = " ".join(case["raw_quote"].split()).casefold()
        if quote not in source:
            raise SystemExit(f"Manual review quote is not a literal raw-source span: encounter={ident}")
        encounter = enc_by_id[ident]
        patient_id = int(encounter["patient_id"])
        evidence = encounter.setdefault("new_postdischarge_stroke_evidence", {})
        action = case["action"]
        if action == "exclude_pre_index_onset":
            encounter["new_postdischarge_stroke"] = False
            encounter["new_postdischarge_stroke_reason"] = "source_review_onset_before_prior_discharge"
            evidence.update({"new_postdischarge_stroke": False, "relation": "onset_before_or_at_previous_discharge"})
        elif action == "exclude_current_followup_not_acute":
            encounter["new_postdischarge_stroke"] = False
            encounter["new_postdischarge_stroke_reason"] = "source_review_prior_stroke_followup_without_new_acute_event"
            evidence.update({"new_postdischarge_stroke": False, "relation": "same_episode_or_continuation"})
            encounter["acute_stroke_admission"] = False
            encounter["acute_stroke_admission_reason"] = "source_review_followup_of_prior_hemorrhage_without_current_acute_event"
            acute_evidence = encounter.setdefault("acute_stroke_admission_evidence", {})
            acute_evidence.update({
                "acute_stroke_admission": False, "subtype": "none",
                "reason": "Source note documents residual deficits after a hemorrhage discharged one month earlier; no current acute onset or new imaging is present.",
                "source_review": {"decision": action, "reason": case["reason"], "raw_quote": case["raw_quote"]},
            })
        elif action == "uncertain_transition":
            encounter["new_postdischarge_stroke"] = False
            encounter["new_postdischarge_stroke_reason"] = "source_review_uncertain_transition_mask_outcome"
            evidence.update({"new_postdischarge_stroke": False, "relation": "uncertain"})
            unknown_transition_ids.add(ident)
        elif action in {"set_event_time", "set_event_time_and_mask_boundary"}:
            if not encounter.get("new_postdischarge_stroke"):
                raise SystemExit(f"Expected a positive event encounter for onset correction {ident}")
            event_time_overrides[ident] = parse_dt(case["event_time"])
            evidence["audited_event_time"] = case["event_time"]
            evidence["event_time_precision"] = case["precision"]
            if action == "set_event_time_and_mask_boundary":
                boundary_masks[ident].add(int(case["mask_horizon"]))
        elif action == "repair_reason_only":
            encounter["new_postdischarge_stroke_reason"] = case["reason"]
            evidence["reason"] = case["reason"]
        elif action in {"retain_positive_date_typo"}:
            if not encounter.get("new_postdischarge_stroke"):
                raise SystemExit(f"Expected a positive encounter for retained case {ident}")
        evidence["source_review"] = {
            "decision": action, "reason": case["reason"], "raw_quote": case["raw_quote"],
            "review_basis": "manual source-record review; no LLM output used for this override",
        }
        audit_cases.append({"visit_id": ident, "patient_id": patient_id, **case})

    for item in excluded_incomplete_review:
        ident = item["visit_id"]
        if ident not in raw_by_id:
            raise SystemExit(f"Reviewed incomplete-outTime exclusion missing from raw source: {ident}")
        raw_text = " ".join(source_note(raw_by_id[ident]).split()).casefold()
        if " ".join(item["raw_quote"].split()).casefold() not in raw_text:
            raise SystemExit(f"Incomplete-outTime review quote is not literal for {ident}")

    # Mirror the corrected encounter-level outcome metadata into every
    # longitudinal input copy. These fields are audit metadata (not modalities),
    # but keeping copies identical avoids contradictory cohort artifacts.
    outcome_fields = (
        "acute_stroke_admission", "acute_stroke_admission_reason", "acute_stroke_admission_evidence",
        "new_postdischarge_stroke", "new_postdischarge_stroke_reason",
        "new_postdischarge_stroke_evidence",
    )
    for sample in samples:
        sample["schema_version"] = NEW_SCHEMA
        for visit in sample["input_visits"]:
            current = enc_by_id.get(str(int(visit["visit_id"])))
            if current is None:
                raise SystemExit(f"Input visit {visit['visit_id']} absent from encounters.jsonl")
            for field in outcome_fields:
                if field in current:
                    visit[field] = current[field]

    # Every transition adjudication that remained uncertain despite being a
    # completed acute-stroke encounter is retained as boolean false but its
    # affected outcome windows are no longer asserted to be true negatives.
    transition_unknowns = []
    for encounter in encounters:
        ident = str(int(encounter["visit_id"]))
        if ident in unknown_transition_ids:
            continue
        ev = encounter.get("new_postdischarge_stroke_evidence") or {}
        if not encounter.get("acute_stroke_admission") or encounter.get("new_postdischarge_stroke"):
            continue
        if ev.get("relation") != "uncertain":
            continue
        pid = int(encounter["patient_id"])
        admit = parse_dt(encounter["admit_time"])
        prior = [e for e in by_pid[pid] if parse_dt(e["discharge_time"]) and parse_dt(e["discharge_time"]) < admit]
        if not prior:
            continue
        unknown_transition_ids.add(ident)
        ev["source_review"] = {
            "decision": "mask_uncertain_transition_outcome",
            "reason": "v3 transition adjudication was explicitly uncertain; do not train/evaluate affected negative horizons as confirmed negatives.",
            "review_basis": "source-based conservative label masking",
        }
        transition_unknowns.append({"visit_id": ident, "patient_id": pid, "admit_time": encounter["admit_time"], "reason": ev.get("reason")})

    # An onset-date review list is the only source for the corrected event time;
    # otherwise the original encounter admission timestamp remains the proxy.
    event_times: dict[int, list[tuple[datetime, str]]] = defaultdict(list)
    unknown_times: dict[int, list[tuple[datetime, str]]] = defaultdict(list)
    for encounter in encounters:
        ident = str(int(encounter["visit_id"]))
        admit = parse_dt(encounter["admit_time"])
        if encounter.get("new_postdischarge_stroke"):
            when = event_time_overrides.get(ident, admit)
            if when:
                event_times[int(encounter["patient_id"])].append((when, ident))
        elif ident in unknown_transition_ids and admit:
            unknown_times[int(encounter["patient_id"])].append((admit, ident))
    for item in missing_discharge:
        unknown_times[int(item["patient_id"])].append((parse_dt(item["admit_time"]), item["visit_id"]))

    raw_missing_outtime_total = sum(not parse_dt(row.get("outTime")) for row in raw_records)
    print(
        f"[3/6] recomputing labels from audited event times; uncertain transition encounters="
        f"{len(unknown_transition_ids)}, unresolved missing-outTime records={len(missing_discharge)}", flush=True,
    )
    # Recompute outcome vectors without changing index/input histories/splits.
    original_masks_by_sample = {s["sample_id"]: dict(s["label_masks"]) for s in samples}
    for sample in samples:
        pid = int(sample["patient_id"])
        index = parse_dt(sample["index_time"])
        censor = parse_dt(sample["followup"]["censor_time"])
        known_events = sorted((t, ident) for t, ident in event_times.get(pid, []) if index < t)
        possible_events = sorted((t, ident) for t, ident in unknown_times.get(pid, []) if index < t)
        first_known = known_events[0] if known_events else None
        event_record = {
            "first_event_time": admission.iso(first_known[0]) if first_known else None,
            "first_event_visit_id": int(first_known[1]) if first_known else None,
            "first_event_subtype": None,
            "days_to_event": round((first_known[0] - index).total_seconds() / 86400, 6) if first_known else None,
            "time_definition": "new_acute_stroke_encounter_admission_inTime",
        }
        if first_known:
            event_record["first_event_subtype"] = (
                (enc_by_id.get(first_known[1], {}).get("acute_stroke_admission_evidence") or {}).get("subtype")
            )
            if first_known[1] in event_time_overrides:
                precision = MANUAL_CASES[first_known[1]]["precision"]
                event_record["time_definition"] = (
                    "source_reviewed_stroke_recognition_date_only"
                    if "recognition" in precision else "source_reviewed_symptom_onset_date_only"
                )
        sample["event"] = event_record
        labels, masks = {}, {}
        for h in HORIZONS:
            key = HORIZON_KEYS[h]
            cutoff = index + timedelta(days=h)
            definite = first_known is not None and first_known[0] <= cutoff
            uncertain_inside = any(t <= cutoff for t, _ in possible_events)
            labels[key] = int(definite)
            if definite:
                masks[key] = 1
            elif uncertain_inside:
                masks[key] = 0
            else:
                masks[key] = int(censor is not None and censor >= cutoff)
            # Date-only onset on the same calendar day as cutoff cannot be
            # classified relative to the exact cutoff clock time.
        for ident, horizons in boundary_masks.items():
            if first_known and first_known[1] == ident:
                for h in horizons:
                    cutoff = index + timedelta(days=h)
                    # Only ambiguous when the date-only onset interval and
                    # the exact horizon cutoff fall on the same calendar day.
                    # Earlier/later cutoffs have a known binary relation.
                    if cutoff.date() == event_time_overrides[ident].date():
                        labels[HORIZON_KEYS[h]] = 0
                        masks[HORIZON_KEYS[h]] = 0
        sample["labels"], sample["label_masks"] = labels, masks
        public_history = sample["input_visits"]
        sample["hard_negative_tags"] = postdischarge._hard_negative_tags(public_history, labels, masks)
    newly_masked_cells = sum(
        bool(original_masks_by_sample[s["sample_id"]].get(key, 0)) and not bool(s["label_masks"].get(key, 0))
        for s in samples for key in s["label_masks"]
    )

    print("[4/6] auditing complete cohort and preserving source artifacts", flush=True)
    support = stats_for(samples, args.minimum_5fold_class_count)
    split = json.loads((original / "split.json").read_text(encoding="utf-8"))
    # Preserve the exact patient-level split and recalculate only its sample index.
    split["samples"] = {k: [] for k in ("train", "val", "test")}
    for sample in samples:
        split["samples"][sample["split"]].append(sample["sample_id"])
    patients_by_pid = {pid: rows for pid, rows in by_pid.items()}
    failures = Counter()
    seen_samples = set()
    for sample in samples:
        if sample["sample_id"] in seen_samples:
            failures["duplicate_sample_id"] += 1
        seen_samples.add(sample["sample_id"])
        if sample["index_time_definition"] != "index_encounter_discharge_outTime":
            failures["wrong_index_time_definition"] += 1
        if sample["input_visits"][-1]["visit_id"] != sample["index_visit_id"]:
            failures["index_visit_not_last"] += 1
        labs = [sample["labels"][HORIZON_KEYS[h]] for h in HORIZONS]
        if labs != sorted(labs):
            failures["nonmonotonic_labels"] += 1
        for h in HORIZONS:
            key = HORIZON_KEYS[h]
            if sample["labels"][key] and not sample["label_masks"][key]:
                failures["positive_without_observation"] += 1
        index_time = parse_dt(sample["index_time"])
        if sample["event"]["first_event_time"] and parse_dt(sample["event"]["first_event_time"]) <= index_time:
            failures["event_not_after_index_discharge"] += 1
        if sample["is_last_observed_discharge"] and any(sample["label_masks"].values()) and not any(sample["labels"].values()):
            failures["last_discharge_negative_observed"] += 1
    patients = {int(s["patient_id"]) for s in samples}
    split_patients = split.get("patients", {})
    flat = [int(p) for vals in split_patients.values() for p in vals]
    if len(flat) != len(set(flat)) or set(flat) != patients:
        failures["patient_split_not_disjoint_or_complete"] += 1
    # Independent relabeling must not alter the modalities, IDs, histories,
    # anchor dates, or patient partitions. Only outcome metadata may change.
    old_by_id = {json.loads(line)["sample_id"]: json.loads(line) for line in (original / "patients_multihorizon.jsonl").read_text(encoding="utf-8").splitlines()}
    for sample in samples:
        old = old_by_id[sample["sample_id"]]
        for key in ("patient_id", "index_visit_id", "index_time", "split"):
            if sample[key] != old[key]:
                failures[f"unexpected_non_outcome_change_{key}"] += 1
        old_visits = {str(int(v["visit_id"])): v for v in old["input_visits"]}
        for visit in sample["input_visits"]:
            old_visit = old_visits[str(int(visit["visit_id"]))]
            for field in outcome_fields:
                old_visit.pop(field, None)
            visit_without_outcome = {k: v for k, v in visit.items() if k not in outcome_fields}
            if visit_without_outcome != old_visit:
                failures["unexpected_modality_or_history_change"] += 1
    if failures:
        raise SystemExit(f"v3.1 validation failed: {dict(failures)}")

    old_audit = json.loads((original / "modality_audit.json").read_text(encoding="utf-8"))
    old_audit["schema_version"] = NEW_SCHEMA
    old_audit["label_stats"] = support
    old_audit["acute_stroke_admissions"] = sum(bool(e.get("acute_stroke_admission")) for e in encounters)
    old_audit["new_postdischarge_stroke_encounters"] = sum(bool(e.get("new_postdischarge_stroke")) for e in encounters)
    old_audit["all_zero_mask_samples"] = sum(not any(s["label_masks"].values()) for s in samples)
    old_audit["hard_negative_candidates"] = sum(bool(s["hard_negative_tags"].get("hard_negative_candidate")) for s in samples)
    old_audit["outcome_source_review"] = {
        "llm_used_for_repair": False,
        "manual_cases": len(audit_cases),
        "uncertain_transition_encounters_masked": len(unknown_transition_ids),
        "missing_outTime_unresolved_candidates_masked": len(missing_discharge),
        "raw_encounters_missing_outTime": raw_missing_outtime_total,
        "newly_masked_negative_horizon_cells": newly_masked_cells,
        "note": "See outcome_review.json for case-level provenance. No uncertain candidate was promoted to positive from ICD alone.",
    }
    # These two counters were stale admission-v3 diagnostics copied by the v3
    # builder; they did not describe the post-discharge selection process.
    for key in ("patients_dropped_less_than_two_visits", "samples_skipped_no_completed_history"):
        old_audit.get("builder_stats", {}).pop(key, None)
    old_audit["failures"] = {}

    semantic_audit = json.loads((original / "semantic_audit.json").read_text(encoding="utf-8"))
    semantic_audit["source_review"] = old_audit["outcome_source_review"]

    print("[5/6] writing v3_1 to a new directory", flush=True)
    shutil.copytree(original, staging)
    for row in encounters:
        ident = str(int(row["visit_id"]))
        case = MANUAL_CASES.get(ident)
        if case:
            row.setdefault("new_postdischarge_stroke_evidence", {}).setdefault("source_review", {
                "decision": case["action"], "reason": case["reason"], "raw_quote": case["raw_quote"],
                "review_basis": "manual source-record review; no LLM output used for this override",
            })
    dump_jsonl(staging / "encounters.jsonl", encounters)
    dump_jsonl(staging / "patients_multihorizon.jsonl", samples)
    dump_json(staging / "split.json", split)
    dump_json(staging / "label_stats.json", support)
    dump_json(staging / "modality_audit.json", old_audit)
    dump_json(staging / "semantic_audit.json", semantic_audit)
    review = {
        "schema_version": NEW_SCHEMA,
        "method": "source-based deterministic manual review and conservative outcome masking; no Qwen calls",
        "manual_cases": audit_cases,
        "uncertain_completed_transition_encounters": transition_unknowns,
        "missing_outTime_unresolved_candidates": missing_discharge,
        "raw_encounters_missing_outTime": raw_missing_outtime_total,
        "missing_outTime_candidates_manually_excluded": excluded_incomplete_review,
        "known_limits": [
            "This is not a physician-adjudicated gold standard; ambiguous windows remain masked for clinician review.",
            "Only cases flagged by source-level chronology/evidence checks were manually reviewed in detail; all cohort rows received structural integrity checks.",
            "For non-reviewed event records, encounter admission remains the event-time proxy, so onset-to-admission delay can still cause horizon misclassification.",
        ],
    }
    dump_json(staging / "outcome_review.json", review)
    manifest_path = staging / "cohort_manifest.md"
    manifest = manifest_path.read_text(encoding="utf-8")
    manifest = manifest.replace("# internal_stroke_postdischarge_v3", f"# {NEW_SCHEMA}")
    manifest = manifest.replace(
        "- Event time: future acute-stroke encounter admission (`inTime`), not an inferred onset date.",
        "- Event time: source-reviewed onset/recognition date when available; otherwise encounter admission (`inTime`) remains a proxy.",
    )
    manifest = manifest.replace(
        f"- LLM enabled: True; model=qwen3.5-35b-a3b.",
        "- English translations and v3 semantic adjudications are inherited from source-validated v3; this repair pass made no LLM calls.",
    )
    table = (
        "## Horizon support\n\n"
        "| horizon | observed | positive | negative | prevalence | 5-fold support |\n"
        "|---|---:|---:|---:|---:|:---:|\n"
    )
    for key, row in support.items():
        table += f"| {key} | {row['observed']} | {row['positive']} | {row['negative']} | {row['prevalence']:.6f} | {row['recommended_for_5fold']} |\n"
    manifest = re.sub(r"## Horizon support\n.*?(?=\n## |\Z)", table.rstrip(), manifest, flags=re.S)
    manifest += (
        "\n\n## v3.1 source review\n\n"
        "- Encounter phenotypes and translations remain copied from source-validated v3; no LLM was used for repair.\n"
        "- Source-verified symptom-onset dates replace encounter admission time for reviewed recurrent events where available.\n"
        "- Explicitly uncertain transitions and unresolved post-discharge candidates with missing discharge time mask affected negative horizons.\n"
        "- The event Boolean remains true/false; uncertainty is carried by the existing per-horizon `label_masks`.\n"
        "- See `outcome_review.json` for case-level source evidence, decisions, and limitations.\n"
        "- v3 is unchanged; v3.1 is the new audited copy.\n"
        "\n- Some horizon masks are intentionally non-monotone when the 30-day exact cutoff is interval-uncertain but later follow-up confirms stroke; the model loss consumes each horizon mask independently.\n"
    )
    admission.atomic_write_text(manifest_path, manifest)
    if output.exists():
        raise SystemExit(f"Output appeared while building; leaving staging at {staging}")
    staging.rename(output)

    print("[6/6] complete", flush=True)
    print(json.dumps({
        "output": str(output), "samples": len(samples), "patients": len(patients),
        "encounters": len(encounters), "manual_cases": len(audit_cases),
        "uncertain_transitions": len(unknown_transition_ids),
        "missing_outTime_candidates": len(missing_discharge),
        "newly_masked_negative_horizon_cells": newly_masked_cells,
        "horizon_support": support,
        "all_zero_mask_samples": old_audit["all_zero_mask_samples"], "failures": {},
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
