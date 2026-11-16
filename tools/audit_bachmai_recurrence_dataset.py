#!/usr/bin/env python3
"""Read-only integrity and research-readiness audit of a completed dataset.

Does not rebuild datasets, change labels, run extraction or contact an LLM.
Clinical text flags are candidates for review, never automatic label corrections.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.bachmai_analysis.cleaning import folded, parse_date
from src.bachmai_analysis.v2.sources import sha
from src.bachmai_recurrence.dataset import iter_samples
from src.bachmai_recurrence.io import (
    digest,
    disjoint_output,
    instant,
    read_jsonl,
    write_json,
    write_jsonl,
)
from src.bachmai_recurrence.pipeline import (
    DIAGNOSIS,
    HISTORY,
    code_fingerprint,
    completed_results,
)

LATE_TEXT = re.compile(
    r"tinh trang ra vien|cho ra vien|duoc ra vien|xuat vien|sau \d+ ngay dieu tri"
)
CONTINUATION_TEXT = re.compile(
    r"(?:vao vien|vao khoa|vao tt|vao trung tam|vao dieu tri).{0,100}(?:phuc hoi chuc nang|phcn|tap tiep)|"
    r"(?:phcn|phuc hoi chuc nang).{0,40}(?:tiep|dot nay)|hien tai con liet|vao vien tiep tuc dieu tri"
)
REHAB_INITIAL = re.compile(
    r"phcn|phuc hoi chuc nang|tiep tuc dieu tri|hien tai con liet|vao vien dieu tri tiep"
)
DATE = re.compile(r"\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b")


def date_signature(text):
    return tuple(
        date.date().isoformat() if (date := parse_date(m.group())) else m.group()
        for m in DATE.finditer(text)
    )


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"n": 0}
    return {
        "n": len(a),
        "minimum": float(a.min()),
        "q1": float(np.quantile(a, 0.25)),
        "median": float(np.median(a)),
        "q3": float(np.quantile(a, 0.75)),
        "maximum": float(a.max()),
    }


def audit(dataset_dir, prepared_dir, cache_dir, output_dir, regression_cases=None):
    root, prepared, output = (
        Path(x).resolve() for x in (dataset_dir, prepared_dir, output_dir)
    )
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    prep = json.loads((prepared / "preparation_manifest.json").read_text())
    disjoint_output(output, root, prepared, cache_dir, prep["source_root"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "restricted").mkdir(exist_ok=True)
    checks = {}
    checks["published_full_dataset"] = (
        manifest["status"] == "complete" and manifest["scope"] == "full"
    )
    checks["source_fingerprints_match"] = (
        manifest["source"]["fingerprint"] == prep["source"]["fingerprint"]
    )
    checks["code_matches_build"] = (
        manifest["code_sha256"] == prep["code_sha256"] == code_fingerprint()
    )
    checks["exported_artifact_checksums"] = all(
        digest(root / name) == expected
        for name, expected in manifest["artifact_sha256"].items()
    )
    checks["prepared_artifact_checksums"] = all(
        digest(prepared / name) == expected
        for name, expected in prep["artifact_sha256"].items()
    )
    source_manifest = json.loads((prepared / "audit/source_manifest.json").read_text())
    checks["raw_source_checksums"] = all(
        digest(Path(prep["source_root"]) / r["relative_path"]) == r["sha256"]
        for r in source_manifest
    )
    checks["only_deidentified_sources"] = all(
        "deid" in Path(r["relative_path"]).parts[1] for r in source_manifest
    )
    print("Source and artifact checksum verification complete", flush=True)

    tasks = list(read_jsonl(prepared / "llm_tasks.jsonl"))
    cached, llm_status = completed_results(cache_dir, tasks)
    imports = {
        r["task_id"]: r for r in read_jsonl(root / "audit/restricted/llm_imports.jsonl")
    }
    checks["llm_imports_match_complete_cache"] = set(imports) == set(cached) and all(
        imports[tid]["cache_key"] == r["cache_key"]
        and imports[tid]["response_sha256"] == sha(r["content"])
        for tid, r in cached.items()
    )
    llm_status["withheld_claims"] = sum(r["withheld_claims"] for r in imports.values())
    del cached, tasks

    labels_list = list(read_jsonl(root / "encounter_labels.jsonl"))
    labels = {r["target_encounter_id"]: r for r in labels_list}
    targets = {
        task: list(read_jsonl(root / "tasks" / task / "samples.jsonl"))
        for task in (DIAGNOSIS, HISTORY)
    }
    checks["unique_label_ids"] = (
        len(labels) == len(labels_list) == len({r["label_id"] for r in labels_list})
    )
    canonical = {}
    time_counts, modality_rows, source_meta = Counter(), [], {}
    for r in read_jsonl(root / "audit/restricted/source_metadata.jsonl"):
        source_meta[r["encounter_id"]] = r
    llm_status["semantic_withheld_fields"] = dict(
        Counter(
            k
            for r in source_meta.values()
            for k in r.get("semantic_llm_withheld", "").split(";")
            if k
        )
    )
    llm_status["corroborated_fields"] = dict(
        Counter(
            k
            for r in source_meta.values()
            for k in r.get("llm_fields_corroborated", "").split(";")
            if k
        )
    )
    sex_by_patient = defaultdict(set)
    patient_encounters = defaultdict(set)
    for r in read_jsonl(root / "encounters.jsonl.gz"):
        e = r["encounter"]
        d = r["modalities"]["demographics"]
        canonical[r["encounter_id"]] = {
            "patient_id": r["patient_id"],
            **e,
            "demographics": d,
            "quarantined": r["data_quality"]["quarantined"],
        }
        patient_encounters[r["patient_id"]].add(r["encounter_id"])
        time_counts["missing_start_timestamp"] += instant(e["start_time"]) is None
        time_counts["missing_end_timestamp"] += instant(e["end_time"]) is None
        time_counts["age_missing"] += d["age_at_encounter_years"] is None
        time_counts["sex_unknown"] += d["recorded_sex"] == "unknown"
        time_counts["item_availability_unknown"] += r["data_quality"][
            "item_availability_unknown"
        ]
        if d["recorded_sex"] != "unknown":
            sex_by_patient[r["patient_id"]].add(d["recorded_sex"])
    checks["all_encounters_have_shared_labels"] = set(canonical) == set(labels)
    checks["manifest_encounter_count"] = len(canonical) == prep["encounters"]
    checks["patient_index_exact"] = {
        r["patient_id"]: set(r["encounter_ids"])
        for r in read_jsonl(root / "patients.jsonl")
    } == dict(patient_encounters)

    technical_flags, review_flags = [], []
    task_metrics = {}
    for task, samples in targets.items():
        ids = [r["target_encounter_id"] for r in samples]
        checks[task + "_unique_targets"] = len(set(ids)) == len(ids)
        history_lengths, gaps = [], []
        for s in samples:
            target = canonical[s["target_encounter_id"]]
            expected = labels[s["target_encounter_id"]]
            if s["label"] != expected["label"] or s["label_id"] != expected["label_id"]:
                technical_flags.append(
                    {"sample_id": s["sample_id"], "issue": "label_mismatch"}
                )
            if (
                target["patient_id"] != s["patient_id"]
                or s["cv_group_id"] != s["patient_id"]
            ):
                technical_flags.append(
                    {"sample_id": s["sample_id"], "issue": "patient_group_mismatch"}
                )
            if s["index_time"] != target["start_time"]:
                technical_flags.append(
                    {"sample_id": s["sample_id"], "issue": "index_time_mismatch"}
                )
            if task == HISTORY:
                if s["target_encounter_id"] in s["input_encounter_ids"]:
                    technical_flags.append(
                        {"sample_id": s["sample_id"], "issue": "target_in_history"}
                    )
                time_pairs = []
                for i, eid in enumerate(s["input_encounter_ids"]):
                    past = canonical[eid]
                    a, d, t = (
                        instant(past["start_time"]),
                        instant(past["end_time"]),
                        instant(s["index_time"]),
                    )
                    if not (
                        a
                        and d
                        and t
                        and a <= d < t
                        and past["patient_id"] == s["patient_id"]
                        and not past["quarantined"]
                    ):
                        technical_flags.append(
                            {
                                "sample_id": s["sample_id"],
                                "issue": "invalid_history_order_or_identity",
                            }
                        )
                    else:
                        gap = (t - d).total_seconds() / 86400
                        if (
                            abs(gap - s["days_from_history_discharge_to_index"][i])
                            > 1e-8
                        ):
                            technical_flags.append(
                                {"sample_id": s["sample_id"], "issue": "wrong_time_gap"}
                            )
                        gaps.append(gap)
                    time_pairs.append((past["start_time"], eid))
                if time_pairs != sorted(time_pairs) or len(
                    set(s["input_encounter_ids"])
                ) != len(time_pairs):
                    technical_flags.append(
                        {
                            "sample_id": s["sample_id"],
                            "issue": "duplicated_or_unsorted_history",
                        }
                    )
                history_lengths.append(len(time_pairs))
            elif s["input_encounter_ids"] != [s["target_encounter_id"]]:
                technical_flags.append(
                    {"sample_id": s["sample_id"], "issue": "wrong_diagnosis_input"}
                )
        checks[task + "_loader_verified"] = sum(
            1 for _ in iter_samples(root, task)
        ) == len(samples)
        task_metrics[task] = {
            "samples": len(samples),
            "patients": len({s["patient_id"] for s in samples}),
            "positive": sum(s["label"] == 1 for s in samples),
            "negative": sum(s["label"] == 0 for s in samples),
            "positive_percent": 100
            * sum(s["label"] == 1 for s in samples)
            / len(samples)
            if samples
            else None,
            "negative_subtypes": dict(
                Counter(s["negative_subtype"] for s in samples if s["label"] == 0)
            ),
            "encounter_kinds": dict(
                Counter(
                    canonical[s["target_encounter_id"]]["encounter_kind"]
                    for s in samples
                )
            ),
            "history_length": distribution(history_lengths),
            "history_discharge_to_index_days": distribution(gaps),
        }
    checks["sample_semantic_integrity"] = not technical_flags
    print(
        "Both task loaders, group linkage and strict history ordering verified",
        flush=True,
    )

    # Coverage counts are over unique encounters actually used by each task.
    flags_by_id = defaultdict(set)
    assessment_signs = defaultdict(set)
    discharge_score_inputs, calendar_inputs = set(), set()
    calendar = re.compile(
        r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-](?:19|20)\d{2}|(?:19|20)\d{2}[/.-]\d{1,2}[/.-]\d{1,2})\b"
    )
    for task, view_name in (
        (DIAGNOSIS, "diagnosis_assessment"),
        (HISTORY, "history_completed"),
    ):
        used = {eid for s in targets[task] for eid in s["input_encounter_ids"]}
        coverage = Counter()
        clinical_lengths = []
        very_short = 0
        for view in read_jsonl(root / "feature_views" / (view_name + ".jsonl.gz")):
            eid = view["encounter_id"]
            if eid not in used:
                continue
            texts = []
            for name, block in view["modalities"].items():
                present = (
                    block.get("capture_status") == "partial"
                    if name == "demographics"
                    else bool(block["records"])
                )
                coverage[name] += present
                for measurement in block.get("records", []):
                    if task == DIAGNOSIS and measurement.get("name", "").endswith(
                        "_discharge"
                    ):
                        discharge_score_inputs.add(eid)
                    if any(
                        calendar.search(measurement.get(k) or "")
                        for k in ("text", "report_text", "display_text")
                    ):
                        calendar_inputs.add(eid)
                if name == "clinical_notes":
                    for r in block["records"]:
                        text = r.get("text", "")
                        texts.append(text)
                        if task == DIAGNOSIS and "clinicalSigns" in r["source_fields"]:
                            assessment_signs[eid].add(sha(text))
                        if task == DIAGNOSIS and LATE_TEXT.search(folded(text)):
                            flags_by_id[eid].add(
                                "assessment_contains_treatment_or_discharge_wording"
                            )
                            review_flags.append(
                                {
                                    "encounter_id": eid,
                                    "flag": "assessment_contains_treatment_or_discharge_wording",
                                    "label": labels[eid]["label"],
                                    "source_fields": r["source_fields"],
                                    "text": text,
                                    "interpretation": "Candidate only: some text may describe treatment at a referring hospital before admission",
                                }
                            )
            length = sum(len(x) for x in set(texts))
            clinical_lengths.append(length)
            very_short += length < 80
        task_metrics[task]["unique_input_encounters"] = len(used)
        task_metrics[task]["clinical_note_characters"] = distribution(clinical_lengths)
        task_metrics[task]["input_encounters_with_under_80_note_characters"] = (
            very_short
        )
        for name, count in sorted(coverage.items()):
            modality_rows.append(
                {
                    "task": task,
                    "modality": name,
                    "unique_input_encounters": len(used),
                    "with_any_exported_content": count,
                    "percent": 100 * count / len(used) if used else None,
                }
            )
    positive_methods = Counter()
    (
        repeated_summary_ids,
        positive_initial_rehab_ids,
        positive_continuation_ids,
        date_anomaly_ids,
    ) = set(), set(), set(), set()
    concern_by_acute = Counter()
    prior_during_admission_ids, retained_summary_ids = set(), set()
    date_variant_ids, positive_date_variant_ids = set(), set()
    for rec in read_jsonl(prepared / "records.jsonl.gz"):
        eid = rec["rule_row"]["encounter_id"]
        label = labels[eid]
        if label["label"] == 1:
            positive_methods[label["label_method"]] += 1
        if label["reason"] == "current_stroke_evidence_requires_review":
            concern_by_acute[label["acute_status"]] += 1
        texts_by_field = defaultdict(set)
        date_variants = defaultdict(list)
        for segment in rec["segments"]:
            text = folded(segment["text"])
            if DATE.search(text) and len(text) > 40:
                date_variants[
                    (segment["field"], segment["section"], DATE.sub("[DATE]", text))
                ].append(segment)
        for variants in date_variants.values():
            if len({date_signature(v["text"]) for v in variants}) > 1:
                date_variant_ids.add(eid)
                if label["label"] == 1:
                    positive_date_variant_ids.add(eid)
                review_flags.append(
                    {
                        "encounter_id": eid,
                        "flag": "same_narrative_differs_only_in_full_calendar_dates",
                        "label": label["label"],
                        "source_fields": [variants[0]["field"]],
                        "text_versions": [v["text"] for v in variants],
                        "interpretation": "Versions of one encounter disagree on dates; do not treat them automatically as separate lifetime stroke events",
                    }
                )
        for note in rec["full_features"]["modalities"]["clinical_notes"]["records"]:
            for field in note["source_fields"]:
                texts_by_field[field].add(note["text"])
        if texts_by_field["clinicalSigns"] & texts_by_field["clinicalNote"]:
            repeated_summary_ids.add(eid)
        if any(
            sha(text) in assessment_signs[eid]
            for text in texts_by_field["clinicalNote"]
        ):
            retained_summary_ids.add(eid)
        start = instant(rec["canonical"]["encounter"]["start_time"])
        end = instant(rec["canonical"]["encounter"]["end_time"])
        if label["label"] == 1 and start:
            for evidence in rec["evidence"]:
                if (
                    evidence["variable"] != "prior_stroke"
                    or evidence["value"] != "Present"
                ):
                    continue
                dates = [
                    parse_date(match.group())
                    for match in DATE.finditer(evidence["quote"])
                ]
                if any(
                    d
                    and start.date() <= d.date()
                    and (end is None or d.date() <= end.date())
                    for d in dates
                ):
                    prior_during_admission_ids.add(eid)
                    review_flags.append(
                        {
                            "encounter_id": eid,
                            "flag": "positive_prior_support_mentions_date_during_current_admission",
                            "label": 1,
                            "source_fields": [evidence["field"]],
                            "text": evidence["quote"],
                            "assigned_section": evidence["section"],
                            "interpretation": "Review the specific stroke event: mixed sentences can also contain an independent genuinely old stroke",
                        }
                    )
        for s in rec["segments"]:
            t = folded(s["text"])
            if (
                label["label"] == 1
                and s["field"] in ("pathologicalProcess", "clinicalNote")
                and CONTINUATION_TEXT.search(t)
            ):
                positive_continuation_ids.add(eid)
                review_flags.append(
                    {
                        "encounter_id": eid,
                        "flag": "positive_with_rehabilitation_or_continuation_wording",
                        "label": 1,
                        "source_fields": [s["field"]],
                        "text": s["text"],
                        "interpretation": "Not necessarily an error: later rehabilitation may follow a genuinely new acute stroke in this encounter",
                    }
                )
            if (
                label["label"] == 1
                and s["field"] == "pathologicalProcess"
                and REHAB_INITIAL.search(t)
            ):
                positive_initial_rehab_ids.add(eid)
            if s["field"] in ("pathologicalProcess", "clinicalSigns"):
                demo = rec["canonical"]["modalities"]["demographics"]
                start = rec["canonical"]["encounter"]["start_time"]
                if demo["age_at_encounter_years"] is None or not start:
                    continue
                estimated_birth_year = int(start[:4]) - demo["age_at_encounter_years"]
                for match in DATE.finditer(s["text"]):
                    date = parse_date(match.group())
                    if date and date.year < estimated_birth_year:
                        date_anomaly_ids.add(eid)
                        review_flags.append(
                            {
                                "encounter_id": eid,
                                "flag": "narrative_date_before_encounter_local_birth_year",
                                "label": label["label"],
                                "source_fields": [s["field"]],
                                "text": s["text"],
                                "interpretation": "Source timeline inconsistency; either narrative dates or deidentified birth year may be wrong",
                            }
                        )
                        break
    for eid in positive_initial_rehab_ids:
        flags_by_id[eid].add(
            "positive_initial_process_mentions_rehabilitation_or_continuation"
        )
    for task, samples in targets.items():
        task_metrics[task]["target_screening_flags"] = {
            "positive_continuation_wording": sum(
                s["target_encounter_id"] in positive_continuation_ids for s in samples
            ),
            "positive_initial_rehabilitation_wording": sum(
                s["target_encounter_id"] in positive_initial_rehab_ids for s in samples
            ),
            "date_variant_narrative": sum(
                s["target_encounter_id"] in date_variant_ids for s in samples
            ),
            "prior_support_during_admission": sum(
                s["target_encounter_id"] in prior_during_admission_ids for s in samples
            ),
        }
    segment_lookup = {}
    for record in read_jsonl(root / "audit/restricted/segments.jsonl.gz"):
        for s in record["segments"] + record.get("legacy_segments", []):
            segment_lookup[(record["encounter_id"], s["evidence_id"])] = s["text"]
    checks["all_evidence_resolves_verbatim"] = all(
        e["evidence_id"].startswith("code_")
        or segment_lookup.get((e["encounter_id"], e["evidence_id"])) == e["quote"]
        for e in read_jsonl(root / "audit/restricted/evidence.jsonl.gz")
    )
    checks["assessment_no_discharge_scores"] = not discharge_score_inputs
    checks["predictor_text_no_full_calendar_dates"] = not calendar_inputs
    if str(manifest["builder_version"]).startswith("2."):
        checks["assessment_no_summary_alias"] = not retained_summary_ids
        checks["assessment_no_late_treatment_wording"] = not any(
            "assessment_contains_treatment_or_discharge_wording" in f
            for f in flags_by_id.values()
        )
        checks["no_recovery_contact_as_positive"] = all(
            l["label"] != 1
            or l.get("event_phase")
            not in (
                "recovery_or_continuation",
                "stable_followup",
                "new_event_at_recovery_contact_requires_review",
            )
            for l in labels_list
        )
    regression_results = []
    if str(manifest["builder_version"]).startswith("2."):
        checks["positive_labels_have_current_event_evidence"] = all(
            l["label"] != 1 or bool(l.get("current_acute_evidence_ids"))
            for l in labels_list
        )
        checks["conflicting_final_diagnoses_not_binary_targets"] = all(
            l["label"] is None or not l.get("final_diagnosis_text_conflict")
            for l in labels_list
        )
        checks["positive_labels_have_no_event_timing_conflict"] = all(
            l["label"] != 1 or not l.get("current_event_timing_conflicts")
            for l in labels_list
        )
        checks["unresolved_event_phases_not_binary_targets"] = all(
            l["label"] is None
            or not l.get("event_phase", "").endswith("requires_review")
            for l in labels_list
        )
    if regression_cases:
        for example in json.loads(Path(regression_cases).read_text()):
            eid = example["encounter_id"]
            regression_results.append(
                {
                    "encounter_id": eid,
                    "old_label": example["label"]["label"],
                    "new_label": labels[eid]["label"],
                    "reason": labels[eid]["reason"],
                    "passed": (
                        labels[eid]["label"] == example["expected_label"]
                        if "expected_label" in example
                        else labels[eid]["label"] != 1
                    ),
                }
            )
        checks["known_v1_false_positive_mechanisms_not_reintroduced"] = all(
            r["passed"] for r in regression_results
        )
    checks["no_technical_violations"] = not technical_flags
    checks["no_binary_unknown_labels"] = all(
        r["label"] in (None, 0, 1) for r in labels_list
    )
    unknown = sum(l["label"] is None for l in labels_list)
    result = {
        "technical_passed": all(checks.values()),
        "checks": checks,
        "generated_at": datetime.now().astimezone().isoformat(),
        "dataset_dir": str(root),
        "raw_files": len(source_manifest),
        "encounters": len(canonical),
        "patients": prep["patients"],
        "llm": llm_status,
        "tasks": task_metrics,
        "unknown_labels": unknown,
        "unknown_percent": 100 * unknown / len(labels_list),
        "unknown_reasons": dict(
            Counter(l["reason"] for l in labels_list if l["label"] is None)
        ),
        "concern_reasons_by_acute_status": dict(concern_by_acute),
        "time_and_demographic_availability": dict(time_counts),
        "patients_with_disagreeing_recorded_sex": sum(
            len(v) > 1 for v in sex_by_patient.values()
        ),
        "positive_label_methods": dict(positive_methods),
        "clinical_review_candidates": {
            "positive_continuation_wording": len(positive_continuation_ids),
            "positive_initial_rehabilitation_wording": len(positive_initial_rehab_ids),
            "assessment_late_treatment_wording_unique_encounters": sum(
                "assessment_contains_treatment_or_discharge_wording" in f
                for f in flags_by_id.values()
            ),
            "clinical_signs_exactly_duplicate_whole_encounter_summary": len(
                repeated_summary_ids
            ),
            "narrative_date_before_local_birth_year": len(date_anomaly_ids),
            "same_narrative_with_conflicting_date_versions": len(date_variant_ids),
            "positive_same_narrative_with_conflicting_date_versions": len(
                positive_date_variant_ids
            ),
            "positive_prior_evidence_mentions_current_admission_date": len(
                prior_during_admission_ids
            ),
            "assessment_clinical_signs_identical_to_whole_encounter_summary": len(
                retained_summary_ids
            ),
        },
        "clinical_status": "Requires clinical review and temporal-input assessment before model evaluation",
        "flag_interpretation": "Text flags are screening candidates, not an estimated label error rate; prior-hospital treatment and same-encounter rehabilitation can be legitimate",
        "dataset_modified": False,
        "llm_requests": 0,
        "regression_results": regression_results,
    }
    write_json(output / "summary.json", result)
    write_json(output / "modality_coverage.json", modality_rows)
    write_jsonl(output / "restricted/review_candidates.jsonl", review_flags)
    write_jsonl(output / "restricted/technical_violations.jsonl", technical_flags)
    report = [
        "# Kiểm tra dataset tái phát Bạch Mai",
        "",
        (
            f"Kiểm tra kỹ thuật: **{'PASS' if result['technical_passed'] else 'FAIL'}**. "
            "Không sửa dataset, không gán lại nhãn, không gọi LLM."
        ),
        "",
        (
            f"Nguồn: {len(source_manifest):,} file; {len(canonical):,} lượt; {prep['patients']:,} bệnh nhân. "
            f"LLM hoàn tất {llm_status['complete']:,}/{llm_status['requested']:,}; "
            f"{llm_status['withheld_claims']} kết luận bị giữ lại bởi kiểm tra bằng chứng, không phải task thất bại."
        ),
        "",
        "| Task | Samples | Patients | Positive | Negative |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in task_metrics.items():
        report.append(
            f"| {name} | {m['samples']:,} | {m['patients']:,} | {m['positive']:,} | {m['negative']:,} |"
        )
    report += [
        "",
        (
            f"**{unknown:,}/{len(labels_list):,} lượt ({result['unknown_percent']:.2f}%) chưa xác định nhãn.** "
            "Chúng được giữ trong encounter_labels và loại khỏi mẫu nhị phân; không phải mất dữ liệu khi build."
        ),
        "",
        "Các điểm cần giải quyết trước khi chốt thí nghiệm:",
        "",
        f"- Tiên phát: {task_metrics[DIAGNOSIS]['negative_subtypes'].get('first_ever', 0)} mẫu ở task chẩn đoán, {task_metrics[HISTORY]['negative_subtypes'].get('first_ever', 0)} mẫu ở task lịch sử; cần đánh giá mức đại diện trước khi diễn giải khả năng phân biệt tiên phát với tái phát.",
        "- Input chẩn đoán dùng proxy trường đánh giá, không có timestamp từng mục. Cần rà nội dung hồi cứu/trùng tóm tắt trong clinicalSigns và các trường được coi là ban đầu.",
        "- Rà các nhãn dương có nội dung phục hồi chức năng/điều trị tiếp diễn. Không tự đổi tất cả cờ thành nhãn âm: một số mô tả chăm sóc sau đột quỵ mới trong chính lượt đó.",
        f"- {len(prior_during_admission_ids)} nhãn dương có bằng chứng được coi là tiền sử chứa ngày thuộc chính lượt hiện tại. Kiểm tra kế thừa section history, phẫu thuật trong đợt hiện tại và bằng chứng tiền sử độc lập; không tự coi tất cả các ca này là sai nhãn.",
        "- Có bất nhất giữa ngày trong văn bản và năm sinh. Chưa đủ thông tin xác định trường nào bị lỗi/khử định danh; không dùng chúng như mốc thời gian chắc chắn.",
        "- Phủ các modality xem ở modality_coverage.json; khối có tên không đồng nghĩa đã có dữ liệu đo lường, và text xét nghiệm không phải chuỗi phép đo.",
        "",
        "Số cờ và số ca chưa rõ không phải tỷ lệ lỗi nhãn đã được bác sĩ xác nhận. Bằng chứng mức hồ sơ chỉ nằm trong restricted/review_candidates.jsonl.",
    ]
    (output / "report_vi.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "technical_passed",
                    "raw_files",
                    "encounters",
                    "unknown_labels",
                    "clinical_review_candidates",
                )
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path, default=ROOT / "data/clean/bachmai_recurrence/v1"
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=ROOT / "results/bachmai_recurrence_v1/prepared",
    )
    parser.add_argument(
        "--llm-cache", type=Path, default=ROOT / "results/bachmai_selective_llm_cache"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/bachmai_recurrence_v1/quality_audit",
    )
    parser.add_argument("--regression-cases", type=Path)
    args = parser.parse_args()
    result = audit(
        args.dataset_dir,
        args.prepared_dir,
        args.llm_cache,
        args.output_dir,
        args.regression_cases,
    )
    if not result["technical_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
