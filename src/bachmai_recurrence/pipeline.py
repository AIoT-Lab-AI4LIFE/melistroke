"""Two-phase, offline dataset builder sharing the audited analysis extractor."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from src.bachmai_analysis.cleaning import folded
from src.bachmai_analysis.v2.enrichment import (
    PROMPT,
    Response,
    apply_result,
    audit_completion_coverage,
    cache_lock,
    read_cache,
    task_for,
    validate_claim,
)
from src.bachmai_analysis.v2.rules import extract
from src.bachmai_analysis.v2.sources import SOURCES, load, sha

from . import VERSION
from .clinical import DATE, LATE, abstract, merge_proposals
from .features import (
    ASSESSMENT_FIELDS,
    MODALITIES,
    assessment_view,
    discloses_current_label,
    history_view,
    informative,
    project,
)
from .io import (
    atomic_directory,
    digest,
    disjoint_output,
    instant,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .labels import assign_episodes, label_encounter

DIAGNOSIS = "current_encounter_diagnosis"
HISTORY = "history_to_current_recurrence"
HISTORY_POLICY = "completed_encounter_redacted_dates_proxy_v2"
FORBIDDEN_FEATURE_KEYS = {
    "label",
    "label_id",
    "acute_status",
    "prior_stroke_status",
    "recurrence_group",
    "explicit_first",
    "explicit_recurrent",
    "llm_fields_applied",
    "llm_conflicts",
    "source_ever_stroke_confirmation",
    "primary_source",
    "batches",
    "episode_id",
    "recorded_death",
    "disposition",
    "source_files",
    "source_record_count",
    "patientCode",
    "treatmentCode",
    "patientDob",
    "phone",
    "cccdNumber",
    "heinCardNumber",
}


def code_fingerprint():
    own = sorted(Path(__file__).parent.glob("*.py"))
    analysis = Path(__file__).parents[1] / "bachmai_analysis"
    dependencies = [
        analysis / "cleaning.py",
        analysis / "clinical.py",
        analysis / "pipeline.py",
        *[analysis / "v2" / n for n in ("sources.py", "rules.py", "enrichment.py")],
    ]
    return {
        str(p.relative_to(Path(__file__).parents[1])): digest(p)
        for p in own + dependencies
    }


def _source_record_metadata(manifest):
    return {
        "files": len(manifest),
        "fingerprint": sha(manifest),
        "deidentified_only": True,
        "source_ever_stroke_confirmation": {
            batch: batch in ("BN1", "BN2", "BN3") for batch, _ in SOURCES
        },
    }


def prepare(source_root, work_dir, *, max_files_per_source=None):
    """No network calls. Source cap is applied before opening any JSON files."""
    source_root, work_dir = Path(source_root).resolve(), Path(work_dir).resolve()
    disjoint_output(work_dir, source_root)
    started_code = code_fingerprint()
    with atomic_directory(work_dir) as stage:
        (stage / "audit").mkdir()
        print(
            "Reading deidentified JSON and reconciling encounter versions", flush=True
        )
        canonical, inventory, manifest, conflicts, lineage, invalid = load(
            source_root,
            max_files_per_source=max_files_per_source,
            retain_source_records=True,
        )
        if not canonical:
            raise ValueError(
                "No encounters with usable identifiers; inspect the raw export"
            )
        records, tasks = [], []
        for i, record in enumerate(canonical):
            legacy_row, legacy_segments, _ = extract(record)
            row, segments, evidence = abstract(record)
            encounter, full = project(record, row, segments, evidence)
            records.append(
                {
                    "canonical": encounter,
                    "full_features": full,
                    "rule_row": row,
                    "legacy_rule_row": legacy_row,
                    "legacy_segments": legacy_segments,
                    "segments": segments,
                    "evidence": evidence,
                }
            )
            task = task_for(legacy_row, legacy_segments)
            if task:
                tasks.append(task)
            if (i + 1) % 1000 == 0:
                print(f"Prepared {i + 1:,}/{len(canonical):,} encounters", flush=True)
        # Refuse a mixed snapshot if source files changed during extraction.
        if any(
            digest(source_root / m["relative_path"]) != m["sha256"] for m in manifest
        ):
            raise ValueError(
                "Source files changed during preparation; rerun on a stable export"
            )
        write_jsonl(stage / "records.jsonl.gz", records)
        write_jsonl(stage / "llm_tasks.jsonl", tasks)
        write_json(stage / "audit/source_manifest.json", manifest)
        inventory.to_csv(stage / "audit/source_inventory.csv", index=False)
        conflicts.to_csv(stage / "audit/source_conflicts.csv", index=False)
        lineage.to_csv(stage / "audit/source_linkage.csv", index=False)
        write_json(stage / "audit/quarantined_identifiers.json", invalid)
        if code_fingerprint() != started_code:
            raise ValueError(
                "Code changed during preparation; rerun on a stable version"
            )
        result = {
            "builder_version": VERSION,
            "status": "prepared",
            "network_calls": 0,
            "source_root": str(source_root),
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "scope": "smoke" if max_files_per_source is not None else "full",
            "max_files_per_source": max_files_per_source,
            "source": _source_record_metadata(manifest),
            "encounters": len(records),
            "patients": len({r["rule_row"]["patient_id"] for r in records}),
            "llm_tasks": len(tasks),
            "invalid_identifier_objects": len(invalid),
            "code_sha256": code_fingerprint(),
            "artifact_sha256": {
                name: digest(stage / name)
                for name in (
                    "records.jsonl.gz",
                    "llm_tasks.jsonl",
                    "audit/source_manifest.json",
                )
            },
        }
        write_json(stage / "preparation_manifest.json", result)
    print(
        f"Prepared ({result['scope']}): {result['encounters']:,} encounters; {len(tasks):,} LLM tasks; no LLM calls",
        flush=True,
    )
    return result


def load_prepared(work_dir):
    work_dir = Path(work_dir)
    manifest = json.loads((work_dir / "preparation_manifest.json").read_text())
    if (
        manifest.get("status") != "prepared"
        or manifest.get("builder_version") != VERSION
    ):
        raise ValueError(
            "Incomplete or unsupported preparation; prepare a new version directory"
        )
    if manifest.get("code_sha256") != code_fingerprint():
        raise ValueError(
            "Builder/extraction code changed after preparation; prepare a new directory"
        )
    for name, expected in manifest["artifact_sha256"].items():
        if digest(work_dir / name) != expected:
            raise ValueError(
                f"Prepared artifact checksum mismatch: {name}; prepare again"
            )
    records = list(read_jsonl(work_dir / "records.jsonl.gz"))
    tasks = list(read_jsonl(work_dir / "llm_tasks.jsonl"))
    if len(records) != manifest["encounters"] or len(tasks) != manifest["llm_tasks"]:
        raise ValueError("Prepared artifact counts differ from manifest")
    ids = [r["rule_row"]["encounter_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Prepared encounters contain duplicate IDs")
    if len({t["task_id"] for t in tasks}) != len(tasks) or len(
        {t["payload"]["encounter_id"] for t in tasks}
    ) != len(tasks):
        raise ValueError("Duplicate LLM tasks")
    for task in tasks:
        if task["prompt_sha256"] != sha(PROMPT) or task["schema_sha256"] != sha(
            Response.model_json_schema()
        ):
            raise ValueError(
                "Prepared LLM protocol differs from current extractor; prepare again"
            )
    return manifest, records, tasks


def completed_results(cache_dir, tasks):
    """Fail closed on technical incompleteness; Unknown is a valid answer."""
    cached, errors = read_cache(cache_dir, tasks)
    coverage = audit_completion_coverage(cache_dir, tasks)
    status = {
        "requested": len(tasks),
        "complete": len(cached) - len(coverage),
        "unresolved": len(tasks) - len(cached) + len(coverage),
        "cache_errors": errors,
        "coverage_issues": coverage,
        "network_calls": 0,
    }
    if errors or coverage or len(cached) != len(tasks):
        raise ValueError(
            "LLM cache incomplete or invalid: "
            + json.dumps(status)
            + ". Run enrich_bachmai_dataset.py with this preparation's llm_tasks.jsonl and --retry-failed"
        )
    validated = {}
    for task in tasks:
        original = cached[task["task_id"]]
        if original.get("finish_reason") != "stop" or original.get(
            "output_repaired", False
        ):
            raise ValueError(
                "Cached result is truncated, unfinished or repaired; regenerate this task"
            )
        if "content" not in original:
            raise ValueError(
                "Cached result lacks original JSON content; regenerate this task"
            )
        response = Response.model_validate_json(original["content"])
        claims = [c.model_dump() for c in response.claims]
        names = [c["variable"] for c in claims]
        if set(names) != set(task["requested_variables"]) or len(names) != len(
            set(names)
        ):
            raise ValueError(
                "Cached reply has missing, extra or duplicate requested variables"
            )
        stored = original.get("validated_claims", [])
        if len(stored) != len(claims) or [x["claim"] for x in stored] != claims:
            raise ValueError(
                "Cached claims differ from original response; inspect cache before use"
            )
        checks = []
        for claim, old in zip(claims, stored):
            valid, reason = validate_claim(claim, task)
            checks.append(
                {
                    "claim": claim,
                    "valid": bool(old["valid"] and valid),
                    "reason": reason,
                }
            )
        validated[task["task_id"]] = {**original, "validated_claims": checks}
    return validated, status


def _feature_keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from _feature_keys(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _feature_keys(value)


def make_samples(records, labels):
    """History includes unlabelled visits; label certainty is a target property."""
    diagnosis, prediction, eligibility = [], [], []
    assessment = {
        r["rule_row"]["encounter_id"]: assessment_view(r["full_features"])
        for r in records
    }
    by_patient = defaultdict(list)
    for record in records:
        by_patient[record["canonical"]["patient_id"]].append(record)
    for patient_id, visits in sorted(by_patient.items()):
        visits.sort(
            key=lambda r: (
                r["canonical"]["encounter"]["start_time"] or "9999",
                r["rule_row"]["encounter_id"],
            )
        )
        for r in visits:
            eid = r["rule_row"]["encounter_id"]
            label = labels[eid]
            index = instant(r["canonical"]["encounter"]["start_time"])
            ready = label["label"] is not None and not r["rule_row"]["quarantined"]
            current_ok = ready and informative(assessment[eid])
            info = {
                "encounter_id": eid,
                "patient_id": patient_id,
                "label": label["label"],
                "diagnosis_eligible": current_ok,
                "history_eligible": False,
                "reason": label["reason"] if not ready else "supported_label",
                "history_encounter_count": 0,
            }
            common = {
                "patient_id": patient_id,
                "cv_group_id": patient_id,
                "target_encounter_id": eid,
                "index_time": index.isoformat() if index else None,
                "label_id": label["label_id"],
                "label": label["label"],
                "negative_subtype": label["negative_subtype"],
                "episode_id": label["episode_id"],
            }
            if current_ok:
                diagnosis.append(
                    {
                        **common,
                        "sample_id": "diagnosis_" + eid,
                        "input_encounter_ids": [eid],
                        "input_view": "diagnosis_assessment",
                        "feature_policy": "assessment_content_filtered_proxy_v2",
                    }
                )
            elif ready:
                info["diagnosis_exclusion"] = "no_eligible_current_clinical_features"
            history, gaps = [], []
            if ready and index:
                for previous in visits:
                    previous_id = previous["rule_row"]["encounter_id"]
                    time = previous["canonical"]["encounter"]
                    start, end = instant(time["start_time"]), instant(time["end_time"])
                    if (
                        previous_id != eid
                        and not previous["rule_row"]["quarantined"]
                        and start
                        and end
                        and start <= end < index
                        and informative(previous["full_features"])
                    ):
                        history.append(previous_id)
                        gaps.append((index - end).total_seconds() / 86400)
            info["history_encounter_count"] = len(history)
            if history:
                prediction.append(
                    {
                        **common,
                        "sample_id": "history_" + eid,
                        "input_encounter_ids": history,
                        "input_view": "history_completed",
                        "feature_policy": HISTORY_POLICY,
                        "history_encounter_count": len(history),
                        "days_from_history_discharge_to_index": gaps,
                    }
                )
                info["history_eligible"] = True
            elif ready:
                info["history_exclusion"] = (
                    "missing_precise_index_time"
                    if not index
                    else "no_usable_completed_prior_encounter"
                )
            eligibility.append(info)
    return {DIAGNOSIS: diagnosis, HISTORY: prediction}, assessment, eligibility


def validate_dataset(records, labels, samples, assessment):
    by_id = {r["rule_row"]["encounter_id"]: r for r in records}
    checks = {
        "unique_encounter_ids": len(by_id) == len(records),
        "labels_cover_all_encounters": set(labels) == set(by_id),
        "label_values_binary_or_unknown": all(
            l["label"] is None or type(l["label"]) is int and l["label"] in (0, 1)
            for l in labels.values()
        ),
        "no_label_or_source_fields_in_features": all(
            not (set(_feature_keys(r["full_features"])) & FORBIDDEN_FEATURE_KEYS)
            for r in records
        ),
        "all_modality_blocks_present": all(
            set(r["full_features"]["modalities"]) == set(MODALITIES) for r in records
        ),
        "diagnosis_assessment_fields_only": True,
        "diagnosis_no_overt_current_label": True,
        "samples_reference_known_encounters": True,
        "samples_match_shared_labels": True,
        "patient_group_consistent": True,
        "history_target_absent": True,
        "history_strictly_completed_before_index": True,
        "history_sorted_and_unique": True,
        "no_quarantined_inputs_or_targets": True,
        "no_fixed_splits_or_horizons": True,
        "no_continuation_target": True,
        "unique_sample_ids": True,
        "diagnosis_has_no_late_treatment_tail": True,
        "predictor_text_has_no_absolute_calendar_dates": True,
        "positive_labels_have_prior_event_support": True,
        "positive_labels_have_current_event_support": True,
        "no_conflicting_final_diagnosis_target": True,
        "positive_labels_have_no_event_timing_conflict": True,
    }
    for view in assessment.values():
        for name, block in view["modalities"].items():
            if name != "demographics":
                checks["diagnosis_assessment_fields_only"] &= all(
                    set(r["source_fields"]) <= ASSESSMENT_FIELDS
                    for r in block["records"]
                )
                checks["diagnosis_no_overt_current_label"] &= all(
                    not discloses_current_label(r) for r in block["records"]
                )
                checks["diagnosis_has_no_late_treatment_tail"] &= all(
                    not LATE.search(folded(r.get("text", ""))) for r in block["records"]
                )
                checks["predictor_text_has_no_absolute_calendar_dates"] &= all(
                    not DATE.search(r.get("text", "")) for r in block["records"]
                )
    for record in records:
        for block in history_view(record["full_features"])["modalities"].values():
            checks["predictor_text_has_no_absolute_calendar_dates"] &= all(
                not DATE.search(r.get(key) or "")
                for r in block.get("records", [])
                for key in ("text", "report_text", "display_text")
            )
        label = labels[record["rule_row"]["encounter_id"]]
        checks["no_conflicting_final_diagnosis_target"] &= label[
            "label"
        ] is None or not label.get("final_diagnosis_text_conflict")
        if label["label"] == 1:
            checks["positive_labels_have_no_event_timing_conflict"] &= not label.get(
                "current_event_timing_conflicts"
            )
            checks["positive_labels_have_current_event_support"] &= bool(
                label.get("current_acute_evidence_ids")
            )
            checks["positive_labels_have_prior_event_support"] &= bool(
                record["rule_row"].get("explicit_recurrent")
                or any(
                    e["variable"] == "prior_stroke" and e["value"] == "Present"
                    for e in record["evidence"]
                )
            )
    for task, rows in samples.items():
        checks["unique_sample_ids"] &= len({s["sample_id"] for s in rows}) == len(rows)
        for s in rows:
            ids = [s["target_encounter_id"], *s["input_encounter_ids"]]
            checks["samples_reference_known_encounters"] &= all(
                eid in by_id for eid in ids
            )
            if not checks["samples_reference_known_encounters"]:
                raise ValueError("Unknown encounter reference")
            label = labels[s["target_encounter_id"]]
            checks["samples_match_shared_labels"] &= (
                s["label"] in (0, 1)
                and s["label"] == label["label"]
                and s["label_id"] == label["label_id"]
            )
            checks["patient_group_consistent"] &= s["cv_group_id"] == s[
                "patient_id"
            ] and all(
                by_id[eid]["rule_row"]["patient_id"] == s["patient_id"] for eid in ids
            )
            checks["no_quarantined_inputs_or_targets"] &= not any(
                by_id[eid]["rule_row"]["quarantined"] for eid in ids
            )
            checks["no_fixed_splits_or_horizons"] &= not bool(
                set(s) & {"split", "fold", "fold_id", "horizons", "horizon_days"}
            )
            checks["no_continuation_target"] &= label["episode_status"] in (
                "not_acute",
                "new_or_unlinked_acute_event",
            )
            if task == HISTORY:
                checks["history_target_absent"] &= (
                    s["target_encounter_id"] not in s["input_encounter_ids"]
                )
                times = []
                index = instant(s["index_time"])
                for eid in s["input_encounter_ids"]:
                    enc = by_id[eid]["canonical"]["encounter"]
                    a, d = instant(enc["start_time"]), instant(enc["end_time"])
                    checks["history_strictly_completed_before_index"] &= bool(
                        a and d and index and a <= d < index
                    )
                    times.append((enc["start_time"], eid))
                checks["history_sorted_and_unique"] &= times == sorted(times) and len(
                    set(s["input_encounter_ids"])
                ) == len(times)
            else:
                checks["samples_reference_known_encounters"] &= s[
                    "input_encounter_ids"
                ] == [s["target_encounter_id"]]
    if not all(checks.values()):
        raise ValueError(
            "Dataset validation failed: "
            + json.dumps({k: v for k, v in checks.items() if not v})
        )
    return {"passed": True, "checks": checks, "clinical_accuracy_certified": False}


def _task_summary(rows):
    patients = defaultdict(set)
    for row in rows:
        patients[row["patient_id"]].add(row["label"])
    return {
        "samples": len(rows),
        "patients": len(patients),
        "positive_samples": sum(r["label"] == 1 for r in rows),
        "negative_samples": sum(r["label"] == 0 for r in rows),
        "positive_patients": sum(1 in labels for labels in patients.values()),
        "negative_subtypes": dict(
            Counter(r["negative_subtype"] for r in rows if r["label"] == 0)
        ),
    }


def build(work_dir, output_dir, *, llm_cache=None, mode="selective-llm"):
    if mode not in ("selective-llm", "rules-only"):
        raise ValueError("mode must be selective-llm or rules-only")
    if mode == "rules-only" and llm_cache is not None:
        raise ValueError("rules-only mode must not import an LLM cache")
    if mode == "selective-llm" and llm_cache is None:
        raise ValueError(
            "selective-llm requires --llm-cache (build never calls a model)"
        )
    work_dir, output_dir = Path(work_dir).resolve(), Path(output_dir).resolve()
    disjoint_output(output_dir, work_dir, llm_cache)
    manifest, records, tasks = load_prepared(work_dir)
    started_code = code_fingerprint()
    disjoint_output(output_dir, manifest["source_root"])
    if mode == "selective-llm":
        with cache_lock(llm_cache):
            cached, llm_status = completed_results(llm_cache, tasks)
    else:
        cached, llm_status = {}, {"requested": 0, "complete": 0, "network_calls": 0}
    tasks_by_id = {t["payload"]["encounter_id"]: t for t in tasks}
    labels, all_evidence = {}, []
    for rec in records:
        row = deepcopy(rec["rule_row"])
        evidence = list(rec["evidence"])
        t = tasks_by_id.get(row["encounter_id"])
        if t and t["task_id"] in cached:
            proposed, additions = apply_result(
                rec["legacy_rule_row"], t, cached[t["task_id"]]
            )
            row = merge_proposals(row, proposed, rec["segments"])
            # Preserve proposal evidence for audit, but never present a rejected
            # proposal as support for the final target label.
            accepted = set(row["llm_fields_applied"].split(";"))
            evidence.extend(e for e in additions if e["variable"] in accepted)
        rec["final_row"] = row
        labels[row["encounter_id"]] = label_encounter(row, rec["segments"], evidence)
        all_evidence.extend(evidence)
    assign_episodes(records, labels)
    samples, assessment, eligibility = make_samples(records, labels)
    validation = validate_dataset(records, labels, samples, assessment)
    summary = {
        "scope": manifest["scope"],
        "mode": mode,
        "encounters": len(records),
        "patients": manifest["patients"],
        "labels": dict(
            Counter(
                "unknown" if l["label"] is None else str(l["label"])
                for l in labels.values()
            )
        ),
        "label_reasons": dict(Counter(l["reason"] for l in labels.values())),
        "tasks": {name: _task_summary(rows) for name, rows in samples.items()},
        "llm": llm_status,
        "physician_adjudication_completed": False,
        "network_calls": 0,
    }
    with atomic_directory(output_dir) as stage:
        for name in ("tasks", "audit", "feature_views", "audit/restricted"):
            (stage / name).mkdir()
        for task, rows in samples.items():
            (stage / "tasks" / task).mkdir()
            write_jsonl(stage / "tasks" / task / "samples.jsonl", rows)
        write_jsonl(stage / "encounters.jsonl.gz", (r["canonical"] for r in records))
        write_jsonl(stage / "encounter_labels.jsonl", labels.values())
        patients = defaultdict(list)
        for r in sorted(
            records,
            key=lambda r: (
                r["canonical"]["encounter"]["start_time"] or "9999",
                r["rule_row"]["encounter_id"],
            ),
        ):
            patients[r["rule_row"]["patient_id"]].append(r["rule_row"]["encounter_id"])
        write_jsonl(
            stage / "patients.jsonl",
            (
                {"patient_id": p, "encounter_ids": ids}
                for p, ids in sorted(patients.items())
            ),
        )
        # No target record is placed in the history view solely because it is a
        # target: the sample contract restricts which view IDs can be loaded.
        write_jsonl(
            stage / "feature_views/diagnosis_assessment.jsonl.gz", assessment.values()
        )
        write_jsonl(
            stage / "feature_views/history_completed.jsonl.gz",
            (history_view(r["full_features"]) for r in records),
        )
        write_jsonl(stage / "audit/eligibility.jsonl", eligibility)
        write_jsonl(stage / "audit/restricted/evidence.jsonl.gz", all_evidence)
        write_jsonl(
            stage / "audit/restricted/segments.jsonl.gz",
            (
                {
                    "encounter_id": r["rule_row"]["encounter_id"],
                    "segments": r["segments"],
                    "legacy_segments": r["legacy_segments"],
                }
                for r in records
            ),
        )
        write_jsonl(
            stage / "audit/restricted/clinical_review_queue.jsonl",
            (
                {**l, "reviewer_label": None, "reviewer_comments": ""}
                for l in labels.values()
            ),
        )
        write_jsonl(
            stage / "audit/restricted/source_metadata.jsonl",
            (
                {
                    "encounter_id": r["rule_row"]["encounter_id"],
                    "batches": r["rule_row"]["batches"],
                    "ever_stroke_source_confirmation": bool(
                        set(r["rule_row"]["batches"].split(";")) & {"BN1", "BN2", "BN3"}
                    ),
                    "llm_fields_applied": r["final_row"]["llm_fields_applied"],
                    "llm_conflicts": r["final_row"]["llm_conflicts"],
                    "semantic_llm_withheld": r["final_row"].get(
                        "semantic_llm_withheld", ""
                    ),
                    "event_phase": r["final_row"].get("event_phase"),
                    "final_diagnosis_text_conflict": r["final_row"].get(
                        "final_diagnosis_text_conflict", False
                    ),
                    "llm_fields_corroborated": r["final_row"].get(
                        "llm_fields_corroborated", ""
                    ),
                }
                for r in records
            ),
        )
        write_jsonl(
            stage / "audit/restricted/llm_imports.jsonl",
            (
                {
                    "task_id": task_id,
                    "cache_key": r["cache_key"],
                    "input_sha256": r["input_sha256"],
                    "response_sha256": sha(r["content"]),
                    "settings": r["settings"],
                    "valid_claims": sum(c["valid"] for c in r["validated_claims"]),
                    "withheld_claims": sum(
                        not c["valid"] for c in r["validated_claims"]
                    ),
                }
                for task_id, r in sorted(cached.items())
            ),
        )
        write_json(
            stage / "audit/source_manifest.json",
            json.loads((work_dir / "audit/source_manifest.json").read_text()),
        )
        write_json(stage / "audit/validation.json", validation)
        write_json(stage / "audit/summary.json", summary)
        (stage / "README.txt").write_text(
            "Bach Mai recurrence datasets\nRead dataset_manifest.json before use.\n"
            "Both tasks share encounter_labels.jsonl. Unknown labels are not training samples.\n"
            "Only the named feature view and input_encounter_ids are predictors. Patient/sample IDs are linkage only.\n"
            "Never load encounters.jsonl.gz, labels, audit, target_encounter_id, negative_subtype or episode_id as model features.\n"
            "Cross-validation must group every encounter/sample by patient_id. Fit transforms only within training folds.\n"
            "No splits, class balancing, imputation, vocabulary fitting or horizon outcomes are generated.\n"
            "Proxy timing and automated clinical labels require validation before clinical interpretation.\n",
            encoding="utf-8",
        )
        if code_fingerprint() != started_code:
            raise ValueError("Code changed during build; rerun on a stable version")
        write_json(
            stage / "dataset_manifest.json",
            {
                "builder_version": VERSION,
                "status": "complete",
                "scope": manifest["scope"],
                "mode": mode,
                "source": manifest["source"],
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "code_sha256": code_fingerprint(),
                "prepared_artifacts": manifest["artifact_sha256"],
                "label_definition": "recurrent acute stroke at the target encounter; first-ever and supported nonacute encounters are negative; uncertainty remains null",
                "diagnosis_policy": "assessment_content_filtered_proxy_v2; not a certified admission-time snapshot",
                "llm_semantics": "Compatible legacy responses are evidence-linked proposals, rechecked under current event-scoping; legacy resolved rules are not imported as label proof",
                "narrative_calendar_dates": "redacted in predictor views; original text and date conflicts preserved in canonical encounters and evidence",
                "history_policy": HISTORY_POLICY
                + "; late edits cannot be excluded without item availability timestamps",
                "cross_validation_group": "patient_id",
                "preassigned_splits": False,
                "horizon_labels": False,
                "predictor_contract": "load only feature_views named by each sample; supervision and audit fields are not predictors",
                "unsupported_modalities": "lab series and ECG unavailable; mixed investigation text is preserved without fabricated numeric measurements",
                "clinical_validation": "Pending physician adjudication; software validation does not establish label accuracy",
                "llm_status": llm_status,
                "artifact_sha256": {
                    str(p.relative_to(stage)): digest(p)
                    for p in sorted(stage.rglob("*"))
                    if p.is_file()
                },
            },
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary
