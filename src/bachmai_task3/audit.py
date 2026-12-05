"""Check serialized cohort, time ordering, labels and ranking inputs."""

import csv
import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from src.bachmai_recurrence.io import digest, instant, read_jsonl
from src.bachmai_recurrence.pipeline import FORBIDDEN_FEATURE_KEYS

from . import VERSION
from .build import (
    FEATURE_PATH,
    POLICY,
    apply_adjudications,
    feature_keys,
    load_coverage,
    load_inputs,
    modality_support,
    summarize,
    unique_by,
)
from .cohort import (
    COHORTS,
    HORIZONS,
    PLANNED_MODEL_HORIZONS,
    PROFILES,
    event_after_index,
    history_for,
    select_indexes,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(root, visits, source_features, coverage, summary):
    features = unique_by(read_jsonl(root / FEATURE_PATH), "encounter_id")
    outcomes = unique_by(read_jsonl(root / "restricted/outcomes.jsonl"), "sample_id")
    reviews = defaultdict(dict)
    for row in read_jsonl(root / "restricted/episode_review_queue.jsonl"):
        existing = reviews[row["sample_id"]]
        require(
            row["candidate_encounter_id"] not in existing, "Repeated review candidate"
        )
        existing[row["candidate_encounter_id"]] = row
    by_patient = defaultdict(list)
    for visit in visits.values():
        by_patient[visit.patient_id].append(visit)
    expected_indexes = {}
    for pid, timeline in by_patient.items():
        selected, _ = select_indexes(timeline, source_features)
        expected_indexes.update(
            {(cohort, pid): v.encounter_id for cohort, v in selected.items()}
        )
    samples = {}
    used = set()
    counts = Counter()
    positivity = 0
    for cohort in COHORTS:
        patients = set()
        for sample in read_jsonl(root / "cohorts" / f"{cohort}.jsonl"):
            sid, pid = sample["sample_id"], sample["patient_id"]
            require(
                pid == sample["cv_group_id"]
                and pid not in patients
                and sid not in samples,
                "Duplicate landmark or invalid patient split group",
            )
            patients.add(pid)
            samples[sid] = sample
            target = outcomes[sid]
            require(
                target["cohort"] == cohort and target["patient_id"] == pid,
                "Supervision linkage mismatch",
            )
            require(
                not (set(sample) & {"label", "horizons", "source_group", "phenotype"}),
                "Supervision exposed in predictor manifest",
            )
            require(
                sample["input_view"] == FEATURE_PATH
                and sample["feature_policy"] == POLICY,
                "Wrong feature view",
            )
            ids = sample["input_encounter_ids"]
            index_id = sample["index_encounter_id"]
            index = visits[index_id]
            t = instant(sample["index_time"])
            require(
                expected_indexes.pop((cohort, pid), None) == index_id
                and ids
                == [
                    v.encounter_id
                    for v in history_for(index, by_patient[pid], source_features)
                ],
                "Missing or incorrect eligible landmark or prediction history",
            )
            require(
                index.completed
                and index.routine
                and index.adult
                and not (index.death or index.quarantined or index.death_conflict)
                and index.kind.casefold() == "inpatient"
                and t == index.end.latest,
                "Invalid release index",
            )
            if cohort == "after_acute_stroke":
                require(
                    index.phenotype == "supported_acute",
                    "Recurrence cohort without an acute index",
                )
            timeline = []
            for eid in ids:
                f, v = features[eid], visits[eid]
                used.add(eid)
                require(
                    v.patient_id == f["patient_id"] == pid and not v.quarantined,
                    "Patient or identity leakage",
                )
                require(
                    v.completed and v.end.latest <= t,
                    "Predictor encounter goes beyond discharge",
                )
                require(
                    eid == index_id or v.end.latest < index.start.earliest,
                    "Earlier visit crosses index admission",
                )
                timeline.append(v.end.latest)
            require(timeline == sorted(timeline), "History events out of order")
            require(
                sample["input_days_before_index"]
                == [(t - end).total_seconds() / 86400 for end in timeline],
                "Predictor recency is not anchored at index discharge",
            )
            require(
                set(target["horizons"]) == {str(h) for h in HORIZONS},
                "Horizon coverage incomplete",
            )
            declared = instant(target["verified_capture_through"])
            reached = t
            for begin, end in sorted(coverage.get(pid, [])):
                if begin <= reached < end:
                    reached = end
            require(reached == declared, "Verified capture has unsupported follow-up")
            contacted = instant(target["last_contact_proxy_through"])
            possible_contacts = [
                v.end.latest
                for v in by_patient[pid]
                if v.completed and not v.quarantined and v.start.earliest > t
            ]
            require(
                contacted == max(possible_contacts, default=t),
                "Contact proxy includes invalid follow-up",
            )
            seen_positive = {}
            for eid, row in reviews[sid].items():
                event = visits[eid]
                status, reason = event_after_index(index, event, by_patient[pid])
                require(
                    event.patient_id == pid
                    and row["index_encounter_id"] == index_id
                    and row["cohort"] == cohort
                    and row["candidate_status"]
                    == ("excluded" if status == "unrelated" else status)
                    and row["reason"] == reason
                    and row["source_group"] == event.source_group
                    and row["evidence_ids"] == list(event.evidence)
                    and row["admission"]
                    == (event.start.json() if event.start else None)
                    and row["onset"] == (event.onset.json() if event.onset else None),
                    "Review row disagreeing with source episode or timeline",
                )
            for h in HORIZONS:
                cutoff = t + timedelta(days=h)
                require(
                    set(target["horizons"][str(h)]) == set(PROFILES),
                    "Profile coverage incomplete",
                )
                for profile, state in target["horizons"][str(h)].items():
                    y, mask = state["label"], state["mask"]
                    reason = state["reason"]
                    eid = state["event_encounter_id"]
                    counts[(cohort, h, profile, y)] += 1
                    require(
                        (y is None or type(y) is int and y in {0, 1})
                        and type(mask) is int
                        and mask == int(y is not None),
                        "Invalid label or mask",
                    )
                    if y == 1:
                        event = visits[eid]
                        adjudication = reviews[sid][eid]
                        require(
                            eid not in ids
                            and event.patient_id == pid
                            and event.start
                            and t
                            < event.start.earliest
                            <= event.start.latest
                            <= cutoff,
                            "Positive is not a future admission within horizon",
                        )
                        require(
                            event.phenotype == "supported_acute"
                            and event.kind.casefold() == "inpatient"
                            and not event.quarantined,
                            "Positive lacks eligible phenotype",
                        )
                        if reason == "positive_supported":
                            require(
                                event.onset
                                and event.onset.earliest > t
                                and adjudication["candidate_status"] == "supported",
                                "Proposed event has unverified post-discharge onset",
                            )
                        else:
                            require(
                                profile == "contact_proxy"
                                and reason == "positive_proxy"
                                and adjudication["candidate_status"] == "proxy",
                                "Admission proxy contaminated evidence-supported positives",
                            )
                        require(
                            profile not in seen_positive
                            or seen_positive[profile] == eid,
                            "First recorded event changed with a longer horizon",
                        )
                        seen_positive[profile] = eid
                        positivity += 1
                    else:
                        require(
                            eid is None and profile not in seen_positive,
                            "Invalid post-event label or event attached to nonpositive",
                        )
                    if y == 0:
                        if reason == "negative_verified_capture":
                            require(
                                declared >= cutoff,
                                "Negative without documented continuous capture",
                            )
                        else:
                            require(
                                profile == "contact_proxy"
                                and reason == "negative_last_contact_proxy"
                                and contacted >= cutoff,
                                "Proxy negative without late contact",
                            )
                        require(
                            not any(
                                row["candidate_status"] != "excluded"
                                and (
                                    not visits[e].start
                                    or visits[e].start.earliest <= cutoff
                                )
                                for e, row in reviews[sid].items()
                            ),
                            "Negative contains an unresolved future candidate",
                        )
                        require(
                            not any(
                                not visits[d["encounter_id"]].start
                                or visits[d["encounter_id"]].start.earliest <= cutoff
                                for d in target["competing_death"]
                            ),
                            "Death treated as event-free follow-up",
                        )
                strict, proxy = (target["horizons"][str(h)][p] for p in PROFILES)
                require(
                    not strict["mask"] or strict["label"] == proxy["label"],
                    "Proxy contradicted evidence-supported label",
                )
    require(set(samples) == set(outcomes), "Outcomes and predictor samples differ")
    require(not expected_indexes, "Eligible patients missing from released cohorts")
    require(used == set(features), "Unused or missing feature encounter")
    for f in features.values():
        require(
            f == source_features[f["encounter_id"]],
            "Exported predictor changed from source view",
        )
        require(
            not FORBIDDEN_FEATURE_KEYS.intersection(feature_keys(f)),
            "Outcome metadata entered predictor view",
        )
        for block in f["modalities"].values():
            for record in [block, *block.get("records", [])]:
                available = instant(record.get("available_time"))
                if available:
                    require(
                        available <= visits[f["encounter_id"]].end.latest,
                        "Post-completion item entered features",
                    )
    for row in summary:
        key = row["cohort"], row["horizon_days"], row["profile"]
        require(
            all(
                counts[(*key, v)] == row[k]
                for v, k in [(1, "positive"), (0, "negative"), (None, "unknown")]
            ),
            "Public support table does not match labels",
        )
    require(set(reviews) <= set(samples), "Review rows have unknown landmarks")
    seen = set()
    for row in read_jsonl(root / "restricted/ranking_candidates.jsonl"):
        sid, h, profile = row["sample_id"], row["horizon_days"], row["label_profile"]
        key = sid, h, profile
        require(
            key not in seen and h in PLANNED_MODEL_HORIZONS,
            "Duplicate or unexpected ranking candidate",
        )
        seen.add(key)
        y = outcomes[sid]["horizons"][str(h)][profile]
        require(
            y["mask"] == 1
            and row["label"] == y["label"]
            and row["label_basis"] == y["reason"],
            "Unobserved or mismatched ranking supervision",
        )
        require(
            row["patient_id"] == samples[sid]["patient_id"]
            and row["hardness"] == "unscored_training_candidate",
            "Ranking candidate contains incorrect group or mined score",
        )
    require(bool(samples), "Empty cohort output")
    return {
        "passed": True,
        "samples": len(samples),
        "feature_encounters": len(used),
        "positive_horizon_profile_assignments_checked": positivity,
        "ranking_candidates_checked": len(seen),
        "clinical_validation": "pending_physician_adjudication",
        "checks": [
            "patient_and_encounter_linkage",
            "as_of_discharge_order",
            "predictor_supervision_separation",
            "horizon_boundary_and_onset",
            "negative_observation_basis",
            "death_not_negative",
            "uncertain_event_veto",
            "positive_monotonicity",
            "first_event_consistency",
            "nested_profile_consistency",
            "aggregate_reconciliation",
            "feature_view_matches_source",
            "episode_review_matches_source",
            "ranking_candidate_eligibility",
        ],
    }


def audit_release(root):
    """Reopen a published dataset and verify it against the frozen source."""
    root = Path(root)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    require(
        manifest["status"] == "complete"
        and manifest["scope"] == "full"
        and manifest["version"] == VERSION,
        "Unsupported or incomplete Task 3 release",
    )
    files = {
        str(path.relative_to(root)): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != root / "dataset_manifest.json"
    }
    require(
        files == manifest["artifact_sha256"],
        "Task 3 artifact inventory or checksum changed",
    )
    source, prepared = Path(manifest["source_release"]), Path(manifest["prepared"])
    require(
        digest(source / "dataset_manifest.json") == manifest["source_manifest_sha256"],
        "Source manifest changed",
    )
    visits, features, upstream = load_inputs(source, prepared)
    require(
        upstream["prepared_artifacts"]["records.jsonl.gz"]
        == manifest["prepared_records_sha256"],
        "Source preparation changed",
    )
    for field in ("coverage_file", "adjudication_file"):
        path = manifest[field]
        require(
            (digest(path) if path else None) == manifest[field + "_sha256"],
            f"{field} changed",
        )
    apply_adjudications(manifest["adjudication_file"], visits)
    coverage = load_coverage(
        manifest["coverage_file"], {v.patient_id for v in visits.values()}
    )
    cohorts = {c: list(read_jsonl(root / "cohorts" / f"{c}.jsonl")) for c in COHORTS}
    outcomes = unique_by(read_jsonl(root / "restricted/outcomes.jsonl"), "sample_id")
    summary = summarize(cohorts, outcomes)
    tables = {
        "horizon_support": summary,
        "modality_support": modality_support(cohorts, features),
    }
    for name, rows in tables.items():
        with (root / "audit" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in row.items()} for row in rows],
                f"{name} does not reconcile to released records",
            )
    result = validate(root, visits, features, coverage, summary)
    require(
        result == json.loads((root / "audit/validation.json").read_text()),
        "Release audit no longer matches build validation",
    )
    print(
        f"Release audit passed: {result['samples']:,} samples and {len(files):,} artifact checksums",
        flush=True,
    )
