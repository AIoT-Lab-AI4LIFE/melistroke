"""Build an immutable, audited post-discharge dataset from the clean release."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from src.bachmai_analysis.v2.sources import sha
from src.bachmai_recurrence.features import informative
from src.bachmai_recurrence.io import (
    atomic_directory,
    digest,
    disjoint_output,
    instant,
    read_jsonl,
    write_json,
    write_jsonl,
)
from src.bachmai_recurrence.pipeline import FORBIDDEN_FEATURE_KEYS

from . import VERSION
from .cohort import (
    COHORTS,
    HORIZONS,
    PLANNED_MODEL_HORIZONS,
    PROFILES,
    history_for,
    make_outcome,
    select_indexes,
)
from .phenotype import Bounds, abstract

DATASET = Path("data/clean/bachmai_recurrence/v2_2_3")
PREPARED = Path("results/bachmai_recurrence_v2_2_3/prepared")
DEFAULT_OUTPUT = Path("data/clean/bachmai_task3_postdischarge/v1")
FEATURE_PATH = "feature_views/history_completed.jsonl.gz"
POLICY = "completed_encounter_export_proxy_v1"


def unique_by(rows, key):
    result = {}
    for row in rows:
        identifier = row[key]
        if identifier in result:
            raise ValueError(f"Duplicate {key}")
        result[identifier] = row
    return result


def load_inputs(source, prepared):
    manifest = json.loads((source / "dataset_manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("scope") != "full":
        raise ValueError("A complete upstream full build is required")
    for path, checksum in manifest["artifact_sha256"].items():
        if digest(source / path) != checksum:
            raise ValueError(f"Upstream release checksum mismatch for {path}")
    records_path = prepared / "records.jsonl.gz"
    if digest(records_path) != manifest["prepared_artifacts"]["records.jsonl.gz"]:
        raise ValueError("Prepared facts do not belong to the released encounters")
    labels = unique_by(
        read_jsonl(source / "encounter_labels.jsonl"), "target_encounter_id"
    )
    sources = unique_by(
        read_jsonl(source / "audit/restricted/source_metadata.jsonl"), "encounter_id"
    )
    canonical = unique_by(read_jsonl(source / "encounters.jsonl.gz"), "encounter_id")
    if set(canonical) != set(labels) or set(canonical) != set(sources):
        raise ValueError("Upstream linkage coverage differs across tables")
    visits = {}
    for r in read_jsonl(records_path):
        eid = r["canonical"]["encounter_id"]
        if (
            eid in visits
            or r["canonical"] != canonical[eid]
            or labels[eid]["patient_id"] != canonical[eid]["patient_id"]
        ):
            raise ValueError(
                "Prepared encounter, canonical and label linkage disagrees"
            )
        visits[eid] = abstract(r, labels[eid], sources[eid]["batches"])
    if set(visits) != set(canonical):
        raise ValueError("Preparation did not cover all released encounters")
    features = unique_by(read_jsonl(source / FEATURE_PATH), "encounter_id")
    if set(features) != set(canonical):
        raise ValueError(
            "Historical feature coverage differs from canonical encounters"
        )
    for eid, view in features.items():
        if view["patient_id"] != canonical[eid]["patient_id"]:
            raise ValueError("Historical view and canonical timeline disagree")
    return visits, {e: v for e, v in features.items() if informative(v)}, manifest


def load_coverage(path, patients):
    """Explicit confirmation of continuous hospital admission capture only."""
    intervals = defaultdict(list)
    if path is None:
        return intervals
    for row in read_jsonl(path):
        required = {"patient_id", "start", "end", "basis", "evidence_reference"}
        if set(row) != required or row["patient_id"] not in patients:
            raise ValueError("Invalid coverage record or patient")
        if (
            row["basis"] != "verified_continuous_hospital_capture"
            or not row["evidence_reference"].strip()
        ):
            raise ValueError(
                "Administrative coverage requires an explicit confirmation reference"
            )
        start, end = instant(row["start"]), instant(row["end"])
        if start is None or end is None or start >= end:
            raise ValueError("Coverage requires ordered precise timestamps")
        intervals[row["patient_id"]].append((start, end))
    return intervals


def apply_adjudications(path, visits):
    if path is None:
        return {}
    reviews = unique_by(read_jsonl(path), "encounter_id")
    for eid, row in reviews.items():
        visit = visits.get(eid)
        if (
            visit is None
            or visit.quarantined
            or not row.get("reviewer")
            or not row.get("evidence_reference")
        ):
            raise ValueError(
                "Adjudication requires a valid encounter, reviewer and source reference"
            )
        action = row.get("decision")
        if action in {"continuation", "non_event", "uncertain"}:
            visits[eid] = replace(
                visit,
                phenotype=action,
                phenotype_reason="reviewed_" + action,
                history_stroke=False,
            )
        elif action == "supported_acute":
            start = instant(row.get("onset_earliest"))
            end = instant(row.get("onset_latest"))
            if (
                start is None
                or end is None
                or not visit.start
                or end > visit.start.latest
            ):
                raise ValueError(
                    "An acute episode review needs source-supported onset bounds by admission"
                )
            visits[eid] = replace(
                visit,
                phenotype="supported_acute",
                phenotype_reason="reviewed_supported_acute",
                history_stroke=True,
                onset=Bounds(start, end),
            )
        else:
            raise ValueError("Unknown episode review decision")
    return reviews


def index_record(index, visits, features, cohort):
    history = history_for(index, visits, features)
    return {
        "sample_id": "t3_" + sha([cohort, index.encounter_id])[:20],
        "patient_id": index.patient_id,
        "cv_group_id": index.patient_id,
        "index_encounter_id": index.encounter_id,
        "index_time": index.end.latest.isoformat(),
        "input_encounter_ids": [v.encounter_id for v in history],
        "input_days_before_index": [
            (index.end.latest - v.end.latest).total_seconds() / 86400 for v in history
        ],
        "input_view": FEATURE_PATH,
        "feature_policy": POLICY,
    }, history


def candidate_pairs(sample, outcomes, history):
    context = {
        "index_stroke_supported": history[-1].history_stroke,
        "documented_stroke_context": any(
            v.history_stroke or v.prior_stroke for v in history
        ),
        "history_length_band": "one" if len(history) == 1 else "multiple",
    }
    for h in PLANNED_MODEL_HORIZONS:
        for profile, state in outcomes[str(h)].items():
            if state["label"] is None or (
                state["label"] == 0 and not context["documented_stroke_context"]
            ):
                continue
            yield {
                "sample_id": sample["sample_id"],
                "patient_id": sample["patient_id"],
                "horizon_days": h,
                "label_profile": profile,
                "label": state["label"],
                "context": context,
                "label_basis": state["reason"],
                "hardness": "unscored_training_candidate",
            }


def summarize(cohorts, outcomes):
    table = []
    for cohort, samples in cohorts.items():
        for h in HORIZONS:
            for profile in PROFILES:
                counts, unknown_reasons = Counter(), Counter()
                positive_patients, negative_patients, event_ids = set(), set(), set()
                for sample in samples:
                    y = outcomes[sample["sample_id"]]["horizons"][str(h)][profile]
                    counts[y["label"]] += 1
                    if y["label"] == 1:
                        positive_patients.add(sample["patient_id"])
                        event_ids.add(y["event_encounter_id"])
                    elif y["label"] == 0:
                        negative_patients.add(sample["patient_id"])
                    else:
                        unknown_reasons[y["reason"]] += 1
                # A planning heuristic. Actual train and validation support
                # still needs checking after fixing patient-grouped folds.
                support = min(len(positive_patients), len(negative_patients)) >= 25
                table.append(
                    {
                        "cohort": cohort,
                        "horizon_days": h,
                        "profile": profile,
                        "samples": len(samples),
                        "positive": counts[1],
                        "negative": counts[0],
                        "unknown": counts[None],
                        "unknown_insufficient_observation": unknown_reasons[
                            "insufficient_observation"
                        ],
                        "unknown_unresolved_event": unknown_reasons[
                            "potential_stroke_unresolved_in_window"
                        ],
                        "unknown_competing_death": unknown_reasons[
                            "competing_death_or_imprecise_death_time"
                        ],
                        "positive_patients": len(positive_patients),
                        "negative_patients": len(negative_patients),
                        "positive_encounters": len(event_ids),
                        "exploratory_5fold_count_support": support,
                        "planned_head": h in PLANNED_MODEL_HORIZONS,
                    }
                )
    return table


def feature_keys(value):
    if isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from feature_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from feature_keys(item)


def modality_support(cohorts, features):
    modalities = sorted(
        {name for view in features.values() for name in view["modalities"]}
    )
    rows = []
    for cohort, samples in cohorts.items():
        for name in modalities:
            index_count = any_count = past_count = 0
            for sample in samples:
                states = []
                for eid in sample["input_encounter_ids"]:
                    block = features[eid]["modalities"][name]
                    present = (
                        block["capture_status"] == "partial"
                        if name == "demographics"
                        else bool(block["records"])
                    )
                    states.append(present)
                index_count += states[-1]
                any_count += any(states)
                past_count += any(states[:-1])
            rows.append(
                {
                    "cohort": cohort,
                    "modality": name,
                    "samples": len(samples),
                    "index_documented": index_count,
                    "any_input_documented": any_count,
                    "prior_input_documented": past_count,
                }
            )
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(source, prepared, output, coverage_path=None, adjudication_path=None):
    source, prepared, output = map(Path, (source, prepared, output))
    disjoint_output(output, source, prepared, coverage_path, adjudication_path)
    visits, features, upstream = load_inputs(source, prepared)
    print(f"Verified and abstracted {len(visits):,} source encounters", flush=True)
    reviews = apply_adjudications(adjudication_path, visits)
    people = defaultdict(list)
    for v in visits.values():
        people[v.patient_id].append(v)
    coverage = load_coverage(coverage_path, people)
    cohorts = {name: [] for name in COHORTS}
    outcomes = {}
    review_queue, ranking, index_exclusions = [], [], []
    reasons = Counter()
    used = set()
    for patient_id, timeline in sorted(people.items()):
        selected, excluded = select_indexes(timeline, features)
        index_exclusions.extend(
            {"encounter_id": eid, "reason": reason} for eid, reason in excluded
        )
        for cohort, index in selected.items():
            sample, history = index_record(index, timeline, features, cohort)
            sid = sample["sample_id"]
            cohorts[cohort].append(sample)
            used.update(sample["input_encounter_ids"])
            labels, records, deaths, last_contact, verified = make_outcome(
                index, timeline, coverage[patient_id]
            )
            outcomes[sid] = {
                "sample_id": sid,
                "patient_id": patient_id,
                "cohort": cohort,
                "source_group": index.source_group,
                "horizons": labels,
                "last_contact_proxy_through": last_contact.isoformat(),
                "verified_capture_through": verified.isoformat(),
                "competing_death": [
                    {
                        "encounter_id": v.encounter_id,
                        "start": v.start.json() if v.start else None,
                        "end": v.end.json() if v.end else None,
                        "source_conflict": v.death_conflict,
                    }
                    for v in deaths
                ],
            }
            ranking.extend(
                {**r, "cohort": cohort}
                for r in candidate_pairs(sample, labels, history)
            )
            t = index.end.latest
            for v, status, reason in records:
                if v.start and v.start.earliest > t + timedelta(days=max(HORIZONS)):
                    continue
                reasons[(cohort, status, reason)] += 1
                review_queue.append(
                    {
                        "sample_id": sid,
                        "cohort": cohort,
                        "index_encounter_id": index.encounter_id,
                        "candidate_encounter_id": v.encounter_id,
                        "candidate_status": status,
                        "reason": reason,
                        "phenotype_basis": v.phenotype_reason,
                        "admission": v.start.json() if v.start else None,
                        "onset": v.onset.json() if v.onset else None,
                        "evidence_ids": v.evidence,
                        "source_group": v.source_group,
                        "review_supplied": v.encounter_id in reviews,
                    }
                )
    summary = summarize(cohorts, outcomes)
    with atomic_directory(output) as stage:
        for path in (
            stage / "restricted",
            stage / "feature_views",
            stage / "audit",
            stage / "cohorts",
        ):
            path.mkdir(mode=0o700)
        for name, rows in cohorts.items():
            write_jsonl(stage / "cohorts" / f"{name}.jsonl", rows)
        for eid in sorted(used):
            forbidden = FORBIDDEN_FEATURE_KEYS & set(feature_keys(features[eid]))
            if forbidden:
                raise ValueError(f"Forbidden feature keys {sorted(forbidden)}")
        write_jsonl(stage / FEATURE_PATH, (features[e] for e in sorted(used)))
        write_jsonl(stage / "restricted/outcomes.jsonl", outcomes.values())
        write_jsonl(stage / "restricted/episode_review_queue.jsonl", review_queue)
        write_jsonl(stage / "restricted/ranking_candidates.jsonl", ranking)
        write_jsonl(stage / "restricted/index_exclusions.jsonl", index_exclusions)
        write_csv(stage / "audit/horizon_support.csv", summary)
        write_csv(
            stage / "audit/modality_support.csv", modality_support(cohorts, features)
        )
        write_json(
            stage / "audit/build_summary.json",
            {
                "source_patients": len(people),
                "source_encounters": len(visits),
                "cohort_sizes": {name: len(rows) for name, rows in cohorts.items()},
                "feature_encounters": len(used),
                "unique_index_patients": len(
                    {s["patient_id"] for rows in cohorts.values() for s in rows}
                ),
                "input_history_length": {
                    name: dict(
                        sorted(
                            Counter(len(s["input_encounter_ids"]) for s in rows).items()
                        )
                    )
                    for name, rows in cohorts.items()
                },
                "episode_review_rows": len(review_queue),
                "episode_reviews_imported": len(reviews),
                "patients_with_verified_capture_intervals": sum(
                    bool(c) for c in coverage.values()
                ),
                "ranking_candidate_rows": len(ranking),
                "index_exclusions": dict(
                    Counter(r["reason"] for r in index_exclusions)
                ),
                "event_dispositions": [
                    {"cohort": k[0], "status": k[1], "reason": k[2], "count": n}
                    for k, n in sorted(reasons.items())
                ],
                "upstream_phenotype_counts": dict(
                    Counter(v.phenotype for v in visits.values())
                ),
                "clinical_validation": "source_supported_evidence_pending_physician_adjudication",
            },
        )
        from .audit import validate

        validation = validate(stage, visits, features, coverage, summary)
        write_json(stage / "audit/validation.json", validation)
        write_report(stage, summary, validation)
        write_json(
            stage / "dataset_manifest.json",
            {
                "status": "complete",
                "version": VERSION,
                "scope": "full",
                "source_release": str(source),
                "prepared": str(prepared),
                "source_manifest_sha256": digest(source / "dataset_manifest.json"),
                "prepared_records_sha256": upstream["prepared_artifacts"][
                    "records.jsonl.gz"
                ],
                "coverage_file": str(coverage_path) if coverage_path else None,
                "coverage_file_sha256": digest(coverage_path)
                if coverage_path
                else None,
                "adjudication_file": str(adjudication_path)
                if adjudication_path
                else None,
                "adjudication_file_sha256": digest(adjudication_path)
                if adjudication_path
                else None,
                "horizons_days": HORIZONS,
                "planned_head_days": PLANNED_MODEL_HORIZONS,
                "prediction_time": "first eligible routine inpatient discharge per patient within each cohort",
                "endpoint": "first subsequent recorded inpatient admission associated with a distinct acute stroke",
                "label_profiles": PROFILES,
                "feature_policy": POLICY,
                "predictor_contract": "Reuse modality payloads and relative recency. Patient, encounter and sample IDs are only join or grouping keys. Absolute landmark time, delivery source, review, outcomes and ranking metadata are not predictors.",
                "clinical_validation": validation["clinical_validation"],
                "verified_capture_documented": bool(any(coverage.values())),
                "artifact_sha256": {
                    str(path.relative_to(stage)): digest(path)
                    for path in sorted(stage.rglob("*"))
                    if path.is_file()
                },
                "code_sha256": {
                    path.name: digest(path)
                    for path in sorted(Path(__file__).parent.glob("*.py"))
                },
            },
        )
    print(
        f"Built and audited {sum(map(len, cohorts.values())):,} samples at {output}",
        flush=True,
    )


def write_report(stage, summary, validation):
    counts = json.loads((stage / "audit/build_summary.json").read_text())
    lines = [
        "# Bach Mai Task 3 post-discharge dataset",
        "",
        f"Full source release: {counts['source_encounters']:,} encounters from {counts['source_patients']:,} patients.",
        "Landmark: first eligible routine inpatient discharge per patient in each cohort. Predictor views use completed encounter content as a proxy for availability, because item publication times are unavailable.",
        "Endpoint: a recorded inpatient acute stroke admission with evidence supporting a distinct episode. Admission time defines the window. Onset bounds govern whether the episode began after discharge.",
        "",
        "The evidence-supported profile requires identified post-landmark onset for automatic positives and explicit continuous hospital capture for negatives. The contact proxy profile also accepts eligible acute admission proxies and negatives supported only by a later completed encounter. Both retain uncertainty and competing death outside the binary loss.",
        "A later contact does not establish absence of stroke or complete follow-up outside the hospital. These labels are retrospective research labels. Clinical verification of individual cases requires source review.",
        "The after-acute-stroke cohort is nested by patient. It can use a different landmark for the same patient. Report the cohorts separately and use `cv_group_id` as the patient grouping key.",
        "",
        "| Cohort | Days | Profile | Positive | Negative | Unknown | Positive patients | Exploratory count support |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    lines.extend(
        f"| {r['cohort']} | {r['horizon_days']} | {r['profile']} | {r['positive']:,} | {r['negative']:,} | {r['unknown']:,} | {r['positive_patients']:,} | {'Yes' if r['exploratory_5fold_count_support'] else 'No'} |"
        for r in summary
    )
    lines.extend(
        [
            "",
            "The count screen requires at least 25 distinct patients of each class. Fold-specific feasibility still requires review. Head selection must use frozen, reviewed label support. The planned model horizons are 30 and 90 days.",
            "Each label profile uses the earliest event it can support. An unknown label has mask 0 and stays outside training and evaluation for that horizon. The 7-, 180- and 365-day rows are support audits.",
            f"Dataset validation passed across {validation['samples']:,} analytic landmarks. Physician adjudication remains pending for the dataset.",
            "Ranking metadata contains unscored, horizon-specific candidates. Keep it outside predictor inputs. Fit all hardness scores and pair sampling inside each training partition.",
            "Patient-level outcomes, exclusions and review candidates are under `restricted/`. Supervision and source metadata are stored separately from feature views.",
            "",
        ]
    )
    for name, lengths in counts["input_history_length"].items():
        lines.append(
            f"- `{name}`: {lengths.get('1', 0):,} of {counts['cohort_sizes'][name]:,} landmarks have only the index encounter."
        )
    lines.extend(
        [
            "",
            "See `audit/modality_support.csv` for modality documentation counts by input scope. Demographics coverage means age or recorded sex is available. Other blocks are counted when they have at least one exported record.",
            "",
        ]
    )
    (stage / "report.md").write_text("\n".join(lines), encoding="utf-8")
