"""Evidence-supported binary labels, with abstention and episode safeguards."""

from __future__ import annotations

import re
from collections import defaultdict

from src.bachmai_analysis.cleaning import folded, parse_date
from src.bachmai_analysis.v2.rules import (
    ACUTE,
    GROUPS,
    PREVENTION,
    RECURRENT,
    STROKE,
    old_context,
    personal,
)
from src.bachmai_analysis.v2.sources import sha

from .clinical import assertion
from .io import instant

LABEL_VARIABLES = {
    "acute_status",
    "prior_stroke_status",
    "explicit_first",
    "explicit_recurrent",
}
STABLE = re.compile(
    r"khong (?:co )?(?:trieu chung|dau hieu|dot quy|ton thuong) moi|"
    r"di chung.{0,35}on dinh|(?:liet|yeu).{0,30}(?:nhu cu|khong thay doi)|"
    r"^(?:benh nhan\s+)?(?:tai kham|kham lai|kham dinh ky|cap thuoc|lay thuoc)\b"
)


def current_stroke_concerns(row, segments):
    """Negative labels need more than a nonstroke primary ICD code."""
    refs = []
    for s in segments:
        if not personal(s) or s["section"] in (
            "history",
            "history_field",
            "referral",
            "admission_diagnosis",
        ):
            continue
        t = folded(s["text"])
        for m in STROKE.finditer(t):
            state = assertion(t, m)
            if state not in ("Present", "Uncertain") or old_context(
                t, m, s, parse_date(row.get("admit_time"))
            ):
                continue
            if (
                state == "Present"
                and row["acute_status"] == "Past stroke / follow-up"
                and re.search(r"(?:tai kham|di chung|sau)\s*$", t[: m.start()])
            ):
                continue
            if (
                state == "Present"
                and row["acute_status"] == "Past stroke / follow-up"
                and s["field"] == "icdName"
                and not ACUTE.search(t)
                and not RECURRENT.search(t)
            ):
                continue  # an unqualified stroke code may describe follow-up
            # Prophylaxis is neither a new event nor a reason to reject a clear
            # stable follow-up. Suspected current stroke, however, is unresolved.
            if PREVENTION.search(t[max(0, m.start() - 65) : m.end()]):
                continue
            refs.append(s["evidence_id"])
    return sorted(set(refs))


def label_encounter(row, segments, evidence):
    concerns = current_stroke_concerns(row, segments)
    result = {
        "label_id": "label_" + row["encounter_id"],
        "patient_id": row["patient_id"],
        "target_encounter_id": row["encounter_id"],
        "label": None,
        "label_status": "unresolved",
        "negative_subtype": None,
        "reason": "insufficient_or_uncertain_evidence",
        "acute_status": row["acute_status"],
        "recurrence_group": row["recurrence_group"],
        "prior_stroke_status": row["prior_stroke_status"],
        "label_method": "rules_and_selective_llm"
        if LABEL_VARIABLES & set(row.get("llm_fields_applied", "").split(";"))
        else "rules",
        "evidence_ids": sorted(
            {
                e["evidence_id"]
                for e in evidence
                if e["variable"]
                in LABEL_VARIABLES
                | {"acute_evidence", "prior_stroke", "stroke_sequela_code"}
            }
        ),
        "negative_safety_concern_ids": concerns,
        "physician_adjudicated": False,
        "source_confirmation_used_as_label": False,
        "episode_status": "not_acute",
        "episode_id": None,
        "event_phase": row.get("event_phase", "legacy"),
        "current_acute_evidence_ids": row.get("current_acute_evidence_ids", []),
        "current_event_timing_conflicts": row.get("current_event_timing_conflicts", []),
        "final_diagnosis_text_conflict": row.get(
            "final_diagnosis_text_conflict", False
        ),
    }
    # This includes disagreements even when apply_result rightly retained a rule.
    label_conflict = any(v in row.get("llm_conflicts", "") for v in LABEL_VARIABLES)
    if row["quarantined"]:
        result["reason"] = "quarantined_identity_or_material_conflict"
    elif row.get("final_diagnosis_text_conflict"):
        result["reason"] = "conflicting_final_primary_diagnosis_text"
    elif row.get("event_phase") in (
        "recovery_or_continuation",
        "new_event_at_recovery_contact_requires_review",
        "new_or_worsening_symptoms_at_followup_requires_review",
    ):
        result["reason"] = row["event_phase"]
    elif row.get("event_phase") == "stable_followup" and not row.get(
        "explicit_recurrent"
    ):
        result.update(
            label=0,
            label_status="supported",
            negative_subtype="stable_followup",
            reason="routine_followup_without_supported_new_event",
        )
    elif label_conflict or row["prior_stroke_status"] == "Conflicting":
        result["reason"] = "conflicting_label_evidence"
    elif row.get("current_event_timing_conflicts"):
        result["reason"] = "current_event_timing_requires_adjudication"
    elif (
        row.get("onset_date_conflict")
        and row["acute_status"] == "Acute stroke supported"
    ):
        result["reason"] = "conflicting_current_onset_dates"
    elif row["acute_status"] == "Acute stroke supported":
        if row["recurrence_group"] == GROUPS[1]:
            result.update(
                label=1,
                label_status="supported",
                reason="current_acute_stroke_with_prior_stroke_support",
            )
        elif row["recurrence_group"] == GROUPS[0]:
            result.update(
                label=0,
                label_status="supported",
                negative_subtype="first_ever",
                reason="current_acute_stroke_with_explicit_first_or_prior_denial",
            )
        else:
            result["reason"] = "acute_stroke_recurrence_undetermined"
    elif concerns or row.get("has_acute_wording"):
        result["reason"] = "current_stroke_evidence_requires_review"
    elif (
        row["acute_status"] == "Current nonstroke diagnosis"
        and not row["secondary_stroke_code"]
    ):
        narrative = [
            s
            for s in segments
            if s["field"]
            in ("clinicalNote", "pathologicalProcess", "partExam", "fullExam")
        ]
        if any(len(s["text"].strip()) >= 20 for s in narrative):
            result.update(
                label=0,
                label_status="supported",
                negative_subtype="nonstroke_encounter",
                reason="final_nonstroke_diagnosis_with_clinical_context_and_no_current_stroke_support",
            )
        else:
            result["reason"] = "nonstroke_code_without_sufficient_clinical_context"
    elif row["acute_status"] == "Past stroke / follow-up":
        stable = [
            s["evidence_id"]
            for s in segments
            if s["field"]
            in ("hospitalizationReason", "pathologicalProcess", "clinicalNote")
            and personal(s)
            and STABLE.search(folded(s["text"]))
        ]
        if stable:
            result.update(
                label=0,
                label_status="supported",
                negative_subtype="stable_followup",
                reason="documented_stable_or_routine_followup_without_new_stroke_support",
            )
            result["evidence_ids"] = sorted(set(result["evidence_ids"] + stable))
        else:
            result["reason"] = "past_stroke_code_alone_does_not_establish_negative"
    return result


def assign_episodes(records, labels):
    """Use preceding observations only; time gaps alone never prove recurrence.

    The first captured acute event may itself be recurrent. Exact onset dates
    are not required for all labels; they resolve duplicated/overlapping events.
    """
    by_patient = defaultdict(list)
    for rec in records:
        by_patient[rec["canonical"]["patient_id"]].append(rec)
    for visits in by_patient.values():
        visits.sort(
            key=lambda r: (
                r["canonical"]["encounter"]["start_time"] or "9999",
                r["rule_row"]["encounter_id"],
            )
        )
        acute = []
        for rec in visits:
            row = rec["final_row"]
            if row["acute_status"] != "Acute stroke supported" or row["quarantined"]:
                continue
            label = labels[row["encounter_id"]]
            current = rec["canonical"]["encounter"]
            a = instant(current["start_time"])
            onset = row.get("onset_date")
            process = "\n".join(
                folded(s["text"])
                for s in rec["segments"]
                if s["field"] == "pathologicalProcess"
            )
            match, status = None, "new_or_unlinked_acute_event"
            for previous in reversed(acute):
                previous_time = instant(
                    previous["canonical"]["encounter"]["start_time"]
                )
                end = instant(previous["canonical"]["encounter"]["end_time"])
                previous_onset = previous["final_row"].get("onset_date")
                # Without ordered timestamps, distinctness cannot be inferred
                # from lexical IDs or imputed midnight values.
                same_onset = onset and previous_onset and onset == previous_onset
                overlap = (
                    a is not None
                    and previous_time is not None
                    and end is not None
                    and previous_time <= a <= end
                )
                new_onset = onset and previous_onset and onset > previous_onset
                prior_process = "\n".join(
                    folded(s["text"])
                    for s in previous["segments"]
                    if s["field"] == "pathologicalProcess"
                )
                copied = (
                    len(process) >= 40 and process == prior_process and not new_onset
                )
                if same_onset or (overlap and not new_onset):
                    match, status = previous, "same_event_or_overlapping_continuation"
                    break
                if copied:
                    match, status = previous, "copied_onset_narrative_requires_review"
                    break
            label["episode_status"] = status
            label["episode_id"] = (
                labels[match["rule_row"]["encounter_id"]]["episode_id"]
                if match
                else "episode_" + sha([row["patient_id"], row["encounter_id"]])[:20]
            )
            if match:
                label["label_before_episode_check"] = label["label"]
                label.update(label=None, label_status="unresolved", reason=status)
            acute.append(rec)
