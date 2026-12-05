"""As-of-discharge samples and per-horizon observation states."""

from __future__ import annotations

from datetime import timedelta

from .phenotype import Visit

HORIZONS = (7, 30, 90, 180, 365)
PLANNED_MODEL_HORIZONS = (30, 90)
COHORTS = ("all_routine_inpatient", "after_acute_stroke")
PROFILES = ("evidence_supported", "contact_proxy")
SHORT_GAP = timedelta(hours=48)


def is_inpatient(visit):
    return visit.kind.casefold() == "inpatient"


def preparation_order(visit):
    return (visit.end.earliest, visit.start.earliest, visit.encounter_id)


def later_than_index(visit, index_time):
    return visit.start is not None and visit.start.earliest > index_time


def history_for(index, visits, feature_ids):
    history = sorted(
        (
            v
            for v in visits
            if not v.quarantined
            and v.completed
            and v.encounter_id in feature_ids
            and v.encounter_id != index.encounter_id
            and v.end.latest < index.start.earliest
        ),
        key=preparation_order,
    )
    return history + [index]


def select_indexes(visits, feature_ids):
    selected = {}
    excluded = []
    candidates = []
    for v in visits:
        if v.quarantined:
            reason = "identity_or_source_quarantine"
        elif not is_inpatient(v):
            reason = "not_inpatient"
        elif not v.completed:
            reason = "incomplete_or_imprecise_encounter_chronology"
        elif not v.adult:
            reason = "adult_age_not_supported"
        elif v.death or v.death_conflict or not v.routine:
            reason = "routine_alive_discharge_not_supported"
        elif v.encounter_id not in feature_ids:
            reason = "insufficient_index_predictors"
        else:
            t = v.end.latest
            overlaps = any(
                w.encounter_id != v.encounter_id
                and is_inpatient(w)
                and not w.quarantined
                and w.start is not None
                and w.start.latest < t
                and w.end is not None
                and w.end.earliest > t
                for w in visits
            )
            reason = (
                "another_inpatient_encounter_active_at_discharge" if overlaps else None
            )
        if reason:
            excluded.append((v.encounter_id, reason))
        else:
            candidates.append(v)
    if candidates:
        ordered = sorted(candidates, key=preparation_order)
        selected[COHORTS[0]] = ordered[0]
        first_stroke = next(
            (v for v in ordered if v.phenotype == "supported_acute"), None
        )
        if first_stroke is not None:
            selected[COHORTS[1]] = first_stroke
    return selected, excluded


def event_after_index(index: Visit, event: Visit, visits: list[Visit]):
    """Return evidence-supported, proxy, uncertain, or unrelated for this index."""
    t = index.end.latest
    if event.encounter_id == index.encounter_id or event.phenotype in {
        "non_event",
        "continuation",
    }:
        return "unrelated", "not_a_distinct_acute_admission"
    if event.end and event.end.latest <= t:
        return "unrelated", "encounter_completed_before_landmark"
    # A known outpatient review can flag a suspected episode but is not an
    # inpatient endpoint. Its risk-window admission type is ineligible.
    if event.kind.casefold() not in {"inpatient", "unknown"}:
        return "unrelated", "outside_inpatient_endpoint"
    if event.start and event.start.latest < t:
        return "unrelated", "admission_before_landmark"
    if event.onset and event.onset.latest <= t:
        return "unrelated", "onset_at_or_before_landmark"
    if event.quarantined or event.phenotype == "uncertain" or not is_inpatient(event):
        return "uncertain", "candidate_not_resolved_as_acute_inpatient_event"
    if not later_than_index(event, t):
        return "uncertain", "admission_time_not_strictly_after_landmark"
    # Separate from the entire prior treatment chain, not just the selected
    # index. This avoids relabeling duplicate admissions and copied onset.
    possible_prior = [
        v
        for v in visits
        if v.encounter_id != event.encounter_id
        and not v.quarantined
        and is_inpatient(v)
        and v.start
        and v.start.latest < event.start.earliest
        and v.phenotype in {"supported_acute", "uncertain", "continuation"}
    ]
    if any(v.end and v.end.latest > event.start.earliest for v in possible_prior):
        return "uncertain", "overlapping_stroke_related_hospitalization"
    if event.onset:
        relation_cutoff = max(
            [t]
            + [
                v.end.latest
                for v in possible_prior
                if v.end and v.end.latest <= event.start.earliest
            ]
        )
        if event.onset.earliest > relation_cutoff:
            return "supported", "onset_after_landmark_and_prior_episode"
        return "uncertain", "onset_not_distinguished_from_previous_episode"
    close_prior = any(
        (v.end is None and event.start.earliest - v.start.latest <= SHORT_GAP)
        or (v.end and timedelta(0) <= event.start.earliest - v.end.latest <= SHORT_GAP)
        for v in possible_prior
    )
    if close_prior or event.start.earliest - t <= SHORT_GAP:
        return "uncertain", "short_transition_without_separate_onset"
    return "proxy", "distinct_acute_admission_proxy_without_onset"


def verified_through(intervals, index_time):
    end = index_time
    for start, stop in sorted(intervals):
        if start <= end:
            end = max(end, stop)
        else:
            break
    return end


def label_state(label=None, reason="unknown", encounter=None):
    return {
        "label": label,
        "mask": int(label is not None),
        "reason": reason,
        "event_encounter_id": encounter,
    }


def label_window(cutoff, records, deaths, followup, *, allow_proxy):
    def could_have_arrived(visit):
        return visit.start is None or visit.start.earliest <= cutoff

    can_be_positive = {"supported", "proxy"} if allow_proxy else {"supported"}
    known = [
        (v, category)
        for v, category, _ in records
        if category in can_be_positive
        and v.start.latest <= cutoff
        and all(
            d.encounter_id == v.encounter_id
            or (d.start and d.start.earliest >= v.start.latest)
            for d in deaths
        )
    ]
    if known:
        v, category = min(
            known, key=lambda row: (row[0].start.latest, row[0].encounter_id)
        )
        return label_state(1, "positive_" + category, v.encounter_id)
    if any(
        could_have_arrived(v) and category != "unrelated" for v, category, _ in records
    ):
        return label_state(reason="potential_stroke_unresolved_in_window")
    if any(could_have_arrived(d) for d in deaths):
        return label_state(reason="competing_death_or_imprecise_death_time")
    if followup >= cutoff:
        reason = (
            "negative_last_contact_proxy"
            if allow_proxy
            else "negative_verified_capture"
        )
        return label_state(0, reason)
    return label_state(reason="insufficient_observation")


def make_outcome(index, visits, coverage):
    t = index.end.latest
    contacts = [
        v
        for v in visits
        if later_than_index(v, t) and not v.quarantined and v.completed
    ]
    last_contact = max((v.end.latest for v in contacts), default=t)
    verified = verified_through(coverage, t)
    deaths = [v for v in visits if v.death and (not v.end or v.end.latest > t)]
    records = []
    for v in visits:
        status, reason = event_after_index(index, v, visits)
        if status != "unrelated":
            records.append((v, status, reason))
        elif (
            later_than_index(v, t)
            and is_inpatient(v)
            and (
                v.phenotype == "continuation" or reason == "onset_at_or_before_landmark"
            )
        ):
            records.append((v, "excluded", reason))
    relevant = [r for r in records if r[1] != "excluded"]
    result = {}
    for h in HORIZONS:
        cutoff = t + timedelta(days=h)
        supported = label_window(cutoff, relevant, deaths, verified, allow_proxy=False)
        proxy = (
            supported
            if supported["label"] == 0
            else label_window(
                cutoff, relevant, deaths, max(last_contact, verified), allow_proxy=True
            )
        )
        result[str(h)] = {PROFILES[0]: supported, PROFILES[1]: proxy}
    return result, records, deaths, last_contact, verified
