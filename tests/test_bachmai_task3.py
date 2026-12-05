from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from src.bachmai_recurrence.io import LOCAL_TZ
from src.bachmai_task3.cohort import (
    COHORTS,
    event_after_index,
    history_for,
    make_outcome,
    select_indexes,
    verified_through,
)
from src.bachmai_task3.phenotype import Bounds, Visit, bounds, onset_bounds

DAY = timedelta(days=1)
BASE = datetime(2026, 1, 20, 14, tzinfo=LOCAL_TZ)


def visit(identifier, day, *, status="non_event", onset=None, **changes):
    start = BASE + day * DAY
    end = start + DAY
    base = Visit(
        encounter_id=identifier,
        patient_id="p",
        start=Bounds(start, start),
        end=Bounds(end, end),
        kind="Inpatient",
        quarantined=False,
        adult=True,
        routine=True,
        death=False,
        death_conflict=False,
        phenotype=status,
        phenotype_reason="example",
        history_stroke=status == "supported_acute",
        prior_stroke=False,
        onset=onset,
    )
    return replace(base, **changes)


def segment(text, **changes):
    return {
        "text": text,
        "evidence_id": "s1",
        "field": "pathologicalProcess",
        "section": "current",
        **changes,
    }


def test_precision_is_not_imputed():
    d = bounds("2026-01-20")
    assert d.earliest.hour == 0 and d.latest.hour == 23
    assert d.latest > BASE > d.earliest


@pytest.mark.parametrize(
    "text",
    [
        "Cách 3 ngày bệnh nhân ra viện, giờ yếu tay",
        "Cách 3 ngày chụp MRI, phát hiện yếu tay",
        "Sáng nay không xuất hiện liệt tay",
    ],
)
def test_onset_rejects_negation_or_timing_of_care(text):
    assert onset_bounds({}, [segment(text)], BASE) == (None, [], False)


def test_onset_granularity_and_conflicts():
    same_day, refs, conflict = onset_bounds(
        {}, [segment("Sáng nay đột ngột xuất hiện liệt tay phải")], BASE
    )
    assert same_day.earliest == BASE.replace(hour=0)
    assert same_day.latest == BASE and refs == ["s1"] and not conflict
    other = segment(
        "Cách vào viện 3 ngày bệnh nhân đột ngột xuất hiện liệt tay phải",
        evidence_id="s2",
    )
    period, _, conflict = onset_bounds({}, [other], BASE)
    assert period.latest == BASE - 2 * DAY and not conflict
    contradictory = onset_bounds({"onset_date": "2026-01-20"}, [other], BASE)
    assert contradictory[0] is None and contradictory[2]


def test_fragmented_onset_evidence_requires_the_same_source_and_plausible_dates():
    a = segment("Bệnh nhân đột nhiên yếu nửa người từ", source_files=["a"])
    b = segment(
        "Khoảng 04 giờ ngày 20/01/2026, vào viện", source_files=["a"], evidence_id="s2"
    )
    observed, refs, conflict = onset_bounds({}, [a, b], BASE)
    assert observed.latest == BASE and refs == ["s1", "s2"] and not conflict
    assert onset_bounds({}, [a, {**b, "source_files": ["b"]}], BASE)[0] is None
    stale = {**b, "text": "Khoảng 04 giờ ngày 20/01/2024, vào viện"}
    assert onset_bounds({}, [a, stale], BASE) == (None, ["s1", "s2"], True)


def test_same_day_admission_phrase_anchors_focal_symptoms():
    observed, refs, conflict = onset_bounds(
        {},
        [segment("Khoảng 13h cùng ngày vào viện bệnh nhân xuất hiện nói khó, yếu tay")],
        BASE,
    )
    assert observed.latest == BASE and refs == ["s1"] and not conflict


def test_cohorts_and_history_use_only_eligible_discharge():
    history = visit("old", -10, adult=False)
    overlapping = visit("overlap", -0.5, kind="Outpatient")
    broad = visit("index", 0)
    stroke = visit("stroke", 30, status="supported_acute")
    transfer = visit("transfer", -6, routine=False)
    timeline = [stroke, broad, overlapping, history, transfer]
    features = {e.encounter_id for e in timeline}
    selected, excluded = select_indexes(timeline, features)
    assert selected == {COHORTS[0]: broad, COHORTS[1]: stroke}
    assert {e for e, _ in excluded} >= {"transfer", "overlap", "old"}
    assert [v.encounter_id for v in history_for(broad, timeline, features)] == [
        "old",
        "transfer",
        "index",
    ]


def test_overlap_at_discharge_rejects_landmark():
    a, b = visit("a", 0), visit("b", 0.5, routine=False)
    selected, exclusions = select_indexes([a, b], {"a", "b"})
    assert (
        not selected
        and ("a", "another_inpatient_encounter_active_at_discharge") in exclusions
    )


def test_day45_admission_reverses_binary_label_by_horizon():
    index = visit("i", 0)
    event = visit("e", 46, status="supported_acute", onset=bounds("2026-03-05"))
    t = index.end.latest
    outcome, *_ = make_outcome(index, [index, event], [(t, t + 90 * DAY)])
    strict = {int(h): y["evidence_supported"]["label"] for h, y in outcome.items()}
    assert strict == {7: 0, 30: 0, 90: 1, 180: 1, 365: 1}


def test_early_event_exact_at_cutoff_and_no_inferred_followup():
    index = visit("i", 0)
    event = visit("e", 31, status="supported_acute", onset=bounds("2026-02-18"))
    outcomes, *_ = make_outcome(index, [index, event], [])
    assert outcomes["30"]["evidence_supported"]["label"] == 1
    assert outcomes["7"]["evidence_supported"]["label"] is None
    assert outcomes["7"]["contact_proxy"]["label"] == 0


def test_unresolved_possible_event_vetoes_negatives_but_not_definite_future_positive():
    index = visit("i", 0)
    unknown = visit("u", 5, status="uncertain", end=None)
    later = visit("l", 42, status="supported_acute", onset=bounds("2026-02-28"))
    outcome, *_ = make_outcome(index, [index, unknown, later], [])
    assert all(x["mask"] == 0 for x in outcome["30"].values())
    assert outcome["90"]["evidence_supported"]["label"] == 1


def test_recorded_death_is_separate_from_negative():
    index = visit("i", 0)
    death = visit("d", 6, death=True, routine=False)
    t = index.end.latest
    result, _, deaths, *_ = make_outcome(index, [index, death], [(t, t + 90 * DAY)])
    assert deaths == [death]
    assert (
        result["30"]["evidence_supported"]["reason"]
        == "competing_death_or_imprecise_death_time"
    )
    assert result["30"]["contact_proxy"]["mask"] == 0


def test_same_episode_and_approximate_onset_boundary():
    index = visit("i", 0, status="supported_acute")
    at = index.end.latest
    old_onset = Bounds(at - 2 * DAY, at - DAY)
    continuing = visit("c", 3, status="supported_acute", onset=old_onset)
    assert event_after_index(index, continuing, [index, continuing])[0] == "unrelated"
    uncertain = replace(continuing, onset=Bounds(at - DAY, at + DAY))
    assert event_after_index(index, uncertain, [index, uncertain])[0] == "uncertain"
    close = visit("p", 1.5, status="supported_acute")
    assert event_after_index(index, close, [index, close])[0] == "uncertain"


def test_proxy_positives_and_coverage_gap():
    index = visit("i", 0)
    event = visit("e", 19, status="supported_acute")
    t = index.end.latest
    capture = [(t, t + 10 * DAY), (t + 11 * DAY, t + 40 * DAY)]
    assert verified_through(capture, t) == t + 10 * DAY
    result, *_ = make_outcome(index, [index, event], capture)
    assert result["7"]["evidence_supported"]["reason"] == "negative_verified_capture"
    assert result["30"]["evidence_supported"]["mask"] == 0
    assert result["30"]["contact_proxy"]["reason"] == "positive_proxy"


def test_profiles_keep_their_first_event_separately():
    index = visit("i", 0)
    earlier = visit("p", 5, status="supported_acute")
    later = visit("s", 22, status="supported_acute", onset=bounds("2026-02-10"))
    result, *_ = make_outcome(index, [index, earlier, later], [])
    assert result["7"]["contact_proxy"]["event_encounter_id"] == "p"
    assert result["30"]["contact_proxy"]["event_encounter_id"] == "p"
    assert result["30"]["evidence_supported"]["event_encounter_id"] == "s"
