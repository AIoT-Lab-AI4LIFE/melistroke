"""Evidence and time rules for incident admissions after discharge."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from src.bachmai_analysis.cleaning import folded
from src.bachmai_recurrence.clinical import DATE, FOCAL, assertion, clinical_date
from src.bachmai_recurrence.io import LOCAL_TZ, instant

ACUTE = "Acute stroke supported"
STROKE_TYPES = {
    "Ischemic stroke",
    "Intracerebral hemorrhage",
    "Subarachnoid hemorrhage",
    "Unspecified stroke",
}
ROUTINE = {
    "Discharged",
    "Discharged with follow-up appointment",
    "Discharged with prescription",
}
AMBIGUOUS = {"Stroke-coded; timing unclear", "Suspected / conflicting"}
UNRESOLVED_PHASES = {
    "new_event_at_recovery_contact_requires_review",
    "new_or_worsening_symptoms_at_followup_requires_review",
}
CONTINUATION = re.compile(
    r"(?:chuyen .{0,55}dieu tri tiep|(?:vao|chuyen) .{0,55}phuc hoi chuc nang|"
    r"dieu tri tiep .{0,50}(?:nhoi mau nao|dot quy|xuat huyet nao))"
)
TIME_CUE = re.compile(
    r"(?:(?:cach(?: day)?|truoc)\s+(?:(?:khi|luc)\s+)?(?:(?:vao|nhap)\s+vien\s+)?"
    r"(?:khoang\s+)?(\d{1,2})\s*(gio|tieng|ngay|tuan)"
    r"|(?:khoang\s+)?(\d{1,2})\s*(gio|tieng|ngay|tuan)\s+(?:truoc|nay)"
    r"|benh\s+(\d{1,2})\s*(gio|tieng|ngay|tuan)\s+nay)\b"
)
ILLNESS_DURATION = re.compile(
    r"^(?:benh nhan|benh nhen|nguoi benh)\s+bi benh\s+(?:khoang\s+)?"
    r"(\d{1,2})\s*(gio|tieng|ngay|tuan)\b"
)
TODAY = re.compile(
    r"\b(?:hom nay|sang nay|chieu nay|toi nay|dem nay|cung ngay vao vien|ngay vao vien)\b"
)
ONSET_TOKEN = re.compile(
    r"\b(?:khoi phat|dot ngot|xuat hien|yeu|liet|meo mieng|noi kho|noi ngong)\b"
)
OLD_OR_CARE = re.compile(
    r"\b(?:tien su|di chung|ton thuong cu|ra vien|xuat vien|dieu tri|chup|xet nghiem|tai kham)\b"
)
PERSISTENCE = re.compile(
    r"\b(?:sau (?:khi )?(?:ra vien|xuat vien)|tu khi (?:ra vien|xuat vien))"
    r"\b[^.;]{0,55}\b(?:van|thi|con|keo dai)\b"
)
SYMPTOM_JUNCTION = re.compile(
    r"\b(?:tu|luc|khoang|benh nhan|nguoi benh|benh phat|bi benh)\s*$"
)


def onset_context(text):
    """Require an affirmative onset or focal symptom before care terms."""
    for cue in ONSET_TOKEN.finditer(text[:115]):
        if OLD_OR_CARE.search(text[: cue.start()]):
            break
        if assertion(text, cue) == "Present" and (
            cue.group() == "khoi phat"
            or any(assertion(text, m) == "Present" for m in FOCAL.finditer(text[:115]))
        ):
            return True
    return False


def narrative_spans(segments):
    previous = None
    for segment in segments:
        if (
            segment["field"] != "pathologicalProcess"
            or segment["section"] != "current"
            or segment.get("date_conflict")
            or segment.get("date_before_birth")
        ):
            previous = None
            continue
        text = folded(segment["text"])
        eid = segment["evidence_id"]
        sources = set(segment.get("source_files", []))
        yield text, (eid,)
        if previous and previous[2] & sources and SYMPTOM_JUNCTION.search(previous[0]):
            yield previous[0] + " " + text, (previous[1], eid)
        previous = text, eid, sources


def relative_bound(admit, amount, unit):
    hours = int(amount) * {"gio": 1, "tieng": 1, "ngay": 24, "tuan": 168}[unit]
    midpoint = admit - timedelta(hours=hours)
    half = timedelta(hours={"gio": 1, "tieng": 1, "ngay": 24, "tuan": 72}[unit])
    return Bounds(midpoint - half, min(admit, midpoint + half))


@dataclass(frozen=True)
class Bounds:
    earliest: datetime
    latest: datetime

    def __post_init__(self):
        if self.earliest > self.latest:
            raise ValueError("Invalid temporal interval")

    def json(self):
        return {
            "earliest": self.earliest.isoformat(),
            "latest": self.latest.isoformat(),
        }


def bounds(value):
    if not value:
        return None
    exact = instant(value)
    if exact is not None:
        return Bounds(exact, exact)
    start = datetime.combine(date.fromisoformat(value), time.min, LOCAL_TZ)
    return Bounds(start, start + timedelta(days=1, microseconds=-1))


def onset_bounds(rule, segments, admit):
    candidates = []
    references = set()
    if not admit:
        return None, [], False
    if rule.get("onset_date") and not rule.get("onset_date_conflict"):
        dated = bounds(rule["onset_date"])
        if dated.earliest <= admit:
            candidates.append(Bounds(dated.earliest, min(dated.latest, admit)))
            references.add("upstream_dated_onset_rule")
    time_conflict = False
    for text, ids in narrative_spans(segments):
        relative = TIME_CUE.match(text) or ILLNESS_DURATION.match(text)
        if relative and onset_context(text[relative.end() :]):
            amount, unit = [v for v in relative.groups() if v is not None]
            candidates.append(relative_bound(admit, amount, unit))
            references.update(ids)
        today = TODAY.search(text)
        if (
            today
            and not OLD_OR_CARE.search(text[: today.start()])
            and onset_context(text[today.end() :])
        ):
            t = admit.astimezone(LOCAL_TZ)
            candidates.append(
                Bounds(t.replace(hour=0, minute=0, second=0, microsecond=0), admit)
            )
            references.update(ids)
        for cue in DATE.finditer(text):
            before, after = text[: cue.start()], text[cue.end() :]
            if OLD_OR_CARE.search(before) or not (
                onset_context(after) or onset_context(before)
            ):
                continue
            parsed = clinical_date(cue.group())
            if parsed is None:
                continue
            dated = bounds(parsed.date().isoformat())
            references.update(ids)
            # A date far from this acute admission can be a copied history or
            # typo. An apparent onset after admission is also unresolved.
            if dated.earliest > admit or admit - dated.latest > timedelta(days=42):
                time_conflict = True
            else:
                candidates.append(Bounds(dated.earliest, min(dated.latest, admit)))
    if time_conflict or rule.get("onset_date_conflict"):
        return None, sorted(references), True
    if not candidates:
        return None, [], False
    lower = max(x.earliest for x in candidates)
    upper = min(x.latest for x in candidates)
    if lower > upper:
        return None, sorted(references), True
    # Retain the envelope of compatible source statements. Their agreement is
    # not sufficient to narrow the clinical time beyond either source.
    return (
        Bounds(min(x.earliest for x in candidates), max(x.latest for x in candidates)),
        sorted(references),
        False,
    )


@dataclass(frozen=True)
class Visit:
    encounter_id: str
    patient_id: str
    start: Bounds | None
    end: Bounds | None
    kind: str
    quarantined: bool
    adult: bool
    routine: bool
    death: bool
    death_conflict: bool
    phenotype: str
    phenotype_reason: str
    history_stroke: bool
    prior_stroke: bool
    onset: Bounds | None = None
    evidence: tuple[str, ...] = ()
    source_group: str = ""

    @property
    def completed(self):
        return (
            self.start is not None
            and self.end is not None
            and self.start.earliest == self.start.latest
            and self.end.earliest == self.end.latest
            and self.start.latest <= self.end.earliest
        )


def abstract(prepared, label, source_group):
    canonical, rule = prepared["canonical"], prepared["rule_row"]
    e = canonical["encounter"]
    start, end = bounds(e["start_time"]), bounds(e["end_time"])
    admit = instant(e["start_time"])
    phase = label["event_phase"]
    status = label["acute_status"]
    plausible = status in AMBIGUOUS | {ACUTE} or phase in UNRESOLVED_PHASES
    if label.get("final_diagnosis_text_conflict") and (
        rule.get("stroke_code") or rule.get("secondary_stroke_code")
    ):
        plausible = True
    phenotype, reason = "non_event", "no_eligible_stroke_admission_signal"
    onset, onset_refs, conflict = (None, [], False)
    if plausible:
        phenotype, reason = "uncertain", "acute_stroke_or_distinct_episode_unresolved"
        onset, onset_refs, conflict = onset_bounds(rule, prepared["segments"], admit)
    if label["episode_status"] == "same_event_or_overlapping_continuation":
        phenotype, reason = "continuation", "linked_same_episode"
    elif phase == "recovery_or_continuation":
        phenotype, reason = "continuation", "recovery_or_continuation"
    elif status == ACUTE and phase == "acute_candidate":
        initial = [
            folded(s["text"])
            for s in prepared["segments"]
            if s["field"] in {"pathologicalProcess", "hospitalizationReason"}
            and s["section"] == "current"
        ]
        if any(CONTINUATION.search(s) for s in initial):
            reason = "transfer_or_continuation_wording_requires_review"
        elif conflict:
            reason = "onset_evidence_conflict"
        elif onset is None and any(PERSISTENCE.search(s) for s in initial):
            reason = "persistent_postdischarge_symptoms_without_distinct_onset"
        elif (
            label["episode_status"] == "new_or_unlinked_acute_event"
            and label.get("current_acute_evidence_ids")
            and not label.get("current_event_timing_conflicts")
            and not label.get("final_diagnosis_text_conflict")
            and label["reason"]
            not in {"conflicting_label_evidence", "conflicting_current_onset_dates"}
            and rule.get("stroke_type") in STROKE_TYPES
        ):
            phenotype, reason = (
                "supported_acute",
                "acute_phenotype_with_current_evidence",
            )
    return Visit(
        encounter_id=canonical["encounter_id"],
        patient_id=canonical["patient_id"],
        start=start,
        end=end,
        kind=e["encounter_kind"],
        quarantined=bool(canonical["data_quality"]["quarantined"]),
        adult=rule.get("age") is not None and rule["age"] >= 18,
        routine=rule["disposition"] in ROUTINE,
        death=bool(rule["recorded_death"]),
        death_conflict=bool(rule.get("death_field_disagreement")),
        phenotype=phenotype,
        phenotype_reason=reason,
        history_stroke=phenotype == "supported_acute",
        prior_stroke=label.get("prior_stroke_status") == "Documented"
        and rule.get("prior_stroke_status") == "Documented",
        onset=onset,
        evidence=tuple(
            sorted(set(label.get("current_acute_evidence_ids", [])) | set(onset_refs))
        ),
        source_group=source_group,
    )
