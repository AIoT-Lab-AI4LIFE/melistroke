"""Event-scoped clinical abstraction and source-conflict safeguards.

Legacy cached LLM responses are proposals, not final labels. They must survive
the same event/context checks as rules. Original evidence is always preserved.
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from copy import deepcopy

from src.bachmai_analysis.cleaning import birth_year, clean_text, folded, parse_date
from src.bachmai_analysis.v2.rules import (
    ACUTE,
    FIRST,
    FOCAL,
    GROUPS,
    ONSET,
    PREVENTION,
    RECURRENT,
    STROKE,
    extract,
    states,
)
from src.bachmai_analysis.v2.rules import (
    assertion as legacy_assertion,
)
from src.bachmai_analysis.v2.sources import CLINICAL_FIELDS, SPLIT, sha

DATE = re.compile(
    r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-](?:19|20)\d{2}|(?:19|20)\d{2}[/.-]\d{1,2}[/.-]\d{1,2})\b"
)


def clinical_date(text):
    if re.fullmatch(r"\d{1,2}[.-]\d{1,2}[.-]\d{4}", text):
        text = re.sub(r"[.-]", "/", text)
    return parse_date(text)


NARRATIVE = re.compile(
    r"\b(?:benh su|benh dien bien|lan gan nhat|lan cuoi|theo loi|theo thong tin|theo nguoi nha|"
    r"khoi phat|dot nay|lan nay|hien tai|vao vien vi|vao vien lan nay|"
    r"khoang|luc|dot ngot|benh nhan (?:di ngu|ngu day|duoc phat hien)|"
    r"cach.{0,30}(?:vao|nhap) vien|truoc (?:vao|nhap) vien|\d{1,2}h\s*(?:ngay|\d))\b"
)
LATE = re.compile(
    r"tinh trang ra vien|luc ra vien|khi ra vien|duoc ra vien|cho ra vien|"
    r"xuat vien|\bra vien\b|sau\s+\d+\s+ngay\s+dieu tri|sau\s+dieu tri|qua trinh dieu tri|"
    r"hien tai dieu tri|hen.{0,30}kham lai"
    r"|tu vong|tinh trang xuat vien"
)
RECOVERY = re.compile(
    r"giai doan (?:phuc hoi|hoi phuc)|di chung|(?:vao|den).{0,65}(?:phcn|phuc hoi chuc nang)|"
    r"dang dieu tri\s+(?:phcn|phuc hoi chuc nang)|"
    r"(?:vua|da)\s+dieu tri.{0,120}(?:benh vien|trung tam|khoa).{0,65}(?:phuc hoi chuc nang|phcn)|"
    r"(?:phcn|phuc hoi chuc nang).{0,45}(?:tiep|dot|thang)|"
    r"hien tai con (?:liet|yeu)|(?:khong|chua) (?:co )?trieu chung moi|"
    r"(?:tai kham|kham lai|cap thuoc|lay thuoc)\b"
)
NEW = re.compile(
    r"\b(?:dot ngot|moi xuat hien|trieu chung moi|khoi phat (?:hom nay|sang nay)|"
    r"sang nay|hom nay|lan nay|dot nay|tang len|nang len)\b"
)
STRONG_OLD = re.compile(
    r"\bcu\b|\btruoc day\b|\bda tung\b|\bdot truoc\b|\blan truoc\b|"
    r"cach\s+\d+\s+(?:nam|thang)|tien su.{0,20}(?:nhieu lan|\d+ lan)"
)
NO_NEW = re.compile(
    r"\b(?:khong|chua)\s+(?:(?:thay|phat hien|ghi nhan|co|con|hinh anh|dau hieu|o|cac|bat ky)\s+)*"
    r"(?:nhoi mau|ton thuong|chay mau|xuat huyet)[^,;:.]{0,35}\b(?:moi|cap(?: tinh)?)\b"
)


def assertion(text, match):
    """Scoped uncertainty abbreviations and compound neurological negatives."""
    value = legacy_assertion(text, match)
    if value != "Present":
        return value
    left = re.split(
        r"[,;.]|=>|\bnhung\b", text[max(0, match.start() - 100) : match.start()]
    )[-1]
    if re.search(
        r"\b(?:td|t/d)\s*[:\-]?\s*(?:(?:cac|o|hinh anh|ton thuong)\s+)*$", left
    ) or re.match(r"\s*\?", text[match.end() :]):
        return "Uncertain"
    if re.search(r"(?:kho danh gia|khong danh gia duoc|chua danh gia).{0,25}$", left):
        return "Uncertain"
    if re.search(
        r"\b(?:khong|chua|ko)\s+(?:(?:co|xuat hien|dau hieu|yeu|te|bi|liet|noi kho|va|hay|hoac)\s+)*$",
        left,
    ):
        return "Absent"
    return value


def current_acute_support(ss, row):
    """Require event-specific affirmative evidence; history never dates an event."""
    current = [
        s
        for s in ss
        if s["section"]
        not in ("history", "history_field", "family", "referral", "discharge")
        and not s.get("date_conflict")
        and not s.get("date_before_birth")
    ]
    proof = []
    for s in current:
        t = folded(s["text"])
        for m in ACUTE.finditer(t):
            if (
                assertion(t, m) == "Present"
                and not STRONG_OLD.search(m.group())
                and not re.search(r"\bban cap\b", m.group())
            ):
                proof.append(s)
        # A final current diagnosis explicitly stating recurrence is evidence;
        # historical repetitions or prophylaxis are not.
        for m in RECURRENT.finditer(t):
            if (
                assertion(t, m) == "Present"
                and not PREVENTION.search(t)
                and not STRONG_OLD.search(m.group())
                and s["section"] != "imaging"
            ):
                proof.append(s)
        if s["field"] not in ("pathologicalProcess", "clinicalNote", "clinicalSigns"):
            continue
        if not (row.get("stroke_code") or row.get("secondary_stroke_code")):
            continue
        symptoms = list(FOCAL.finditer(t))
        if row["stroke_type"] in (
            "Subarachnoid hemorrhage",
            "Intracerebral hemorrhage",
        ):
            symptoms.extend(re.finditer(r"\bdau dau\b", t))
        for m in symptoms:
            local = t[max(0, m.start() - 110) : m.end() + 35]
            before = t[max(0, m.start() - 110) : m.start()]
            new = re.compile(
                r"dot ngot|xuat hien|khoi phat|tu nhien|phat hien|sang nay|hom nay|tang len|nang len"
            )
            if (
                assertion(t, m) == "Present"
                and not STRONG_OLD.search(local)
                and not RECOVERY.search(local)
                and not re.search(r"\bkham\b", before)
                and any(assertion(local, a) == "Present" for a in ONSET.finditer(local))
                and any(assertion(local, a) == "Present" for a in new.finditer(local))
            ):
                proof.append(s)
    return list({s["evidence_id"]: s for s in proof}.values())


def final_name_conflict(record):
    """An unchanged code cannot resolve discordant final diagnosis text."""
    names = {
        folded(x["record"].get("icdName") or "")
        for x in record.get("_source_records", [])
    } - {""}
    return bool(
        any(STROKE.search(t) for t in names)
        and any(not STROKE.search(t) for t in names)
    )


def stroke_clause(text):
    return re.split(
        r",|;|(?<!\d)/(?!\d)|\s*[-–]\s*|=>|\bkem\b|\bnhoi mau co tim\b", text
    )[0][:120]


def timing_conflicts(ss):
    """Old-only diagnoses and non-new lesions cannot confirm a new event.

    Subacute tissue injury remains disease; its timing relative to a reported
    previous stroke requires independent adjudication.
    """
    final = [
        folded(s["text"])
        for s in ss
        if s["field"] == "icdName" and STROKE.search(folded(s["text"]))
    ]
    old_only = bool(final) and all(
        all(
            (
                STRONG_OLD.search(stroke_clause(t[m.start() :]))
                or re.search(
                    r"(?:di chung|tien su)\s*$", t[max(0, m.start() - 30) : m.start()]
                )
            )
            for m in STROKE.finditer(t)
        )
        for t in final
    )
    # I64's uncertainty about hemorrhage versus infarction is subtype uncertainty.
    current_assertions = [
        assertion(t, m)
        for t in final
        for m in STROKE.finditer(t)
        if not STRONG_OLD.search(stroke_clause(t[m.start() :]))
        and not re.search(r"khong xac dinh do xuat huyet hay nhoi mau", t)
    ]
    uncertain_final = bool(current_assertions) and all(
        v != "Present" for v in current_assertions
    )
    imaging = [folded(s["text"]) for s in ss if s["field"] == "subclinicalResult"]
    fresh = any(
        assertion(t, m) == "Present"
        and not STRONG_OLD.search(m.group())
        and not re.search(r"\bban cap\b", m.group())
        and not NO_NEW.search(t)
        for t in imaging
        for m in ACUTE.finditer(t)
    )
    no_new = any(NO_NEW.search(t) for t in imaging)
    subacute = any(re.search(r"\bban cap\b", t) and STROKE.search(t) for t in imaging)
    flags = []
    if old_only:
        flags.append("final_primary_stroke_diagnosis_is_old_only")
    if uncertain_final:
        flags.append("final_current_stroke_diagnosis_not_affirmed")
    if not fresh and no_new:
        flags.append("imaging_reports_no_new_stroke_lesion")
    if not fresh and subacute:
        flags.append("subacute_only_imaging_event_timing_unresolved")
    return flags


def date_signature(text):
    return tuple(
        d.date().isoformat() if (d := clinical_date(m.group())) else m.group()
        for m in DATE.finditer(text)
    )


def mask_dates(text):
    """Absolute narrative dates are unverified; encounter timestamps stay intact."""
    text = DATE.sub("[DATE_UNVERIFIED]", text)
    text = re.sub(r"\b\d{1,2}[/.-](?:19|20)\d{2}\b", "[MONTH_UNVERIFIED]", text)
    return re.sub(r"(?i)\bn(?:ă|a)m\s+(?:19|20)\d{2}\b", "[YEAR_UNVERIFIED]", text)


def clinical_segments(record):
    result, seen = [], {}
    versions = record.get("_versions") or [
        {
            "fields": {
                k: record[k] for k in CLINICAL_FIELDS if clean_text(record.get(k))
            },
            "source": {},
        }
    ]
    for version in versions:
        for field, value in version["fields"].items():
            text = clean_text(value)
            section = (
                "family"
                if field.endswith("Family")
                else "history_field"
                if field == "ptPathologicalHistory"
                else "imaging"
                if field == "subclinicalResult"
                else "final_diagnosis"
                if field in ("icdName", "icdText")
                else "admission_diagnosis"
                if field in ("inIcdName", "inIcdText")
                else "referral"
                if field == "transferInIcdName"
                else "current"
            )
            for part in SPLIT.split(text):
                if not part.strip():
                    continue
                # Break mixed history/current sentences at a narrative switch.
                t = folded(part)
                cuts = sorted(
                    {0, len(part), *[m.start() for m in NARRATIVE.finditer(t)]}
                )
                for a, b in itertools.pairwise(cuts):
                    quote = part[a:b].strip()
                    if not quote:
                        continue
                    t = folded(quote)
                    if field == "clinicalNote":
                        if re.match(r"tien su\s*:", t):
                            section = "history"
                        elif NARRATIVE.match(t) or re.match(
                            r"(?:sang|hom) nay|ngay\s*\d|den\s+\d|\d{1,2}h|\d{1,2}/\d",
                            t,
                        ):
                            section = "current"
                        elif LATE.match(t):
                            section = "discharge"
                        elif re.match(
                            r"chup|chan doan|dieu tri|giai thich|co chi dinh", t
                        ):
                            section = "current"
                    key = (field, section, quote)
                    if key in seen:
                        seen[key]["source_files"] = sorted(
                            set(
                                seen[key]["source_files"]
                                + [version["source"].get("path", "")]
                            )
                        )
                        continue
                    s = {
                        "evidence_id": "s_" + sha(key)[:16],
                        "field": field,
                        "section": section,
                        "text": quote,
                        "source_files": [version["source"].get("path", "")],
                        "date_conflict": False,
                    }
                    seen[key] = s
                    result.append(s)
    groups = defaultdict(list)
    for s in result:
        if DATE.search(s["text"]):
            groups[(s["field"], DATE.sub("[DATE]", folded(s["text"])))].append(s)
    for ss in groups.values():
        if len({date_signature(s["text"]) for s in ss}) > 1:
            for s in ss:
                s["date_conflict"] = True
    return result


def prior_mentions(ss, admit, onset=None):
    """Return only stroke-specific assertions independent of the current event."""
    proof = []
    ongoing_transfer = any(
        s["field"] == "pathologicalProcess"
        and (
            re.search(r"dieu tri.{0,35}(?:" + STROKE.pattern + ")", folded(s["text"]))
            or re.search(
                "(?:" + STROKE.pattern + r").{0,45}dieu tri", folded(s["text"])
            )
        )
        for s in ss
    )
    for s in ss:
        if s["section"] in ("family", "imaging", "referral"):
            continue
        t = folded(s["text"])
        for m in STROKE.finditer(t):
            state = assertion(t, m)
            if state not in ("Present", "Absent"):
                continue
            left = t[max(0, m.start() - 65) : m.start()]
            if re.search(
                r"chup|\bmri\b|\bmsct\b|\bclvt\b|hinh anh|ton thuong|\bo\s*$", left
            ):
                continue  # a radiology finding is not a prior clinical stroke
            # A qualifier belongs to its own diagnosis, not a subsequent MI,
            # surgery or another diagnosis after a list delimiter.
            tail = stroke_clause(t[m.start() :])
            history = s["section"] in ("history", "history_field") or bool(
                re.search(r"tien su\s*:?\s*$", left)
            )
            if state == "Absent":
                if history or re.search(r"tien su|truoc day|da tung", left):
                    proof.append(("Absent", s))
                continue
            if PREVENTION.search(left[-55:]):
                continue
            # Dates must attach to THIS stroke, not a later diagnosis/procedure.
            dates = [clinical_date(x.group()) for x in DATE.finditer(tail)]
            dates = [d for d in dates if d]
            current_dated = bool(admit and any(d.date() >= admit.date() for d in dates))
            if onset and any(d.date().isoformat() == onset for d in dates):
                current_dated = True
            if (
                current_dated or s.get("date_conflict") or s.get("date_before_birth")
            ) and not STRONG_OLD.search(tail[:65]):
                # Retain literal independent old-stroke assertions, not a date
                # alone or a procedure listed retrospectively as history.
                continue
            if re.search(r"\bcap\b|\bmoi\b", tail[:55]) and not re.search(
                r"(?:nao|nmn|tbmmn)\s+cu", tail[:60]
            ):
                continue
            repeated = RECURRENT.search(tail) or re.search(
                r"(?:dot quy|nhoi mau nao).{0,25}(?:\d+ lan|nhieu lan)", tail
            )
            old = bool(STRONG_OLD.search(tail[:65]) or repeated)
            procedure_history = bool(
                re.search(r"\bmo\b|phau thuat|lay mau tu|giai toa nao", t)
            )
            if (
                (s["section"] == "history" or re.search(r"tien su\s*:?\s*$", left))
                and not procedure_history
                and not NARRATIVE.search(t[: m.end()])
                and not ONSET.search(t)
                and not re.search(
                    r"vao vien|nhap vien|chuyen.{0,20}(?:vien|benh vien|trung tam)",
                    t[: m.start()],
                )
                and not s.get("date_conflict")
                and not s.get("date_before_birth")
                and not current_dated
                and not ongoing_transfer
            ):
                old = True
            if old:
                proof.append(("Present", s))
    return proof


def new_symptom_at_contact(segment):
    if segment.get("date_conflict"):
        return False
    text = folded(segment["text"])
    recovery = list(RECOVERY.finditer(text))
    boundary = recovery[-1].start() if recovery else -1
    return any(
        m.start() > boundary and assertion(text, m) == "Present"
        for m in NEW.finditer(text)
    ) and any(assertion(text, m) == "Present" for m in FOCAL.finditer(text))


def event_phase(ss, row, departments=()):
    initial = [
        s for s in ss if s["field"] in ("hospitalizationReason", "pathologicalProcess")
    ]
    initial_text = "\n".join(folded(s["text"]) for s in initial)
    recovery = bool(
        RECOVERY.search(initial_text)
        or any(re.search(r"phuc hoi chuc nang", folded(d)) for d in departments)
    )
    # A new focal deficit within the current encounter overrides a follow-up
    # reason only when affirmative and explicitly presented as new.
    new = any(new_symptom_at_contact(s) for s in initial)
    current_note = "\n".join(
        s["text"]
        for s in ss
        if s["field"] == "clinicalNote"
        and s["section"] == "current"
        and not s.get("date_conflict")
        and not s.get("date_before_birth")
    )
    new |= bool(
        re.search(r"sang nay|hom nay|moi xuat hien", folded(current_note))
        and new_symptom_at_contact({"text": current_note})
    )
    explicit = any(
        any(
            assertion(folded(s["text"]), m) == "Present"
            for m in RECURRENT.finditer(folded(s["text"]))
        )
        and not PREVENTION.search(folded(s["text"]))
        and s["section"] not in ("history", "history_field", "family", "referral")
        for s in initial
    )
    routine = any(
        re.match(
            r"(?:benh nhan\s+)?(?:tai kham|kham lai|kham dinh ky|cap thuoc|lay thuoc)\b",
            folded(s["text"]),
        )
        for s in initial
    )
    if (
        routine
        and not new
        and not explicit
        and not any(re.search(r"phuc hoi chuc nang", folded(d)) for d in departments)
    ):
        # A follow-up reason is not evidence of stability when the patient
        # reports a new/worsening problem, even without a classic focal deficit.
        changes = re.compile(
            r"cham hon|tang len|nang len|moi xuat hien|trieu chung moi"
        )
        nonspecific = re.compile(
            r"chong mat|dau dau|co giat|nhin mo|mat thang bang|giam y thuc|\bnon\b"
        )
        if any(
            any(
                assertion(folded(s["text"]), m) == "Present"
                for m in changes.finditer(folded(s["text"]))
            )
            or (
                ONSET.search(folded(s["text"]))
                and any(
                    assertion(folded(s["text"]), m) == "Present"
                    for m in nonspecific.finditer(folded(s["text"]))
                )
            )
            for s in initial
        ):
            return "new_or_worsening_symptoms_at_followup_requires_review"
        return "stable_followup"
    if recovery and not new and not explicit:
        return "recovery_or_continuation"
    if recovery:
        return "new_event_at_recovery_contact_requires_review"
    return (
        "acute_candidate"
        if row["acute_status"] == "Acute stroke supported"
        else "nonacute_or_unresolved"
    )


def abstract(record):
    ss = clinical_segments(record)
    years = {
        birth_year(x["record"].get("patientDob"))
        for x in record.get("_source_records", [])
    } - {None}
    for s in ss:
        s["date_before_birth"] = len(years) == 1 and any(
            d and d.year < next(iter(years))
            for d in (clinical_date(m.group()) for m in DATE.finditer(s["text"]))
        )
    row, _, evidence = extract(record, evidence_segments=deepcopy(ss))
    evidence = [
        e
        for e in evidence
        if e["variable"]
        not in ("acute_evidence", "explicit_first", "explicit_recurrent")
    ]
    # Refresh the two explicit flags using corrected assertion semantics.
    for key, pattern in (("explicit_first", FIRST), ("explicit_recurrent", RECURRENT)):
        explicit_proof = [
            s
            for s in ss
            if (
                s["section"]
                not in (
                    "history",
                    "history_field",
                    "family",
                    "referral",
                    "imaging",
                    "discharge",
                )
                and not PREVENTION.search(folded(s["text"]))
                and any(
                    assertion(folded(s["text"]), m) == "Present"
                    and not STRONG_OLD.search(m.group())
                    for m in pattern.finditer(folded(s["text"]))
                )
            )
        ]
        row[key] = bool(explicit_proof)
        for s in explicit_proof:
            evidence.append(
                {
                    "patient_id": row["patient_id"],
                    "encounter_id": row["encounter_id"],
                    "variable": key,
                    "value": True,
                    "evidence_id": s["evidence_id"],
                    "field": s["field"],
                    "section": s["section"],
                    "quote": s["text"],
                    "rule": "affirmative_current_explicit_status",
                    "timing": "current",
                    "method": "rule",
                }
            )
    acute_proof = current_acute_support(ss, row)
    row["current_acute_evidence_ids"] = [s["evidence_id"] for s in acute_proof]
    row["final_diagnosis_text_conflict"] = final_name_conflict(record)
    row["current_event_timing_conflicts"] = timing_conflicts(ss)
    row["has_acute_wording"] = bool(acute_proof)
    if row["acute_status"] == "Acute stroke supported" and not acute_proof:
        row["acute_status"] = "Stroke-coded; timing unclear"
    if (
        row["acute_status"] == "Acute stroke supported"
        and row["current_event_timing_conflicts"]
    ):
        row["acute_status"] = "Suspected / conflicting"
    for s in acute_proof:
        evidence.append(
            {
                "patient_id": row["patient_id"],
                "encounter_id": row["encounter_id"],
                "variable": "acute_evidence",
                "value": True,
                "evidence_id": s["evidence_id"],
                "field": s["field"],
                "section": s["section"],
                "quote": s["text"],
                "rule": "current_event_affirmative_support",
                "timing": "current",
                "method": "rule",
            }
        )
    admit = row["admit_time"]
    proofs = prior_mentions(ss, admit, row.get("onset_date"))
    row["prior_stroke_status"] = states([v for v, s in proofs])
    # Any conflicted onset mention remains undated. A plausible version is not
    # promoted over a conflicting version simply because its year looks recent.
    if any(s.get("date_conflict") and ONSET.search(folded(s["text"])) for s in ss):
        row["onset_date"] = None
        row["onset_date_conflict"] = False
    evidence = [
        e
        for e in evidence
        if e["variable"] not in ("prior_stroke", "previous_stroke_date")
    ]
    for value, s in proofs:
        evidence.append(
            {
                "patient_id": row["patient_id"],
                "encounter_id": row["encounter_id"],
                "variable": "prior_stroke",
                "value": value,
                "evidence_id": s["evidence_id"],
                "field": s["field"],
                "section": s["section"],
                "quote": s["text"],
                "rule": "event_scoped_personal_history",
                "timing": "before_current_event",
                "method": "rule",
            }
        )
    row["previous_stroke_date"] = None
    row["previous_stroke_date_precision"] = "unknown"
    phase = event_phase(ss, row, [record.get("inDepartmentName") or ""])
    if phase not in ("acute_candidate", "nonacute_or_unresolved"):
        row["acute_status"] = (
            "Past stroke / follow-up"
            if phase in ("recovery_or_continuation", "stable_followup")
            else "Suspected / conflicting"
        )
        row["has_acute_wording"] = False
    row["event_phase"] = phase
    row["date_conflict_segments"] = sum(s.get("date_conflict", False) for s in ss)
    recompute(row)
    return row, ss, evidence


def recompute(row):
    if (row["explicit_first"] and row["prior_stroke_status"] == "Documented") or (
        row["explicit_recurrent"] and row["prior_stroke_status"] == "Reported absent"
    ):
        row["prior_stroke_status"] = "Conflicting"
    if row["prior_stroke_status"] == "Conflicting":
        row["recurrence_group"] = (
            GROUPS[2]
            if row["acute_status"] == "Acute stroke supported"
            else "Not applicable"
        )
    elif row["acute_status"] == "Acute stroke supported":
        row["recurrence_group"] = (
            GROUPS[1]
            if row["prior_stroke_status"] == "Documented" or row["explicit_recurrent"]
            else GROUPS[0]
            if row["prior_stroke_status"] == "Reported absent" or row["explicit_first"]
            else GROUPS[2]
        )
    else:
        row["recurrence_group"] = "Not applicable"


def merge_proposals(safe, proposed, ss):
    """A resolved legacy rule is never a shortcut around corrected semantics."""
    row = deepcopy(safe)
    accepted, withheld, corroborated = [], [], []
    # Only a true LLM addition, not the old rule's output, is a proposal here.
    for key in proposed.get("llm_fields_applied", "").split(";"):
        if not key:
            continue
        if proposed[key] == row[key]:
            corroborated.append(key)
            continue
        if key == "acute_status":
            supported = bool(current_acute_support(ss, row))
            if (
                row["event_phase"] in ("acute_candidate", "nonacute_or_unresolved")
                and supported
                and not row.get("current_event_timing_conflicts")
                and row["acute_status"]
                in ("Stroke-coded; timing unclear", "Suspected / conflicting")
            ):
                row[key] = proposed[key]
                accepted.append(key)
            else:
                withheld.append(key)
        elif key in ("prior_stroke_status", "explicit_first", "explicit_recurrent"):
            # Safe abstraction must independently find the requisite event
            # context. LLM confidence or an old history section is insufficient.
            if proposed[key] == row[key]:
                corroborated.append(key)
            else:
                withheld.append(key)
        else:
            # These variables are not target labels or LLM predictor features.
            row[key] = proposed[key]
            accepted.append(key)
    row["llm_fields_applied"] = ";".join(sorted(accepted))
    row["semantic_llm_withheld"] = ";".join(sorted(withheld))
    row["llm_fields_corroborated"] = ";".join(sorted(corroborated))
    row["llm_conflicts"] = ""  # semantic disagreements are logged separately
    if accepted:
        row["evidence_method"] = (
            "rules + selective LLM (semantically checked; unadjudicated)"
        )
    recompute(row)
    return row
