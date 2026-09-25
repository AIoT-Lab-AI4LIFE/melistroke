#!/usr/bin/env python3
"""Build the leakage-safe Bach Mai stroke-after-discharge cohort.

This builder deliberately reuses the validated encounter extraction,
translation, acute-stroke phenotyping, laboratory conversion and vocabulary
logic from ``build_internal_admission_dataset.py``. Only the prediction
landmark and outcome construction differ:

* one anchor per completed encounter, with ``index_time = outTime``;
* model input contains prior encounters completed before the index admission,
  plus the complete index encounter available at discharge;
* an outcome is a distinct new acute-stroke encounter whose admission is
  strictly after index discharge;
* negative labels are observed only when a later recorded contact reaches the
  requested horizon (observed-only censoring);
* canonical records retain native ICD-10 codes. Separate MIMIC-source,
  internal and hybrid vocabularies support zero-shot, scratch and transfer
  experiments without duplicating or rewriting the cohort.

The current-encounter acute phenotype and the post-discharge episode relation
are separate decisions. This prevents a transfer, follow-up encounter or a
copied old-stroke note from being counted as recurrent stroke merely because
it contains I60-I64.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

try:  # ``python -m tools...`` and test imports
    from tools import build_internal_admission_dataset as admission
except ModuleNotFoundError:  # direct script execution
    import build_internal_admission_dataset as admission


HORIZONS = (7, 30, 90)
SCHEMA_VERSION = "internal_stroke_postdischarge_v3"
TRANSITION_RELATIONS = {
    "new_after_previous_discharge",
    "same_episode_or_continuation",
    "onset_before_or_at_previous_discharge",
    "uncertain",
}
SOURCE_EVIDENCE_MIN_CHARS = 24
EVIDENCE_PREFIX_RE = re.compile(
    r"^(?:current\s+|previous\s+)?(?:clinicalNote|pathologicalProcess|"
    r"ptPathologicalHistory|ptPathologicalHistoryFamily|fullExam|partExam|"
    r"clinicalSigns|neuroimaging|icd_name|current_icd_name)\s*:\s*",
    re.IGNORECASE,
)
RELATIVE_ONSET_RE = re.compile(
    r"(?:cách\s+(?:(?:vào|nhập)\s+viện|ngày\s+vào\s+viện)\s*|cách\s+)"
    r"(\d{1,3})\s*(ngày|tuần|tháng)(?:\s*trước\s+(?:khi\s+)?(?:vào|nhập)\s+viện)?"
    r"|(?:khoảng\s*)?(\d{1,3})\s*(ngày|tuần|tháng)\s*"
    r"trước\s+khi\s+(?:vào|nhập)\s+viện",
    re.IGNORECASE,
)
CLINICAL_ONSET_CONTEXT_RE = re.compile(
    r"(đột\s*ngột|xuất\s*hiện|phát\s*hiện|khởi\s*phát|"
    r"liệt|yếu\s*nửa|nói\s*khó|nói\s*ngọng|tê\s*bì|"
    r"nhìn\s*mờ|rối\s*loạn\s*hành\s*vi|"
    r"nhồi\s*máu\s*não|xuất\s*huyết\s*não|chảy\s*máu\s*não)",
    re.IGNORECASE,
)
EXPLICIT_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?!\d)")
CLOCK_BEFORE_DATE_RE = re.compile(r"(\d{1,2})\s*h(?:\s*(\d{1,2}))?\s*(?:ngày\s*)?$", re.IGNORECASE)

TRANSITION_SYSTEM = """You are a conservative clinical stroke-outcome abstractor.
The CURRENT encounter has already been independently adjudicated as an acute-stroke
admission. Decide whether it represents a DISTINCT NEW stroke episode after the most
recent completed encounter's discharge. A transfer, continuation of the same stroke,
rehabilitation/follow-up, copied old-stroke narrative, or onset at/before the previous
discharge is false. A genuinely new ischemic or non-traumatic hemorrhagic stroke with
onset after the previous discharge is true. ICD I60-I64 alone is never enough. Use only
the supplied records; do not invent chronology. If chronology is insufficient, return
false with relation uncertain. Evidence entries must be short EXACT quotes copied from
the supplied record (not paraphrases); use [] when there is no quote. Return JSON only,
mapping each current id to exactly: new_postdischarge_stroke (boolean), relation
(new_after_previous_discharge|same_episode_or_continuation|
onset_before_or_at_previous_discharge|uncertain), reason (short string), evidence_for
(array of strings), evidence_against (array of strings). Never return null."""


def _record_context(record: dict | None, max_chars: int) -> dict | None:
    if record is None:
        return None
    fields: dict[str, str] = {}
    remaining = max_chars
    for field in admission.TEXT_FIELDS:
        value = admission.nfc(record.get(field))
        if not value or remaining <= 0:
            continue
        budget = min(1800, remaining)
        if len(value) > budget:
            head = max(160, int(budget * 0.7))
            value = value[:head] + "\n[...middle omitted...]\n" + value[-(budget - head):]
        fields[field] = value
        remaining -= len(value)
    _, neuro = admission.extract_imaging(record.get("subclinicalResult"))
    return {
        "id": admission.nfc(record.get("treatmentCode")),
        "admit_time": admission.nfc(record.get("inTime")),
        "discharge_time": admission.nfc(record.get("outTime")),
        "icd_codes": [raw for _, raw in admission.icd_codes_of(record)],
        "icd_name": admission.nfc(record.get("icdName")),
        "department": admission.nfc(record.get("inDepartmentName")),
        "treatment_type": admission.nfc(record.get("treatmentTypeName")),
        "clinical_text": fields,
        "neuroimaging": neuro[:2400],
    }


def _clinical_text(record: dict | None) -> str:
    if record is None:
        return ""
    parts = [admission.nfc(record.get(field)) for field in admission.TEXT_FIELDS]
    parts.append(admission.nfc(record.get("subclinicalResult")))
    parts.extend(admission.nfc(record.get(field)) for field in ("icdName", "icdText"))
    return "\n".join(part for part in parts if part)


def _normalized_quote(value: str) -> str:
    return re.sub(r"\s+", " ", admission.nfc(value)).casefold()


def _source_strings(context: dict | None, *, clinical_only: bool = False) -> list[str]:
    if not isinstance(context, dict):
        return []
    fields = context.get("clinical_text") or {}
    strings = [value for value in fields.values() if isinstance(value, str) and value.strip()]
    neuro = context.get("neuroimaging")
    if isinstance(neuro, str) and neuro.strip():
        strings.append(neuro)
    if not clinical_only:
        diagnosis = context.get("icd_name")
        if isinstance(diagnosis, str) and diagnosis.strip():
            strings.append(diagnosis)
    return strings


def _source_excerpt(quote: str, context: dict | None, *, clinical_only: bool = False) -> str | None:
    """Recover an exact source span from a model citation with field prefix/ellipsis.

    JSON serialization is deliberately excluded: escaped newlines and quotes
    caused the previous validator to discard genuine citations. A fuzzy
    similarity score is never treated as evidence; SequenceMatcher only finds
    the longest *exact contiguous* substring in the supplied source text.
    """

    if not isinstance(quote, str) or not quote.strip():
        return None
    candidate = EVIDENCE_PREFIX_RE.sub("", admission.nfc(quote)).strip(" \t\r\n'\"“”")
    if not candidate:
        return None
    best = ""
    for source in _source_strings(context, clinical_only=clinical_only):
        match = SequenceMatcher(None, candidate.casefold(), source.casefold(), autojunk=False).find_longest_match()
        excerpt = source[match.b:match.b + match.size].strip(" \t\r\n'\"“”")
        if len(excerpt) > len(best):
            best = excerpt
    if len(best) < SOURCE_EVIDENCE_MIN_CHARS or len(best.split()) < 4:
        return None
    return best


def _quote_in_context(quote: str, context: dict | None, *, clinical_only: bool = False) -> bool:
    return _source_excerpt(quote, context, clinical_only=clinical_only) is not None


def _dated_new_onset_excerpt(payload: dict) -> str | None:
    """Recover a literal current-record quote only for a clearly dated new deficit.

    This narrowly rescues a true positive when Qwen paraphrases every citation.
    A current acute ICD or undated neurological phrase alone is insufficient.
    """
    prior_discharge = admission.parse_time(payload.get("previous_discharge"))
    current_admission = admission.parse_time(payload.get("current_admission"))
    current = payload.get("current_encounter") or {}
    if not prior_discharge or not current_admission:
        return None
    focal = re.compile(
        r"(liệt|yếu\s*nửa|nói\s*khó|nói\s*ngọng|méo\s*miệng|"
        r"tê\s*bì|nhồi\s*máu\s*não|xuất\s*huyết\s*não)", re.IGNORECASE,
    )
    for source in _source_strings(current, clinical_only=True):
        for onset in re.finditer(r"(?:đột\s*ngột\s*)?(?:xuất\s*hiện|khởi\s*phát)", source, re.IGNORECASE):
            before = source[max(0, onset.start() - 65):onset.start()]
            after = source[onset.end():min(len(source), onset.end() + 100)]
            if not focal.search(after):
                continue
            onset_time = None
            for match in EXPLICIT_DATE_RE.finditer(before):
                day, month = int(match.group(1)), int(match.group(2))
                year = int(match.group(3)) if match.group(3) else current_admission.year
                try:
                    onset_time = datetime(year, month, day)
                except ValueError:
                    continue
            if onset_time is None and re.search(r"\b(?:hôm\s*qua|ngày\s*qua)\b", before, re.IGNORECASE):
                onset_time = current_admission - timedelta(days=1)
            if onset_time is None:
                continue
            # Compare calendar days: an onset on the previous discharge day
            # cannot be proven to occur after that discharge's clock time.
            if onset_time.date() <= prior_discharge.date() or onset_time.date() > current_admission.date():
                continue
            excerpt = source[max(0, onset.start() - 55):min(len(source), onset.end() + 110)].strip()
            if len(excerpt) >= SOURCE_EVIDENCE_MIN_CHARS:
                return excerpt
    return None


def _text_similarity(left: dict | None, right: dict | None) -> float:
    left_text = _normalized_quote(_clinical_text(left))
    right_text = _normalized_quote(_clinical_text(right))
    if len(left_text) < 80 or len(right_text) < 80:
        return 0.0
    return float(SequenceMatcher(None, left_text[:12000], right_text[:12000], autojunk=False).ratio())


def _short_gap_chronology_veto(job: dict) -> str | None:
    """Catch documented pre-discharge symptom onset in rapid readmissions.

    The LLM sometimes equated a later *admission* with a later *stroke onset*.
    This high-specificity rail only applies within 24 hours of the preceding
    discharge and only when source text itself dates focal symptoms earlier.
    """

    current = job["current_record"]
    previous = job.get("previous_record")
    if previous is None:
        return None
    admit = admission.parse_time(current.get("inTime"))
    discharge = admission.parse_time(previous.get("outTime"))
    if admit is None or discharge is None:
        return None
    gap_days = (admit - discharge).total_seconds() / 86400.0
    if not 0 < gap_days <= 1:
        return None
    # A TIA followed by an imaging-confirmed infarct may be a distinct stroke
    # despite continuation of symptoms; this simple onset rule cannot resolve it.
    if admission.has_prefix(admission.icd_codes_of(previous), admission.TIA_PREFIXES):
        return None
    narrative = "\n".join(
        admission.nfc(current.get(field)) for field in ("pathologicalProcess", "clinicalNote")
        if admission.nfc(current.get(field))
    )[:5000]
    if not narrative:
        return None
    for match in RELATIVE_ONSET_RE.finditer(narrative):
        count = int(match.group(1) or match.group(3))
        unit = admission.folded(match.group(2) or match.group(4))
        days = count * (7 if unit == "tuan" else 30 if unit == "thang" else 1)
        context = narrative[match.end():match.end() + 130]
        if days > gap_days + 1 and CLINICAL_ONSET_CONTEXT_RE.search(context):
            return "documented_neurological_onset_before_previous_discharge_relative"
    dated_onsets: list[datetime] = []
    for match in EXPLICIT_DATE_RE.finditer(narrative):
        day, month = int(match.group(1)), int(match.group(2))
        year = int(match.group(3)) if match.group(3) else admit.year
        if abs(year - admit.year) > 1:
            continue
        context = narrative[max(0, match.start() - 50):match.end() + 110]
        if not CLINICAL_ONSET_CONTEXT_RE.search(context):
            continue
        clock = CLOCK_BEFORE_DATE_RE.search(narrative[max(0, match.start() - 30):match.start()])
        hour = int(clock.group(1)) if clock else 0
        minute = int(clock.group(2)) if clock and clock.group(2) else 0
        try:
            dated_onsets.append(datetime(year, month, day, hour, minute))
        except ValueError:
            continue
    if dated_onsets and max(dated_onsets) < discharge - timedelta(hours=12):
        return "documented_neurological_onset_before_previous_discharge_dated"
    return None


def _latest_completed_before(record: dict, candidates: list[dict]) -> dict | None:
    admit = admission.parse_time(record.get("inTime"))
    if admit is None:
        return None
    eligible = [
        row for row in candidates
        if row is not record
        and admission.parse_time(row.get("outTime")) is not None
        and admission.parse_time(row.get("outTime")) < admit
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (admission.parse_time(row.get("outTime")), admission.nfc(row.get("treatmentCode"))),
    )


def transition_payload(job: dict) -> dict:
    current = job["current_record"]
    previous = job["previous_record"]
    similar = job.get("similar_prior_acute_record")
    previous_discharge = admission.parse_time(previous.get("outTime"))
    current_admit = admission.parse_time(current.get("inTime"))
    gap_days = (
        (current_admit - previous_discharge).total_seconds() / 86400.0
        if previous_discharge and current_admit else None
    )
    return {
        "id": admission.nfc(current.get("treatmentCode")),
        "previous_discharge": admission.iso(previous_discharge),
        "current_admission": admission.iso(current_admit),
        "gap_days": round(gap_days, 4) if gap_days is not None else None,
        "current_acute_phenotype": {
            "subtype": job["current_visit"]["acute_stroke_admission_evidence"].get("subtype"),
            "reason": job["current_visit"].get("acute_stroke_admission_reason"),
        },
        "previous_completed_encounter": _record_context(previous, 4200),
        "current_encounter": _record_context(current, 7600),
        "most_similar_prior_acute_encounter": (
            _record_context(similar, 3000) if similar is not None and similar is not previous else None
        ),
        "maximum_prior_acute_text_similarity": round(float(job.get("prior_acute_similarity", 0.0)), 6),
    }


def transition_quality_reasons(item: dict, payload: dict) -> list[str]:
    if not isinstance(item, dict):
        return ["not_an_object"]
    reasons: list[str] = []
    label = item.get("new_postdischarge_stroke")
    relation = admission.nfc(item.get("relation")).lower()
    if not isinstance(label, bool):
        reasons.append("missing_boolean_label")
    if relation not in TRANSITION_RELATIONS:
        reasons.append("invalid_relation")
    elif isinstance(label, bool):
        if label and relation != "new_after_previous_discharge":
            reasons.append("positive_without_new_relation")
        if not label and relation == "new_after_previous_discharge":
            reasons.append("negative_with_new_relation")
    if not admission.nfc(item.get("reason")):
        reasons.append("missing_reason")
    for key in ("evidence_for", "evidence_against"):
        evidence = item.get(key)
        if not isinstance(evidence, list) or not all(isinstance(value, str) for value in evidence):
            reasons.append(f"invalid_{key}")
            continue
        contexts = [
            payload.get("current_encounter"), payload.get("previous_completed_encounter"),
            payload.get("most_similar_prior_acute_encounter"),
        ]
        if any(not any(_quote_in_context(value, context) for context in contexts) for value in evidence):
            reasons.append(f"unsupported_quote_{key}")
    if label is True:
        evidence_for = item.get("evidence_for")
        if not isinstance(evidence_for, list) or not evidence_for:
            reasons.append("positive_without_evidence")
        elif not any(
            _quote_in_context(value, payload.get("current_encounter"), clinical_only=True)
            for value in evidence_for
        ):
            reasons.append("positive_without_current_quote")
    return reasons


def sanitize_transition_evidence(item: dict, payload: dict) -> tuple[dict, int]:
    """Replace model citations with exact clinical source spans.

    A positive without independent current-record clinical evidence is marked
    false with an explicit audit reason. This is an adjudication safety rule,
    rather than an LLM format failure that can stall a full build.
    """

    if not isinstance(item, dict):
        return {}, 0
    result = dict(item)
    contexts = [payload.get("current_encounter"), payload.get("previous_completed_encounter")]
    contexts.append(payload.get("most_similar_prior_acute_encounter"))
    dropped = 0
    for key in ("evidence_for", "evidence_against"):
        raw = result.get(key)
        if not isinstance(raw, list):
            continue
        supported: list[str] = []
        for value in raw:
            excerpt = None
            if isinstance(value, str):
                for context in contexts:
                    excerpt = _source_excerpt(value, context, clinical_only=(context is contexts[0]))
                    if excerpt is not None:
                        break
            if excerpt is None:
                dropped += 1
            elif excerpt not in supported:
                supported.append(excerpt)
        result[key] = supported
    if result.get("new_postdischarge_stroke") is True:
        current = payload.get("current_encounter")
        supported_current = [
            excerpt for excerpt in result.get("evidence_for", [])
            if _quote_in_context(excerpt, current, clinical_only=True)
        ]
        if not supported_current:
            recovered = _dated_new_onset_excerpt(payload)
            if recovered:
                result["evidence_for"] = [recovered]
                result["dated_onset_evidence_recovered"] = True
            else:
                result["new_postdischarge_stroke"] = False
                result["relation"] = "uncertain"
                result["reason"] = "no_verifiable_current_clinical_evidence_for_distinct_new_stroke"
                result["evidence_for"] = []
                result["evidence_against"] = []
                result["evidence_quality_veto"] = True
    return result, dropped


def _transition_batches(jobs: list[dict], batch_size: int = 12, max_chars: int = 50000):
    batch: list[dict] = []
    chars = 0
    for job in jobs:
        size = len(json.dumps(transition_payload(job), ensure_ascii=False))
        if batch and (len(batch) >= batch_size or chars + size > max_chars):
            yield batch
            batch = []
            chars = 0
        batch.append(job)
        chars += size
    if batch:
        yield batch


def _repair_transition_item(client: admission.QwenClient, payload_item: dict) -> dict:
    ident = str(payload_item["id"])
    for attempt in range(1, 3):
        payload = {"attempt": attempt, "item": payload_item}
        user = (
            "Adjudicate this single transition. Return the complete schema and use only exact "
            "quotes copied from the supplied records:\n" + json.dumps(payload, ensure_ascii=False)
        )
        answer = client.ask(
            "semantic_postdischarge_transition_single_v3", payload, TRANSITION_SYSTEM, user, max_tokens=1800,
        )
        candidate = answer.get("item", answer) if isinstance(answer, dict) else {}
        if isinstance(candidate, dict) and ident in candidate and isinstance(candidate[ident], dict):
            candidate = candidate[ident]
        candidate, dropped = sanitize_transition_evidence(candidate, payload_item)
        if dropped:
            client.bump("transition_unsupported_evidence_dropped", dropped)
        if not transition_quality_reasons(candidate, payload_item):
            return candidate
        client.invalidate_cached_answer(
            "semantic_postdischarge_transition_single_v3", payload, TRANSITION_SYSTEM, user,
        )
    return {}


def transition_batch(client: admission.QwenClient, jobs: list[dict]) -> dict[str, dict]:
    if not client.enabled:
        return {}
    results: dict[str, dict] = {}
    batches = list(_transition_batches(jobs))

    def adjudicate(batch: list[dict]) -> tuple[dict[str, dict], Counter]:
        payload = {"items": [transition_payload(job) for job in batch]}
        user = (
            "Adjudicate each current encounter independently. Evidence arrays may contain only "
            "exact quotes from its supplied records:\n" + json.dumps(payload, ensure_ascii=False)
        )
        answer = client.ask(
            "semantic_postdischarge_transition_batch_v3", payload, TRANSITION_SYSTEM, user, max_tokens=7000,
        )
        indexed = admission.indexed_response_items(answer)
        out: dict[str, dict] = {}
        stats = Counter()
        for payload_item in payload["items"]:
            ident = str(payload_item["id"])
            item = admission.response_item(indexed, ident)
            item, dropped = sanitize_transition_evidence(item, payload_item)
            if dropped:
                stats["transition_unsupported_evidence_dropped"] += dropped
            if item.get("evidence_quality_veto"):
                stats["transition_positive_vetoed_no_source_evidence"] += 1
            if item.get("dated_onset_evidence_recovered"):
                stats["transition_dated_onset_evidence_recovered"] += 1
            reasons = transition_quality_reasons(item, payload_item)
            if reasons:
                stats["transition_items_queued_for_single_repair"] += 1
                for reason in reasons:
                    stats[f"transition_initial_{reason}"] += 1
                item = _repair_transition_item(client, payload_item)
                if transition_quality_reasons(item, payload_item):
                    stats["transition_items_unrepaired"] += 1
                    item = {}
                else:
                    stats["transition_items_repaired"] += 1
            out[ident] = item
        return out, stats

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=client.workers) as pool:
        for batch, (batch_results, batch_stats) in zip(batches, pool.map(adjudicate, batches)):
            results.update(batch_results)
            client.merge_stats(batch_stats)
            completed += len(batch)
            print(f"  post-discharge semantics {completed}/{len(jobs)} | {client.stats_snapshot()}", flush=True)
    return results


def resolve_transition_label(job: dict, answer: dict) -> dict:
    current = job["current_visit"]
    previous = job.get("previous_record")
    current_admit = current.get("_admit")
    previous_discharge = admission.parse_time(previous.get("outTime")) if previous else None
    if not current.get("acute_stroke_admission", False):
        return {
            "new_postdischarge_stroke": False, "relation": "uncertain",
            "reason": "current_encounter_not_an_acute_stroke_admission",
            "evidence_for": [], "evidence_against": [], "llm_used": False,
        }
    if previous is None:
        return {
            "new_postdischarge_stroke": False, "relation": "uncertain",
            "reason": "no_prior_completed_discharge_for_postdischarge_event",
            "evidence_for": [], "evidence_against": [], "llm_used": False,
        }
    if not current_admit or not previous_discharge or current_admit <= previous_discharge:
        return {
            "new_postdischarge_stroke": False,
            "relation": "onset_before_or_at_previous_discharge",
            "reason": "current_admission_not_strictly_after_previous_discharge",
            "evidence_for": [], "evidence_against": [], "llm_used": False,
        }
    payload = transition_payload(job)
    valid = not transition_quality_reasons(answer, payload)
    if not valid:
        # Offline smoke builds are structural tests only. Research builds
        # enforce 100% valid transition adjudication before this function.
        return {
            "new_postdischarge_stroke": False, "relation": "uncertain",
            "reason": "missing_or_invalid_transition_adjudication",
            "evidence_for": [], "evidence_against": [], "llm_used": False,
        }
    label = bool(answer["new_postdischarge_stroke"])
    relation = admission.nfc(answer["relation"]).lower()
    reason = admission.nfc(answer["reason"])
    # An almost verbatim reuse of a prior acute-stroke record supplies no
    # independent evidence of recurrence. This deterministic rail addresses
    # copied BN3 templates that previously produced false recurrent events.
    if label and float(job.get("prior_acute_similarity", 0.0)) >= 0.985:
        label = False
        relation = "same_episode_or_continuation"
        reason = "near_duplicate_prior_acute_record_without_independent_recurrence_evidence"
    chronology_veto = _short_gap_chronology_veto(job) if label else None
    if chronology_veto:
        label = False
        relation = "onset_before_or_at_previous_discharge"
        reason = chronology_veto
    return {
        "new_postdischarge_stroke": bool(label),
        "relation": relation,
        "reason": reason,
        "evidence_for": list(answer.get("evidence_for") or []),
        "evidence_against": list(answer.get("evidence_against") or []),
        "llm_used": True,
        "evidence_quality_veto": bool(answer.get("evidence_quality_veto", False)),
        "dated_onset_evidence_recovered": bool(answer.get("dated_onset_evidence_recovered", False)),
        "chronology_veto": chronology_veto,
        "maximum_prior_acute_text_similarity": round(float(job.get("prior_acute_similarity", 0.0)), 6),
    }


def _public_visit(visit: dict) -> dict:
    return {key: value for key, value in visit.items() if not key.startswith("_")}


def _hard_negative_tags(history: list[dict], labels: dict[str, int], masks: dict[str, int]) -> dict[str, bool]:
    base = admission.hard_negative_tags(history, {})
    base.pop("hard_negative_candidate", None)
    risk_like = any(bool(value) for value in base.values())
    per_horizon = {}
    for horizon in HORIZONS:
        key = f"stroke_{horizon}d"
        per_horizon[f"hard_negative_{key}"] = bool(risk_like and masks[key] and not labels[key])
    base.update(per_horizon)
    # The loader uses this scalar together with each horizon's y/mask. Delayed
    # positives therefore remain valid short-horizon hard negatives.
    base["hard_negative_candidate"] = any(per_horizon.values())
    return {key: bool(value) for key, value in base.items()}


def build_samples(visits_by_patient: dict[str, list[dict]], stats: Counter) -> list[dict]:
    samples: list[dict] = []
    for patient_id, raw_visits in sorted(visits_by_patient.items()):
        visits = sorted(raw_visits, key=lambda row: (row["_admit"], row["_discharge"], row["visit_id"]))
        completed = [visit for visit in visits if visit.get("_admit") and visit.get("_discharge")]
        if not completed:
            stats["patients_dropped_no_completed_encounters"] += 1
            continue
        censor_time = max(visit["_discharge"] for visit in completed)
        events = sorted(
            [(visit["_admit"], visit) for visit in completed if visit.get("new_postdischarge_stroke", False)],
            key=lambda pair: (pair[0], pair[1]["visit_id"]),
        )
        for index_visit in completed:
            index_admit = index_visit["_admit"]
            index_time = index_visit["_discharge"]
            # Preserve a true longitudinal sequence: prior encounters must be
            # completed before the index admission, then append the current
            # encounter whose complete record is available at discharge.
            prior = [
                visit for visit in completed
                if visit["visit_id"] != index_visit["visit_id"]
                and visit["_admit"] < index_admit
                and visit["_discharge"] < index_admit
            ]
            history = sorted(prior, key=lambda row: (row["_admit"], row["visit_id"])) + [index_visit]
            first = next(((time, visit) for time, visit in events if time > index_time), None)
            event_time, event_visit = first if first else (None, None)
            days_to_event = (
                (event_time - index_time).total_seconds() / 86400.0 if event_time is not None else None
            )
            labels: dict[str, int] = {}
            masks: dict[str, int] = {}
            for horizon in HORIZONS:
                key = f"stroke_{horizon}d"
                horizon_time = index_time + timedelta(days=horizon)
                positive = event_time is not None and event_time <= horizon_time
                observed = bool(positive or censor_time >= horizon_time)
                labels[key] = int(positive)
                masks[key] = int(observed)
            public_history = [_public_visit(visit) for visit in history]
            tags = _hard_negative_tags(public_history, labels, masks)
            samples.append({
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"{patient_id}_{index_visit['visit_id']}",
                "patient_id": int(patient_id), "subject_id": int(patient_id),
                "index_visit_id": index_visit["visit_id"],
                "index_time": admission.iso(index_time),
                "index_time_definition": "index_encounter_discharge_outTime",
                "history_start_time": admission.iso(history[0]["_admit"]),
                "history_end_time": admission.iso(index_time),
                "history_length": len(history),
                "input_visits": public_history,
                "index_visit": {
                    "visit_id": index_visit["visit_id"],
                    "admit_time": admission.iso(index_admit),
                    "discharge_time": admission.iso(index_time),
                    "demographics": index_visit["demographics"],
                },
                "labels": labels, "label_masks": masks,
                "event": {
                    "first_event_time": admission.iso(event_time),
                    "first_event_visit_id": event_visit["visit_id"] if event_visit else None,
                    "first_event_subtype": (
                        event_visit["acute_stroke_admission_evidence"].get("subtype") if event_visit else None
                    ),
                    "days_to_event": round(days_to_event, 6) if days_to_event is not None else None,
                    "time_definition": "new_acute_stroke_encounter_admission_inTime",
                },
                "followup": {
                    "censor_time": admission.iso(censor_time),
                    "available_days": round(max(0.0, (censor_time - index_time).total_seconds() / 86400.0), 6),
                    "censoring": "last_recorded_encounter_discharge",
                },
                "hard_negative_tags": tags,
                "is_last_observed_discharge": bool(index_time == censor_time),
            })
    return samples


def horizon_support(samples: list[dict], minimum_class_count: int) -> dict[str, dict]:
    support = {}
    for horizon in HORIZONS:
        key = f"stroke_{horizon}d"
        observed = [sample for sample in samples if sample["label_masks"][key]]
        positives = sum(sample["labels"][key] for sample in observed)
        negatives = len(observed) - positives
        support[key] = {
            "observed": len(observed), "positive": positives, "negative": negatives,
            "prevalence": positives / len(observed) if observed else None,
            "recommended_for_5fold": positives >= minimum_class_count and negatives >= minimum_class_count,
            "minimum_class_count": int(minimum_class_count),
        }
    return support


def patient_split(samples: list[dict], seed: int, val_ratio: float, test_ratio: float) -> dict:
    patients = sorted({int(sample["patient_id"]) for sample in samples})
    random.Random(seed).shuffle(patients)
    n_test = int(round(len(patients) * test_ratio))
    n_val = int(round(len(patients) * val_ratio))
    split = {
        "patients": {
            "test": sorted(patients[:n_test]),
            "val": sorted(patients[n_test:n_test + n_val]),
            "train": sorted(patients[n_test + n_val:]),
        }
    }
    lookup = {patient: name for name, values in split["patients"].items() for patient in values}
    split["samples"] = {name: [] for name in ("train", "val", "test")}
    for sample in samples:
        name = lookup[int(sample["patient_id"])]
        sample["split"] = name
        split["samples"][name].append(sample["sample_id"])
    return split


def audit_dataset(
    samples: list[dict], visits_by_patient: dict[str, list[dict]], support: dict,
) -> dict:
    failures = Counter()
    seen: set[str] = set()
    for sample in samples:
        if sample["sample_id"] in seen:
            failures["duplicate_sample_id"] += 1
        seen.add(sample["sample_id"])
        index_time = admission.parse_time(sample["index_time"])
        index_admit = admission.parse_time(sample["index_visit"]["admit_time"])
        visits = sample["input_visits"]
        if sample.get("index_time_definition") != "index_encounter_discharge_outTime":
            failures["wrong_index_definition"] += 1
        if not visits or visits[-1].get("visit_id") != sample["index_visit_id"]:
            failures["index_visit_not_last_input"] += 1
        if visits and admission.parse_time(visits[-1].get("discharge_time")) != index_time:
            failures["index_visit_discharge_not_index_time"] += 1
        dates = [admission.parse_time(visit.get("admit_time")) for visit in visits]
        if any(left is None or right is None or left > right for left, right in zip(dates, dates[1:])):
            failures["input_visits_not_chronological"] += 1
        for visit in visits[:-1]:
            discharge = admission.parse_time(visit.get("discharge_time"))
            if not discharge or not index_admit or discharge >= index_admit:
                failures["prior_visit_not_completed_before_index_admission"] += 1
        for visit in visits:
            if not isinstance(visit.get("acute_stroke_admission"), bool):
                failures["acute_stroke_admission_not_boolean"] += 1
            if not isinstance(visit.get("new_postdischarge_stroke"), bool):
                failures["new_postdischarge_stroke_not_boolean"] += 1
        event_time = admission.parse_time(sample["event"].get("first_event_time"))
        if event_time is not None and (index_time is None or event_time <= index_time):
            failures["event_not_strictly_after_discharge"] += 1
        labels = [sample["labels"][f"stroke_{horizon}d"] for horizon in HORIZONS]
        masks = [sample["label_masks"][f"stroke_{horizon}d"] for horizon in HORIZONS]
        if labels != sorted(labels):
            failures["non_monotonic_labels"] += 1
        if any(masks[index] < masks[index + 1] for index in range(len(masks) - 1)):
            failures["non_monotonic_masks"] += 1
        if any(label and not mask for label, mask in zip(labels, masks)):
            failures["positive_without_observation"] += 1
        if sample["is_last_observed_discharge"] and any(masks):
            failures["last_discharge_has_observed_horizon"] += 1
    all_visits = [visit for values in visits_by_patient.values() for visit in values]
    history_lengths = [sample["history_length"] for sample in samples]
    return {
        "schema_version": SCHEMA_VERSION,
        "patients": len({sample["patient_id"] for sample in samples}),
        "samples": len(samples), "unique_encounters": len(all_visits),
        "acute_stroke_admissions": sum(bool(visit.get("acute_stroke_admission")) for visit in all_visits),
        "new_postdischarge_stroke_encounters": sum(bool(visit.get("new_postdischarge_stroke")) for visit in all_visits),
        "history_length": {
            "min": min(history_lengths, default=0),
            "median": statistics.median(history_lengths) if history_lengths else 0,
            "max": max(history_lengths, default=0),
        },
        "modality_coverage": {
            "visits_with_icd": sum(bool(visit.get("diagnoses_icd")) for visit in all_visits),
            "visits_with_labs": sum(bool(visit.get("labs")) for visit in all_visits),
            "visits_with_vitals": sum(bool(visit.get("vitals")) for visit in all_visits),
            "visits_with_english_notes": sum(
                bool(" ".join((visit.get("notes") or {}).values()).strip()) for visit in all_visits
            ),
            "visits_with_vietnamese_notes": sum(
                bool(" ".join((visit.get("notes_vi") or {}).values()).strip()) for visit in all_visits
            ),
        },
        "label_stats": support,
        "all_zero_mask_samples": sum(not any(sample["label_masks"].values()) for sample in samples),
        "hard_negative_candidates": sum(
            bool(sample["hard_negative_tags"].get("hard_negative_candidate")) for sample in samples
        ),
        "failures": dict(failures),
    }


def _write_json(path: Path, payload: Any) -> None:
    admission.atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    admission.atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def load_validated_admission_visits(
    records: list[dict], encounter_path: Path, *, require_full_source: bool,
) -> tuple[dict[str, dict], dict]:
    """Reuse admission-v3 phenotypes only when they match the current raw source.

    Rebuilding the same English channels and acute labels through a live LLM is
    unnecessary and can create a different cohort. Compare every selected raw
    encounter against the canonical admission-v3 extraction before reuse.
    """
    audit_path = encounter_path.parent / "modality_audit.json"
    if not encounter_path.is_file() or not audit_path.is_file():
        raise SystemExit(
            f"Validated admission-v3 encounters/audit missing: {encounter_path}, {audit_path}"
        )
    admission_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        admission_audit.get("schema_version") != "internal_stroke_history_to_index_v3"
        or admission_audit.get("failures")
        or admission_audit.get("translation_fallback_rate") != 0
        or admission_audit.get("llm_stats", {}).get("semantic_candidates")
        != admission_audit.get("llm_stats", {}).get("semantic_complete_answers")
    ):
        raise SystemExit("Admission-v3 source artifact did not pass its quality gates")
    selected = {str(int(admission.nfc(row["treatmentCode"]))): row for row in records}
    if len(selected) != len(records):
        raise SystemExit("Duplicate treatmentCode after raw encounter selection")
    artifact: dict[str, dict] = {}
    with encounter_path.open(encoding="utf-8") as handle:
        for line in handle:
            visit = json.loads(line)
            ident = str(int(visit["visit_id"]))
            if ident in artifact:
                raise SystemExit(f"Duplicate admission-v3 visit_id: {ident}")
            artifact[ident] = visit
    if require_full_source and len(artifact) != len(records):
        raise SystemExit(
            f"Raw/admission encounter count mismatch: {len(records)} raw, {len(artifact)} admission"
        )
    missing = set(selected) - set(artifact)
    if missing:
        raise SystemExit(f"Raw encounters absent from admission-v3 artifact: {sorted(missing)[:10]}")

    validated: dict[str, dict] = {}
    for ident, record in selected.items():
        saved = artifact[ident]
        if int(admission.nfc(record["patientCode"])) != int(saved["patient_id"]):
            raise SystemExit(f"Admission-v3 patient mismatch at visit {ident}")
        semantic = saved.get("acute_stroke_admission_evidence")
        if not isinstance(semantic, dict) or not isinstance(semantic.get("acute_stroke_admission"), bool):
            raise SystemExit(f"Admission-v3 acute phenotype missing at visit {ident}")
        rebuilt = admission.build_visit(record, saved.get("notes") or {}, semantic, Counter())
        for field in (
            "visit_id", "admit_time", "discharge_time", "demographics", "audit_demographics",
            "diagnoses_icd", "labs", "vitals", "notes_vi", "target_like_features",
            "acute_stroke_admission", "acute_stroke_admission_reason",
        ):
            if rebuilt[field] != saved.get(field):
                raise SystemExit(
                    f"Admission-v3/raw mismatch at visit {ident}, field {field}; "
                    "source or extraction code changed. Do not reuse stale phenotypes."
                )
        for channel, source_text in rebuilt["notes_vi"].items():
            english = saved.get("notes", {}).get(channel, "")
            if source_text and admission.translation_quality_reasons(source_text, english):
                raise SystemExit(f"Admission-v3 translation QC failed at visit {ident}, {channel}")
        rebuilt["patient_id"] = saved["patient_id"]
        validated[ident] = rebuilt
    return validated, admission_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path,
        default=Path("data/raw/BachMai/BN3/benh-an-dot-3-by-code"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/internal_stroke_postdischarge_v3"),
    )
    parser.add_argument(
        "--llm-cache-dir", type=Path,
        default=Path("data/internal_stroke_admission_v3/llm_cache"),
        help="Shared LLM cache for post-discharge transition adjudication.",
    )
    parser.add_argument(
        "--admission-encounters", type=Path,
        default=Path("data/internal_stroke_admission_v3/encounters.jsonl"),
        help="Quality-gated admission-v3 encounters reused after raw-source identity checks.",
    )
    parser.add_argument(
        "--mimic-vocab", type=Path,
        default=Path("data/stroke_prediction_standard_v2_1/icd_vocab.json"),
    )
    parser.add_argument(
        "--mimic-lab-stats", type=Path,
        default=Path("data/internal_stroke_admission_v3/mimic_lab_stats.json"),
    )
    parser.add_argument(
        "--qwen-env", type=Path, default=Path("/home/azureuser/minhnion/Qwen-serving/.env"),
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-llm", action="store_true", help="Structural smoke test only; not a research build.")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--limit-patients", type=int, default=None)
    parser.add_argument("--minimum-5fold-class-count", type=int, default=20)
    parser.add_argument("--residual-min-patients", type=int, default=5)
    parser.add_argument("--max-translation-fallback-rate", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    cache_dir = args.llm_cache_dir.resolve()
    if not source.is_dir():
        raise SystemExit(f"Source directory not found: {source}")
    if not args.mimic_vocab.exists():
        raise SystemExit(f"MIMIC ICD vocabulary not found: {args.mimic_vocab}")
    if not args.mimic_lab_stats.exists():
        raise SystemExit(f"MIMIC lab statistics not found: {args.mimic_lab_stats}")
    if args.val_ratio < 0 or args.test_ratio < 0 or args.val_ratio + args.test_ratio >= 1:
        raise SystemExit("val-ratio and test-ratio must be non-negative and sum to less than one")

    client = admission.QwenClient(cache_dir, args.qwen_env, not args.no_llm, args.workers)
    extraction = Counter()
    records = admission.load_encounters(source, extraction, args.max_records)
    by_patient_records: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        pid = admission.nfc(record.get("patientCode"))
        admit = admission.parse_time(record.get("inTime"))
        discharge = admission.parse_time(record.get("outTime"))
        if not pid or not admit or not discharge or discharge < admit:
            extraction["dropped_invalid_patient_or_time"] += 1
            continue
        by_patient_records[pid].append(record)
    if args.limit_patients:
        selected = set(sorted(by_patient_records)[: int(args.limit_patients)])
        by_patient_records = defaultdict(list, {
            pid: rows for pid, rows in by_patient_records.items() if pid in selected
        })
    records = [
        record
        for pid in sorted(by_patient_records)
        for record in sorted(
            by_patient_records[pid],
            key=lambda row: (admission.parse_time(row.get("inTime")), admission.nfc(row.get("treatmentCode"))),
        )
    ]
    print(
        f"[1/7] loaded {len(records)} completed encounters / {len(by_patient_records)} patients; "
        f"llm={client.enabled}", flush=True,
    )

    print("[2/7] validating and reusing admission-v3 encounter extraction", flush=True)
    validated, admission_audit = load_validated_admission_visits(
        records,
        args.admission_encounters.resolve(),
        require_full_source=args.max_records is None and args.limit_patients is None,
    )
    nonempty_channels = sum(
        bool(value)
        for visit in validated.values()
        for value in visit["notes_vi"].values()
    )
    unrepaired_channels = 0
    fallback_rate = 0.0
    semantic_jobs = [visit for visit in validated.values() if visit["acute_stroke_admission_evidence"].get("llm_used")]
    complete_semantics = len(semantic_jobs)

    build_stats = Counter(admission_audit.get("builder_stats", {}))
    visits_by_patient: dict[str, list[dict]] = defaultdict(list)
    visit_by_id: dict[str, dict] = {}
    for record in records:
        pid = admission.nfc(record.get("patientCode"))
        ident = admission.nfc(record.get("treatmentCode"))
        visit = validated[str(int(ident))]
        visits_by_patient[pid].append(visit)
        visit_by_id[ident] = visit

    print("[3/7] adjudicating distinct post-discharge stroke episodes", flush=True)
    transition_jobs: list[dict] = []
    transition_job_by_id: dict[str, dict] = {}
    for pid, patient_records in sorted(by_patient_records.items()):
        ordered = sorted(
            patient_records,
            key=lambda row: (admission.parse_time(row.get("inTime")), admission.nfc(row.get("treatmentCode"))),
        )
        for record in ordered:
            ident = admission.nfc(record.get("treatmentCode"))
            visit = visit_by_id[ident]
            previous = _latest_completed_before(record, ordered)
            current_admit = admission.parse_time(record.get("inTime"))
            prior_acute_records = []
            if visit.get("acute_stroke_admission", False) and previous is not None:
                prior_acute_records = [
                    prior for prior in ordered
                    if admission.parse_time(prior.get("inTime")) < current_admit
                    and visit_by_id[admission.nfc(prior.get("treatmentCode"))].get("acute_stroke_admission", False)
                ]
            similar = None
            similarity = 0.0
            if prior_acute_records:
                scored = [(_text_similarity(record, prior), prior) for prior in prior_acute_records]
                similarity, similar = max(scored, key=lambda item: item[0])
            job = {
                "patient_id": pid, "current_record": record, "current_visit": visit,
                "previous_record": previous, "similar_prior_acute_record": similar,
                "prior_acute_similarity": similarity,
            }
            transition_job_by_id[ident] = job
            if visit.get("acute_stroke_admission", False) and previous is not None:
                transition_jobs.append(job)
    transition_answers = transition_batch(client, transition_jobs)
    complete_transitions = sum(
        not transition_quality_reasons(
            transition_answers.get(str(transition_payload(job)["id"]), {}), transition_payload(job),
        )
        for job in transition_jobs
    )
    if client.enabled and complete_transitions != len(transition_jobs):
        raise SystemExit(
            "Post-discharge transition quality gate failed: "
            f"{complete_transitions}/{len(transition_jobs)} complete answers. Rerun the same command."
        )
    transition_resolution = Counter()
    for ident, job in transition_job_by_id.items():
        transition = resolve_transition_label(job, transition_answers.get(ident, {}))
        visit = job["current_visit"]
        visit["new_postdischarge_stroke"] = bool(transition["new_postdischarge_stroke"])
        visit["new_postdischarge_stroke_reason"] = transition["reason"]
        visit["new_postdischarge_stroke_evidence"] = transition
        if visit["acute_stroke_admission"] and job["previous_record"] is not None:
            transition_resolution["candidate_total"] += 1
            transition_resolution["llm_positive_before_safety_rails"] += bool(
                transition_answers.get(ident, {}).get("new_postdischarge_stroke")
            )
            transition_resolution["final_positive"] += bool(visit["new_postdischarge_stroke"])
            transition_resolution["evidence_quality_veto"] += bool(transition.get("evidence_quality_veto"))
            transition_resolution["dated_onset_evidence_recovered"] += bool(
                transition.get("dated_onset_evidence_recovered")
            )
            transition_resolution["chronology_veto"] += bool(transition.get("chronology_veto"))
            transition_resolution["near_duplicate_veto"] += (
                transition["reason"] == "near_duplicate_prior_acute_record_without_independent_recurrence_evidence"
            )

    print("[4/7] building discharge-indexed samples", flush=True)
    samples = build_samples(visits_by_patient, build_stats)
    support = horizon_support(samples, args.minimum_5fold_class_count)
    split = patient_split(samples, args.seed, args.val_ratio, args.test_ratio)
    source_vocab, internal_vocab, hybrid_vocab, transfer_map = admission.build_vocabs(
        samples, args.mimic_vocab, args.residual_min_patients,
    )
    audit = audit_dataset(samples, visits_by_patient, support)
    audit["source_extraction"] = dict(extraction)
    audit["builder_stats"] = dict(build_stats)
    audit["llm_stats"] = client.stats_snapshot()
    audit["admission_v3_reused_and_source_validated"] = True
    audit["translation_fallback_rate"] = fallback_rate
    audit["current_semantic_candidates"] = len(semantic_jobs)
    audit["current_semantic_complete"] = complete_semantics
    audit["transition_candidates"] = len(transition_jobs)
    audit["transition_complete"] = complete_transitions
    audit["transition_resolution"] = dict(transition_resolution)
    if not samples:
        audit["failures"]["no_samples"] = 1
    print(
        f"[5/7] cohort={len(samples)}; events={audit['new_postdischarge_stroke_encounters']}; "
        f"support={support}", flush=True,
    )
    if audit["failures"]:
        raise SystemExit(f"Cohort quality gate failed: {audit['failures']}")

    output.mkdir(parents=True, exist_ok=True)
    public_encounters = []
    for pid, visits in sorted(visits_by_patient.items()):
        for visit in sorted(visits, key=lambda row: (row["_admit"], row["visit_id"])):
            public_encounters.append({"patient_id": int(pid), **_public_visit(visit)})
    print("[6/7] writing canonical cohort and audit artifacts atomically", flush=True)
    _write_jsonl(output / "encounters.jsonl", public_encounters)
    _write_jsonl(output / "patients_multihorizon.jsonl", samples)
    _write_json(output / "icd_vocab_mimic_source.json", source_vocab)
    _write_json(output / "icd_vocab_internal.json", internal_vocab)
    _write_json(output / "icd_vocab_hybrid.json", hybrid_vocab)
    _write_json(output / "icd_transfer_map.json", transfer_map)
    _write_json(output / "split.json", split)
    _write_json(output / "label_stats.json", support)
    _write_json(output / "modality_audit.json", audit)
    _write_json(output / "lab_parse_audit.json", {
        key: value for key, value in build_stats.items() if key.startswith("lab_") or key.startswith("vital_")
    })
    _write_json(output / "translation_audit.json", {
        "nonempty_channels": nonempty_channels,
        "unrepaired_channels": unrepaired_channels,
        "fallback_rate": fallback_rate,
        "maximum_allowed_fallback_rate": float(args.max_translation_fallback_rate),
        "llm_enabled": client.enabled,
    })
    _write_json(output / "semantic_audit.json", {
        "current_candidates": len(semantic_jobs), "current_complete": complete_semantics,
        "transition_candidates": len(transition_jobs), "transition_complete": complete_transitions,
        "transition_resolution": dict(transition_resolution),
        "llm_enabled": client.enabled,
    })
    _write_json(
        output / "mimic_lab_stats.json",
        json.loads(args.mimic_lab_stats.read_text(encoding="utf-8")),
    )

    manifest = [
        f"# {SCHEMA_VERSION}", "",
        "- Index: encounter discharge (`outTime`).",
        "- Input: encounters completed before index admission, plus the complete index encounter.",
        "- Event: a distinct new acute-stroke encounter admitted strictly after index discharge.",
        "- Event time: future acute-stroke encounter admission (`inTime`), not an inferred onset date.",
        "- Censoring: observed-only through the last recorded encounter discharge.",
        "- Labels cover 7, 30 and 90 days only.",
        "- Vietnamese originals and quality-gated English translations are both retained.",
        "- Canonical ICDs are never rewritten; source/internal/hybrid vocabularies select experiment space.",
        f"- LLM enabled: {client.enabled}; model={client.model}.", "",
        "## Horizon support", "",
        "| horizon | observed | positive | negative | prevalence | 5-fold support |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for key, row in support.items():
        prevalence = row["prevalence"] if row["prevalence"] is not None else 0.0
        manifest.append(
            f"| {key} | {row['observed']} | {row['positive']} | {row['negative']} | "
            f"{prevalence:.6f} | {row['recommended_for_5fold']} |"
        )
    admission.atomic_write_text(output / "cohort_manifest.md", "\n".join(manifest) + "\n")
    print(f"[7/7] complete: {output}", flush=True)


if __name__ == "__main__":
    main()
