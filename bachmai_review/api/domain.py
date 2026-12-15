"""Shared rules for field identity, applicability and worklist roll-ups."""

import re
from collections import defaultdict

from db import js, many, run
from dictionary import FORMS, RQ

CLOSED = {"confirmed", "corrected", "added", "unresolved", "adjudicated", "na"}
PRIORITY = {"conflict": 5, "changed": 4, "consult": 4, "his": 3, "clarify": 2}
# Extra protection for residual contact details in the already deidentified extracts.
sensitive = re.compile(
    r"(?<!\d)(?:(?:\+?84|0)[ .-]?[235789](?:[ .-]?\d){8,9}|\d{12})(?!\d)|[\w.+-]+@[\w.-]+\.\w+|(?:họ và tên|tên bệnh nhân)\s*[:=]\s*[^\n;,]+",
    re.I,
)


def safe(v):
    return sensitive.sub("[đã ẩn]", v) if isinstance(v, str) else v


def expand(rows, states):
    """State belongs to a single (record, field). Rebuild flags, never fill a reviewed null."""
    dynamic = {
        "Cần xác minh nơi và mốc thực hiện",
        "Bổ sung thông tin chuyển viện",
        "Xác minh diễn biến và thời điểm đợt cấp",
        "Có điểm nhưng chưa rõ mốc đánh giá",
    }
    for r in rows:
        for key, f in list(r["fields"].items()):
            # Old proposals may include contextual flags. Recompute only those flags
            # after a decision (e.g. IVT confirmed as a plan, not performed).
            if f.get("flags") and any(msg in dynamic for _, msg in f["flags"]):
                f["flags"] = [x for x in f["flags"] if x[1] not in dynamic]
                if (
                    (r["id"], key) not in states
                    and not f.get("src")
                    and "v" not in f
                    and not f["flags"]
                ):
                    del r["fields"][key]
                    continue
            st = states.get((r["id"], key))
            f["state"] = st["state"] if st else "open"
            f["current"] = st["value"] if st and st["state"] in CLOSED else f.get("v")
            if st:
                f["decision"] = st["decision_id"]
                if st["state"] in CLOSED:
                    f["flags"] = []
                elif st["state"] in ("his", "consult", "changed"):
                    f["flags"] = [
                        [
                            st["state"],
                            {
                                "his": "Chờ đối chiếu HIS",
                                "consult": "Cần hội ý",
                                "changed": "Bằng chứng đã thay đổi",
                            }[st["state"]],
                        ]
                    ] + f.get("flags", [])

    def field(r, k, reason):
        f = r["fields"].setdefault(k, {"state": "open", "current": None})
        if f["state"] not in CLOSED and not f.get("flags"):
            f["flags"] = [["clarify", reason]]

    for r in rows:
        fs = r["fields"]

        def get(k, fs=fs):
            return fs.get(k, {}).get("current")

        if r["kind"] == "reperfusion_assessments" and get("status") == "Đã thực hiện":
            for key in (
                "performing_facility_id",
                "needle_time" if get("procedure_name") == "IVT" else "puncture_time",
            ):
                if not get(key):
                    field(r, key, "Cần xác minh nơi và mốc thực hiện")
        if r["kind"] == "transfers" and get("status") == "Có":
            for k in (
                "to_facility_id" if get("direction") == "Đi" else "from_facility_id",
                "reason",
            ):
                if not get(k):
                    field(r, k, "Bổ sung thông tin chuyển viện")
        if (
            r["kind"] == "stroke_assessments"
            and get("prior_stroke_status") == "Có"
            and get("relationship_to_previous_episode") == "Tiên phát có căn cứ"
        ):
            for k in ("prior_stroke_status", "relationship_to_previous_episode"):
                f = fs[k]
                if f["state"] not in CLOSED:
                    f["flags"] = [
                        ["conflict", "Tiền sử và kết luận tiên phát mâu thuẫn"]
                    ]
        if r["kind"] == "stroke_assessments" and get("acute_stroke_status") == "Có":
            for k in (
                "stroke_subtype",
                "symptom_onset_time",
                "relationship_to_previous_episode",
                "event_phase",
            ):
                if get(k) in [None, "Chưa rõ", "Không áp dụng"]:
                    field(r, k, "Xác minh diễn biến và thời điểm đợt cấp")
        if r["kind"] == "neurological_assessments" and get("timepoint") == "Chưa rõ":
            field(r, "timepoint", "Có điểm nhưng chưa rõ mốc đánh giá")
    return rows


def rollup(rows):
    buckets = defaultdict(
        lambda: {
            "n": 0,
            "done": 0,
            "na": 0,
            "unclear": 0,
            "alerts": 0,
            "priority": 0,
            "reason": "",
            "flags": [],
        }
    )
    meta = {}
    for r in rows:
        g = FORMS[r["kind"]]["group"]
        for k, f in r["fields"].items():
            state = f.get("state", "open")
            if g in [1, 2] and k in (
                "age_at_encounter_years",
                "recorded_sex",
                "admit_time",
                "encounter_type",
                "department_code",
            ):
                meta[k] = f.get("current", f.get("v"))
            if f.get("fixed"):
                continue
            for h in [str(g), "all"] + ["rq" + q for q in RQ[g - 1]]:
                s = buckets[h]
                if state == "na":
                    s["na"] += 1
                    continue
                s["n"] += 1
                if state in CLOSED:
                    s["done"] += 1
                    if state == "unresolved" or f.get("current") in [
                        None,
                        "Chưa rõ",
                        "Mâu thuẫn",
                    ]:
                        s["unclear"] += 1
                if f.get("flags"):
                    s["alerts"] += 1
                for tag, msg in f.get("flags", []):
                    if tag not in s["flags"]:
                        s["flags"].append(tag)
                    if PRIORITY[tag] > s["priority"]:
                        s.update(priority=PRIORITY[tag], reason=msg)
    a = buckets["all"]
    return dict(
        admitted=meta.get("admit_time"),
        age=meta.get("age_at_encounter_years"),
        sex=meta.get("recorded_sex"),
        kind=meta.get("encounter_type"),
        department=meta.get("department_code"),
        stats=js(buckets),
        groups=[int(g) for g in buckets if g.isdigit()],
        total=a["n"],
        **{k: a[k] for k in ("priority", "reason", "flags", "done", "unclear", "na")},
    )


def records(c, eid):
    rows = many(
        c,
        "select * from clinical.records where eid=:e and not void order by seq,id",
        e=eid,
    )
    states = many(
        c,
        "select v.* from review.current_values v join clinical.records r on v.rid=r.id where r.eid=:e",
        e=eid,
    )
    return expand(rows, {(s["rid"], s["field_key"]): s for s in states})


def refresh(c, eid):
    data = rollup(records(c, eid))
    run(
        c,
        "update clinical.encounters set "
        + ",".join(k + "=:" + k + (" ::jsonb" if k == "stats" else "") for k in data)
        + " where id=:e",
        e=eid,
        **data,
    )
