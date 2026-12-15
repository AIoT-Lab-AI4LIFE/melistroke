"""Integration tests. Run only in the isolated restored project via check.sh."""

import os
import secrets

import pytest
from admin import account, independent
from app import app, connection
from db import engine, one, uid, val
from dictionary import FORMS, valid_date, validate
from domain import expand, rollup
from fastapi.testclient import TestClient
from mapping import redact
from sqlalchemy import create_engine

assert os.environ.get("QA_ISOLATED") == "yes"
with engine.connect() as c:
    assert val(c, "select to_regclass('public.qa_only')") == "qa_only"

web = create_engine(
    engine.url.set(username="registry_web", password=os.environ["APP_PASSWORD"]),
    hide_parameters=True,
)


def as_web():
    with web.begin() as c:
        yield c


app.dependency_overrides[connection] = as_web


def client():
    return TestClient(
        app, base_url="https://testserver/api/v1/", headers={"X-Review": "1"}
    )


def ok(resp, code=200):
    assert resp.status_code == code, (
        resp.status_code,
        resp.json().get("detail") if isinstance(resp.json(), dict) else "error",
    )
    return resp.json()


def write(t, url, data=None, version=1, code=200, key=None, method="POST"):
    return ok(
        t.request(
            method,
            url,
            json=data or {},
            headers={"Idempotency-Key": key or uid(), "If-Match": str(version)},
        ),
        code,
    )


@pytest.fixture()
def staff():
    people = []
    with engine.begin() as c:
        for _ in range(3):
            username, password = "qa" + secrets.token_hex(5), secrets.token_hex(15)
            account(c, username, password, username)
            people.append((username, password))
    result = []
    for username, password in people:
        t = client()
        t.username = username
        ok(t.post("login", json=dict(username=username, password=password)))
        result.append(t)
    return result


def research(t, multi=False):
    with engine.begin() as c:
        return dict(
            one(
                c,
                """select e.pid,e.id,e.code from clinical.encounters e
        where e.latest_run is not null and not exists(select from review.assignments a where a.pid=e.pid)
        and not exists(select from source.source_records r where r.eid=e.id and r.blocked)"""
                + (
                    " and (select count(*) from source.source_records r where r.eid=e.id)>1"
                    if multi
                    else ""
                )
                + " limit 1",
            )
        )


def start(t, x):
    return "assignments/" + write(t, "assignments", {"pid": x["pid"]})["aid"]


def chart(t, b, e=""):
    return ok(t.get(b + "/chart?eid=" + e))


def row(d, k):
    return next(r for r in d["rows"] if r["kind"] == k)


def decision(r, k, v):
    return dict(
        rid=r["id"],
        field_key=k,
        value=v,
        action="corrected",
        origin="Đánh giá lâm sàng",
        reason="kiểm thử",
    )


def manual(t):
    d = write(
        t,
        "patients",
        dict(
            kind="encounter",
            values={"encounter_type": "Nội trú", "admit_time": "2024-03-01"},
            reason="Kiểm thử",
            origin="Tài liệu đã xác minh",
        ),
    )
    return "assignments/" + d["aid"]


def add(t, b, k, v, status=200):
    d = chart(t, b)
    return write(
        t,
        b + "/records",
        dict(
            eid=d["eid"],
            kind=k,
            values=v,
            reason="Kiểm thử",
            origin="Đánh giá lâm sàng",
        ),
        d["version"],
        status,
    )


def test_auth():
    t = client()
    ok(t.get("me"), 401)
    ok(t.post("login", json={"username": "unknown", "password": "bad"}), 401)
    ok(t.post("login", headers={"origin": "https://invalid.test"}, json={}), 403)
    ok(t.post("logout", headers={"x-review": "no"}), 403)
    with engine.connect() as c:
        for table, permission in [
            ("source.files", "select"),
            ("source.source_records", "insert"),
            ("review.decisions", "update"),
            ("review.audit_events", "delete"),
        ]:
            assert not val(
                c,
                "select has_table_privilege('registry_web',:t,:p)",
                t=table,
                p=permission,
            )


def test_list(staff):
    t = staff[0]
    assert len(ok(t.get("me"))["groups"]) == 17
    assert ok(t.get("worklist?size=2"))["total"] >= 7023
    for n in range(1, 6):
        assert (
            ok(t.get("worklist?size=1&unit=encounter&group=rq" + str(n)))["total"]
            >= 12013
        )
    assert ok(t.get("worklist?batch=BN4&kind=Nội+trú&flag=conflict"))["total"] > 0
    ok(t.post("logout"))
    ok(t.get("worklist"), 401)


def test_access_source_and_block(staff):
    t, x, _ = staff
    rec = research(t, True)
    b = start(t, rec)
    d = chart(t, b, rec["id"])
    assert len(d["sources"]) >= 2
    s = b + "/sources/" + d["sources"][0]["id"]
    for r in d["sources"]:
        data = ok(t.get(b + "/sources/" + r["id"]))
        assert data["patientCode"] == "[đã ẩn]" and data["treatmentCode"] == "[đã ẩn]"
    ok(x.get(s), 403)
    ok(x.get(b + "/chart"), 403)
    write(x, "assignments", dict(pid=rec["pid"]), code=409)
    other = research(x)
    xbase = start(x, other)
    ok(t.get(b + "/chart?eid=" + other["id"]), 403)
    ok(x.get(xbase + "/sources/" + d["sources"][0]["id"]), 403)
    write(t, s + "/block", version=d["version"])
    ok(t.get(s), 403)
    ok(t.get(b + "/chart?eid=" + rec["id"]), 403)


def test_drafts_version_and_his(staff):
    t = staff[0]
    b = manual(t)
    d = chart(t, b)
    r = row(d, "encounter_demographics")
    z = decision(r, "age_at_encounter_years", 55)
    v = d["version"]
    z["origin"] = "HIS"
    write(t, b + "/decisions", z, v, 422)
    z["details"] = {"checked": "2026-01-03", "document": "Tóm tắt", "event": "Vào viện"}
    draft = dict(
        rid=r["id"], field_key=z["field_key"], body={"action": "corrected", "value": 55}
    )
    write(t, b + "/draft", draft, v, method="PUT")
    assert len(chart(t, b)["drafts"]) == 1
    write(t, b + "/submit", version=v, code=409)
    key = uid()
    saved = write(t, b + "/decisions", z, v, key=key)
    assert write(t, b + "/decisions", z, v, key=key) == saved
    write(t, b + "/decisions", {**z, "value": 60}, v, 409, key)
    write(t, b + "/decisions", z, v, 412)
    d = chart(t, b)
    assert d["drafts"] == [] and d["visits"][0]["age"] == 55
    assert (
        len(ok(t.get(b + "/history?rid=" + r["id"] + "&field_key=" + z["field_key"])))
        == 1
    )
    for action in ("his", "consult", "unresolved", "na", "reopen"):
        v = write(t, b + "/decisions", {**z, "action": action}, d["version"])["version"]
        d = chart(t, b)
        assert row(d, "encounter_demographics")["fields"][z["field_key"]]["state"] == (
            "open" if action == "reopen" else action
        )
    write(t, b + "/submit", version=v)
    ok(t.get(b + "/chart"), 403)


def test_manual_checks(staff):
    t = staff[0]
    b = manual(t)
    add(
        t,
        b,
        "neurological_assessments",
        {"instrument": "NIHSS", "total_score": 43},
        422,
    )
    for score in (12, 18):
        add(
            t,
            b,
            "neurological_assessments",
            {"instrument": "NIHSS", "total_score": score},
        )
    d = chart(t, b)
    r = row(d, "neurological_assessments")
    write(t, b + "/decisions", decision(r, "timepoint", "Vào viện"), d["version"])
    rows = [r for r in chart(t, b)["rows"] if r["kind"] == "neurological_assessments"]
    assert (
        len(rows) == 2 and rows[1]["fields"].get("timepoint", {}).get("current") is None
    )
    add(t, b, "reperfusion_assessments", {"procedure_name": "IVT", "status": "Dự kiến"})
    assert "needle_time" not in row(chart(t, b), "reperfusion_assessments")["fields"]
    add(
        t,
        b,
        "follow_ups",
        {"period_start_time": "2024", "period_end_time": "2022"},
        422,
    )
    add(t, b, "clinical_notes", {"text": "test@example.com"}, 422)
    add(t, b, "missing", {"text": "x"}, 422)
    d = chart(t, b)
    write(t, b + "/void", {"rid": r["id"], "reason": "Sai lần đo"}, d["version"])
    assert row(chart(t, b), "neurological_assessments")["id"] != r["id"]


def test_episode_graph(staff):
    t = staff[0]
    b = manual(t)
    d = chart(t, b)
    r = row(d, "stroke_assessments")
    write(
        t,
        b + "/decisions",
        decision(r, "relationship_to_previous_episode", "Tiên phát có căn cứ"),
        d["version"],
    )
    first = add(
        t,
        b,
        "stroke_episodes",
        {"event_class": "Đột quỵ cấp", "symptom_onset_time": "2020"},
    )["rid"]
    d = chart(t, b)
    assert (
        row(d, "stroke_assessments")["fields"]["relationship_to_previous_episode"][
            "state"
        ]
        == "changed"
    )
    assert len(d["visits"]) == 1 and d["episodes"][0]["symptom_onset_time"] == "2020"
    second = add(
        t,
        b,
        "stroke_episodes",
        {"event_class": "Đột quỵ cấp", "previous_stroke_episode_id": first},
    )["rid"]
    d = chart(t, b)
    write(
        t,
        b + "/decisions",
        decision({"id": first}, "previous_stroke_episode_id", second),
        d["version"],
        422,
    )
    add(t, b, "encounter_episodes", {"stroke_episode_id": first})
    add(t, b, "encounter_episodes", {"stroke_episode_id": first}, 409)
    add(t, manual(t), "encounter_episodes", {"stroke_episode_id": first}, 422)
    add(t, b, "encounter", {"encounter_type": "Ngoại trú", "admit_time": "2025"})
    add(t, b, "encounter_episodes", {"stroke_episode_id": first})
    d = chart(t, b)
    assert len(d["episodes"]) == len(d["links"]) == len(d["visits"]) == 2


@pytest.mark.parametrize("agree", [True, False])
def test_blind(staff, agree):
    first, second, third = staff
    x = research(first)
    with engine.begin() as c:
        independent(c, x["id"], *(t.username for t in staff), scope="age")
    for i, t in enumerate(staff[:2]):
        work = ok(t.get("worklist?tab=mine"))["items"][0]
        assert not work["progress"] and not work["age"] and work["mode"] == "blind"
        assert ok(t.get("worklist?tab=mine&flag=conflict"))["items"] == []
        b = start(t, x)
        d = chart(t, b)
        r = d["rows"][0]
        k = "age_at_encounter_years"
        assert not d["evidence"] and not d["links"] and not d["episodes"]
        assert (
            list(r["fields"]) == [k]
            and r["fields"][k]["current"] is None
            and "readings" not in r["fields"][k]
        )
        ok(t.get(b + "/history?rid=" + r["id"] + "&field_key=" + k), 403)
        write(t, b + "/submit", version=d["version"], code=422)
        z = decision(r, k, 41 if agree else 41 + i)
        write(t, b + "/decisions", z, d["version"], 422)
        z.update(origin="JSON", source_id=d["sources"][0]["id"])
        write(t, b + "/decisions", z, d["version"])
        write(t, b + "/submit", version=chart(t, b)["version"])
        ok(t.get(b + "/chart"), 403)
    if not agree:
        b = start(third, x)
        d = chart(third, b)
        assert (
            d["mode"] == "adjudicate"
            and len(d["rows"][0]["fields"][k]["readings"]) == 2
        )
        write(third, b + "/decisions", decision(r, k, 41), d["version"])
        write(third, b + "/submit", version=chart(third, b)["version"])
    result = chart(first, start(first, x), x["id"])
    assert row(result, "encounter_demographics")["fields"][k]["state"] == "adjudicated"
    assert row(result, "encounter_demographics")["fields"][k]["current"] == 41


def test_dictionary_and_rollups():
    assert (
        valid_date("2024") and valid_date("2024-02-29") and not valid_date("2023-02-29")
    )
    assert len(FORMS) >= 25 and redact({"patientDob": "x", "new": "x"}) == {
        "patientDob": "[đã ẩn]",
        "new": "[đã ẩn]",
    }
    for v in [-1, 121, "nan", "inf", False]:
        with pytest.raises(ValueError):
            validate("encounter_demographics", "age_at_encounter_years", v)
    x = [
        dict(
            id="r",
            kind="stroke_assessments",
            fields={
                "prior_stroke_status": {
                    "v": "Có",
                    "flags": [["conflict", "a"], ["clarify", "b"]],
                }
            },
        )
    ]
    assert rollup(expand(x, {}))["priority"] == 5
    p = rollup(
        expand(
            x,
            {
                ("r", "prior_stroke_status"): dict(
                    state="unresolved", value=None, decision_id=1
                )
            },
        )
    )
    assert p["done"] == p["unclear"] == 1 and not p["flags"]


def test_raw_only_reimport_and_split(tmp_path, staff):
    import json

    from importer import match, raw_only

    folder = tmp_path / "BN4" / "mimic-by-code-deid"
    folder.mkdir(parents=True)
    code = str(secrets.randbelow(10**10)).zfill(11)
    people = [
        {
            "patientCode": "00" + str(i) + code,
            "treatmentCode": "0" + str(i) + code,
            "clinicalNote": "Kiểm thử " + str(i),
        }
        for i in (1, 2)
    ]
    (folder / "sample.json").write_text(json.dumps(people))
    with engine.begin() as c:
        assert raw_only(c, tmp_path) == 2
        assert raw_only(c, tmp_path) == 0
    t = staff[0]
    charts = []
    for p in people:
        b = start(t, {"pid": match("patient", p["patientCode"])})
        d = chart(t, b)
        s = d["sources"][0]["id"]
        assert ok(t.get(b + "/sources/" + s))["clinicalNote"] == p["clinicalNote"]
        charts.append((b, s))
    ok(t.get(charts[0][0] + "/sources/" + charts[1][1]), 403)
    (folder / "sample.json").write_text(json.dumps(people[:1]))
    with pytest.raises(ValueError), engine.begin() as c:
        raw_only(c, tmp_path)


def test_reopen_only_changed_fields(staff):
    from db import many
    from importer import reopen

    t = staff[0]
    x = research(t)
    b = start(t, x)
    d = chart(t, b, x["id"])
    r = row(d, "encounter_demographics")
    v = d["version"]
    for key, value in [("age_at_encounter_years", 40), ("recorded_sex", "Nam")]:
        v = write(t, b + "/decisions", decision(r, key, value), v)["version"]
    with engine.begin() as c:
        rows = many(c, "select id,fields from clinical.records where eid=:e", e=x["id"])
        versions = [
            (s["batch"], s["body"])
            for s in many(
                c,
                "select batch,body from source.source_records where eid=:e",
                e=x["id"],
            )
        ]
        reopen(c, x["id"], rows, versions + versions)
        assert (
            val(
                c,
                "select count(*) from review.current_values where rid=:r and state='corrected'",
                r=r["id"],
            )
            == 2
        )
        current = next(y for y in rows if y["id"] == r["id"])
        current["fields"]["age_at_encounter_years"]["v"] = 41
        reopen(c, x["id"], rows, versions)
        assert (
            val(
                c,
                "select count(*) from review.current_values where rid=:r and state='changed'",
                r=r["id"],
            )
            == 1
        )
        assert (
            val(
                c,
                "select recorded_sex from clinical.encounter_demographics where record_id=:r",
                r=r["id"],
            )
            == "Nam"
        )
        assert (
            val(
                c,
                "select age_at_encounter_years from clinical.encounter_demographics where record_id=:r",
                r=r["id"],
            )
            is None
        )


def test_confirm_and_evidence(staff):
    t = staff[0]
    x = research(t)
    b = start(t, x)
    d = chart(t, b, x["id"])
    r = row(d, "stroke_assessments")
    k = "acute_stroke_status"
    action = (
        "confirmed"
        if r["fields"][k]["v"] not in ["Chưa rõ", "Mâu thuẫn"]
        else "unresolved"
    )
    payload = dict(
        rid=r["id"], field_key=k, action=action, origin="JSON", reason="Đã kiểm tra"
    )
    write(t, b + "/decisions", payload, d["version"], 422)
    payload.update(source_id=d["sources"][0]["id"])
    write(t, b + "/decisions", {**payload, "evidence_id": uid()}, d["version"], 403)
    write(t, b + "/decisions", payload, d["version"])
    checked = row(chart(t, b, x["id"]), "stroke_assessments")
    assert checked["fields"][k]["state"] == action


def test_flag_scope():
    r = {
        "id": "a",
        "kind": "reperfusion_assessments",
        "fields": {
            "procedure_name": {"v": "IVT", "fixed": True},
            "status": {"v": "Đã thực hiện"},
        },
    }
    rows = expand([r], {})
    assert rows[0]["fields"]["needle_time"]["flags"]
    rows = expand(
        rows, {("a", "status"): dict(value="Dự kiến", state="corrected", decision_id=1)}
    )
    assert "needle_time" not in rows[0]["fields"]


def test_withdrawal_and_protection(staff):
    t = staff[0]
    b = manual(t)
    d = chart(t, b)
    code = d["patient"]
    write(t, b + "/withdraw", {"rid": d["eid"], "reason": ""}, d["version"], 422)
    assert (
        write(
            t,
            b + "/withdraw",
            {"rid": d["eid"], "reason": "Lượt thử nhập nhầm"},
            d["version"],
        )["eid"]
        is None
    )
    ok(t.get(b + "/chart"), 403)
    assert ok(t.get("worklist?q=" + code))["total"] == 0
    x = research(t)
    b = start(t, x)
    d = chart(t, b)
    write(
        t,
        b + "/withdraw",
        {"rid": d["eid"], "reason": "Bảo vệ bản gốc"},
        d["version"],
        403,
    )
