"""Offline administration. Never mount inputs or operator credentials into the API."""

import getpass
import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from argon2 import PasswordHasher
from db import engine, js, many, one, run, uid, val
from dictionary import FORMS, VERSION
from domain import records
from importer import ingest, raw_only


def account(c, user, password, display, reset=False):
    if not re.fullmatch("[A-Za-z0-9_.-]{3,48}", user) or len(password) < 14:
        raise ValueError("Invalid username or password under 14 characters")
    if reset:
        run(
            c,
            "delete from review.sessions where doctor=(select id from review.users where username=:u)",
            u=user,
        )
    run(
        c,
        "insert into review.users(id,username,display,secret) values(:i,:u,:d,:s) on conflict(username) do "
        + (
            "update set secret=excluded.secret,active=true,display=excluded.display"
            if reset
            else "nothing"
        ),
        i=uid(),
        u=user,
        d=display,
        s=PasswordHasher().hash(password),
    )


def init():
    command.upgrade(Config("alembic.ini"), "head")
    with engine.begin() as c:
        pw = os.environ["APP_PASSWORD"]
        if not re.fullmatch("[a-f0-9]{64}", pw):
            raise ValueError("Invalid APP_PASSWORD")
        if not val(c, "select 1 from pg_roles where rolname='registry_web'"):
            run(c, "create role registry_web login")
        c.exec_driver_sql("alter role registry_web password '" + pw + "'")
        c.exec_driver_sql("""
        grant usage on schema clinical,source,extraction,review to registry_web;
        grant select on extraction.review_inputs,source.source_records,extraction.evidence,extraction.proposal_evidence to registry_web;
        grant update(blocked) on source.source_records to registry_web;
        grant select, insert, update on all tables in schema clinical to registry_web;
        grant select on review.users to registry_web;
        grant select,insert,update on review.assignments,review.rounds,review.flags,review.current_values to registry_web;
        grant select,insert,delete,update on review.drafts,review.sessions to registry_web;
        grant select,insert on review.withdrawals,review.requests,review.decisions,review.decision_evidence to registry_web;
        grant insert on review.audit_events to registry_web;
        grant usage on all sequences in schema review to registry_web;
        """)
        account(
            c,
            os.environ["DOCTOR_USER"],
            os.environ["DOCTOR_PASSWORD"],
            "Bác sĩ nghiên cứu",
        )
    print("Schema ready. Initial account ensured.")


def independent(c, eid, first, second, third, scope="stroke"):
    """A blind round has only a neutral list of questions with no model-derived titles."""
    e = one(c, "select * from clinical.encounters where code=:e or id=:e", e=eid)
    if not e:
        raise ValueError("Unknown encounter")
    p = e["pid"]
    run(c, "select id from clinical.patients where id=:p for update", p=p)
    if val(c, "select 1 from review.assignments where pid=:p and state='open'", p=p):
        raise ValueError("Finish the active assignment first")
    if val(
        c,
        "select 1 from source.source_records s join clinical.encounters e on s.eid=e.id where e.pid=:p and blocked",
        p=p,
    ) or not val(c, "select 1 from source.source_records where eid=:e", e=e["id"]):
        raise ValueError("Need accessible JSON evidence")
    doctors = [
        val(c, "select id from review.users where active and username=:u", u=s)
        for s in (first, second, third)
    ]
    if None in doctors or len(set(doctors)) != 3:
        raise ValueError("Need three distinct accounts")
    targets = []
    for r in records(c, e["id"]):
        if r["kind"] == "stroke_assessments" and scope == "stroke":
            keys = [
                "acute_stroke_status",
                "prior_stroke_status",
                "relationship_to_previous_episode",
            ]
        elif (
            r["kind"] == "condition_assessments"
            and scope == "af"
            and r["title"] in ("Rung nhĩ", "Cuồng nhĩ")
        ):
            keys = ["assertion_status"]
        elif r["kind"] == "encounter_demographics" and scope == "age":
            keys = ["age_at_encounter_years"]
        else:
            continue
        for k in keys:
            targets.append([r["id"], k])
    if not targets:
        raise ValueError("Choose stroke, af or age on a source visit")
    rid = uid()
    run(
        c,
        "insert into review.rounds(id,pid,eid,scope,third_reader) values(:r,:p,:e,cast(:s as jsonb),:d)",
        r=rid,
        p=p,
        e=e["id"],
        s=js(targets),
        d=doctors[2],
    )
    for d in doctors[:2]:
        run(
            c,
            "insert into review.assignments(id,pid,doctor,mode,round_id) values(:i,:p,:d,'blind',:r)",
            i=uid(),
            p=p,
            d=d,
            r=rid,
        )
    print("Independent review assigned")


def snapshot(c, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        raise ValueError("Invalid snapshot name")
    path = Path("/private") / name
    path.mkdir(mode=0o700)
    run(c, "set transaction isolation level repeatable read,read only")
    meta = {
        "at": str(val(c, "select transaction_timestamp()")),
        "dictionary": VERSION,
        "runs": many(
            c,
            "select id,metadata->>'source_fingerprint' as fingerprint from extraction.runs",
        ),
        "files": {},
    }

    def dump(file, rows):
        target = path / (file + ".jsonl.gz")
        n = 0
        with gzip.open(target, "xt") as f:
            for row in rows:
                f.write(js(row) + "\n")
                n += 1
        meta["files"][file] = {
            "rows": n,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }

    def fetch(sql):
        for r in (
            c.execution_options(stream_results=True).exec_driver_sql(sql).mappings()
        ):
            yield dict(r)

    dump(
        "pipeline_inputs",
        fetch("select * from extraction.review_inputs order by run_id,eid"),
    )
    dump(
        "patients",
        fetch(
            "select id,pending from clinical.patients p where exists(select from clinical.active_visits where pid=p.id) order by id"
        ),
    )
    dump(
        "encounters",
        fetch(
            "select id,pid,batches,latest_run,total,done,unclear,na from clinical.active_visits order by id"
        ),
    )
    dump(
        "coverage",
        fetch(
            "select * from clinical.block_coverage where eid in (select id from clinical.active_visits) order by eid,block"
        ),
    )
    pending = {
        (rid, k)
        for row in fetch("select scope from review.rounds where state!='closed'")
        for rid, k in row["scope"]
    }
    blocked = {
        row["eid"]
        for row in fetch("select distinct eid from source.source_records where blocked")
    }

    def export():
        for r in fetch("""select r.id,r.pid,r.eid,r.kind,r.fields,r.manual,
          (select jsonb_object_agg(v.field_key,jsonb_build_object('state',state,'decision_id',v.decision_id,
          'basis',d.origin,'reviewed_at',d.reviewed_at,'dictionary',d.form_version,
          'accepted',case when state in ('confirmed','corrected','added','adjudicated') then v.value end))
          from review.current_values v join review.decisions d on d.id=v.decision_id where v.rid=r.id) as reviews
          from clinical.records r where not r.void order by r.id"""):
            out = {}
            states = r.pop("reviews") or {}
            for k, f in r.pop("fields").items():
                info = FORMS[r["kind"]]["fields"][k]
                decision = states.get(k, {"state": "open"})
                if r["eid"] in blocked:
                    out[k] = {"state": "withheld"}
                    continue
                if (r["id"], k) in pending:
                    decision = {"state": "pending_review"}
                # Free text stays local even when verified. Export only structured codes
                # and categorical constants from the dictionary.
                is_code = k in (
                    "code",
                    "ethnicity_code",
                    "residence_province_code",
                    "occupation_code",
                ) and all(
                    v is None or re.fullmatch(r"[A-Za-z0-9.-]{1,9}", str(v))
                    for v in [f.get("v"), decision.get("accepted")]
                )
                if info["type"] == "text" and not f.get("fixed") and not is_code:
                    decision.pop("accepted", None)
                    out[k] = {**decision, "omitted": True}
                else:
                    out[k] = {
                        **decision,
                        "origin": f.get("src"),
                        "suggested": f.get("v"),
                        "rule": f.get("base"),
                    }
            yield {**r, "fields": out}

    dump("records", export())
    meta["pending_fields"] = len(pending)
    meta["blocked_encounters"] = len(blocked)
    (path / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    for f in path.iterdir():
        f.chmod(0o400)
    path.chmod(0o500)
    print(meta["files"])


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "init":
        init()
    elif cmd in ("check", "import"):
        ingest(cmd == "check")
    else:
        with engine.begin() as c:
            if cmd == "doctor":
                account(c, args[0], getpass.getpass("New password: "), args[1], True)
            elif cmd == "disable":
                run(
                    c,
                    "update review.users set active=false where username=:u",
                    u=args[0],
                )
                run(
                    c,
                    "delete from review.sessions where doctor in (select id from review.users where username=:u)",
                    u=args[0],
                )
            elif cmd == "independent":
                independent(c, *args)
            elif cmd == "raw-only":
                raw_only(c)
            elif cmd == "export":
                snapshot(c, *args)
            elif cmd == "stats":
                for t in [
                    "clinical.patients",
                    "clinical.encounters",
                    "source.files",
                    "source.source_records",
                    "clinical.records",
                    "extraction.proposal_evidence",
                    "review.decisions",
                ]:
                    print(t, val(c, "select count(*) from " + t))
            else:
                raise ValueError("Unknown command")
