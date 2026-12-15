"""Session-protected internal HTTP endpoints. Credentials and chart data never enter request logs."""

import logging
import secrets
from typing import Literal

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from db import digest, engine, js, many, one, run, val
from dictionary import FORMS, GROUPS, RQ
from domain import safe
from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from service import (
    assignment,
    bump,
    chart,
    check_target,
    check_version,
    claim,
    create_record,
    log,
    new_patient,
    require,
    save_decision,
    submit,
    void_record,
    withdraw_visit,
)
from worklist import listing

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
router = APIRouter(prefix="/api/v1")
ph = PasswordHasher()
dummy = ph.hash(secrets.token_hex(20))
COOKIE = "__Host-bmr"


def connection():
    with engine.begin() as c:
        yield c


DB = Depends(connection, scope="function")


@app.middleware("http")
async def protect(req: Request, call_next):
    if req.method != "GET":
        if (
            req.headers.get("x-review") != "1"
            or req.headers.get("origin", "https://" + req.headers["host"])
            != "https://" + req.headers["host"]
        ):
            return JSONResponse({"detail": "Yêu cầu sai nguồn"}, 403)
    try:
        return await call_next(req)
    except Exception as exc:
        # Never echo SQL parameters, request bodies or document text.
        import traceback

        frames = traceback.extract_tb(exc.__traceback__)
        logging.error(
            "request failed %s %s",
            type(exc).__name__,
            [(f.name, f.lineno) for f in frames if "/app/" in f.filename],
        )
        return JSONResponse(
            {"detail": "Không hoàn tất thao tác. Vui lòng tải lại hồ sơ."}, 500
        )


@app.exception_handler(RequestValidationError)
async def invalid(req, exc):
    return JSONResponse({"detail": "Định dạng yêu cầu không hợp lệ"}, 422)


def user(req: Request, c=DB):
    u = one(
        c,
        "select u.id,u.display,u.username from review.sessions s join review.users u on s.doctor=u.id where s.hash=:h and u.active and s.expires>now()",
        h=digest(req.cookies.get(COOKIE, "")),
    )
    require(u, "Vui lòng đăng nhập lại", 401)
    return dict(u)


AUTH = Depends(user)


class Data(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Login(Data):
    username: str = Field(max_length=48)
    password: str = Field(max_length=256)


class Patient(Data):
    pid: str


class Basis(Data):
    origin: Literal[
        "JSON", "HIS", "Đánh giá lâm sàng", "Tài liệu đã xác minh", "Mã bệnh"
    ]
    reason: str = ""
    details: dict[str, str] = {}
    source_id: str | None = None
    evidence_id: str | None = None


class Decision(Basis):
    rid: str
    field_key: str
    action: str
    value: str | float | int | None = None


class Draft(Data):
    rid: str
    field_key: str
    body: dict | None = None


class Addition(Basis):
    kind: str
    eid: str = ""
    code: str = ""
    patient_code: str = ""
    values: dict[str, str | int | float]


class Cancel(Data):
    rid: str
    reason: str


@router.get("/health")
def health(c=DB):
    return {"ok": val(c, "select count(*)>=0 from review.users")}


@router.post("/login")
def login(data: Login, res: Response, c=DB):
    found = one(
        c,
        "select * from review.users where active and username=:login",
        login=data.username,
    )
    try:
        ok = ph.verify(found["secret"] if found else dummy, data.password)
    except VerificationError:
        ok = False
    require(ok and found, "Tài khoản hoặc mật khẩu không đúng", 401)
    token = secrets.token_urlsafe(36)
    run(c, "delete from review.sessions where expires<=now()")
    run(
        c,
        "insert into review.sessions values(:h,:u,now()+interval '8 hours')",
        h=digest(token),
        u=found["id"],
    )
    res.set_cookie(
        COOKIE, token, max_age=28800, secure=True, httponly=True, samesite="strict"
    )
    log(c, found["id"], "login", None)
    return {"ok": True}


@router.post("/logout")
def logout(req: Request, res: Response, c=DB):
    run(
        c,
        "delete from review.sessions where hash=:h",
        h=digest(req.cookies.get(COOKIE, "")),
    )
    res.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
    return {"ok": True}


@router.get("/me")
def me(u=AUTH, c=DB):
    return {
        **u,
        "forms": FORMS,
        "groups": GROUPS,
        "rq": RQ,
        "doctors": many(
            c, "select id,display from review.users where active order by display"
        ),
    }


@router.get("/worklist")
def worklist(
    tab: Literal["all", "mine", "consult", "done"] = "all",
    unit: Literal["patient", "encounter"] = "patient",
    q: str = Query("", max_length=64),
    batch: str = "",
    start: str = "",
    end: str = "",
    kind: str = "",
    group: str = "all",
    flag: str = "",
    status: str = "",
    owner: str = "",
    page: int = Query(1, ge=1, le=100000),
    size: int = Query(20, ge=1, le=100),
    u=AUTH,
    c=DB,
):
    log(c, u["id"], "worklist", None)
    return listing(
        c,
        u["id"],
        tab,
        unit,
        q,
        batch,
        start,
        end,
        kind,
        group,
        flag,
        status,
        owner,
        page,
        size,
    )


def write(req, c, u, data, fn, aid=None, version=True):
    key = req.headers.get("idempotency-key", "")
    require(8 <= len(key) <= 100 and key.isascii(), "Thiếu mã yêu cầu", 422)
    sig = digest([req.url.path, data, req.headers.get("if-match")])
    doctor = u["id"]
    run(c, "select pg_advisory_xact_lock(hashtextextended(:k,0))", k=key)
    prior = one(
        c,
        "select * from review.requests where doctor=:u and request_id=:k",
        u=doctor,
        k=key,
    )
    if prior:
        require(prior["signature"] == sig, "Mã yêu cầu đã dùng", 409)
        return prior["result"]
    a = None
    if aid:
        a = assignment(c, doctor, aid, True)
        if version:
            check_version(a, req.headers.get("if-match"))
    result = fn(a)
    run(
        c,
        "insert into review.requests values(:u,:k,:s,cast(:v as jsonb))",
        u=doctor,
        k=key,
        s=sig,
        v=js(result),
    )
    return result


@router.post("/assignments")
def take(req: Request, d: Patient, c=DB, u=AUTH):
    return write(req, c, u, d.model_dump(), lambda _: {"aid": claim(c, u["id"], d.pid)})


@router.post("/patients")
def add_patient(req: Request, d: Addition, c=DB, u=AUTH):
    return write(
        req, c, u, d.model_dump(), lambda _: new_patient(c, u["id"], d.model_dump())
    )


record = APIRouter(prefix="/assignments/{aid}")


@record.get("/chart")
def get_chart(aid: str, eid: str = "", c=DB, u=AUTH):
    return chart(c, assignment(c, u["id"], aid), eid)


def scoped_source(c, a, sid):
    s = one(
        c,
        """select s.body from source.source_records s join clinical.encounters e on s.eid=e.id
        where s.id=:i and e.pid=:p and not exists(select from source.source_records where eid=e.id and blocked)""",
        i=sid,
        p=a["pid"],
    )
    require(s)
    return s["body"]


@record.get("/sources/{sid}")
def get_source(aid: str, sid: str, c=DB, u=AUTH):
    body = scoped_source(c, assignment(c, u["id"], aid), sid)
    log(c, u["id"], "source", sid)
    return body


@record.post("/sources/{sid}/block")
def block(aid: str, sid: str, req: Request, c=DB, u=AUTH):
    def lock(a):
        scoped_source(c, a, sid)
        run(c, "update source.source_records set blocked=true where id=:s", s=sid)
        log(c, u["id"], "block", sid)
        return {"version": bump(c, a)}

    return write(req, c, u, {}, lock, aid)


@record.get("/history")
def history(aid: str, rid: str, field_key: str, c=DB, u=AUTH):
    a = assignment(c, u["id"], aid)
    require(not a["round_id"])
    check_target(c, a, rid, field_key)
    require(
        not val(
            c,
            "select 1 from source.source_records s join clinical.records r on s.eid=r.eid where r.id=:r and s.blocked",
            r=rid,
        )
    )
    log(c, u["id"], "history", rid)
    return many(
        c,
        """select d.id,d.action,d.previous,d.value,d.origin,d.details,d.reason,d.reviewed_at,x.display,
        de.source_id,de.evidence_id from review.decisions d join review.users x on x.id=d.doctor
        left join review.decision_evidence de on de.decision_id=d.id
        where d.rid=:r and d.field_key=:k order by d.id desc""",
        r=rid,
        k=field_key,
    )


@record.put("/draft")
def draft(aid: str, req: Request, d: Draft, c=DB, u=AUTH):
    def save(a):
        check_target(c, a, d.rid, d.field_key)
        p = dict(i=aid, r=d.rid, k=d.field_key)
        if d.body is None:
            run(
                c,
                "delete from review.drafts where aid=:i and rid=:r and field_key=:k",
                **p,
            )
        else:
            require(
                len(js(d.body)) <= 25000 and safe(js(d.body)) == js(d.body),
                "Kiểm tra bản nháp và định danh",
                422,
            )
            run(
                c,
                """insert into review.drafts(aid,rid,field_key,body) values(:i,:r,:k,cast(:v as jsonb))
              on conflict(aid,rid,field_key) do update set body=excluded.body,modified=now()""",
                v=js(d.body),
                **p,
            )
        return {"ok": True}

    return write(req, c, u, d.model_dump(), save, aid)


@record.post("/decisions")
def decide(aid: str, req: Request, d: Decision, c=DB, u=AUTH):
    def decide_one(a):
        if a["mode"] == "blind":
            require(d.origin == "JSON", "Đợt đọc chỉ dùng JSON", 422)
        did = save_decision(c, a, d.model_dump())
        if a["round_id"]:
            return dict(
                id=did,
                version=val(
                    c,
                    "update review.assignments set reader_version=reader_version+1 where id=:a returning reader_version",
                    a=aid,
                ),
            )
        return dict(id=did, version=bump(c, a))

    return write(req, c, u, d.model_dump(), decide_one, aid)


@record.post("/records")
def add(aid: str, req: Request, d: Addition, c=DB, u=AUTH):
    return write(
        req, c, u, d.model_dump(), lambda a: create_record(c, a, d.model_dump()), aid
    )


@record.post("/void")
def cancel(aid: str, req: Request, d: Cancel, c=DB, u=AUTH):
    return write(
        req, c, u, d.model_dump(), lambda a: void_record(c, a, d.model_dump()), aid
    )


@record.post("/withdraw")
def withdraw(aid: str, req: Request, d: Cancel, c=DB, u=AUTH):
    return write(
        req, c, u, d.model_dump(), lambda a: withdraw_visit(c, a, d.rid, d.reason), aid
    )


@record.post("/submit")
def finish(aid: str, req: Request, c=DB, u=AUTH):
    return write(req, c, u, {}, lambda a: submit(c, a), aid)


router.include_router(record)
app.include_router(router)
