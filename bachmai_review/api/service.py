"""Review state transitions. All writes take the patient lock first."""

from db import js, many, one, run, uid, val
from dictionary import FORMS, VERSION, valid_date, validate
from domain import CLOSED, records, refresh, safe
from fastapi import HTTPException


def require(ok, msg="Không có quyền truy cập hồ sơ", code=403):
    if not ok:
        raise HTTPException(status_code=code, detail=msg)


def log(c, u, event, target):
    run(
        c,
        "insert into review.audit_events(doctor,event,target) values(:u,:ev,:t)",
        u=u,
        ev=event,
        t=target,
    )


def assignment(c, u, aid, lock=False):
    if lock:
        run(
            c,
            "select id from clinical.patients where id=(select pid from review.assignments where id=:a and doctor=:u) for update",
            a=aid,
            u=u,
        )
    row = one(
        c,
        """select a.*,p.code,p.pending,case when a.round_id is null then p.version else a.reader_version end as version,b.scope,b.eid,b.third_reader from review.assignments a
        join clinical.patients p on p.id=a.pid left join review.rounds b on b.id=a.round_id
        where a.id=:a and a.doctor=:u and a.state='open'
        and (a.round_id is not null or not exists(select from review.rounds where pid=a.pid and state!='closed'))""",
        a=aid,
        u=u,
    )
    require(row)
    return dict(row)


def bump(c, a):
    return val(
        c,
        "update clinical.patients set version=version+1 where id=:p returning version",
        p=a["pid"],
    )


def check_version(a, v):
    require(
        v is not None and str(a["version"]) == v.strip('"'),
        "Hồ sơ đã thay đổi. Tải lại và đối chiếu với bản nháp.",
        412,
    )


def check_target(c, a, rid, k):
    r = one(
        c,
        "select * from clinical.records where id=:r and pid=:p and not void and not exists(select 1 from source.source_records s where s.eid=clinical.records.eid and s.blocked)",
        r=rid,
        p=a["pid"],
    )
    require(r and (not a["round_id"] or [rid, k] in a["scope"]))
    require(
        k in FORMS[r["kind"]]["fields"] and not r["fields"].get(k, {}).get("fixed"),
        "Trường không thể sửa",
        422,
    )
    return dict(r)


def claim(c, u, p):
    require(
        one(
            c,
            "select id from clinical.patients where id=:p and (exists(select from clinical.active_visits where pid=:p) or not exists(select from clinical.encounters where pid=:p)) for update",
            p=p,
        ),
        "Không tìm thấy bệnh nhân",
        404,
    )
    active = one(
        c,
        "select * from review.assignments where pid=:p and state='open' and doctor=:u",
        p=p,
        u=u,
    )
    if active:
        return active["id"]
    require(
        not val(c, "select 1 from review.rounds where pid=:p and state!='closed'", p=p)
    )
    require(
        not val(
            c, "select 1 from review.assignments where pid=:p and state='open'", p=p
        ),
        "Đang có bác sĩ khác xử lý",
        409,
    )
    aid = uid()
    run(
        c,
        "insert into review.assignments(id,pid,doctor) values(:a,:p,:u)",
        a=aid,
        p=p,
        u=u,
    )
    log(c, u, "claim", aid)
    return aid


def current_records(c, a, e):
    if not a["round_id"]:
        return records(c, e)
    items = {}
    for rid, k in a["scope"]:
        r = check_target(c, a, rid, k)
        if rid not in items:
            items[rid] = dict(
                id=rid, kind=r["kind"], eid=e, title=r["title"], fields={}
            )
        own = one(
            c,
            "select id,value,action from review.decisions where aid=:a and rid=:r and field_key=:k order by id desc limit 1",
            a=a["id"],
            r=rid,
            k=k,
        )
        f = {
            "v": None,
            "src": "Đọc độc lập",
            "current": own["value"] if own else None,
            "state": own["action"] if own else "open",
        }
        if a["mode"] == "adjudicate":
            f["readings"] = many(
                c,
                """select distinct on(d.aid) d.value,d.action,d.reason,d.origin from review.decisions d
               join review.assignments x on x.id=d.aid where x.round_id=:b and x.mode='blind'
               and d.rid=:r and d.field_key=:k order by d.aid,d.id desc""",
                b=a["round_id"],
                r=rid,
                k=k,
            )
        items[rid]["fields"][k] = f
    return list(items.values())


def chart(c, a, e):
    p = a["pid"]
    blind = bool(a["round_id"])
    if blind:
        e = a["eid"]
    visits = many(
        c,
        (
            "select id,code from clinical.active_visits where pid=:p order by id"
            if blind
            else "select id,code,age,sex,batches,admitted,kind,department,done,total from clinical.active_visits where pid=:p order by admitted nulls last,id"
        ),
        p=p,
    )
    e = e or visits[-1]["id"]
    require(any(x["id"] == e for x in visits))
    sources = many(
        c,
        """select s.id,s.eid,batch,left(file_id,8) as file_code,pos,blocked from source.source_records s
      join clinical.encounters e on s.eid=e.id where e.pid=:p and (s.eid=:e or :blind)
      order by (s.eid=:e) desc,batch,file_id,pos""",
        p=p,
        e=e,
        blind=blind,
    )
    require(not any(x["blocked"] for x in sources), "Nguồn đang chờ xử lý bảo mật", 403)
    rows = current_records(c, a, e)
    episodes = []
    ev = []
    links = []
    inputs = None
    if not blind:
        # Some LLM claims support a derived relation without directly setting its value.
        inputs = one(
            c,
            "select llm_fields,reasons from extraction.review_inputs i join clinical.encounters x on i.eid=x.id and i.run_id=x.latest_run where x.id=:e",
            e=e,
        )
        if inputs and set(inputs["llm_fields"]) & {
            "explicit_recurrent",
            "explicit_first",
        }:
            for row in rows:
                if row["kind"] == "stroke_assessments":
                    row["fields"]["relationship_to_previous_episode"]["src"] = (
                        "Tổng hợp · LLM"
                    )
        ev = many(
            c,
            """select l.variable,l.method,l.assertion,v.id,v.field,v.section,v.quote,v.source_ids
          from extraction.proposal_evidence l join extraction.evidence v on v.id=l.evidence_id
          join clinical.encounters x on x.id=l.eid and x.latest_run=l.run_id where x.id=:e
          order by v.field,l.variable,v.id""",
            e=e,
        )
        for other in many(
            c,
            """select r.id,r.kind,r.eid,r.title,symptom_onset_time,stroke_subtype,l.stroke_episode_id,l.event_phase
          from clinical.records r left join clinical.stroke_episodes s on r.id=s.record_id
          left join clinical.encounter_episodes l on r.id=l.record_id where r.pid=:p and not r.void
          and r.kind in ('stroke_episodes','encounter_episodes') order by symptom_onset_time nulls last,r.id""",
            p=p,
        ):
            (episodes if other["kind"] == "stroke_episodes" else links).append(other)
    drafts = many(
        c, "select rid,field_key,body from review.drafts where aid=:a", a=a["id"]
    )
    log(c, a["doctor"], "chart", e)
    return dict(
        patient=a["code"],
        pending=a["pending"],
        pipeline_reasons=inputs["reasons"] if inputs else [],
        pid=p,
        eid=e,
        mode=a["mode"],
        version=a["version"],
        visits=visits,
        rows=rows,
        sources=sources,
        evidence=ev,
        drafts=drafts,
        episodes=episodes,
        links=links,
        coverage=[]
        if blind
        else many(
            c,
            "select block,capture_status from clinical.block_coverage where eid=:e",
            e=e,
        ),
    )


def validate_values(c, p, rid, kind, values):
    result = {}
    for k, v in values.items():
        require(k in FORMS[kind]["fields"], "Trường không hợp lệ", 422)
        try:
            v = validate(kind, k, v)
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(
                422, "Giá trị không hợp lệ · " + FORMS[kind]["fields"][k]["name"]
            )
        if isinstance(v, str):
            require(safe(v) == v, "Ẩn thông tin nhận dạng trước khi lưu", 422)
        if FORMS[kind]["fields"][k]["type"] == "episode":
            require(
                v != rid
                and one(
                    c,
                    "select id from clinical.records where id=:v and pid=:p and kind='stroke_episodes' and not void",
                    p=p,
                    v=v,
                ),
                "Liên kết biến cố không hợp lệ",
                422,
            )
            if k == "previous_stroke_episode_id":
                require(
                    not val(
                        c,
                        """with recursive chain as (select record_id,previous_stroke_episode_id from clinical.stroke_episodes where record_id=:v
                    union select s.record_id,s.previous_stroke_episode_id from clinical.stroke_episodes s
                    join chain t on t.previous_stroke_episode_id=s.record_id) select 1 from chain where record_id=:rid""",
                        v=v,
                        rid=rid,
                    ),
                    "Liên kết tạo vòng lặp",
                    422,
                )
        result[k] = v
    return result


def check_consistency(c, r, key, value):
    kind = r["kind"]
    values = {
        k: f["current"]
        for x in records(c, r["eid"])
        if x["id"] == r["id"]
        for k, f in x["fields"].items()
    }
    values[key] = value
    if kind in ("stroke_assessments", "stroke_episodes") and key in (
        "prior_stroke_status",
        "previous_stroke_episode_id",
        "relationship_to_previous_episode",
    ):
        if values.get("relationship_to_previous_episode") == "Tiên phát có căn cứ":
            require(
                not values.get("previous_stroke_episode_id")
                and values.get("prior_stroke_status") != "Có",
                "Tiên phát mâu thuẫn với tiền sử. Kiểm tra hoặc mở lại trường liên quan.",
                422,
            )
    if kind == "encounter_episodes" and key == "stroke_episode_id" and value:
        require(
            not val(
                c,
                """select 1 from clinical.encounter_episodes l join clinical.records r on l.record_id=r.id
         where not r.void and r.id!=:i and r.eid=:e and l.stroke_episode_id=:v""",
                i=r["id"],
                e=r["eid"],
                v=value,
            ),
            "Đã liên kết biến cố này",
            409,
        )
    if kind == "neurological_assessments" and values.get("total_score") is not None:
        low, high = {
            "GCS": (3, 15),
            "NIHSS": (0, 42),
            "mRS": (0, 6),
            "Barthel": (0, 100),
        }.get(values.get("instrument"), (0, 100))
        require(low <= values["total_score"] <= high, "Điểm ngoài khoảng cho phép", 422)
    for lo, hi in [
        ("admit_time", "discharge_time"),
        ("period_start_time", "period_end_time"),
        ("start_time", "end_time"),
        ("onset_lower", "onset_upper"),
    ]:
        x = values.get(lo)
        y = values.get(hi)
        if key in (lo, hi) and x and y and len(x) == len(y):
            require(
                x.replace("T", " ") <= y.replace("T", " "),
                "Mốc kết thúc sớm hơn mốc bắt đầu",
                422,
            )


def apply_value(c, r, k, v, state, did):
    kind = r["kind"]
    rid = r["id"]
    assert kind in FORMS and k in FORMS[kind]["fields"]
    if state in CLOSED:
        run(
            c,
            "update review.flags set closed=now() where rid=:i and field_key=:k and closed is null",
            i=rid,
            k=k,
        )
    else:
        v = None
    run(
        c,
        """insert into review.current_values values(:i,:k,:d,:s,cast(:v as jsonb))
        on conflict(rid,field_key) do update set value=excluded.value,state=excluded.state,decision_id=excluded.decision_id""",
        i=rid,
        k=k,
        d=did,
        s=state,
        v=js(v),
    )
    run(
        c,
        f"""insert into clinical.{kind}(record_id,{k}) values(:i,:v)
        on conflict(record_id) do update set {k}=excluded.{k}""",
        i=rid,
        v=v,
    )


def save_decision(c, a, data, manual=False):
    rid = data["rid"]
    k = data["field_key"]
    r = check_target(c, a, rid, k)
    act = data["action"]
    f = r["fields"].get(k)
    if f is None:
        require(not a["round_id"] or a["mode"] in ["blind", "adjudicate"])
        f = {"src": "Bổ sung", "v": None}
        if not a["round_id"]:
            run(
                c,
                "update clinical.records set fields=fields || cast(:v as jsonb) where id=:r",
                r=rid,
                v=js({k: f}),
            )
    origin = data.get("origin", "")
    reason = data.get("reason", "").strip()
    require(origin and (act == "confirmed" or reason), "Chọn căn cứ và ghi lý do", 422)
    require(
        safe(reason) == reason and len(reason) <= 1200, "Kiểm tra nội dung lý do", 422
    )
    if a["round_id"]:
        require(
            act in ("corrected", "unresolved", "na"), "Chỉ nhận kết luận độc lập", 422
        )
    value = None
    if act == "confirmed":
        require(
            not f.get("flags")
            or not any(x[0] == "conflict" for x in f["flags"])
            or reason,
            "Cần ghi lý do khi xác nhận giá trị mâu thuẫn",
            422,
        )
        value = f.get("v")
        require(
            value not in (None, "", "Chưa rõ", "Mâu thuẫn"),
            "Cần nhập nhận định hoặc chọn vẫn chưa rõ",
            422,
        )
    elif act in ("added", "corrected"):
        value = data.get("value")
    elif act not in ("his", "consult", "na", "unresolved", "reopen"):
        raise HTTPException(422, "Thao tác không hợp lệ")
    if act in ("confirmed", "added", "corrected"):
        value = validate_values(c, r["pid"], rid, r["kind"], {k: value})[k]
        require(
            value not in ("Chưa rõ", "Mâu thuẫn", "Không áp dụng"),
            "Chọn trạng thái chưa rõ hoặc không áp dụng",
            422,
        )
        if not a["round_id"]:
            check_consistency(c, r, k, value)
    prev = (
        one(
            c,
            "select decision_id,value from review.current_values where rid=:i and field_key=:k",
            i=rid,
            k=k,
        )
        if not a["round_id"]
        else None
    )
    if not a["round_id"] and prev and act == "confirmed" and prev["value"] != value:
        require(reason, "Ghi lý do đổi nhận định trước đó", 422)
    details = data.get("details") or {}
    require(
        len(js(details)) <= 1800 and set(details) <= {"event", "checked", "document"},
        "Kiểm tra thông tin căn cứ",
        422,
    )
    if origin == "HIS":
        require(
            len(details.get("checked", "")) == 10
            and details.get("document")
            and valid_date(details.get("checked", ""))
            and details.get("event"),
            "Cần loại tài liệu, mốc thông tin và ngày tra HIS",
            422,
        )
    require(safe(js(details)) == js(details), "Ghi chú có thể chứa định danh", 422)
    source = data.get("source_id")
    ev = data.get("evidence_id")
    if source:
        require(
            val(
                c,
                "select 1 from source.source_records s join clinical.encounters e on e.id=s.eid where s.id=:s and not blocked and e.pid=:p",
                s=source,
                p=a["pid"],
            )
        )
    if ev:
        require(
            not a["round_id"]
            and source
            and val(
                c,
                "select 1 from extraction.evidence where id=:i and eid=:e and :s=any(source_ids)",
                i=ev,
                e=r["eid"],
                s=source,
            )
        )
    if origin in ("JSON", "Mã bệnh"):
        require(source, "Chọn bản nguồn đối chiếu", 422)
    did = val(
        c,
        """insert into review.decisions(aid,doctor,rid,field_key,action,previous,value,reason,origin,details,version,run_id,form_version,supersedes)
      values(:a,:u,:i,:k,:act,cast(:prev as jsonb),cast(:v as jsonb),:why,:o,cast(:dt as jsonb),:version,
      (select latest_run from clinical.encounters where id=:e),:form,:prev_id) returning id""",
        a=a["id"],
        u=a["doctor"],
        i=rid,
        k=k,
        act=act,
        prev=js(prev["value"] if prev else None if a["round_id"] else f.get("v")),
        v=js(value),
        why=reason,
        o=origin,
        dt=js(details),
        version=a["version"],
        form=VERSION,
        e=r["eid"],
        prev_id=prev["decision_id"] if prev else None,
    )
    if source or ev:
        run(
            c,
            "insert into review.decision_evidence values(:d,:s,:ev)",
            d=did,
            s=source,
            ev=ev,
        )
    if (
        act in ("confirmed", "added", "corrected")
        and not a["round_id"]
        and (source or ev)
    ):
        if source and origin in ["JSON", "Mã bệnh"] and not manual:
            require(
                val(
                    c,
                    "select 1 from source.source_records where id=:s and eid=:e",
                    s=source,
                    e=r["eid"],
                ),
                "Chọn nguồn của đúng lượt",
                422,
            )
    if not a["round_id"]:
        apply_value(c, r, k, value, act if act != "reopen" else "open", did)
        invalidate_prior(c, r, k, value)
        if not manual:
            refresh(c, r["eid"])
    run(
        c,
        "delete from review.drafts where aid=:a and rid=:r and field_key=:k",
        a=a["id"],
        r=rid,
        k=k,
    )
    log(c, a["doctor"], act, rid)
    return did


def research_code(data, prefix):
    import re

    code = data.strip().upper() or prefix + uid().replace("-", "")[:10].upper()
    require(
        re.fullmatch(prefix + r"[A-Z0-9]{6,16}", code) and safe(code) == code,
        "Chỉ dùng mã giả danh " + prefix + " và 6–16 ký tự chữ hoặc số.",
        422,
    )
    return code


def new_patient(c, u, d):
    p = uid()
    code = research_code(d.get("patient_code", ""), "NC-")
    require(
        val(
            c,
            "insert into clinical.patients(id,code,pending) values(:p,:code,:pending) on conflict do nothing returning id",
            p=p,
            code=code,
            pending=not d.get("patient_code"),
        ),
        "Trùng mã nghiên cứu. Hãy tìm bệnh nhân đã có.",
        409,
    )
    a = assignment(c, u, claim(c, u, p))
    return {**create_record(c, a, {**d, "kind": "encounter"}), "aid": a["id"], "pid": p}


def create_record(c, a, d):
    require(not a["round_id"])
    p = a["pid"]
    kind = d["kind"]
    values = d.get("values") or {}
    e = d.get("eid")
    if kind == "encounter":
        e = uid()
        code = research_code(d.get("code", ""), "LT-")
        require(
            val(
                c,
                "insert into clinical.encounters(id,pid,code) values(:e,:p,:t) on conflict do nothing returning id",
                e=e,
                p=p,
                t=code,
            ),
            "Trùng mã lượt",
            409,
        )
        run(
            c,
            "insert into clinical.block_coverage select :e,i,'unknown' from generate_series(1,17) i",
            e=e,
        )
        kinds = [k for k, v in FORMS.items() if not v["repeat"]]
        require(
            values.get("encounter_type") and values.get("admit_time"),
            "Cần loại lượt và thời gian vào viện",
            422,
        )
    else:
        require(
            one(
                c,
                "select id from clinical.active_visits where pid=:p and id=:e",
                p=p,
                e=e,
            )
        )
        require(
            kind in FORMS and FORMS[kind]["repeat"] and values,
            "Cần chọn loại bản ghi và nhập thông tin",
            422,
        )
        if kind == "encounter_episodes":
            require(values.get("stroke_episode_id"), "Thiếu biến cố", 422)
        kinds = [kind]
    require(
        set(values) <= set().union(*(FORMS[t]["fields"] for t in kinds)),
        "Tên trường không đúng",
        422,
    )
    for t in kinds:
        rid = uid()
        form = FORMS[t]
        fields = {
            k: {"v": None, "src": "Bổ sung"}
            for k, f in form["fields"].items()
            if f["core"] or k in values
        }
        run(
            c,
            """insert into clinical.records(id,pid,eid,kind,title,fields,seq,manual)
        values(:r,:p,:e,:t,:title,cast(:f as jsonb),(select coalesce(max(seq),0)+1 from clinical.records where eid=:e),true)""",
            r=rid,
            e=e,
            p=p,
            t=t,
            title=form["name"],
            f=js(fields),
        )
        for key in fields:
            if key in values:
                save_decision(
                    c,
                    a,
                    {
                        **d,
                        "action": "added",
                        "rid": rid,
                        "field_key": key,
                        "value": values[key],
                    },
                    True,
                )
        log(c, a["doctor"], "create", rid)
    refresh(c, e)
    return dict(eid=e, rid=rid, version=bump(c, a))


def invalidate_prior(c, r, key, v):
    if r["kind"] != "stroke_episodes" or key != "symptom_onset_time" or not v:
        return
    affected = many(
        c,
        """select x.id,x.eid,x.kind,coalesce(s.symptom_onset_time,y.symptom_onset_time,e.admitted) as onset
       from clinical.records x join review.current_values f on f.rid=x.id
       join clinical.encounters e on x.eid=e.id
       left join clinical.stroke_assessments s on x.id=s.record_id left join clinical.stroke_episodes y on x.id=y.record_id
       where x.pid=:p and x.id!=:i and not x.void and f.field_key='relationship_to_previous_episode'
       and f.value=to_jsonb('Tiên phát có căn cứ'::text) and f.state in ('added','confirmed','corrected','adjudicated')""",
        p=r["pid"],
        i=r["id"],
    )
    for row in affected:
        if row["onset"] and row["onset"][: len(v)] > v:
            k = "relationship_to_previous_episode"
            run(
                c,
                "update review.current_values set state='changed' where rid=:i and field_key=:k",
                i=row["id"],
                k=k,
            )
            assert row["kind"] in FORMS
            run(
                c,
                f"update clinical.{row['kind']} set relationship_to_previous_episode=null where record_id=:i",
                i=row["id"],
            )
            run(
                c,
                "insert into review.flags(id,rid,field_key,reason) values(:id,:r,:k,'Bổ sung mốc biến cố trước')",
                id=uid(),
                r=row["id"],
                k=k,
            )
            refresh(c, row["eid"])


def void_record(c, a, d):
    require(not a["round_id"])
    r = one(
        c,
        "select * from clinical.records where id=:i and pid=:p and manual and not void",
        i=d["rid"],
        p=a["pid"],
    )
    require(r and FORMS[r["kind"]]["repeat"], "Chỉ hủy bản ghi bổ sung lặp", 422)
    require(
        not val(
            c,
            """select 1 from review.current_values v join clinical.records r on r.id=v.rid
      where not r.void and field_key in ('stroke_episode_id','previous_stroke_episode_id') and value=to_jsonb(cast(:i as text))""",
            i=r["id"],
        ),
        "Hãy gỡ liên kết trước",
        409,
    )
    k = next(iter(r["fields"]))
    save_decision(
        c, a, {**d, "field_key": k, "action": "reopen", "origin": "Hủy bản ghi"}, True
    )
    if r["kind"] == "encounter_episodes":
        run(
            c,
            "update clinical.encounter_episodes set stroke_episode_id=null where record_id=:r",
            r=r["id"],
        )
    run(c, "update clinical.records set void=true where id=:i", i=r["id"])
    log(c, a["doctor"], "void", r["id"])
    refresh(c, r["eid"])
    return dict(version=bump(c, a))


def submit(c, a):
    aid = a["id"]
    rnd = a["round_id"]
    require(
        not val(c, "select 1 from review.drafts where aid=:a", a=aid),
        "Còn bản nháp. Hãy nộp hoặc xóa nháp.",
        409,
    )

    def readings(i):
        ans = many(
            c,
            "select distinct on(rid,field_key) * from review.decisions where aid=:i order by rid,field_key,id desc",
            i=i,
        )
        return {(d["rid"], d["field_key"]): d for d in ans}

    if rnd:
        require(
            not val(
                c,
                "select 1 from source.source_records s join clinical.encounters e on e.id=s.eid where e.pid=:p and blocked",
                p=a["pid"],
            ),
            "Nguồn đã bị khóa",
            403,
        )
        own = readings(aid)
        require(
            len(own) == len(a["scope"]), "Cần kết luận tất cả các trường được giao", 422
        )
    run(
        c,
        "update review.assignments set state='closed',closed_at=now() where id=:i",
        i=aid,
    )
    log(c, a["doctor"], "submit", aid)
    if not rnd:
        return {"state": "released"}
    if a["mode"] == "blind":
        other = val(
            c,
            "select id from review.assignments where round_id=:b and id!=:a and mode='blind' and state='closed'",
            b=rnd,
            a=aid,
        )
        if not other:
            return {"state": "submitted"}
        answers = readings(other)
        if any(
            (d["action"], d["value"]) != (answers[k]["action"], answers[k]["value"])
            for k, d in own.items()
        ):
            run(c, "update review.rounds set state='adjudicating' where id=:i", i=rnd)
            run(
                c,
                "insert into review.assignments(id,pid,doctor,mode,round_id) values(:i,:p,:u,'adjudicate',:b)",
                i=uid(),
                p=a["pid"],
                u=a["third_reader"],
                b=rnd,
            )
            return {"state": "submitted"}
    for (rid, k), d in own.items():
        r = check_target(c, a, rid, k)
        if k not in r["fields"]:
            run(
                c,
                "update clinical.records set fields=fields || cast(:v as jsonb) where id=:r",
                r=rid,
                v=js({k: {"src": "Đọc độc lập", "v": None}}),
            )
        apply_value(
            c,
            r,
            k,
            d["value"],
            "adjudicated" if d["action"] == "corrected" else d["action"],
            d["id"],
        )
    run(c, "update review.rounds set state='closed' where id=:i", i=rnd)
    refresh(c, a["eid"])
    bump(c, a)
    return {"state": "submitted"}


def withdraw_visit(c, a, eid, reason):
    require(not a["round_id"])
    reason = reason.strip()
    require(
        reason and len(reason) <= 1200 and safe(reason) == reason,
        "Cần lý do hủy đã ẩn định danh",
        422,
    )
    require(
        val(
            c,
            """select 1 from clinical.active_visits e where e.id=:e and pid=:p
        and e.latest_run is null and cardinality(e.batches)=0 and not exists(select from source.source_records where eid=:e)""",
            e=eid,
            p=a["pid"],
        ),
        "Chỉ có thể hủy lượt đã thêm tay",
        403,
    )
    require(
        not val(c, "select 1 from review.drafts where aid=:i", i=a["id"]),
        "Hãy xử lý các bản nháp trước khi hủy lượt",
        409,
    )
    require(
        not val(
            c,
            """select 1 from clinical.records ep join review.current_values v
      on v.value=to_jsonb(ep.id) and v.field_key in ('stroke_episode_id','previous_stroke_episode_id')
      join clinical.records child on v.rid=child.id
      where ep.eid=:e and ep.kind='stroke_episodes' and not ep.void and child.eid<>:e and not child.void""",
            e=eid,
        ),
        "Có biến cố đang được lượt khác tham chiếu",
        409,
    )
    run(
        c,
        "insert into review.withdrawals(eid,aid,reason) values(:e,:a,:r)",
        e=eid,
        a=a["id"],
        r=reason,
    )
    run(c, "update clinical.records set void=true where eid=:e", e=eid)
    new_id = val(
        c,
        "select id from clinical.active_visits where pid=:p order by admitted desc nulls last,id limit 1",
        p=a["pid"],
    )
    if not new_id:
        run(
            c,
            "update review.assignments set state='closed',closed_at=now() where id=:a",
            a=a["id"],
        )
    log(c, a["doctor"], "withdraw", eid)
    return dict(version=bump(c, a), eid=new_id)
