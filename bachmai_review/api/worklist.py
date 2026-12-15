from db import many


def listing(
    c,
    doctor,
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
):
    params = dict(u=doctor, scope=group, limit=size, offset=(page - 1) * size)
    where = ["(b.id is null or a.doctor=:u)"]
    if tab == "mine":
        where.append("a.doctor=:u")
    if tab == "consult":
        where.append(
            "(a.mode='adjudicate' or (b.id is null and 'consult'=any(e.flags)))"
        )
    if tab == "done":
        where.append("b.id is null and e.total>0 and e.done=e.total")
    if q:
        where.append("(p.code ilike :q or e.code ilike :q)")
        params["q"] = "%" + q.replace("%", "").replace("_", "") + "%"
    if batch:
        where.append(":batch=any(e.batches)")
        params["batch"] = batch
    if start:
        where.append("left(e.admitted,10)>=:start")
        params["start"] = start
    if end:
        where.append("left(e.admitted,10)<=:end")
        params["end"] = end
    if kind:
        where.append("e.kind=:kind")
        params["kind"] = kind
    if owner:
        where.append("a.doctor=:owner")
        params["owner"] = owner
    if group != "all" or flag or status or start or end or kind:
        where.append("b.id is null")
    if group != "all":
        where.append("e.stats ? :scope")
    if flag:
        where.append("e.stats->:scope->'flags' ? :flag")
        params["flag"] = flag
    if status == "open":
        where.append("(e.stats->:scope->>'done')::int < (e.stats->:scope->>'n')::int")
    if status == "done":
        where.append(
            "(e.stats->:scope->>'done')::int = (e.stats->:scope->>'n')::int and (e.stats->:scope->>'n')::int>0"
        )
    if status == "free":
        where.append("a.id is null")
    sql = (
        """with matches as (
      select e.id, p.id pid,p.code patient_code,e.code,e.batches,a.id aid,a.mode,
        a.doctor=:u mine,case when b.id is null then usr.display else 'Đọc độc lập' end owner,
        case when b.id is null then e.kind end kind,
        case when b.id is null then e.admitted end admitted,
        case when b.id is null then e.age end age, case when b.id is null then e.sex end sex,
        case when b.id is null then e.stats->:scope end progress,
        case when b.id is null then (e.stats->:scope->>'priority')::int else 0 end rank
      from clinical.active_visits e join clinical.patients p on e.pid=p.id
      left join review.rounds b on b.pid=p.id and b.state!='closed'
      left join review.assignments a on a.pid=p.id and a.state='open' and
          ((b.id is null and a.mode='assisted') or (a.round_id=b.id and a.doctor=:u and b.eid=e.id))
      left join review.users usr on a.doctor=usr.id where """
        + " and ".join(where)
        + """
    ), numbered as (
      select *,row_number() over(partition by pid order by rank desc,admitted desc nulls last,id) as rn,
      count(*) over(partition by pid) as matched from matches
    ), selected as (
      select *,count(*) over() as count_all from numbered """
        + ("where rn=1" if unit == "patient" else "")
        + """
      order by rank desc,admitted desc nulls last,id limit :limit offset :offset
    )
    select s.*,(select count(*) from clinical.active_visits x where x.pid=s.pid) as visits
    from selected s order by rank desc,admitted desc nulls last,id"""
    )
    items = many(c, sql, **params)
    # Counters must not reveal unassigned or other readers' validation status.
    counts = dict(
        many(
            c,
            """select count(*) filter(where a.doctor=:u) mine,count(*) as all,
        count(*) filter(where a.mode='adjudicate' or (b.id is null and 'consult'=any(e.flags))) consult,
        count(*) filter(where b.id is null and e.total>0 and e.done=e.total) done
      from clinical.active_visits e left join review.rounds b on e.pid=b.pid and b.state!='closed'
      left join review.assignments a on a.pid=e.pid and a.state='open'
         and ((b.id is null and a.mode='assisted') or (a.round_id=b.id and a.doctor=:u and b.eid=e.id))
      where b.id is null or a.doctor=:u""",
            u=doctor,
        )[0]
    )
    return {
        "items": items,
        "total": items[0]["count_all"] if items else 0,
        "counts": counts,
    }
