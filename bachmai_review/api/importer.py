"""Read only deidentified sources. Validate first, then atomically import and reconcile."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from db import digest, engine, js, many, run, uid, val
from dictionary import FORMS
from domain import refresh, rollup, safe
from mapping import build, redact

ROOT = Path("/in")
P = ROOT / "enriched"


def table(p):
    with gzip.open(p, "rt") as f:
        return {r["encounter_id"]: r for r in csv.DictReader(f)}


def readjson(p):
    return json.loads(p.read_bytes())


def stream(p):
    with gzip.open(p, "rt") as f:
        for line in f:
            yield json.loads(line)


def rawfile(m):
    path = m["relative_path"]
    p = (ROOT / path).resolve()
    if (
        m["batch"] not in ("BN1", "BN2", "BN3", "BN4")
        or not p.is_relative_to(ROOT / m["batch"])
        or not p.parent.name.endswith("-deid")
    ):
        return None
    data = p.read_bytes()
    if digest(data) != m["sha256"]:
        return None
    obj = json.loads(data.decode("utf-8-sig"))
    return data, obj if isinstance(obj, list) else [obj]


def match(kind, code):
    return hashlib.sha256(
        f"bachmai-descriptive-v1:{kind}:{str(code).strip()}".encode()
    ).hexdigest()[:20]


def preflight():
    r = P / "restricted"
    source = readjson(P / "audit/source_manifest.json")
    m, b = [readjson(ROOT / n / "run_manifest.json") for n in ("enriched", "rules")]
    if (
        digest(source) != m["source_fingerprint"]
        or b["source_fingerprint"] != m["source_fingerprint"]
        or any(
            m["code_sha256"][k] != b["code_sha256"][k]
            for k in ["sources.py", "rules.py", "timeline.py"]
        )
    ):
        raise ValueError("Incompatible pipeline inputs")
    cl = table(r / "clean_encounters.csv.gz")
    base = table(ROOT / "rules/restricted/clean_encounters.csv.gz")
    link = {}
    with (r / "source_linkage.csv").open() as f:
        for row in csv.DictReader(f):
            key = (row["relative_path"], int(row["position"]))
            if key in link:
                raise ValueError("Duplicate source address")
            link[key] = row
    paths = {x["relative_path"] for x in source}
    if paths != {str(p.relative_to(ROOT)) for p in ROOT.glob("BN*/*-deid/*.json")}:
        raise ValueError("Source inventory changed. Regenerate the two reports.")
    data = defaultdict(list)
    files = {}
    bad = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for mfile, res in zip(source, pool.map(rawfile, source)):
            path = mfile["relative_path"]
            fid = uid(path, mfile["sha256"])
            if not res:
                bad.append(fid)
                continue
            files[fid] = (fid, mfile["batch"], mfile["sha256"], res[0])
            for i, raw in enumerate(res[1]):
                item = link.pop((path, i), {})
                eid = item.get("encounter_id")
                pid = item.get("patient_id")
                if (
                    not eid
                    or item.get("batch") != mfile["batch"]
                    or match("patient", raw.get("patientCode")) != pid
                    or match("encounter", raw.get("treatmentCode")) != eid
                    or item["raw_sha256"] != digest(raw)
                    or cl.get(eid, {}).get("patient_id") != pid
                    or base.get(eid, {}).get("patient_id") != pid
                ):
                    bad.append(fid)
                    continue
                data[eid].append(
                    (
                        item["batch"],
                        redact(raw),
                        fid,
                        i,
                        item["raw_sha256"],
                        uid(fid, i),
                        path,
                    )
                )
    if bad or link or set(data) != set(cl) or set(data) != set(base):
        with engine.begin() as c:
            for bid in set(bad or [uid()]):
                run(
                    c,
                    "insert into source.import_issues(id,reason) values(:i,'Integrity check failed') on conflict do nothing",
                    i=bid,
                )
        raise ValueError(
            f"Quarantine: {len(bad)} mismatches, {len(link)} unresolved. No clinical updates."
        )
    queue = set()
    with (r / "clinical_review_queue.csv").open() as f:
        for row in csv.DictReader(f):
            queue.add(row["encounter_id"])
    if queue != {k for k, v in cl.items() if v["review_reasons"]}:
        raise ValueError("Queue mismatch")
    stats = dict(
        files=len(files),
        objects=sum(map(len, data.values())),
        patients=len({r["patient_id"] for r in cl.values()}),
        encounters=len(data),
        multiple_versions=sum(len({x[4] for x in vs}) > 1 for vs in data.values()),
        queue=len(queue),
        llm=sum(bool(r["llm_fields_applied"]) for r in cl.values()),
    )
    print("Preflight", stats)
    fingerprint = digest(
        [
            m["source_fingerprint"],
            m["code_sha256"],
            digest((r / "clean_encounters.csv.gz").read_bytes()),
            digest((r / "evidence.jsonl.gz").read_bytes()),
        ]
    )
    return uid(fingerprint), m, data, files, cl, base, stats


def copy(c, target, cols, rows):
    if not rows:
        return
    with c.connection.driver_connection.cursor() as cur:
        with cur.copy(f"COPY {target} ({cols}) FROM STDIN") as cp:
            for row in rows:
                cp.write_row(row)


def insert_fields(c, rows, run_id, initial):
    recs = []
    proposals = []
    flags = []
    for r in rows:
        fields = js(r["fields"])
        recs.append(
            (r["id"], r["pid"], r["eid"], r["kind"], r["title"], fields, r["seq"])
        )
        proposals.append((run_id, r["id"], fields))
        for k, f in r["fields"].items():
            for _, why in f.get("flags", []):
                flags.append((uid(run_id, r["id"], k, why), r["id"], k, why, run_id))
    if initial:
        copy(c, "clinical.records", "id,pid,eid,kind,title,fields,seq", recs)
    else:
        for rid, pid, eid, kind, title, fields, seq in recs:
            run(
                c,
                """insert into clinical.records(id,pid,eid,kind,title,fields,seq)
                values(:i,:p,:e,:k,:t,cast(:f as jsonb),:s) on conflict(id) do update set fields=excluded.fields,title=excluded.title,void=false""",
                i=rid,
                p=pid,
                e=eid,
                k=kind,
                t=title,
                f=fields,
                s=seq,
            )
    copy(c, "extraction.proposals", "run_id,record_id,fields", proposals)
    copy(
        c, "review.flags", "id,rid,field_key,reason,run_id", list(dict.fromkeys(flags))
    )


def reopen(c, eid, rows, versions):
    old = many(
        c, "select id,fields from clinical.records where eid=:e and not manual", e=eid
    )
    fresh = {x["id"]: x["fields"] for x in rows}
    sources = many(c, "select body from source.source_records where eid=:e", e=eid)

    def distinct(objs, k):
        return {js(o[k]) for o in objs if k in o}

    for item in old:
        rid = item["id"]
        for key, f in item["fields"].items():
            if f.get("fixed"):
                continue
            updated = fresh.get(rid, {}).get(key, {})
            if not updated and rid in fresh and f.get("src") == "Bổ sung":
                fresh[rid][key] = f
                continue
            if updated != f or any(
                distinct([x["body"] for x in sources], k)
                != distinct([v[1] for v in versions], k)
                for k in f.get("paths", [])
            ):
                if val(
                    c,
                    "update review.current_values set state='changed' where rid=:rid and field_key=:k returning decision_id",
                    rid=rid,
                    k=key,
                ):
                    kind = val(
                        c, "select kind from clinical.records where id=:r", r=rid
                    )
                    assert kind in FORMS and key in FORMS[kind]["fields"]
                    run(
                        c,
                        f"update clinical.{kind} set {key}=null where record_id=:i",
                        i=rid,
                    )
        if rid not in fresh:
            run(
                c,
                "update clinical.records set void=true where id=:i and not exists(select 1 from review.current_values where rid=:i)",
                i=rid,
            )
    run(
        c,
        "update review.flags set closed=now() where closed is null and rid in(select id from clinical.records where eid=:e)",
        e=eid,
    )


def review_inputs(c, run_id, cl):
    def parse(v):
        return sorted({x.strip() for x in v.split(";") if x.strip()})

    copy(
        c,
        "extraction.review_inputs",
        "run_id,eid,reasons,llm_fields",
        [
            (run_id, e, parse(r["review_reasons"]), parse(r["llm_fields_applied"]))
            for e, r in cl.items()
        ],
    )
    print("Pipeline provenance recorded.")


def ingest(dry=False):
    run_id, manifest, data, files, cl, base, stats = preflight()
    if dry:
        return
    with engine.begin() as c:
        run(c, "select pg_advisory_xact_lock(650401)")
        if val(c, "select count(*) from extraction.runs where id=:r", r=run_id):
            if not val(
                c,
                "select 1 from extraction.review_inputs where run_id=:r limit 1",
                r=run_id,
            ):
                review_inputs(c, run_id, cl)
                return
            print("Unchanged release. No writes.")
            return
        if val(c, "select exists(select from review.rounds where state!='closed')"):
            raise ValueError("Complete active independent rounds before importing")
        run(c, "lock table clinical.patients in share row exclusive mode")
        run(
            c,
            "insert into extraction.runs values(:id,cast(:m as jsonb),now())",
            id=run_id,
            m=js(manifest),
        )
        existing = {
            r["id"]: r["source_hash"]
            for r in many(c, "select id,source_hash from clinical.encounters")
        }
        file_ids = {r["id"] for r in many(c, "select id from source.files")}
        objs = {r["id"] for r in many(c, "select id from source.source_records")}
        for batch in sorted({v[1] for v in files.values()}):
            run(
                c,
                "insert into source.batches(id,fingerprint,metadata) values(:i,:f,cast(:m as jsonb))",
                i=run_id + batch,
                f=manifest["source_fingerprint"],
                m=js(
                    {
                        "batch": batch,
                        "ever_stroke_source": batch in ["BN1", "BN2", "BN3"],
                        "selection": "unknown",
                        "date_shift": "unknown",
                        "counts": stats,
                    }
                ),
            )
        copy(
            c,
            "source.files",
            "id,batch,sha,payload",
            [x for k, x in files.items() if k not in file_ids],
        )
        patients = {r["patient_id"] for r in cl.values()} - {
            r["id"] for r in many(c, "select id from clinical.patients")
        }
        old_pids = {r["id"] for r in many(c, "select id from clinical.patients")}
        copy(
            c,
            "clinical.patients",
            "id,code",
            [(p, "NC-" + p[:10].upper()) for p in patients],
        )
        changed = set()
        cols = "admitted,age,sex,kind,department,stats,groups,total,priority,reason,flags,done,unclear,na"
        eids = list(cl)
        for j in range(0, len(eids), 300):
            records = []
            encs = []
            objects = []
            coverage = []
            for e in eids[j : j + 300]:
                r = cl[e]
                pid = r["patient_id"]
                vs = data[e]
                h = digest([r, base[e], sorted(v[5] for v in vs)])
                if h == existing.get(e):
                    continue
                changed.add(e)
                rows = build(r, base[e], [(v[0], v[1]) for v in vs])
                summary = rollup(rows)
                for row in rows:
                    row.update(pid=pid, eid=e)
                batches = sorted({v[0] for v in vs})
                if e not in existing:
                    if pid in old_pids:
                        run(
                            c,
                            "update clinical.patients set version=version+1 where id=:p",
                            p=pid,
                        )
                    encs.append(
                        (
                            e,
                            pid,
                            "LT-" + e[:10].upper(),
                            batches,
                            h,
                            run_id,
                            *[summary[k] for k in cols.split(",")],
                        )
                    )
                    records.extend(rows)
                    groups = {FORMS[t["kind"]]["group"] for t in rows}
                    coverage.extend(
                        (e, g, "partial" if g in groups else "unknown")
                        for g in range(1, 18)
                    )
                else:
                    reopen(c, e, rows, vs)
                    insert_fields(c, rows, run_id, False)
                    run(
                        c,
                        "update clinical.encounters set source_hash=:h,latest_run=:r,batches=:b where id=:e",
                        h=h,
                        r=run_id,
                        b=batches,
                        e=e,
                    )
                    run(
                        c,
                        "update clinical.patients set version=version+1 where id=:p",
                        p=pid,
                    )
                    refresh(c, e)
                for batch, obj, fid, pos, sha, sid, _ in vs:
                    if sid not in objs:
                        objects.append((sid, e, batch, fid, pos, sha, js(obj)))
            copy(
                c,
                "clinical.encounters",
                "id,pid,code,batches,source_hash,latest_run," + cols,
                encs,
            )
            copy(
                c, "source.source_records", "id,eid,batch,file_id,pos,sha,body", objects
            )
            copy(c, "clinical.block_coverage", "eid,block,capture_status", coverage)
            insert_fields(c, records, run_id, True)
            if j % 1500 == 0:
                print("Encounters", min(len(cl), j + 300), "/", len(cl))
        review_inputs(c, run_id, cl)
        print("Loading evidence for", len(changed), "encounters")
        sources = {}
        for group in stream(P / "restricted/segments.jsonl.gz"):
            eid = group["encounter_id"]
            if eid not in changed:
                continue
            for s in group["segments"]:
                sources[(eid, s["evidence_id"])] = [
                    v[5] for v in data[eid] if v[6] in s["source_files"]
                ]
        ev = {}
        links = []
        for x in stream(P / "restricted/evidence.jsonl.gz"):
            e = x["encounter_id"]
            if e not in changed:
                continue
            sid = x["evidence_id"]
            key = uid(run_id, e, sid, x["quote"])
            if (e, sid) not in sources and not sid.startswith("code_"):
                raise ValueError("Missing evidence")
            ids = sources.get((e, sid), [v[5] for v in data[e]])
            ev[key] = (
                key,
                run_id,
                e,
                sid,
                x["field"],
                x["section"],
                safe(x["quote"]),
                ids,
            )
            links.append((run_id, e, x["variable"], key, x["method"], str(x["value"])))
        copy(
            c,
            "extraction.evidence",
            "id,run_id,eid,segment_id,field,section,quote,source_ids",
            ev.values(),
        )
        copy(
            c,
            "extraction.proposal_evidence",
            "run_id,eid,variable,evidence_id,method,assertion",
            links,
        )
        print("Evidence links", len(links))
        for t in (
            "clinical.encounters",
            "clinical.records",
            "extraction.proposal_evidence",
            "source.source_records",
        ):
            run(c, f"analyze {t}")
    print("Import committed.")


def raw_only(c, root=ROOT):
    """Append previously unseen encounters only. A changed existing encounter
    must pass the full evidence reconciliation before it can replace suggestions.
    """
    run(c, "select pg_advisory_xact_lock(650401)")
    run(c, "lock table clinical.patients in share row exclusive mode")
    files = {r["id"] for r in many(c, "select id from source.files")}
    known = {
        r["id"]: r["pid"] for r in many(c, "select id,pid from clinical.encounters")
    }
    added = defaultdict(list)
    paths = sorted(root.glob("BN[1-4]/*-deid/*.json"))
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid input")
        raw = path.read_bytes()
        sha = digest(raw)
        rel = str(path.relative_to(root))
        fid = uid(rel, sha)
        batch = rel.split("/")[0]
        if fid in files:
            continue
        obj = json.loads(raw.decode("utf-8-sig"))
        items = obj if isinstance(obj, list) else [obj]
        run(
            c,
            "insert into source.files values(:i,:b,:s,:payload)",
            i=fid,
            b=batch,
            s=sha,
            payload=raw,
        )
        for pos, body in enumerate(items):
            if not isinstance(body, dict) or not all(
                isinstance(body.get(k), str) and body[k].strip().isdigit()
                for k in ("patientCode", "treatmentCode")
            ):
                raise ValueError(
                    "Expected pseudonymous patient and treatment codes as strings"
                )
            pid = match("patient", body["patientCode"])
            eid = match("encounter", body["treatmentCode"])
            if eid in known or (added[eid] and added[eid][0][0] != pid):
                raise ValueError(
                    "Overlapping or conflicting encounter. Regenerate matching reports."
                )
            added[eid].append((pid, batch, fid, pos, redact(body), digest(body)))
    for eid, vs in added.items():
        pid = vs[0][0]
        if val(
            c, "select 1 from review.rounds where pid=:p and state!='closed'", p=pid
        ):
            raise ValueError("Finish independent review before updating a patient")
        run(
            c,
            """insert into clinical.patients(id,code) values(:p,:code)
        on conflict(id) do update set version=clinical.patients.version+1""",
            p=pid,
            code="NC-" + pid[:10].upper(),
        )
        run(
            c,
            "insert into clinical.encounters(id,pid,code,batches) values(:e,:p,:t,:b)",
            e=eid,
            p=pid,
            t="LT-" + eid[:10].upper(),
            b=sorted({v[1] for v in vs}),
        )
        copy(
            c,
            "source.source_records",
            "id,eid,batch,file_id,pos,sha,body",
            [
                (uid(fid, pos), eid, b, fid, pos, sha, js(obj))
                for _, b, fid, pos, obj, sha in vs
            ],
        )
        rows = build({"encounter_id": eid}, {}, [(v[1], v[4]) for v in vs])
        groups = {FORMS[r["kind"]]["group"] for r in rows}
        for r in rows:
            run(
                c,
                "insert into clinical.records(id,eid,pid,kind,title,seq,fields) values(:i,:e,:p,:k,:t,:n,cast(:v as jsonb))",
                i=r["id"],
                e=eid,
                p=pid,
                k=r["kind"],
                t=r["title"],
                n=r["seq"],
                v=js(r["fields"]),
            )
        copy(
            c,
            "clinical.block_coverage",
            "eid,block,capture_status",
            [(eid, g, "partial" if g in groups else "unknown") for g in range(1, 18)],
        )
        refresh(c, eid)
    print("Raw-only encounters", len(added))
    return len(added)
