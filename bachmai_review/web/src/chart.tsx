import { useState, useEffect, useRef } from "react";
import {
  Button,
  Select,
  Modal,
  Input,
  Spin,
  Segmented,
  Tooltip,
  message,
} from "antd";
import {
  ArrowLeft,
  Plus,
  ChevronDown,
  ChevronRight,
  ListChecks,
  CheckCircle2,
  AlertTriangle,
  CalendarDays,
  Waypoints,
  Save,
  Trash2,
} from "lucide-react";
import {
  User,
  Dict,
  Chart,
  Pick,
  Row,
  api,
  warn,
  date,
  show,
  labels,
  closed,
} from "./api";
import { Evidence } from "./evidence";
import { Basis, Value, Add } from "./forms";

const priority: Dict = {
  conflict: 5,
  changed: 4,
  consult: 4,
  his: 3,
  clarify: 2,
};
function rowsFor(c: Chart) {
  return c.rows.flatMap((r) =>
    Object.entries(r.fields)
      .filter(([, f]) => !f.fixed)
      .map(([k, f]) => ({ r, k, f })),
  );
}
function rank(x: Pick) {
  return Math.max(0, ...(x.f.flags || []).map(([tag]) => priority[tag] || 0));
}
const keyOf = (x: Pick) => x.r.id + "." + x.k;
const missing = { state: "open", src: "Bổ sung" };
type Props = {
  user: User;
  job: { aid: string; eid: string; group?: string; flag?: string };
  back: () => void;
};
export function PatientChart({ user, job, back }: Props) {
  const base = "assignments/" + job.aid;
  const [c, chart] = useState<Chart>(),
    [focus, select] = useState(""),
    [opened, expand] = useState<number[]>([]),
    [mode, filter] = useState("Tất cả"),
    [event, setEvent] = useState(""),
    [mobile, page] = useState("Biểu mẫu");
  const [draft, edit] = useState<Dict>({}),
    [saving, status] = useState(""),
    [locked, lock] = useState(false),
    [conflict, stale] = useState(false),
    [add, adding] = useState(""),
    [remove, deleting] = useState(""),
    [why, reason] = useState(""),
    [error, fail] = useState("");
  const rev = useRef(0),
    chain = useRef(Promise.resolve());
  const seq = useRef(0),
    pending = useRef(false),
    timer = useRef<number>(0),
    form = useRef<HTMLDivElement>(null);
  const blind = c?.mode !== "assisted";
  const group = (r: Row) => user.forms[r.kind].group;
  const all = c ? rowsFor(c) : [];
  const [rid, k] = focus.split(".");
  const row = c?.rows.find((r) => r.id === rid),
    pick = row ? { r: row, k, f: row.fields[k] || missing } : undefined;
  const spec = row ? user.forms[row.kind].fields[k] : undefined;
  function choose(d: Chart, x?: Pick, scroll = true) {
    select(x ? keyOf(x) : "");
    const own = d.drafts.find((t) => t.rid === x?.r.id && t.field_key === x?.k);
    edit(own?.body || {});
    status(own ? "Đã lưu nháp" : "");
    if (x) {
      expand((pr) => [...new Set([...pr, group(x.r)])]);
      if (scroll)
        setTimeout(
          () =>
            document
              .getElementById(keyOf(x))
              ?.scrollIntoView({ block: "nearest" }),
          80,
        );
    }
  }
  async function load(eid: string, keep = "", byRecord = "") {
    const n = ++seq.current;
    lock(true);
    fail("");
    try {
      const d = await api<Chart>(base + "/chart?eid=" + eid);
      if (seq.current !== n) return;
      chart(d);
      stale(false);
      const fields = rowsFor(d);
      const target = job.group;
      const preferred = fields.filter((x) => {
        if (closed(x.f.state)) return false;
        if (job.flag && !x.f.flags?.some((f) => f[0] === job.flag))
          return false;
        if (!target || target === "all") return true;
        return target.startsWith("rq")
          ? user.rq[group(x.r) - 1].includes(target.slice(-1))
          : String(group(x.r)) === target;
      });
      const x =
        fields.find((x) => keyOf(x) === keep || x.r.id === byRecord) ||
        fields.find((x) =>
          d.drafts.some((t) => x.r.id === t.rid && x.k === t.field_key),
        ) ||
        preferred.sort((a, b) => rank(b) - rank(a))[0] ||
        fields
          .filter((x) => !closed(x.f.state))
          .sort((a, b) => rank(b) - rank(a))[0] ||
        fields[0];
      if (c?.eid !== d.eid) {
        expand([]);
        filter("Tất cả");
        page("Biểu mẫu");
      }
      choose(d, x, !keep);
    } catch (e: any) {
      if (seq.current === n) {
        chart(undefined);
        fail(e.message);
      }
    } finally {
      if (seq.current === n) lock(false);
    }
  }
  useEffect(() => {
    load(job.eid);
    function guard(e: BeforeUnloadEvent) {
      if (pending.current) {
        e.preventDefault();
        e.returnValue = true;
      }
    }
    window.addEventListener("beforeunload", guard);
    return () => {
      clearTimeout(timer.current);
      seq.current++;
      window.removeEventListener("beforeunload", guard);
    };
  }, []);
  function safe() {
    return !pending.current && !locked;
  }
  function leave() {
    if (safe() || confirm("Còn thay đổi chưa lưu. Rời hồ sơ?")) back();
  }
  if (!c)
    return (
      <div className="empty">
        {error ? (
          <>
            <p className="error">{error}</p>
            <Button onClick={back}>Quay lại</Button>
          </>
        ) : (
          <Spin />
        )}
      </div>
    );
  const current = c;
  const visit = c.visits.find((x) => x.id === c.eid)!;
  const dirty = saving === "Đang lưu nháp…";
  const draftPath = base + "/draft";
  function change(d: Dict) {
    if (!pick || locked || conflict) return;
    const serial = ++rev.current;
    const v = { ...draft, ...d };
    edit(v);
    status("Đang lưu nháp…");
    pending.current = true;
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      chain.current = chain.current.then(async () => {
        try {
          await api(
            draftPath,
            { rid, field_key: k, body: v },
            current.version,
            "PUT",
          );
          if (rev.current !== serial) return;
          const i = current.drafts.findIndex(
            (t) => t.rid === rid && t.field_key === k,
          );
          const t = { rid, field_key: k, body: v };
          if (i === -1) current.drafts.push(t);
          else current.drafts[i] = t;
          pending.current = false;
          status("Đã lưu nháp");
        } catch (e: any) {
          if (rev.current !== serial) return;
          status("Chưa lưu");
          if (e.status === 412) stale(true);
          warn(e);
        }
      });
    }, 420);
  }
  async function drop() {
    clearTimeout(timer.current);
    lock(true);
    try {
      await api(
        draftPath,
        { rid, field_key: k, body: null },
        current.version,
        "PUT",
      );
      current.drafts = current.drafts.filter(
        (t) => t.rid !== rid || t.field_key !== k,
      );
      pending.current = false;
      edit({});
      status("");
    } catch (e: any) {
      warn(e);
    } finally {
      lock(false);
    }
  }
  async function decide() {
    if (!safe() || !pick) return;
    if (!draft.action || !draft.origin)
      return message.warning("Chọn nhận định và căn cứ");
    lock(true);
    try {
      await api(
        base + "/decisions",
        { ...draft, rid, field_key: k },
        current.version,
      );
      message.success(blind ? "Đã ghi nhận câu trả lời" : "Đã lưu quyết định");
      const next = all.find(
        (x) =>
          keyOf(x) !== focus &&
          group(x.r) === group(pick.r) &&
          !closed(x.f.state) &&
          (!x.f.flags?.length ? mode !== "Cần chú ý" : true),
      );
      await load(current.eid, next ? keyOf(next) : focus);
    } catch (e: any) {
      warn(e);
      if (e.status === 412) stale(true);
      lock(false);
    }
  }
  async function finish() {
    if (!safe()) return;
    lock(true);
    try {
      await api(base + "/submit", {}, current.version);
      message.success(blind ? "Đã nộp lượt đọc" : "Đã trả hồ sơ về danh sách");
      back();
    } catch (e: any) {
      warn(e);
      lock(false);
    }
  }
  async function cancel() {
    try {
      const full = remove === current.eid;
      const result = await api(
        base + (full ? "/withdraw" : "/void"),
        { rid: remove, reason: why },
        current.version,
      );
      deleting("");
      reason("");
      if (full && !result.eid) back();
      else await load(result.eid || current.eid);
    } catch (e: any) {
      warn(e);
    }
  }
  function switchTo(x: Pick) {
    if (!safe()) return message.info("Chờ lưu bản nháp trước khi đổi trường");
    choose(current, x, false);
  }
  const actions = blind
    ? ["corrected", "unresolved", "na"]
    : [
        "confirmed",
        pick?.f.v == null ? "added" : "corrected",
        "unresolved",
        "na",
        "his",
        "consult",
        ...(pick && pick.f.state !== "open" ? ["reopen"] : []),
      ];
  const actionNames: Dict = {
    confirmed: "Xác nhận gợi ý",
    corrected: blind ? "Nhập kết luận" : "Sửa",
    added: "Bổ sung",
    his: "Chờ đối chiếu HIS",
  };
  const tab = (x: Pick) =>
    mode === "Tất cả" ||
    (mode === "Cần chú ý" ? rank(x) > 0 : !closed(x.f.state)) ||
    keyOf(x) === focus;
  function renderRow(r: Row) {
    const info = user.forms[r.kind];
    const more = Object.keys(info.fields).filter((k) => !(k in r.fields));
    const options = Object.entries(r.fields)
      .filter(([, f]) => !f.fixed)
      .map(([k, f]) => ({ k, f, r }));
    if (r.id === rid && !(k in r.fields)) options.push({ k, f: missing, r });
    const visible = options.filter(tab);
    if (!visible.length && mode !== "Tất cả") return null;
    const unit = r.fields.unit?.current;
    return (
      <div className="record" key={r.id}>
        <div className="spread">
          <b>
            {r.title} {unit && " · " + unit}{" "}
            {r.fields.timepoint?.current && " · " + r.fields.timepoint.current}
          </b>
          <div className="flex">
            {!blind && more.length > 0 && (
              <Select<string | undefined>
                size="small"
                variant="borderless"
                style={{ width: 125 }}
                value={undefined}
                placeholder="+ Thêm trường"
                popupMatchSelectWidth={240}
                options={more.map((value) => ({
                  value,
                  label: info.fields[value].name,
                }))}
                onChange={(k) => k && switchTo({ k, r, f: missing })}
              />
            )}
            {r.manual && info.repeat && (
              <button
                className="icon"
                onClick={() => deleting(r.id)}
                title="Hủy bản ghi bổ sung"
              >
                <Trash2 size={14} />
              </button>
            )}
          </div>
        </div>
        {visible.map((x) => {
          const active = keyOf(x) === focus,
            fs = x.f.flags || [],
            f = x.f;
          const alert = [...fs].sort(
            ([a], [b]) => priority[b] - priority[a],
          )[0];
          return (
            <button
              id={keyOf(x)}
              onClick={() => switchTo(x)}
              key={x.k}
              className={
                "field " +
                (active ? "selected " : "") +
                (alert ? "hasFlag " : "")
              }
            >
              <span>
                {info.fields[x.k].name}
                <small>
                  {f.src}
                  {current.drafts.some(
                    (d) => d.rid === r.id && d.field_key === x.k,
                  )
                    ? " · Có nháp"
                    : ""}
                </small>
              </span>
              <b className="clamp">
                {f.current == null
                  ? "—"
                  : info.fields[x.k].type === "episode"
                    ? show(f.current).slice(0, 6)
                    : show(f.current)}
              </b>
              <span className={closed(f.state) ? "ok" : "subtle"}>
                {closed(f.state) && <CheckCircle2 size={13} />}{" "}
                {blind && f.state === "corrected" ? "Đã nhập" : labels[f.state]}
              </span>
              {alert && (
                <Tooltip title={fs.map(([, m]) => m).join(" · ")}>
                  <span className={"alert p" + rank(x)}>
                    <AlertTriangle size={13} /> {alert[1]}{" "}
                    {fs.length > 1 && " +" + (fs.length - 1)}
                  </span>
                </Tooltip>
              )}
            </button>
          );
        })}
      </div>
    );
  }
  const related = c.links
    .filter((x) => x.stroke_episode_id === event)
    .map((l) => l.eid);
  const episodes = c.episodes.filter((x) => x.symptom_onset_time),
    unknown = c.episodes.filter((x) => !x.symptom_onset_time);
  const chip = (x: Dict) => (
    <button
      key={x.id}
      className={x.id === event ? "active" : ""}
      onClick={() => {
        if (safe()) {
          setEvent(x.id === event ? "" : x.id);
          if (c.eid !== x.eid) load(x.eid, "", x.id);
          else {
            const p = all.find((t) => t.r.id === x.id);
            if (p) choose(c, p);
          }
        }
      }}
    >
      {x.symptom_onset_time || "Chưa rõ ngày"} ·{" "}
      {x.stroke_subtype || x.id.slice(0, 6)}
    </button>
  );
  return (
    <main className="chart">
      <div className="patient">
        <div className="spread wrap">
          <div className="flex wrap">
            <button onClick={leave} className="link">
              <ArrowLeft size={17} /> Danh sách
            </button>
            <b>{c.patient}</b>
            {c.pending && <small>Chờ đối soát mã</small>}
            <span>
              {blind
                ? c.mode === "blind"
                  ? "Đọc độc lập · chỉ JSON"
                  : "Hội ý"
                : [
                    visit.sex,
                    visit.age != null ? visit.age + " tuổi" : "",
                    visit.kind,
                    visit.department,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
            </span>
          </div>
          <div className="flex">
            <small>{saving}</small>
            {!blind && !c.sources.length && (
              <Button danger disabled={!safe()} onClick={() => deleting(c.eid)}>
                Hủy lượt
              </Button>
            )}
            {!blind && (
              <Button
                onClick={() => adding("encounter")}
                disabled={!safe()}
                icon={<Plus size={15} />}
              >
                Bổ sung
              </Button>
            )}
            <Button
              type="primary"
              disabled={!safe()}
              onClick={() =>
                Modal.confirm({
                  title: blind
                    ? "Nộp và khóa lượt đọc?"
                    : "Trả hồ sơ về danh sách?",
                  content: blind
                    ? "Câu trả lời đã nộp không thể sửa."
                    : "Trường chưa duyệt vẫn giữ nguyên trạng thái. Các bác sĩ khác có thể nhận tiếp.",
                  okText: blind ? "Nộp" : "Trả hồ sơ",
                  cancelText: "Ở lại",
                  onOk: finish,
                })
              }
            >
              {blind ? "Nộp lượt đọc" : "Trả hồ sơ"}
            </Button>
          </div>
        </div>
        <div className="track">
          <span>
            <CalendarDays size={15} /> Lượt khám
          </span>
          <div>
            {c.visits
              .filter((x) => !blind || x.id === c.eid)
              .map((x) => (
                <button
                  key={x.id}
                  className={
                    (x.id === c.eid ? "active " : "") +
                    (related.includes(x.id) ? "related" : "")
                  }
                  onClick={() => safe() && load(x.id)}
                >
                  {!blind && date(x.admitted) + " · "}
                  {x.code}
                </button>
              ))}
          </div>
        </div>
        {!blind && (
          <div className="track">
            <span>
              <Waypoints size={15} /> Biến cố
            </span>
            <div>
              {episodes.map(chip)}
              {unknown.length > 0 && <small>Chưa có mốc</small>}
              {unknown.map(chip)}
              {!c.episodes.length && <small>Chưa lập biến cố</small>}
              <button
                className="link"
                onClick={() => safe() && adding("stroke_episodes")}
              >
                + Thêm biến cố
              </button>
              {!!c.episodes.length && (
                <button
                  className="link"
                  onClick={() => safe() && adding("encounter_episodes")}
                >
                  + Liên kết
                </button>
              )}
            </div>
          </div>
        )}
      </div>
      <div className="mobile">
        <Segmented
          value={mobile}
          onChange={page}
          options={["Biểu mẫu", "Đối chiếu"]}
        />
      </div>
      <div
        className={
          "panes " +
          (mobile === "Biểu mẫu" ? "left" : "right") +
          (locked ? " loading" : "")
        }
      >
        <section className="pane">
          <div className="panehead">
            <div className="spread wrap">
              <h3>
                <ListChecks size={18} /> Thông tin cần duyệt
              </h3>
              <Segmented
                size="small"
                options={
                  blind
                    ? ["Tất cả", "Chưa duyệt"]
                    : ["Tất cả", "Cần chú ý", "Chưa duyệt"]
                }
                value={mode}
                onChange={filter}
              />
            </div>
          </div>
          <div className="scroll" ref={form}>
            {!blind && c.drafts.length > 0 && (
              <div className="supplements flex wrap">
                <small>Bản nháp của tôi</small>
                {c.drafts.map((d, i) => {
                  const r = c.rows.find((x) => x.id === d.rid);
                  return r ? (
                    <button
                      key={i}
                      className="link"
                      onClick={() => {
                        filter("Tất cả");
                        const x = {
                          r,
                          k: d.field_key,
                          f: r.fields[d.field_key] || missing,
                        };
                        if (safe()) choose(c, x);
                      }}
                    >
                      {user.forms[r.kind].fields[d.field_key].name}
                    </button>
                  ) : null;
                })}
              </div>
            )}
            {user.groups.map((name, i) => {
              const g = i + 1,
                rows = c.rows.filter((r) => group(r) === g),
                xs = all.filter((x) => group(x.r) === g),
                open = opened.includes(g),
                alerts = xs.filter((x) => rank(x) > 0).length;
              const n = xs.filter((x) => x.f.state !== "na").length,
                count = xs.filter(
                  (x) => x.f.state !== "na" && closed(x.f.state),
                ).length;
              if (
                ((blind || g === 17) && !rows.length) ||
                (mode !== "Tất cả" && !xs.some(tab))
              )
                return null;
              return (
                <section className="group" key={name}>
                  <button
                    className="spread"
                    onClick={() =>
                      expand(
                        open ? opened.filter((x) => x !== g) : [...opened, g],
                      )
                    }
                  >
                    <span className="flex">
                      {open ? (
                        <ChevronDown size={16} />
                      ) : (
                        <ChevronRight size={16} />
                      )}{" "}
                      {String(g).padStart(2, "0")} · {name}
                    </span>
                    <span className="flex">
                      {!!alerts && <em>{alerts}</em>}
                      <small>
                        {n
                          ? count + " / " + n
                          : rows.length
                            ? "Không áp dụng"
                            : "Chưa có"}
                      </small>
                    </span>
                  </button>
                  {open && (
                    <>
                      {rows.map(renderRow)}
                      {!blind && (
                        <div className="flex wrap supplements">
                          {Object.entries(user.forms)
                            .filter(([, f]) => f.repeat && f.group === g)
                            .map(([k, f]) => (
                              <button
                                key={k}
                                className="link"
                                onClick={() => safe() && adding(k)}
                              >
                                + {f.name}
                              </button>
                            ))}
                        </div>
                      )}
                    </>
                  )}
                </section>
              );
            })}
          </div>
          {pick && spec && (
            <div className="editor" key={focus}>
              <div className="spread">
                <b>
                  {spec.name} · {pick.r.title}
                </b>
                <small>{visit.code}</small>
              </div>
              {!blind &&
                pick.f.var === "acute_status" &&
                c.pipeline_reasons.includes("Stroke timing unresolved") && (
                  <small>
                    Quy tắc ban đầu chưa xác định được thời điểm đột quỵ.
                  </small>
                )}
              {pick.f.flags?.map(([, msg], i) => (
                <small key={i} className="warning">
                  {msg}
                </small>
              ))}
              {pick.f.state === "changed" && (
                <small>Xem giá trị đã duyệt trước đó trong Lịch sử.</small>
              )}
              {pick.f.readings?.map((x, i) => (
                <p key={i}>
                  Lượt đọc {i + 1} · {x.value ?? labels[x.action]} — {x.reason}
                </p>
              ))}
              {!blind && pick.f.v != null && (
                <div className="proposal">
                  Gợi ý · {pick.f.src} · {show(pick.f.v)}
                </div>
              )}
              <div className="pair">
                <label>
                  Nhận định
                  <Select
                    aria-label="Nhận định"
                    placeholder="Chọn thao tác"
                    options={actions.map((value) => ({
                      value,
                      label: actionNames[value] || labels[value],
                      disabled:
                        value === "confirmed" &&
                        [
                          null,
                          undefined,
                          "Chưa rõ",
                          "Mâu thuẫn",
                          "Không áp dụng",
                        ].includes(pick.f.v),
                    }))}
                    value={draft.action}
                    onChange={(action) => change({ action, value: undefined })}
                  />
                </label>
                {["corrected", "added"].includes(draft.action) && (
                  <label>
                    {spec.name}
                    <Value
                      spec={spec}
                      chart={c}
                      value={draft.value}
                      on={(value) => change({ value })}
                    />
                  </label>
                )}
              </div>
              <Basis v={draft} set={change} chart={c} />
              <div className="spread">
                <small>{saving || "Chưa thay đổi"}</small>
                <div className="flex">
                  {!!Object.keys(draft).length && (
                    <Button
                      type="text"
                      onClick={drop}
                      disabled={dirty || conflict}
                    >
                      Xóa nháp
                    </Button>
                  )}
                  <Button
                    type="primary"
                    icon={<Save size={15} />}
                    disabled={!safe() || !draft.action || conflict}
                    onClick={decide}
                  >
                    Lưu quyết định
                  </Button>
                </div>
              </div>
            </div>
          )}
        </section>
        <Evidence
          key={c.eid}
          base={base}
          c={c}
          pick={pick}
          link={(v) => {
            change(v);
            page("Biểu mẫu");
          }}
          leave={back}
        />
      </div>
      {add && (
        <Add
          user={user}
          initial={add}
          chart={c}
          base={base}
          close={() => adding("")}
          done={(d) => {
            adding("");
            load(d.eid, "", d.rid);
          }}
        />
      )}
      <Modal
        title={
          remove === c.eid
            ? "Hủy lượt bổ sung và các bản ghi của lượt này?"
            : "Hủy bản ghi bổ sung"
        }
        open={!!remove}
        onCancel={() => deleting("")}
        onOk={cancel}
        okText="Xác nhận hủy"
        cancelText="Trở lại"
      >
        <Input
          value={why}
          onChange={(e) => reason(e.target.value)}
          placeholder="Lý do hủy"
        />
      </Modal>
      <Modal
        title="Hồ sơ vừa được cập nhật"
        open={conflict}
        closable={false}
        cancelButtonProps={{ style: { display: "none" } }}
        okText="Tải lại để so sánh"
        onOk={async () => {
          const v = draft;
          pending.current = false;
          await load(c.eid, focus);
          edit(v);
          status("Nháp cũ · kiểm tra trước khi nộp");
        }}
      >
        Giữ nội dung đang nhập và đối chiếu với giá trị mới trước khi lưu.
      </Modal>
    </main>
  );
}
