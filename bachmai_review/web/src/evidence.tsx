import { useEffect, useState } from "react";
import { Button, Select, Checkbox, Input, Modal } from "antd";
import { LockKeyhole, Search, ArrowUpRight, BookOpenText } from "lucide-react";
import { api, Dict, Chart, Pick, show, sourceLabel, labels, warn } from "./api";
function useLoad<T>(url: string): T | undefined {
  const [res, set] = useState<{ url: string; data: T }>();
  useEffect(() => {
    let live = true;
    if (url)
      api<T>(url)
        .then((data) => live && set({ url, data }))
        .catch((e) => live && warn(e));
    return () => {
      live = false;
    };
  }, [url]);
  return res?.url === url ? res?.data : undefined;
}
function Mark({ v, q }: { v: string; q?: string }) {
  const start = q ? v.toLowerCase().indexOf(q.toLowerCase()) : -1;
  if (start < 0 || !q) return <>{v}</>;
  return (
    <>
      {v.slice(0, start)}
      <mark>{v.slice(start, start + q.length)}</mark>
      {v.slice(start + q.length)}
    </>
  );
}
export function Evidence({
  base,
  c,
  pick,
  link,
  leave,
}: {
  base: string;
  c: Chart;
  pick?: Pick;
  link: (v: Dict) => void;
  leave: () => void;
}) {
  const blind = c.mode !== "assisted",
    sources = c.sources,
    rawPath = base + "/sources/";
  const [tab, go] = useState(blind ? "JSON gốc" : "Bằng chứng"),
    [id, choose] = useState(sources[0]?.id),
    [b, second] = useState(sources[1]?.id),
    [diff, only] = useState(true),
    [q, search] = useState(""),
    [key, focus] = useState(""),
    [quote, mark] = useState(""),
    [wrap, wrapSet] = useState(true);
  const a = useLoad<Dict>(id ? rawPath + id : ""),
    other = useLoad<Dict>(tab === "So sánh" && b ? rawPath + b : "");
  const f = pick?.f,
    refs = f?.paths || [];
  const history = useLoad<Dict[]>(
    tab === "Lịch sử" && pick
      ? base + "/history?rid=" + pick.r.id + "&field_key=" + pick.k
      : "",
  );
  const sourceOpts = sources.map((s) => ({
    value: s.id,
    label: sourceLabel(s) + (s.eid !== c.eid ? " · lượt khác" : ""),
  }));
  const evidence = blind
    ? []
    : c.evidence.filter(
        (x) =>
          x.variable === f?.var ||
          (f?.var === "prior_stroke_status" &&
            ["prior_stroke", "stroke_sequela_code"].includes(x.variable)) ||
          ((f?.var === "recurrence_group" || f?.var === "acute_status") &&
            [
              "explicit_first",
              "explicit_recurrent",
              "prior_stroke",
              "prior_stroke_status",
              "acute_status",
              "acute_evidence",
              "stroke_sequela_code",
            ].includes(x.variable)),
      );
  const paths = [
    ...new Set([...refs, ...evidence.flatMap((x) => x.field.split(" / "))]),
  ];
  useEffect(() => {
    focus("");
    mark("");
    search("");
  }, [pick?.r.id, pick?.k]);
  useEffect(() => {
    if (tab === "JSON gốc" && key && a)
      document
        .getElementById("source-" + key)
        ?.scrollIntoView({ block: "center" });
  }, [a, key, tab]);
  function jump(path: string, sid: string, text = "") {
    choose(sid);
    search("");
    focus(path.split(" / ")[0]);
    mark(text);
    go("JSON gốc");
  }
  function lock() {
    Modal.confirm({
      title: "Khóa nguồn nghi còn định danh?",
      content:
        "Lượt sẽ bị khóa để nhóm dữ liệu xử lý. Thao tác này không xóa dữ liệu.",
      okText: "Khóa ngay",
      cancelText: "Hủy",
      onOk: async () => {
        try {
          await api(rawPath + id + "/block", {}, c.version);
          leave();
        } catch (e: any) {
          warn(e);
        }
      },
    });
  }
  const lines = a
    ? Object.keys(a).filter(
        (k) =>
          !q || (k + " " + show(a[k])).toLowerCase().includes(q.toLowerCase()),
      )
    : [];
  const keys = Array.from(
    new Set([...Object.keys(a || {}), ...Object.keys(other || {})]),
  ).filter((k) => !diff || a?.[k] !== other?.[k]);
  return (
    <section className="pane source">
      <div className="panehead">
        <h3>
          <BookOpenText size={18} /> Hồ sơ đối chiếu
        </h3>
        <div className="tabs">
          {(blind
            ? ["JSON gốc", "So sánh"]
            : ["Bằng chứng", "JSON gốc", "So sánh", "Lịch sử"]
          ).map((x) => (
            <button
              className={tab === x ? "active" : ""}
              key={x}
              onClick={() => go(x)}
            >
              {x}
            </button>
          ))}
        </div>
      </div>
      {tab !== "Lịch sử" && id && (
        <div className="sources flex wrap">
          <Select
            value={id}
            options={sourceOpts}
            onChange={(v) => {
              choose(v);
              if (b === v) second(id);
            }}
          />
          {tab === "So sánh" && sources.length > 1 ? (
            <Select
              value={b}
              options={sourceOpts.filter((s) => s.value !== id)}
              onChange={second}
            />
          ) : (
            <Button
              size="small"
              type="text"
              onClick={lock}
              title="Khóa khi phát hiện định danh"
            >
              <LockKeyhole size={14} /> Báo định danh
            </Button>
          )}
        </div>
      )}
      <div className="scroll" key={tab + pick?.k + pick?.r.id}>
        {tab !== "Lịch sử" && !id && <p>Lượt bổ sung chưa có bản JSON.</p>}
        {tab === "Bằng chứng" && pick && (
          <>
            <h4>
              {pick.r.title} · {f?.src || "Chưa có nguồn"}
            </h4>
            {f?.base != null && <p>Quy tắc ban đầu · {show(f.base)}</p>}
            {evidence.map((e, i) => (
              <article key={i}>
                <small>
                  {e.method} · {e.section} · {e.field} · {e.assertion}
                </small>
                <p>
                  <mark>{e.quote}</mark>
                </p>
                <div className="flex wrap">
                  {e.source_ids.map((sid: string) => (
                    <button
                      key={sid}
                      className="link"
                      onClick={() => jump(e.field, sid, e.quote)}
                    >
                      {sources.find((s) => s.id === sid)?.batch} ·{" "}
                      {sid.slice(0, 5)} <ArrowUpRight size={13} />
                    </button>
                  ))}
                  <Button
                    size="small"
                    onClick={() =>
                      link({
                        origin: "JSON",
                        source_id: e.source_ids.includes(id)
                          ? id
                          : e.source_ids[0],
                        evidence_id: e.id,
                        details: {},
                      })
                    }
                  >
                    Chọn làm căn cứ
                  </Button>
                </div>
              </article>
            ))}
            {a &&
              paths
                .filter((k) => k in a)
                .map((k) => (
                  <article key={k}>
                    <button className="link" onClick={() => jump(k, id)}>
                      {k} <ArrowUpRight size={13} />
                    </button>
                    <small>Liên kết ở cấp trường · bản đang chọn</small>
                    <p>
                      <Mark
                        v={show(a[k])}
                        q={evidence.find((e) => e.field === k)?.quote}
                      />
                    </p>
                  </article>
                ))}
            {!evidence.length && !paths.some((k) => a && k in a) && (
              <p>
                Chưa có trích đoạn trực tiếp. Kiểm tra các bản JSON hoặc tra
                HIS.
              </p>
            )}
            {id && (
              <Button
                onClick={() =>
                  link({
                    origin: "JSON",
                    source_id: id,
                    evidence_id: undefined,
                    details: {},
                  })
                }
              >
                Dùng bản JSON này
              </Button>
            )}
          </>
        )}
        {tab === "JSON gốc" && a && (
          <>
            <div className="flex">
              <Input
                value={q}
                allowClear
                prefix={<Search size={14} />}
                placeholder="Tìm khóa hoặc nội dung"
                onChange={(e) => search(e.target.value)}
              />
              <Checkbox
                checked={wrap}
                onChange={(e) => wrapSet(e.target.checked)}
              >
                Xuống dòng
              </Checkbox>
            </div>
            <p>
              Chỉ đọc · Đã che thông tin định danh trực tiếp · {lines.length}{" "}
              trường
            </p>
            {lines.map((k) => (
              <details
                key={k}
                open
                id={"source-" + k}
                className={key === k || refs.includes(k) ? "highlight" : ""}
              >
                <summary>
                  {k}
                  {key === k && quote && !show(a[k]).includes(quote)
                    ? " · khớp cấp trường"
                    : ""}
                </summary>
                <pre style={{ whiteSpace: wrap ? "pre-wrap" : "pre" }}>
                  <Mark
                    v={a[k] === null ? "null" : show(a[k])}
                    q={q || (key === k ? quote : "")}
                  />
                </pre>
              </details>
            ))}
          </>
        )}
        {tab === "So sánh" &&
          (sources.length < 2 ? (
            <p>Chỉ có một bản nguồn.</p>
          ) : (
            a &&
            other && (
              <>
                <Checkbox
                  checked={diff}
                  onChange={(e) => only(e.target.checked)}
                >
                  Chỉ hiện khóa khác nhau
                </Checkbox>
                {!keys.length && <p>Hai bản hiển thị giống nhau.</p>}
                {keys.map((k) => (
                  <article key={k}>
                    <b>{k}</b>
                    <div className="pair">
                      {[a, other].map((o, i) => (
                        <pre key={i}>{o[k] === null ? "null" : show(o[k])}</pre>
                      ))}
                    </div>
                  </article>
                ))}
              </>
            )
          ))}
        {tab === "Lịch sử" && (
          <>
            {!history?.length && <p>Chưa có nhận định cho trường này.</p>}
            {history?.map((h) => (
              <article key={h.id}>
                <small>
                  {h.display} ·{" "}
                  {new Date(h.reviewed_at).toLocaleString("vi-VN")}
                </small>
                <h4>
                  {labels[h.action]} · {h.origin}
                </h4>
                <p>
                  {show(h.previous)} → {show(h.value)}
                </p>
                {h.reason}
                <small>{Object.values(h.details || {}).join(" · ")}</small>
                {h.source_id && (
                  <button
                    className="link"
                    onClick={() => jump(refs[0] || "", h.source_id)}
                  >
                    Xem bản nguồn
                  </button>
                )}
              </article>
            ))}
          </>
        )}
      </div>
    </section>
  );
}
