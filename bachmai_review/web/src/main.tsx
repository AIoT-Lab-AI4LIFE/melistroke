import React, { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import "@ant-design/v5-patch-for-react-19";
import {
  ConfigProvider,
  Input,
  Button,
  Spin,
  Select,
  Pagination,
  Segmented,
  Tooltip,
} from "antd";
import vi from "antd/locale/vi_VN";
import {
  Activity,
  ShieldCheck,
  UserRound,
  ArrowRight,
  LogOut,
  Plus,
  Search,
  ChevronRight,
  ChevronDown,
  Filter,
  RotateCcw,
  FolderOpen,
  Inbox,
  HeartPulse,
  Layers3,
  Clock3,
} from "lucide-react";
import "@fontsource/be-vietnam-pro/400.css";
import "@fontsource/be-vietnam-pro/500.css";
import "@fontsource/be-vietnam-pro/600.css";
import "@fontsource/be-vietnam-pro/700.css";
import { User, api, fmt, date, warn, Dict, options } from "./api";
import { Add } from "./forms";
import { PatientChart } from "./chart";
import "./style.css";

function Brand() {
  return (
    <div className="brand">
      <span className="logo">
        <Activity strokeWidth={2.5} />
      </span>
      <div>
        Bạch Mai<small>Nghiên cứu đột quỵ</small>
      </div>
    </div>
  );
}
function Login({ done }: { done: () => void }) {
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  async function login(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api("login", Object.fromEntries(new FormData(e.currentTarget)));
      done();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="login">
      <section className="hero">
        <Brand />
        <svg viewBox="0 0 760 560" aria-hidden="true">
          <defs>
            <linearGradient id="wave">
              <stop stopColor="#1f7279" />
              <stop offset=".53" stopColor="#80ffe2" />
              <stop offset="1" stopColor="#57b9ee" />
            </linearGradient>
          </defs>
          {Array.from({ length: 35 }, (_, i) => (
            <path
              key={i}
              d={
                "M-20 " +
                (320 + i * 2) +
                " C 110 " +
                (335 - i * 7) +
                " 135 " +
                (70 + i * 9) +
                " 252 " +
                (253 + i * 3) +
                " S 420 " +
                (480 - i * 10) +
                " 547 " +
                (204 + i * 5) +
                " S 765 " +
                (315 - i * 8) +
                " 850 315"
              }
              fill="none"
              stroke="url(#wave)"
              opacity={0.82 - i / 58}
              strokeWidth="1.4"
            />
          ))}
          <path
            d="M0 284H245L263 250L285 350L320 133L346 415L378 218L404 284H760"
            stroke="#defffa"
            strokeWidth="3"
            fill="none"
            strokeLinejoin="round"
          />
          {[245, 404, 577].map((x) => (
            <g key={x}>
              <circle cx={x} cy="284" r="16" fill="#adfff6" opacity=".16" />
              <circle cx={x} cy="284" r="6" fill="white" />
            </g>
          ))}
        </svg>
        <div className="heroText">
          <small>HỒ SƠ NGHIÊN CỨU</small>
          <h1>
            Rà soát dữ liệu
            <br />
            đột quỵ
          </h1>
          <p>
            Đối chiếu bệnh án, xác minh thông tin lâm sàng
            <br />
            và theo dõi từng biến cố theo thời gian.
          </p>
        </div>
      </section>
      <section className="loginBody">
        <form onSubmit={login}>
          <div className="mobile">
            <Brand />
          </div>
          <span className="overline">KHÔNG GIAN BÁC SĨ</span>
          <h1>Đăng nhập</h1>
          <p>Dùng tài khoản cá nhân do nhóm nghiên cứu cấp.</p>
          <label>
            Tên tài khoản
            <Input
              size="large"
              name="username"
              autoComplete="username"
              prefix={<UserRound size={17} />}
              placeholder="Tên tài khoản"
              required
            />
          </label>
          <label>
            Mật khẩu
            <Input.Password
              size="large"
              name="password"
              autoComplete="current-password"
              placeholder="Nhập mật khẩu"
              required
            />
          </label>
          {error && (
            <p role="alert" className="error">
              {error}
            </p>
          )}
          <Button
            block
            size="large"
            type="primary"
            loading={busy}
            htmlType="submit"
          >
            Đăng nhập <ArrowRight size={17} />
          </Button>
          <div className="privacy">
            <ShieldCheck size={19} />
            Dữ liệu nội bộ · Chỉ dành cho nghiên cứu
          </div>
        </form>
      </section>
    </div>
  );
}
const questions = [
  "Thể đột quỵ",
  "Rung nhĩ",
  "Người trẻ",
  "Tái tưới máu",
  "Chuyển viện",
];
const flags = [
  ["conflict", "Mâu thuẫn"],
  ["clarify", "Cần làm rõ"],
  ["his", "Cần đối chiếu HIS"],
  ["changed", "Có bản nguồn mới"],
  ["consult", "Cần hội ý"],
];
function Issue({ p }: { p?: Dict }) {
  return p ? (
    <span className={"badge p" + p.priority}>
      {p.reason ||
        (!p.n ? "Không áp dụng" : p.done === p.n ? "Đã duyệt" : "Chưa duyệt")}
      {p.alerts > 1 ? " · " + p.alerts : ""}
    </span>
  ) : (
    <span className="badge">Đọc độc lập</span>
  );
}
function Progress({ p }: { p?: Dict }) {
  return p?.n ? (
    <Tooltip
      title={
        p.done -
        p.unclear +
        " xác định · " +
        p.unclear +
        " chưa rõ · " +
        p.na +
        " không áp dụng"
      }
    >
      <div className="meter">
        {p.done} / {p.n}
        <div>
          <i style={{ width: (p.done / p.n) * 100 + "%" }} />
        </div>
      </div>
    </Tooltip>
  ) : (
    <small>{p ? "Không áp dụng" : "—"}</small>
  );
}
type Job = { aid: string; eid: string; group?: string; flag?: string };
function Work({
  user,
  open,
  refresh,
  hidden,
}: {
  user: User;
  open: (j: Job) => void;
  refresh: number;
  hidden: boolean;
}) {
  const position = React.useRef(0);
  useEffect(() => {
    if (!hidden)
      requestAnimationFrame(() => window.scrollTo(0, position.current));
  }, [hidden]);
  const defaults = { tab: "mine", unit: "patient", group: "all", page: 1 };
  const [filter, set] = useState<Dict>(defaults),
    [more, toggle] = useState(false),
    [data, update] = useState<Dict>(),
    [loading, wait] = useState(false),
    [add, adding] = useState(false),
    [expanded, expand] = useState<Dict>({}),
    [search, query] = useState(""),
    [busy, lock] = useState(false);
  function change(p: Dict) {
    set((old) => ({ ...old, page: 1, ...p }));
    expand({});
  }
  useEffect(() => {
    const t = setTimeout(() => {
      if (search !== (filter.q || "")) change({ q: search.trim() });
    }, 320);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => {
    if (hidden) return;
    let live = true;
    wait(true);
    api("worklist?" + new URLSearchParams(filter))
      .then((d) => {
        if (live) {
          update(d);
          expand({});
        }
      })
      .catch(warn)
      .finally(() => live && wait(false));
    return () => {
      live = false;
    };
  }, [filter, refresh, hidden]);
  async function take(r: Dict) {
    if (busy) return;
    lock(true);
    try {
      position.current = window.scrollY;
      open({
        group: filter.group,
        flag: filter.flag,
        aid: r.aid || (await api("assignments", { pid: r.pid })).aid,
        eid: r.id,
      });
    } catch (e: any) {
      warn(e);
    } finally {
      lock(false);
    }
  }
  function select(k: string, title: string, opts: any[]) {
    return (
      <Select
        aria-label={title}
        allowClear
        placeholder={title}
        value={filter[k] || undefined}
        options={opts}
        onChange={(v) => change({ [k]: v || "" })}
      />
    );
  }
  function result(r: Dict, child = false) {
    const p = r.progress,
      group = filter.unit === "patient" && !child;
    async function reveal() {
      try {
        expand({
          ...expanded,
          [r.pid]: expanded[r.pid]
            ? null
            : (
                await api(
                  "worklist?unit=encounter&tab=all&size=100&q=" +
                    encodeURIComponent(r.patient_code),
                )
              ).items,
        });
      } catch (e: any) {
        warn(e);
      }
    }
    return (
      <React.Fragment key={r.id + (child ? "sub" : "")}>
        <tr className={child ? "nested" : ""}>
          <td>
            <div className="flex">
              {group && r.visits > 1 ? (
                <button className="icon" title="Xem các lượt" onClick={reveal}>
                  {expanded[r.pid] ? <ChevronDown /> : <ChevronRight />}
                </button>
              ) : group ? (
                <span style={{ width: 24 }} />
              ) : null}
              <div>
                <b>{child ? r.code : r.patient_code}</b>
                <small>
                  {group
                    ? r.visits + " lượt điều trị"
                    : child
                      ? r.patient_code
                      : r.code}
                </small>
              </div>
            </div>
          </td>
          <td>
            {r.sex || "—"} · {r.age ?? "—"}
          </td>
          <td>
            {r.admitted ? date(r.admitted) : "—"}
            <small>
              {r.kind} {r.batches.join(" · ")}
            </small>
          </td>
          <td>
            <Issue p={p} />
          </td>
          <td>
            <Progress p={p} />
          </td>
          <td>
            {r.aid && !r.mine ? (
              <small>{r.owner}</small>
            ) : (
              <Button
                size="small"
                type={r.mine ? "primary" : "default"}
                disabled={busy}
                onClick={() => take(r)}
              >
                {r.mode === "adjudicate"
                  ? "Hội ý"
                  : r.mine
                    ? "Tiếp tục"
                    : "Nhận rà soát"}{" "}
                <ChevronRight size={14} />
              </Button>
            )}
          </td>
        </tr>
        {group && expanded[r.pid]?.map((x: Dict) => result(x, true))}
      </React.Fragment>
    );
  }
  return (
    <main className="work" hidden={hidden}>
      <div className="spread">
        <div>
          <h1>Danh sách rà soát</h1>
          <p>Chọn hồ sơ để đối chiếu và xác minh thông tin lâm sàng.</p>
        </div>
        <Button
          type="primary"
          icon={<Plus size={17} />}
          onClick={() => adding(true)}
        >
          Thêm bệnh nhân
        </Button>
      </div>
      <div className="cards">
        {[
          ["mine", "Việc của tôi", Inbox],
          ["all", "Tất cả hồ sơ", Layers3],
          ["consult", "Cần hội ý", HeartPulse],
          ["done", "Đã duyệt", ShieldCheck],
        ].map(([key, label, Icon]: any) => (
          <button
            key={key}
            className={filter.tab === key ? "active" : ""}
            onClick={() => change({ tab: key })}
          >
            <Icon size={20} />
            <span>{label}</span>
            <b>{fmt(data?.counts[key])}</b>
            <small>lượt</small>
          </button>
        ))}
      </div>
      <section className="box">
        <div className="tools">
          <div className="flex wrap">
            <Input
              allowClear
              placeholder="Tìm mã nghiên cứu hoặc mã lượt"
              prefix={<Search size={16} />}
              value={search}
              onChange={(e) => query(e.target.value)}
              style={{ maxWidth: 340 }}
            />
            {select(
              "batch",
              "Đợt nguồn",
              options(["BN1", "BN2", "BN3", "BN4"]),
            )}
            {select(
              "flag",
              "Lý do chú ý",
              flags.map(([value, label]) => ({ value, label })),
            )}
            <Button
              type={filter.status === "open" ? "primary" : "default"}
              onClick={() =>
                change({ status: filter.status === "open" ? "" : "open" })
              }
            >
              Chưa duyệt
            </Button>
            <Button icon={<Filter size={15} />} onClick={() => toggle(!more)}>
              {more ? "Thu gọn" : "Thêm bộ lọc"}
            </Button>
            <Tooltip title="Đặt lại bộ lọc">
              <Button
                aria-label="Đặt lại"
                icon={<RotateCcw size={14} />}
                onClick={() => {
                  query("");
                  set({ ...defaults, tab: filter.tab, unit: filter.unit });
                }}
              />
            </Tooltip>
          </div>
          {more && (
            <div className="flex wrap extra">
              <label>
                Từ{" "}
                <input
                  type="date"
                  value={filter.start || ""}
                  onChange={(e) => change({ start: e.target.value })}
                />
              </label>
              <label>
                đến{" "}
                <input
                  type="date"
                  value={filter.end || ""}
                  onChange={(e) => change({ end: e.target.value })}
                />
              </label>
              {select(
                "kind",
                "Loại lượt",
                options(user.forms.visit_details.fields.encounter_type.options),
              )}
              {select("status", "Tiến độ", [
                { value: "free", label: "Chưa nhận" },
                { value: "open", label: "Chưa duyệt" },
                { value: "done", label: "Đã duyệt" },
              ])}
              {select(
                "owner",
                "Người xử lý",
                user.doctors.map((u) => ({ label: u.display, value: u.id })),
              )}
              {select("group", "Nhóm trường", [
                { label: "Tất cả", value: "all" },
                ...user.groups.map((label, i) => ({
                  label,
                  value: String(i + 1),
                })),
                ...questions.map((label, i) => ({
                  label,
                  value: "rq" + (i + 1),
                })),
              ])}
            </div>
          )}
          <div className="quick">
            {["Tất cả", "Biến cố và tiền sử", ...questions].map((x, i) => {
              const group = i === 0 ? "all" : i === 1 ? "3" : "rq" + (i - 1);
              return (
                <button
                  className={filter.group === group ? "active" : ""}
                  onClick={() => change({ group })}
                  key={x}
                >
                  {i > 1 ? "RQ" + (i - 1) + " · " : ""}
                  {x}
                </button>
              );
            })}
          </div>
        </div>
        <div className="spread count">
          <b>
            {fmt(data?.total)}{" "}
            {filter.unit === "patient" ? "bệnh nhân" : "lượt điều trị"}
          </b>
          <Segmented
            options={[
              { label: "Bệnh nhân", value: "patient" },
              { label: "Lượt điều trị", value: "encounter" },
            ]}
            value={filter.unit}
            onChange={(unit) => change({ unit })}
          />
        </div>
        <Spin spinning={loading}>
          <div className="tablewrap">
            {data?.total ? (
              <table>
                <thead>
                  <tr>
                    {[
                      "Mã nghiên cứu",
                      "Giới · Tuổi",
                      "Ngày vào viện",
                      "Vấn đề tại lượt",
                      "Đã duyệt",
                      "Xử lý",
                    ].map((x) => (
                      <th key={x}>{x}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>{data.items.map((x: Dict) => result(x))}</tbody>
              </table>
            ) : (
              <div className="empty">
                <FolderOpen size={38} />
                <h3>
                  {filter.tab === "mine"
                    ? "Chưa có hồ sơ trong danh sách này"
                    : "Không tìm thấy hồ sơ"}
                </h3>
                <p>Thay đổi bộ lọc hoặc chọn một hồ sơ từ danh sách chung.</p>
                <Button
                  type="primary"
                  onClick={() => {
                    query("");
                    set({ ...defaults, tab: "all" });
                  }}
                >
                  Xem tất cả hồ sơ <ArrowRight size={16} />
                </Button>
              </div>
            )}
          </div>
        </Spin>
        {(data?.total ?? 0) > 0 && (
          <Pagination
            align="end"
            pageSize={20}
            total={data?.total}
            current={filter.page}
            showSizeChanger={false}
            onChange={(page) => change({ page })}
          />
        )}
      </section>
      <p className="foot">
        <Clock3 size={14} /> Tiến độ tính trên các trường áp dụng của lượt đang
        hiển thị. Bấm mũi tên cạnh mã để xem từng lượt.
      </p>
      {add && (
        <Add
          user={user}
          close={() => adding(false)}
          done={(d) => {
            adding(false);
            open(d as Job);
          }}
        />
      )}
    </main>
  );
}
function Root() {
  const [user, setUser] = useState<User | null>(),
    [job, jobSet] = useState<Job>(),
    [refresh, run] = useState(0);
  const load = () =>
    api<User>("me")
      .then(setUser)
      .catch(() => setUser(null));
  useEffect(() => {
    load();
    const expire = () => {
      jobSet(undefined);
      setUser(null);
    };
    window.addEventListener("expired", expire);
    return () => window.removeEventListener("expired", expire);
  }, []);
  if (user === undefined) return <Spin fullscreen />;
  if (!user) return <Login done={load} />;
  return (
    <>
      <header>
        <Brand />
        <div className="flex">
          <span className="avatar">
            <UserRound size={17} />
          </span>
          <b>{user.display}</b>
          <button
            title="Đăng xuất"
            className="icon"
            onClick={async () => {
              if (
                job &&
                !confirm("Thoát phiên? Vui lòng lưu trước khi đăng xuất.")
              )
                return;
              await api("logout", {});
              jobSet(undefined);
              setUser(null);
            }}
          >
            <LogOut size={18} />
          </button>
        </div>
      </header>
      <Work user={user} open={jobSet} hidden={!!job} refresh={refresh} />
      {job && (
        <PatientChart
          user={user}
          job={job}
          back={() => {
            jobSet(undefined);
            run((n) => n + 1);
          }}
        />
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <ConfigProvider
    locale={vi}
    theme={{
      token: {
        fontFamily: '"Be Vietnam Pro",sans-serif',
        colorPrimary: "#087b73",
        colorText: "#173548",
        borderRadius: 8,
        controlHeight: 36,
        fontSize: 13,
      },
    }}
  >
    <Root />
  </ConfigProvider>,
);
