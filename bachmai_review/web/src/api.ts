import { message } from "antd";
export type Dict = Record<string, any>;
export interface Spec {
  name: string;
  type: string;
  options: string[];
  core: boolean;
}
export interface FormSpec {
  name: string;
  group: number;
  fields: Record<string, Spec>;
  repeat: boolean;
}
export interface User {
  username: string;
  display: string;
  groups: string[];
  forms: Record<string, FormSpec>;
  doctors: Dict[];
  rq: string[];
}
export interface Field {
  v?: any;
  current?: any;
  state: string;
  src?: string;
  paths?: string[];
  var?: string;
  base?: any;
  fixed?: boolean;
  flags?: string[][];
  readings?: Dict[];
}
export interface Row {
  id: string;
  kind: string;
  title: string;
  fields: Record<string, Field>;
  manual?: boolean;
}
export interface Pick {
  r: Row;
  k: string;
  f: Field;
}
export interface Chart {
  pid: string;
  patient: string;
  pending: boolean;
  pipeline_reasons: string[];
  eid: string;
  mode: string;
  rows: Row[];
  sources: Dict[];
  visits: Dict[];
  episodes: Dict[];
  links: Dict[];
  version: number;
  drafts: Dict[];
  evidence: Dict[];
  coverage: Dict[];
}
export const labels: Record<string, string> = {
  open: "Chưa duyệt",
  confirmed: "Đã xác nhận",
  corrected: "Đã sửa",
  added: "Bổ sung",
  adjudicated: "Đã chốt",
  na: "Không áp dụng",
  unresolved: "Vẫn chưa rõ",
  changed: "Có thay đổi",
  his: "Chờ đối chiếu",
  consult: "Cần hội ý",
  reopen: "Mở lại",
};
export const closed = (s: string) =>
  [
    "confirmed",
    "corrected",
    "adjudicated",
    "added",
    "unresolved",
    "na",
  ].includes(s);
export const fmt = (n: number) => n?.toLocaleString("vi-VN") ?? "–";
export const date = (s?: string) =>
  s ? s.slice(0, 10).split("-").reverse().join("/") : "Chưa rõ ngày";
export const show = (x: any) =>
  x === undefined
    ? "Vắng khóa"
    : x === null
      ? "Chưa có"
      : x === ""
        ? "Chuỗi trống"
        : String(x);
export const options = (a: string[]) =>
  a.map((value) => ({ value, label: value }));
export const sourceLabel = (s: Dict) =>
  s.batch + " · " + s.file_code + " · #" + s.pos;
export function warn(e: Error) {
  message.error(e.message || "Không kết nối được máy chủ");
}
export class Failure extends Error {
  constructor(
    public status: number,
    detail: string,
  ) {
    super(detail);
  }
}
export async function api<T = Dict>(
  path: string,
  body?: Dict,
  version?: number,
  method = body ? "POST" : "GET",
): Promise<T> {
  const headers: Record<string, string> = { "x-review": "1" };
  if (body) {
    headers["Content-Type"] = "application/json";
    headers["Idempotency-Key"] = crypto.randomUUID();
  }
  if (version != null) headers["If-Match"] = String(version);
  const init = {
    method,
    body: body ? JSON.stringify(body) : undefined,
    headers,
  };
  let res: Response;
  try {
    res = await fetch("/api/v1/" + path, init);
  } catch {
    res = await fetch("/api/v1/" + path, init);
  }
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && path !== "login")
    window.dispatchEvent(new Event("expired"));
  if (!res.ok)
    throw new Failure(
      res.status,
      data.detail ||
        (res.status === 429
          ? "Thử đăng nhập lại sau ít phút"
          : "Không kết nối được máy chủ"),
    );
  return data;
}
