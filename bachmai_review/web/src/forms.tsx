import { useState } from "react";
import { Button, Input, InputNumber, Modal, Select, message } from "antd";
import {
  Spec,
  User,
  Chart,
  Dict,
  options,
  api,
  warn,
  sourceLabel,
} from "./api";

export function Value({
  spec,
  value,
  on,
  chart,
}: {
  spec: Spec;
  value: any;
  on: (x: any) => void;
  chart?: Chart;
}) {
  const attrs = {
    value,
    onChange: on,
    placeholder: "Chọn " + spec.name.toLowerCase(),
    "aria-label": spec.name,
  };
  if (spec.type === "choice" || spec.type === "episode")
    return (
      <Select
        {...attrs}
        showSearch
        allowClear
        optionFilterProp="label"
        options={
          spec.type === "choice"
            ? options(
                spec.options.filter(
                  (s) => !["Không áp dụng", "Mâu thuẫn", "Chưa rõ"].includes(s),
                ),
              )
            : chart?.episodes.map((x) => ({
                value: x.id,
                label:
                  (x.symptom_onset_time || "Không rõ ngày") +
                  " · " +
                  x.id.slice(0, 6),
              }))
        }
      />
    );
  if (["age", "number", "int"].includes(spec.type))
    return (
      <InputNumber
        {...attrs}
        precision={spec.type === "int" ? 0 : undefined}
        placeholder={spec.name}
        controls={false}
      />
    );
  if (spec.type === "date")
    return (
      <Input
        aria-label={spec.name}
        placeholder="YYYY, YYYY-MM hoặc YYYY-MM-DD hh:mm"
        value={value ?? ""}
        onChange={(e) => on(e.target.value)}
      />
    );
  return (
    <Input.TextArea
      aria-label={spec.name}
      placeholder={spec.name}
      value={value ?? ""}
      onChange={(e) => on(e.target.value)}
      autoSize={{ minRows: 1, maxRows: 6 }}
    />
  );
}
export function Basis({
  chart,
  v,
  set,
}: {
  chart?: Chart;
  v: Dict;
  set: (x: Dict) => void;
}) {
  const detail = (key: string, s: string) =>
    set({ details: { ...v.details, [key]: s } });
  const origins =
    chart?.mode === "blind"
      ? ["JSON"]
      : [
          ...(chart?.sources.length ? ["JSON", "Mã bệnh"] : []),
          "HIS",
          "Tài liệu đã xác minh",
          "Đánh giá lâm sàng",
        ];
  return (
    <>
      <div className="pair">
        <label>
          Căn cứ
          <Select
            aria-label="Căn cứ"
            placeholder="Chọn căn cứ"
            options={options(origins)}
            value={v.origin}
            onChange={(origin) =>
              set({
                origin,
                details: {},
                source_id: undefined,
                evidence_id: undefined,
              })
            }
          />
        </label>
        {["JSON", "Mã bệnh"].includes(v.origin) && (
          <label>
            Bản nguồn
            <Select
              aria-label="Bản nguồn"
              placeholder="Chọn bản đối chiếu"
              options={chart?.sources.map((s) => ({
                value: s.id,
                label: sourceLabel(s),
              }))}
              value={v.source_id}
              onChange={(source_id) =>
                set({ source_id, evidence_id: undefined })
              }
            />
          </label>
        )}
      </div>
      {v.origin === "HIS" && (
        <div className="pair">
          <label>
            Loại tài liệu
            <Input
              value={v.details?.document}
              onChange={(e) => detail("document", e.target.value)}
            />
          </label>
          <label>
            Mốc lâm sàng
            <Input
              value={v.details?.event}
              onChange={(e) => detail("event", e.target.value)}
            />
          </label>
          <label>
            Ngày tra HIS
            <input
              type="date"
              value={v.details?.checked || ""}
              onChange={(e) => detail("checked", e.target.value)}
            />
          </label>
        </div>
      )}
      <label>
        Lý do {v.action === "confirmed" ? "(nếu có)" : ""}
        <Input.TextArea
          placeholder="Không nhập thông tin định danh"
          maxLength={1200}
          autoSize={{ minRows: 1, maxRows: 4 }}
          value={v.reason || ""}
          onChange={(e) => set({ reason: e.target.value })}
        />
      </label>
    </>
  );
}
type Props = {
  user: User;
  chart?: Chart;
  base?: string;
  initial?: string;
  close: () => void;
  done: (r: Dict) => void;
};
export function Add({ user, chart, base, initial, close, done }: Props) {
  const [kind, pick] = useState(initial || "encounter"),
    [v, set] = useState<Dict>({}),
    [values, change] = useState<Dict>({}),
    [busy, lock] = useState(false);
  const names = Object.entries(user.forms)
    .filter(([, f]) => f.repeat)
    .map(([value, f]) => ({ value, label: f.group + " · " + f.name }));
  const fields =
    kind === "encounter"
      ? Object.entries({
          ...user.forms.visit_details.fields,
          ...user.forms.encounter_demographics.fields,
        }).filter(([k]) =>
          [
            "encounter_type",
            "admit_time",
            "discharge_time",
            "department_code",
            "age_at_encounter_years",
            "recorded_sex",
          ].includes(k),
        )
      : Object.entries(user.forms[kind].fields);
  async function save() {
    if (!v.origin || !v.reason)
      return message.warning("Chọn căn cứ và ghi lý do bổ sung");
    lock(true);
    try {
      const data = await api(
        chart ? base + "/records" : "patients",
        {
          ...v,
          kind,
          eid: chart?.eid,
          values: Object.fromEntries(
            Object.entries(values).filter(([, x]) => x != null && x !== ""),
          ),
        },
        chart?.version,
      );
      message.success("Đã thêm bản ghi");
      done(data);
    } catch (e: any) {
      warn(e);
    } finally {
      lock(false);
    }
  }
  return (
    <Modal
      title={
        chart ? "Bổ sung · " + chart.patient : "Thêm bệnh nhân và lượt đầu"
      }
      open
      width={680}
      onCancel={() => {
        if (!busy && confirm("Đóng và bỏ nội dung đang nhập?")) close();
      }}
      maskClosable={false}
      onOk={save}
      okText="Lưu bản ghi"
      confirmLoading={busy}
      cancelText="Hủy"
    >
      <div className="add">
        {chart ? (
          <label>
            Loại bản ghi
            <Select
              value={kind}
              showSearch
              optionFilterProp="label"
              options={[
                { value: "encounter", label: "Lượt điều trị mới" },
                ...names,
              ]}
              onChange={(k) => {
                pick(k);
                change({});
                set({});
              }}
            />
          </label>
        ) : (
          <label>
            Mã nghiên cứu
            <Input
              placeholder="NC-… · Để trống nếu cần cấp mã chờ đối soát"
              onChange={(e) => set({ ...v, patient_code: e.target.value })}
            />
          </label>
        )}
        {kind === "encounter" && (
          <>
            <label>
              Mã lượt giả danh
              <Input
                placeholder="LT-… · Để trống để tự tạo"
                value={v.code || ""}
                onChange={(e) => set({ ...v, code: e.target.value })}
              />
            </label>
            <small>
              Kiểm tra trùng trước khi thêm. Cần loại lượt và thời điểm vào
              viện.
            </small>
          </>
        )}
        {kind === "stroke_episodes" && (
          <p>
            Ghi nhận cả đợt cũ chỉ biết năm. Dùng “Liên kết lượt với biến cố” để
            gắn lượt sau khi lưu.
          </p>
        )}
        <div className="pair">
          {fields.map(([k, s]) => (
            <label key={k}>
              {s.name}
              <Value
                chart={chart}
                spec={s}
                value={values[k]}
                on={(x) => change({ ...values, [k]: x })}
              />
            </label>
          ))}
        </div>
        <Basis chart={chart} v={v} set={(d) => set({ ...v, ...d })} />
      </div>
    </Modal>
  );
}
