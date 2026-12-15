/** Run only against the private QA stack. No screenshots, patient data or credentials in traces. */
import { chromium } from "playwright";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const env = Object.fromEntries(
  readFileSync(new URL("../.env", import.meta.url), "utf-8")
    .trim()
    .split("\n")
    .map((x) => x.split("=")),
);
const browser = await chromium.launch({
  executablePath: process.env.BROWSER_PATH || undefined,
});
const page = await browser.newPage({
  ignoreHTTPSErrors: true,
  viewport: { width: 1440, height: 930 },
});
page.setDefaultTimeout(7500);
const qa = "https://127.0.0.1:18463";
const errors = [];
page.on("response", (r) => {
  if (r.status() >= 400 && !r.url().endsWith("/me"))
    errors.push("http " + r.status());
});
page.on("pageerror", (e) => errors.push(e.name));
const btn = (name) => page.getByRole("button", { name, exact: true }).first();
const text = (name) => page.getByText(name, { exact: true }).first();
async function select(label, value) {
  await page
    .locator(".ant-select-selector:visible")
    .filter({ has: page.locator('input[aria-label="' + label + '"]') })
    .last()
    .click();
  await page
    .locator(".ant-select-item-option-content:visible")
    .filter({ hasText: value })
    .first()
    .click();
}
async function api(path, data) {
  const value = await page.evaluate(
    async ([p, data]) => {
      const r = await fetch("/api/v1/" + p, {
        method: data ? "POST" : "GET",
        headers: {
          "content-type": "application/json",
          "x-review": "1",
          "idempotency-key": crypto.randomUUID(),
        },
        body: JSON.stringify(data),
      });
      if (!r.ok) return null;
      return r.json();
    },
    [path, data],
  );
  assert(value);
  return value;
}
let stage = "login";
try {
  await page.goto(qa);
  await page.locator("[name=username]").fill(env.DOCTOR_USER);
  await page.locator("[name=password]").fill(env.DOCTOR_PASSWORD);
  await btn("Đăng nhập").click();
  await text("Danh sách rà soát").waitFor();
  stage = "worklist";
  await page.locator(".cards button").nth(1).click();
  await page.locator("tbody tr").first().waitFor();
  await btn("RQ2 · Rung nhĩ").click();
  await btn("Thêm bộ lọc").click();
  await page.locator("input[type=date]").first().waitFor();
  stage = "real sources";
  const work = await api(
    "worklist?unit=encounter&size=100&status=free&batch=BN2",
  );
  let chart, job;
  for (const r of work.items.filter((x) => x.batches.length > 1)) {
    job = await api("assignments", { pid: r.pid });
    chart = await api("assignments/" + job.aid + "/chart?eid=" + r.id);
    if (chart.sources.length > 1) break;
  }
  assert(chart.sources.length > 1);
  await page
    .getByPlaceholder("Tìm mã nghiên cứu hoặc mã lượt")
    .fill(chart.visits.find((x) => x.id === chart.eid).code);
  await page.waitForTimeout(1200);
  await btn("Tiếp tục").click();
  await text("Hồ sơ đối chiếu").waitFor();
  await btn("JSON gốc").click();
  await page.locator("details").first().waitFor();
  await btn("So sánh").click();
  await text("Chỉ hiện khóa khác nhau").waitFor();
  await btn("Danh sách").click();
  stage = "new patient";
  const id = "NC-QA" + Date.now().toString(36).toUpperCase();
  await btn("Thêm bệnh nhân").click();
  await page.getByPlaceholder("NC-…", { exact: false }).fill(id);
  await select("Loại lượt", "Nội trú");
  await page.getByLabel("Vào viện", { exact: true }).fill("2025-04");
  await select("Căn cứ", "Đánh giá lâm sàng");
  await page
    .getByPlaceholder("Không nhập thông tin định danh")
    .fill("Kiểm thử");
  await btn("Lưu bản ghi").click();
  await text(id).waitFor();
  await text("Hồ sơ đối chiếu").waitFor();
  stage = "review field";
  const toggle = page.locator(".group>button").first();
  if (!(await page.locator(".group").first().locator(".field").count()))
    await toggle.click();
  await page.locator(".field").filter({ hasText: "Tuổi khi vào viện" }).click();
  await select("Nhận định", "Bổ sung");
  await page.getByRole("spinbutton").first().fill("56");
  await select("Căn cứ", "Đánh giá lâm sàng");
  await page
    .getByPlaceholder("Không nhập thông tin định danh")
    .fill("Kiểm thử giao diện");
  await text("Đã lưu nháp").waitFor();
  await page.waitForTimeout(500);
  stage = "narrow screen";
  await page.setViewportSize({ width: 390, height: 890 });
  await text("Đối chiếu").click();
  await btn("Lịch sử").click();
  await text("Biểu mẫu").click();
  assert.equal(await page.getByRole("spinbutton").first().inputValue(), "56");
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page.setViewportSize({ width: 1440, height: 930 });
  stage = "save";
  await btn("Lưu quyết định").click();
  await text("Đã lưu quyết định").waitFor();
  await page.locator(".field").filter({ hasText: "Tuổi khi vào viện" }).click();
  await btn("Lịch sử").click();
  await page
    .locator(".source article")
    .filter({ hasText: "Kiểm thử giao diện" })
    .first()
    .waitFor();
  if (process.env.SYNTHETIC_SHOT)
    await page.screenshot({ path: "/tmp/bmr-synth.png" });
  stage = "release";
  await btn("Trả hồ sơ").click();
  await page.locator(".ant-modal-confirm-btns .ant-btn-primary").click();
  await text("Danh sách rà soát").waitFor();
  await page.getByTitle("Đăng xuất").click();
  await btn("Đăng nhập").waitFor();
  assert.equal(errors.length, 0);
  console.log("Browser workflow passed");
} catch (e) {
  console.error(
    "Browser check failed",
    stage,
    e.name,
    errors,
    e.stack
      .split("\n")
      .filter((l) => l.includes("check.mjs"))
      .slice(-2),
  );
  process.exitCode = 1;
} finally {
  await browser.close();
}
