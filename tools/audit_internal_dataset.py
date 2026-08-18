#!/usr/bin/env python
"""Audit a built benchmark for fitness as HACED input.

Complements the builder's leakage_audit.json, which only proves the label was
not leaked. This asks the other question: does the data actually feed the parts
of HACED that matter, and how far has it drifted from the MIMIC-IV cohort the
method was developed on?

    python tools/audit_internal_dataset.py --dataset data/internal_recurrent_v1
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

HORIZONS = ["stroke_7d", "stroke_30d", "stroke_90d", "stroke_180d", "stroke_365d"]

# MIMIC-IV stroke v2.1, subgroup prior_stroke_or_tia=1 AND history_length<=11.
# This is the comparable slice: same task rules, same "already had a stroke"
# population, same short-history regime. Measured over all 321,509 samples.
MIMIC_REF = {
    "name": "MIMIC prior_stroke_or_tia=1 & hl<=11",
    "samples": 33216,
    # Counted in buckets, not exactly: hl=1 7325, hl=2 5770, hl=3-4 7971,
    # hl=5-11 12150. The median therefore sits inside the 3-4 bucket and the
    # bucket-midpoint mean is about 4.3. Quoted as a range so nobody cites a
    # precision the measurement does not have.
    "hist_median": "3-4", "hist_mean": "~4.3",
    "prev": {"stroke_7d": 8.15, "stroke_30d": 9.80, "stroke_90d": 12.23},
    "hard_negative_candidate": 66.1,
}
MIMIC_ALL_PREV = {"stroke_7d": 2.33, "stroke_30d": 2.87, "stroke_90d": 3.71}

SCHEDULING_RE = re.compile(
    r"(h[eẹ]n[\s_]+kh[aá]m|t[aá]i[\s_]+kh[aá]m|kh[aá]m[\s_]+l[aạ]i|h[eẹ]n[\s_]+t[aá]i|"
    r"chuy[eể]n[\s_]+vi[eệ]n|chuy[eể]n[\s_]+tuy[eế]n|[đd]i[eề]u[\s_]+tr[iị][\s_]+ti[eế]p|"
    r"nh[aậ]p[\s_]+vi[eệ]n[\s_]+l[aạ]i|h[eẹ]n[\s_]+sau|ra[\s_]+vi[eệ]n[\s_]+h[eẹ]n)",
    re.IGNORECASE,
)

warnings: list[str] = []


def warn(msg: str) -> None:
    warnings.append(msg)


def head(title: str) -> None:
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


def pct(part: int, whole: int) -> str:
    return f"{part / whole * 100:5.1f}%" if whole else "    -"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/internal_recurrent_v1")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-note-tokens", type=int, default=256)
    ap.add_argument("--chars-per-token", type=float, default=3.0,
                    help="rough Vietnamese chars/token, used to flag truncation")
    ap.add_argument("--note-char-per-visit", type=int, default=800,
                    help="must match data.note_char_per_visit; the loader applies this budget "
                         "per visit (split evenly across note sources) before tokenizing")
    args = ap.parse_args()

    root = Path(args.dataset)
    samples = [json.loads(l) for l in (root / "patients_multihorizon.jsonl").open(encoding="utf-8") if l.strip()]
    vocab = json.loads((root / "icd_vocab.json").read_text())
    n = len(samples)

    # ---------------------------------------------------------------- cohort
    head("1. COHORT — so với lát cắt MIMIC tương đương")
    patients = {s["patient_id"] for s in samples}
    hist = [s["history_length"] for s in samples]
    print(f"samples {n} | patients {len(patients)} | {n / len(patients):.2f} sample/BN")
    print(f"history_length: min {min(hist)} median {statistics.median(hist):.0f} "
          f"mean {statistics.mean(hist):.2f} p95 {np.percentile(hist, 95):.0f} max {max(hist)}"
          f"   [{MIMIC_REF['name']}: median {MIMIC_REF['hist_median']}, mean {MIMIC_REF['hist_mean']}]")
    single = sum(1 for h in hist if h == 1)
    print(f"sample chỉ có 1 visit lịch sử: {single} ({pct(single, n)})")
    if single / n > 0.4:
        warn(f"{pct(single, n)} sample có T=1: với T=1 thì residual acute r_1 = h_1 - W_r*0 = h_1, "
             "tức z_chronic và z_acute suy biến về cùng một thứ. Bắt buộc báo cáo phân tầng theo history_length.")

    # ------------------------------------------------------------- labels
    head("2. NHÃN")
    print(f"{'horizon':<14}{'observed':>10}{'obs%':>8}{'pos':>7}{'prev':>9}"
          f"{'MIMIC-sub':>11}{'MIMIC-all':>11}")
    for key in HORIZONS:
        obs = sum(s["label_masks"][key] for s in samples)
        pos = sum(s["labels"][key] for s in samples if s["label_masks"][key])
        prev = pos / obs * 100 if obs else 0.0
        ref = MIMIC_REF["prev"].get(key)
        allref = MIMIC_ALL_PREV.get(key)
        print(f"{key:<14}{obs:>10}{obs / n * 100:>7.1f}%{pos:>7}{prev:>8.2f}%"
              f"{(f'{ref:.2f}%' if ref else '—'):>11}{(f'{allref:.2f}%' if allref else '—'):>11}")
        if obs and 0 < pos < 20:
            warn(f"{key}: chỉ {pos} ca dương trên toàn bộ dataset — AUPRC sẽ rất nhiễu.")

    nested = all(
        sum(s["labels"][HORIZONS[i]] for s in samples if s["label_masks"][HORIZONS[i]] and s["label_masks"][HORIZONS[i + 1]])
        <= sum(s["labels"][HORIZONS[i + 1]] for s in samples if s["label_masks"][HORIZONS[i]] and s["label_masks"][HORIZONS[i + 1]])
        for i in range(len(HORIZONS) - 1)
    )
    print(f"nhãn lồng nhau (điều kiện để L_mono hợp lệ): {nested}")
    if not nested:
        warn("Nhãn KHÔNG lồng nhau -> phải đặt loss.monotonic_weight = 0.")

    inversions = sum(
        1 for s in samples
        for i in range(len(HORIZONS) - 1)
        if s["label_masks"][HORIZONS[i]] and s["label_masks"][HORIZONS[i + 1]]
        and s["labels"][HORIZONS[i]] > s["labels"][HORIZONS[i + 1]]
    )
    print(f"cặp horizon bị đảo ở mức từng sample: {inversions}")

    # -------------------------------------------------------- folds (GroupKFold)
    head("3. GROUPED 5-FOLD — số ca dương mỗi fold test")
    from sklearn.model_selection import GroupKFold
    groups = np.array([s["patient_id"] for s in samples])
    dummy = np.zeros((n, 1))
    folds = list(GroupKFold(n_splits=args.n_folds).split(dummy, np.zeros(n), groups=groups))
    for key in HORIZONS[:3]:
        cells = []
        for fid, (_, test_idx) in enumerate(folds):
            obs = sum(samples[i]["label_masks"][key] for i in test_idx)
            pos = sum(samples[i]["labels"][key] for i in test_idx if samples[i]["label_masks"][key])
            cells.append(f"f{fid}:{pos}/{obs}")
            if 0 < pos < 5:
                warn(f"{key} fold {fid} chỉ có {pos} ca dương ở test — gộp out-of-fold rồi mới tính metric.")
        print(f"  {key:<14} " + "  ".join(cells))

    # ------------------------------------------------------------- channels
    head("4. KÊNH ĐẦU VÀO")
    n_visits = sum(len(s["input_visits"]) for s in samples)
    icd_per, lab_per, vital_per, note_chars, empty_note = [], [], [], [], 0
    code_freq: Counter = Counter()
    for s in samples:
        for v in s["input_visits"]:
            icd_per.append(len(v["diagnoses_icd"]))
            for d in v["diagnoses_icd"]:
                code_freq[d["code"]] += 1
            labs = [x for x in v["labs"] if not x["name"].startswith("vital_")]
            vitals = [x for x in v["labs"] if x["name"].startswith("vital_")]
            lab_per.append(len(labs))
            vital_per.append(len(vitals))
            # Mirror the loader: each source is cut to note_char_per_visit /
            # n_sources before the two are concatenated.
            budget = max(1, args.note_char_per_visit // max(len(v["notes"]), 1))
            kept = [t[:budget] for t in v["notes"].values() if t.strip()]
            text = " ".join(v["notes"].values()).strip()
            note_chars.append(sum(len(t) for t in kept))
            if not text:
                empty_note += 1
    print(f"visit lịch sử: {n_visits}  ({n_visits / n:.2f} / sample)")
    print(f"  ICD    {statistics.mean(icd_per):.2f} mã/visit | vocab {len(vocab)} mã "
          f"| top-256 phủ {sum(v for k, v in code_freq.most_common(256)) / max(sum(code_freq.values()), 1) * 100:.1f}% lượt xuất hiện")
    print(f"  labs   {statistics.mean(lab_per):.2f} giá trị/visit | visit có >=1 lab: "
          f"{pct(sum(1 for x in lab_per if x), n_visits)}")
    print(f"  vitals {statistics.mean(vital_per):.2f} giá trị/visit | visit có >=1 vital: "
          f"{pct(sum(1 for x in vital_per if x), n_visits)}")
    print(f"  notes  visit có note: {pct(n_visits - empty_note, n_visits)} | sau khi loader cắt "
          f"({args.note_char_per_visit} ký tự/visit): median {statistics.median(note_chars):.0f}, "
          f"p90 {np.percentile(note_chars, 90):.0f} ký tự")
    over = sum(1 for c in note_chars if c / args.chars_per_token > args.max_note_tokens)
    print(f"         ước lượng vượt {args.max_note_tokens} token: {pct(over, n_visits)}")
    if sum(1 for x in lab_per if x) / n_visits < 0.35:
        warn(f"Chỉ {pct(sum(1 for x in lab_per if x), n_visits)} visit có lab. Kênh lab gần như rỗng — "
             "chạy thêm biến thể vitals (đổi data.lab_names) để kiểm tra kênh structured có đóng góp gì không.")
    if over / n_visits > 0.25:
        warn(f"{pct(over, n_visits)} visit vượt ngân sách token — cân nhắc hạ note_char_per_visit.")

    # --------------------------------------------------------- tags/features
    head("5. HARD-NEGATIVE TAG & TARGET-LIKE FEATURE")
    tags: Counter = Counter()
    for s in samples:
        for k, v in s["hard_negative_tags"].items():
            if v:
                tags[k] += 1
    for k in ("prior_stroke_or_tia", "prior_intracranial_hemorrhage", "prior_sah_subdural",
              "traumatic_hemorrhage", "stroke_ruleout_language", "focal_neuro_symptom_without_target",
              "note_mentions_stroke_but_no_target", "high_vascular_burden", "severe_renal_burden",
              "hard_negative_candidate"):
        print(f"  {k:<38}{tags.get(k, 0):>7}{pct(tags.get(k, 0), n):>8}")
    cand = tags.get("hard_negative_candidate", 0) / n * 100
    print(f"  -> hard_negative_candidate {cand:.1f}%  [MIMIC {MIMIC_REF['hard_negative_candidate']}%]")
    if not (55 <= cand <= 78):
        warn(f"hard_negative_candidate = {cand:.1f}%, lệch xa MIMIC ({MIMIC_REF['hard_negative_candidate']}%). "
             "L_rank sẽ không còn chọn lọc; chỉnh CANDIDATE_TAGS trong builder.")

    tlf: Counter = Counter()
    n_tlf_visits = 0
    for s in samples:
        for v in s["input_visits"]:
            n_tlf_visits += 1
            for k, val in (v.get("target_like_features") or {}).items():
                if val:
                    tlf[k] += 1
    print("\n  target_like_features (mức visit, là input hợp lệ của model):")
    for k, c in sorted(tlf.items(), key=lambda kv: -kv[1]):
        print(f"    {k:<36}{c:>7}{pct(c, n_tlf_visits):>8}")
    if not tlf:
        warn("target_like_features rỗng hoàn toàn — loader sẽ rơi về fallback tiếng Anh, historical stream mù.")

    # ------------------------------------------------------------- leakage
    head("6. KIỂM TRA RÒ RỈ ĐỘC LẬP (không tin builder)")
    v = Counter()
    for s in samples:
        it = datetime.strptime(s["index_time"], "%Y-%m-%d %H:%M:%S")
        for visit in s["input_visits"]:
            if datetime.strptime(visit["admit_time"], "%Y-%m-%d %H:%M:%S") >= it:
                v["input_admit_at_or_after_index"] += 1
            d = visit["discharge_time"]
            if d is None or datetime.strptime(d, "%Y-%m-%d %H:%M:%S") >= it:
                v["input_discharge_missing_or_at_or_after_index"] += 1
            if visit["visit_id"] == s["index_visit_id"]:
                v["index_visit_inside_history"] += 1
            for text in visit["notes"].values():
                if SCHEDULING_RE.search(text):
                    v["scheduling_language_remaining"] += 1
            for banned in ("treatmentEndTypeName", "treatmentResultName", "treatmentDirection",
                           "icdCode", "outCode", "endCode"):
                if banned in visit:
                    v["outcome_field_in_input_visit"] += 1
        d2e = s["event"]["days_to_event"]
        if d2e is not None and d2e <= 0:
            v["event_not_strictly_after_index"] += 1
        for key in ("stroke_180d", "stroke_365d"):
            if s["label_masks"][key]:
                v["unobservable_horizon_unmasked"] += 1
    for k in ("input_admit_at_or_after_index", "input_discharge_missing_or_at_or_after_index",
              "index_visit_inside_history", "scheduling_language_remaining",
              "outcome_field_in_input_visit", "event_not_strictly_after_index",
              "unobservable_horizon_unmasked"):
        mark = "OK " if v[k] == 0 else "!! "
        print(f"  {mark}{k:<52}{v[k]:>8}")
        if v[k]:
            warn(f"RÒ RỈ: {k} = {v[k]}. Không train cho tới khi về 0.")

    # split hygiene
    split_of: dict[int, set] = {}
    for s in samples:
        split_of.setdefault(s["patient_id"], set()).add(s.get("split"))
    straddle = sum(1 for x in split_of.values() if len(x) > 1)
    print(f"  {'OK ' if straddle == 0 else '!! '}patient nằm ở nhiều split{'':<28}{straddle:>8}")
    if straddle:
        warn(f"{straddle} bệnh nhân nằm ở nhiều split -> rò rỉ giữa train/test.")

    # ---------------------------------------------------- selection artefact
    head("7. THIÊN LỆCH CHỌN MẪU")
    last = [s for s in samples if s.get("is_last_visit")]
    for key in HORIZONS[:3]:
        o_l = sum(s["label_masks"][key] for s in last)
        p_l = sum(s["labels"][key] for s in last if s["label_masks"][key])
        o_n = sum(s["label_masks"][key] for s in samples if not s.get("is_last_visit"))
        p_n = sum(s["labels"][key] for s in samples if not s.get("is_last_visit") and s["label_masks"][key])
        print(f"  {key:<14} lượt-cuối {p_l}/{o_l} ({p_l / o_l * 100 if o_l else 0:.2f}%)   "
              f"không-phải-cuối {p_n}/{o_n} ({p_n / o_n * 100 if o_n else 0:.2f}%)")
    print(f"  sample là lượt cuối của bệnh nhân: {len(last)} ({pct(len(last), n)})")
    warn("Sample là lượt cuối luôn âm tính về mặt cấu trúc (không có lượt sau để làm sự kiện). "
         "Đây là kiểm duyệt hành chính, đúng cả với MIMIC, nhưng tỷ lệ ở đây cao hơn — "
         "phải báo cáo metric phân tầng theo is_last_visit.")

    # ------------------------------------------------------------- verdict
    head("KẾT LUẬN")
    blocking = [w for w in warnings if w.startswith("RÒ RỈ")]
    print(f"{len(warnings)} cảnh báo, {len(blocking)} loại chặn train\n")
    for i, w in enumerate(warnings, 1):
        print(f"{i:2d}. {w}")
    print()
    if blocking:
        print("VERDICT: KHÔNG dùng được — còn rò rỉ.")
        raise SystemExit(1)
    print("VERDICT: dùng được cho HACED. Các cảnh báo trên là đặc tính dữ liệu cần công bố, không phải lỗi.")


if __name__ == "__main__":
    main()
