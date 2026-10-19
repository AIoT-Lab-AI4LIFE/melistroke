#!/usr/bin/env python3
"""Paired REF/M1 report from frozen OOF/calibration artifacts, not new fitting.

Counts are pooled OOF; discrimination and probability metrics are mean-fold.
Optional case XAI replays real checkpoints locally. It never changes models,
cohort, calibrators, thresholds, or the production application.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import base64
import copy
import hashlib
import html
import itertools
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.haced.calibration import apply_platt, monotone_probabilities

BASE = ROOT / "results/haced/stroke_internal_admission_v3"
COHORT = ROOT / "data/internal_stroke_admission_v3/patients_multihorizon.jsonl"
RUNS = {"REF": "HACED_Internal_Admission_PhoBERT_Scratch_5Fold",
        "M1": "HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold"}
HORIZONS = (7, 30, 90)
POLICY = "PLATT_PAV_VAL_F1"
VARIANTS = ("RAW_05", "PLATT_PAV_05", POLICY)
BLUE, GREEN, RED, ORANGE = "#42688e", "#168477", "#c94c4c", "#dd9139"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def digest(path):
    out = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            out.update(block)
    return out.hexdigest()


def serial(value):
    if isinstance(value, dict): return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [serial(v) for v in value]
    if isinstance(value, np.ndarray): return serial(value.tolist())
    if isinstance(value, (np.integer, np.bool_)): return value.item()
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    return value


def write_json(path, data):
    Path(path).write_text(json.dumps(serial(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def ratio(a, b):
    return float(a / b) if b else 0.


def counts(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp, fn, tn = (int((y & pred).sum()), int((~y & pred).sum()),
                      int((y & ~pred).sum()), int((~y & ~pred).sum()))
    return {"n": len(y), "positive": int(y.sum()), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision": ratio(tp, tp + fp), "Recall": ratio(tp, tp + fn),
            "Specificity": ratio(tn, tn + fp), "FPR": ratio(fp, tn + fp),
            "F1": ratio(2 * tp, 2 * tp + fp + fn), "alert_rate": ratio(tp + fp, len(y))}


def transitions(y, old, new):
    y, old, new = map(lambda a: np.asarray(a, dtype=bool), (y, old, new))
    return {"FN_to_TP": int((y & ~old & new).sum()), "TP_to_FN": int((y & old & ~new).sum()),
            "both_FN": int((y & ~old & ~new).sum()), "both_TP": int((y & old & new).sum()),
            "FP_to_TN": int((~y & old & ~new).sum()), "TN_to_FP": int((~y & ~old & new).sum()),
            "both_FP": int((~y & old & new).sum()), "both_TN": int((~y & ~old & ~new).sum())}


def load_inputs(base=BASE, cohort=COHORT):
    records = [json.loads(line) for line in Path(cohort).open()]
    filtered = [r for r in records if any(r["label_masks"].values())]
    by_id = {str(r["sample_id"]): r for r in records}
    cohort_hash = digest(cohort)
    frames, params, metrics, receipts = {}, {}, [], []
    for model, name in RUNS.items():
        path = Path(base) / name / "calibration_diagnostic"
        manifest = json.loads((path / "manifest.json").read_text())
        if not manifest["complete_5fold"] or sorted(manifest["folds"]) != list(range(1, 6)):
            raise ValueError("Five complete folds required.")
        parts = []
        for fold in range(1, 6):
            cp = path / f"calibrator_fold_{fold}.json"
            p = json.loads(cp.read_text())
            if p["fit_partition"] != "val" or p["test_used_for_fitting"] is not False:
                raise ValueError("Calibration must be validation-only.")
            if p["provenance"]["cohort_sha256"] != cohort_hash:
                raise ValueError("Cohort changed since calibration.")
            params[model, fold] = p
            d = pd.read_csv(path / f"calibrated_predictions_fold_{fold}.csv",
                            dtype={"sample_id": str, "patient_id": str}).sort_values("idx").reset_index(drop=True)
            exports = {}
            for part in ("val", "test"):
                csv = path / "exports" / part / f"preds_fold_{fold}.csv"
                receipt = json.loads((csv.parent / f"export_fold_{fold}.json").read_text())
                if receipt.get("csv_sha256") != digest(csv):
                    raise ValueError("Calibration export checksum mismatch.")
                if receipt.get("signature", receipt) != p["provenance"]:
                    raise ValueError("Export/calibrator provenance mismatch.")
                exports[part] = pd.read_csv(csv, dtype={"sample_id": str, "patient_id": str}).sort_values("idx").reset_index(drop=True)
            if set(exports["val"].patient_id) & set(exports["test"].patient_id):
                raise ValueError("Validation/test patient leakage.")
            identity = ["idx", "sample_id", "patient_id"] + [f"{a}_stroke_{h}d" for h in HORIZONS for a in ("y_true", "mask")]
            pd.testing.assert_frame_equal(d[identity], exports["test"][identity], check_dtype=False)
            cp_test = monotone_probabilities(np.column_stack([
                apply_platt(exports["test"][f"logit_stroke_{h}d"], p["parameters"][f"stroke_{h}d"])
                for h in HORIZONS]))
            for j, h in enumerate(HORIZONS):
                key = f"stroke_{h}d"
                if not d[f"mask_{key}"].isin([0, 1]).all() or not d[f"y_true_{key}"].isin([0, 1]).all():
                    raise ValueError("Nonbinary labels/masks.")
                for variant in VARIANTS:
                    prob = d[f"{variant}_prob_{key}"].to_numpy()
                    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
                        raise ValueError("Invalid probability.")
                    threshold = p["validation_thresholds"][f"{variant}/{key}"]
                    np.testing.assert_array_equal(prob >= threshold, d[f"{variant}_pred_{key}"])
                np.testing.assert_allclose(cp_test[:, j], d[f"{POLICY}_prob_{key}"], atol=1e-12, rtol=1e-10)
                d[f"threshold_{key}"] = p["validation_thresholds"][f"{POLICY}/{key}"]
                d[f"raw_logit_{key}"] = exports["test"][f"logit_{key}"]
            d["fold"] = fold
            parts.append(d)
            receipts.append({"model": model, "fold": fold, "calibrator_sha256": digest(cp),
                             "checkpoint_sha256": p["provenance"]["checkpoint_sha256"]})
        f = pd.concat(parts).sort_values("idx").reset_index(drop=True)
        if not f.idx.is_unique or not f.sample_id.is_unique or f.groupby("patient_id").fold.nunique().max() != 1:
            raise ValueError("Duplicate OOF rows or non-grouped outer folds.")
        for row in f.itertuples():
            r = filtered[row.idx]
            if row.sample_id != str(r["sample_id"]) or row.patient_id != str(r["patient_id"]):
                raise ValueError("Canonical index/identity mismatch.")
            for h in HORIZONS:
                k = f"stroke_{h}d"
                if getattr(row, f"mask_{k}") != r["label_masks"][k] or getattr(row, f"y_true_{k}") != r["labels"][k]:
                    raise ValueError("Canonical outcome mismatch.")
        frames[model] = f
        m = pd.read_csv(path / "metrics_by_fold.csv"); m["model"] = model; metrics.append(m)
    required = ["idx", "sample_id", "patient_id", "fold"] + [f"{p}_stroke_{h}d" for h in HORIZONS for p in ("y_true", "mask")]
    pd.testing.assert_frame_equal(frames["REF"][required], frames["M1"][required], check_dtype=False)
    for fold in range(1, 6):
        contract = json.loads((Path(base) / RUNS["M1"] / "results" / f"m1_contract_fold_{fold}.json").read_text())
        if contract["cohort_sha256"] != cohort_hash: raise ValueError("M1 contract cohort mismatch.")
        groups = [{str(filtered[i]["patient_id"]) for i in contract[f"{p}_idx"]} for p in ("train", "val", "test")]
        if any(a & b for a, b in itertools.combinations(groups, 2)): raise ValueError("Train/val/test leakage.")
        for model in RUNS:
            path = Path(base) / RUNS[model] / "calibration_diagnostic/exports"
            for part in ("val", "test"):
                d = pd.read_csv(path / part / f"preds_fold_{fold}.csv")
                if set(d.idx) != set(contract[f"{part}_idx"]): raise ValueError("Different validation/test partitions.")
    rows = []
    for sid in frames["REF"].sample_id:
        r = by_id[sid]; vs = r["input_visits"][-50:]; last = vs[-1]
        rows.append({"sample_id": sid, "prior_acute": any(v.get("acute_stroke_admission") is True for v in vs),
                     "n_history": len(vs), "has_labs": any(l.get("value") is not None for v in vs for l in v.get("labs", [])),
                     "gap_days": (pd.Timestamp(r["index_time"]) - pd.Timestamp(last["discharge_time"])).total_seconds() / 86400,
                     "event_days": r["event"].get("days_to_event"), "event_subtype": r["event"].get("first_event_subtype")})
    features = pd.DataFrame(rows)
    for model in frames: frames[model] = frames[model].merge(features, on="sample_id", validate="one_to_one")
    return frames, by_id, params, pd.concat(metrics, ignore_index=True), receipts


def masks(f):
    return {"Tất cả": np.ones(len(f), bool), "Có prior-acute": f.prior_acute.to_numpy(),
            "Không ghi nhận prior-acute": ~f.prior_acute.to_numpy(), "1 encounter": f.n_history.eq(1).to_numpy(),
            "2+ encounter": f.n_history.ge(2).to_numpy(), "Không có labs": ~f.has_labs.to_numpy(),
            "Có labs": f.has_labs.to_numpy(), "Gap ≤7d": f.gap_days.le(7).to_numpy(),
            "Gap 7–30d": f.gap_days.gt(7).to_numpy() & f.gap_days.le(30).to_numpy(),
            "Gap >30d": f.gap_days.gt(30).to_numpy()}


def summarize(frames, out):
    overall, groups, changes, capacity, timing = [], [], [], [], []
    for model, f in frames.items():
        for h in HORIZONS:
            key = f"stroke_{h}d"; obs = f[f"mask_{key}"].eq(1).to_numpy()
            for variant in VARIANTS:
                y = f.loc[obs, f"y_true_{key}"]; p = f.loc[obs, f"{variant}_pred_{key}"]
                overall.append({"model": model, "horizon": h, "variant": variant, **counts(y, p)})
            for group, gm in masks(f).items():
                d = f.loc[obs & gm]; vals = []
                for _, part in d.groupby("fold"):
                    y = part[f"y_true_{key}"]; s = part[f"raw_logit_{key}"]
                    if y.nunique() == 2: vals.append((roc_auc_score(y, s), average_precision_score(y, s)))
                groups.append({"model": model, "horizon": h, "group": group,
                               "AUC": np.mean([v[0] for v in vals]) if vals else np.nan,
                               "AP": np.mean([v[1] for v in vals]) if vals else np.nan,
                               "supported_folds": len(vals), **counts(d[f"y_true_{key}"], d[f"{POLICY}_pred_{key}"])})
            d = f.loc[obs]; selected = []
            for _, part in d.groupby("fold"):
                selected.extend(part.sort_values([f"raw_logit_{key}", "idx"], ascending=[False, True]).head(int(.2 * len(part))).index)
            selected = d.index.isin(selected)
            for group, gm in masks(d).items():
                y = d[f"y_true_{key}"].to_numpy(bool)
                capacity.append({"model": model, "horizon": h, "group": group, "n": int(gm.sum()),
                                 "positive": int((gm & y).sum()), "selected": int((gm & selected).sum()),
                                 "TP": int((gm & selected & y).sum()), "FP": int((gm & selected & ~y).sum())})
            y = d[f"y_true_{key}"].to_numpy(bool); p = d[f"{POLICY}_pred_{key}"].to_numpy(bool)
            for group, gm in {"Event tại index": d.event_days.eq(0).to_numpy() & y,
                              "Event sau index": d.event_days.gt(0).to_numpy() & y,
                              "Âm horizon nhưng event muộn hơn": d.event_days.gt(h).to_numpy() & ~y,
                              "Âm horizon, không ghi nhận event muộn": d.event_days.isna().to_numpy() & ~y}.items():
                timing.append({"model": model, "horizon": h, "group": group, **counts(y[gm], p[gm])})
    for h in HORIZONS:
        k = f"stroke_{h}d"; obs = frames["REF"][f"mask_{k}"].eq(1)
        for group, gm in masks(frames["REF"]).items():
            m = obs & gm
            changes.append({"horizon": h, "group": group, "n": int(m.sum()),
                            **transitions(frames["REF"].loc[m, f"y_true_{k}"],
                                          frames["REF"].loc[m, f"{POLICY}_pred_{k}"],
                                          frames["M1"].loc[m, f"{POLICY}_pred_{k}"])})
    tables = {"overall_pooled": overall, "subgroups": groups, "paired_transitions": changes,
              "same_budget": capacity, "event_timing": timing}
    for name, rows in tables.items():
        tables[name] = pd.DataFrame(rows); tables[name].to_csv(out / f"{name}.csv", index=False)
    return tables


def validate_tables(tables,metrics):
    """Reconcile recomputed confusion with saved fold metrics and paired changes."""
    overall=tables['overall_pooled']
    if not (overall[['TP','FP','FN','TN']].sum(axis=1)==overall.n).all():
        raise ValueError('Confusion counts do not partition observed samples.')
    for r in overall.itertuples():
        m=metrics.loc[metrics.model.eq(r.model)&metrics.horizon.eq(f'stroke_{r.horizon}d')&metrics.variant.eq(r.variant)]
        if set(m.fold)!=set(range(1,6)) or len(m)!=5:raise ValueError('Incomplete saved fold metrics.')
        for key in ['TP','FP','FN','TN']:
            if int(m[key].sum())!=getattr(r,key):raise ValueError('Saved/recomputed confusion differs.')
    t=tables['paired_transitions'];keys=['FN_to_TP','TP_to_FN','both_FN','both_TP','FP_to_TN','TN_to_FP','both_FP','both_TN']
    if not (t[keys].sum(axis=1)==t.n).all():raise ValueError('Transitions do not partition samples.')
    for r in t[t.group.eq('Tất cả')].itertuples():
        a=overall.loc[overall.model.eq('REF')&overall.horizon.eq(r.horizon)&overall.variant.eq(POLICY)].iloc[0]
        b=overall.loc[overall.model.eq('M1')&overall.horizon.eq(r.horizon)&overall.variant.eq(POLICY)].iloc[0]
        if b.TP-a.TP!=r.FN_to_TP-r.TP_to_FN or b.FP-a.FP!=r.TN_to_FP-r.FP_to_TN:
            raise ValueError('Paired changes do not reconcile with confusion.')


def weighted_scores(y, s, w):
    order = np.argsort(s, kind="stable"); a, z = y[order], s[order]; v = w[:, order]
    start = np.r_[0, np.flatnonzero(np.diff(z) != 0) + 1]
    pos = np.add.reduceat(v * a, start, axis=1); neg = np.add.reduceat(v * (1-a), start, axis=1)
    auc = (pos * (neg.cumsum(1) - .5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))
    pos, neg = pos[:, ::-1], neg[:, ::-1]; cp, ct = pos.cumsum(1), (pos + neg).cumsum(1)
    precision = np.divide(cp, ct, out=np.zeros_like(cp), where=ct > 0)
    ap = (precision * pos).sum(1) / pos.sum(1)
    return auc, ap


def bootstrap(frames, repeats, out):
    all_values = {model: {metric: np.zeros(repeats) for metric in ("AUC", "AP", "F1", "Brier")}
                  for model in frames}
    points = {model: {metric: 0. for metric in ("AUC", "AP", "F1", "Brier")} for model in frames}
    for fold in range(1, 6):
        old = frames["REF"]; part = old.loc[old.fold.eq(fold)]
        u, inv = np.unique(part.patient_id, return_inverse=True)
        rng = np.random.default_rng(71642 + fold)
        w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=repeats)[:, inv].astype(float)
        for h in HORIZONS:
            key = f"stroke_{h}d"; obs = part[f"mask_{key}"].eq(1).to_numpy(); wo = w[:, obs]
            y = part.loc[obs, f"y_true_{key}"].to_numpy(float)
            for model, f in frames.items():
                d = f.loc[f.fold.eq(fold)].loc[obs]
                s = d[f"raw_logit_{key}"].to_numpy(); p = d[f"{POLICY}_pred_{key}"].to_numpy(float)
                prob = d[f"{POLICY}_prob_{key}"].to_numpy()
                auc, ap = weighted_scores(y, s, wo)
                tp, fp, fn = wo @ (p*y), wo @ (p*(1-y)), wo @ ((1-p)*y)
                vals = {"AUC": auc, "AP": ap, "F1": np.divide(2*tp, 2*tp+fp+fn, out=np.zeros_like(tp), where=2*tp+fp+fn>0),
                        "Brier": (wo @ ((prob-y)**2)) / wo.sum(1)}
                exact = {"AUC": roc_auc_score(y, s), "AP": average_precision_score(y, s),
                         "F1": counts(y, p)["F1"], "Brier": np.mean((prob-y)**2)}
                for metric in vals:
                    all_values[model][metric] += vals[metric] / 15
                    points[model][metric] += exact[metric] / 15
    rows = []
    for metric in points["REF"]:
        delta = all_values["M1"][metric] - all_values["REF"][metric]
        lo, hi = np.quantile(delta, [.025, .975])
        rows.append({"metric": metric, "REF": points["REF"][metric], "M1": points["M1"][metric],
                     "delta": points["M1"][metric]-points["REF"][metric], "CI_low": lo, "CI_high": hi,
                     "repeats": repeats})
    result = pd.DataFrame(rows); result.to_csv(out / "paired_patient_bootstrap.csv", index=False)
    return result


def figsave(fig, out, name):
    for extension in ("png", "svg"):
        fig.savefig(out / "figures" / f"{name}.{extension}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def architecture_plot(out):
    fig, ax = plt.subplots(figsize=(14, 6)); ax.set(xlim=(0, 14), ylim=(0, 6)); ax.axis("off")
    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.1", fc=color, ec="#b6c5d2"))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=10)
    box(.2, 3.4, 3.4, 1.6, "ĐẦU VÀO CŨ\nICD + 15 labs/masks + demographic\nNote Việt → PhoBERT", "#edf2f8")
    box(.2, .5, 3.4, 2.1, "M1 BỔ SUNG 91 FEATURE / VISIT\n7 thời gian + 24 vitals + 60 lab-context\nSBP, DBP, pulse, BMI\nMissingness / freshness / delta", "#e3f4ed")
    box(4.2, 3.4, 3.4, 1.6, "TIME FIX TRONG DATASET\nRecency neo vào index thật\nNgày lẻ + tuổi cập nhật tới index", "#e3f4ed")
    box(4.2, .5, 3.4, 2.1, "MỞ RỘNG NHẸ KIẾN TRÚC\ns′ₜ = sₜ + Wₘ₁xₜ\nLinear 91 → 64, không bias\nKhởi tạo zero; +5.824 tham số", "#e3f4ed")
    box(8.2, 2.7, 2.3, 2.1, "HACED GIỮ NGUYÊN\nNote–structure fusion\nChronic GRU\nAcute residual\nGate theo horizon", "#edf2f8")
    box(11.1, 2.7, 2.4, 2.1, "HEAD / LOSS CŨ\nMasked BCE + rank\n+ monotonic + gate prior\n7 / 30 / 90 ngày", "#edf2f8")
    box(8.2, .4, 5.3, 1.4, "SAU TRAINING, NGOÀI KIẾN TRÚC HACED\nPlatt từng fold/horizon → PAV → threshold F1\nFit trên validation; đánh giá test không fit lại", "#fff3df")
    for a, b in [((3.7, 4.2), (4.05, 4.2)), ((3.7, 1.6), (4.05, 1.6)), ((7.7, 4.2), (8.05, 4.0)),
                 ((7.7, 1.6), (8.05, 3.2)), ((10.6, 3.7), (10.95, 3.7)), ((12.2, 2.6), (12.2, 1.9))]:
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#526577", "lw": 1.8})
    ax.text(7, 5.65, "M1 = sửa input/time contract + adapter đặc trưng nhỏ; không thay lõi acute–chronic", ha="center", fontsize=14, weight="bold")
    figsave(fig, out, "00_what_changed")


def confusion_plot(tables, out, tuned_only=False):
    table = tables["overall_pooled"]
    setups = [("REF", "RAW_05", "REF · raw cutoff 0,5"), ("M1", "RAW_05", "M1 · raw cutoff 0,5"),
              ("REF", POLICY, "REF · calibrated + val-F1"), ("M1", POLICY, "M1 · calibrated + val-F1")]
    if tuned_only:setups=setups[2:]
    fig, axes = plt.subplots(len(setups), 3, figsize=(13, 3.25*len(setups)))
    for i, (model, variant, name) in enumerate(setups):
        for j, h in enumerate(HORIZONS):
            r = table.loc[table.model.eq(model) & table.variant.eq(variant) & table.horizon.eq(h)].iloc[0]
            matrix = np.array([[r.TN, r.FP], [r.FN, r.TP]], dtype=int)
            frac = matrix / matrix.sum(1, keepdims=True)
            ax = axes[i, j]; ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
            for row, col in itertools.product(range(2), repeat=2):
                ax.text(col, row, f"{['TN','FP','FN','TP'][row*2+col]} {matrix[row,col]:,}\n{frac[row,col]:.1%}",
                        ha="center", va="center", color="white" if frac[row,col]>.55 else "#152f4b", fontsize=12)
            ax.set(xticks=[0,1], xticklabels=["Dự đoán −", "Dự đoán +"], yticks=[0,1], yticklabels=["Nhãn −", "Nhãn +"])
            ax.set_title(f"{name}\n{h}d · P={r.Precision:.3f}  R={r.Recall:.3f}  F1={r.F1:.3f}", fontsize=10)
    fig.suptitle("Confusion matrix gộp OOF · màu/% chuẩn hóa theo từng hàng nhãn thật", fontsize=15, y=1.01)
    fig.tight_layout(h_pad=2.5); figsave(fig, out, "01_confusion_tuned_only" if tuned_only else "01_confusion_before_after")


def changes_plot(tables, out):
    changes = tables["paired_transitions"].query("group == 'Tất cả'").set_index("horizon")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for j, h in enumerate(HORIZONS):
        r = changes.loc[h]
        for i, (names, labels) in enumerate([(["FN_to_TP", "TP_to_FN", "both_FN"], ["Sửa FN → TP", "Sai thêm TP → FN", "Cả hai vẫn FN"]),
                                           (["FP_to_TN", "TN_to_FP", "both_FP"], ["Sửa FP → TN", "Sai thêm TN → FP", "Cả hai vẫn FP"])]):
            ax=axes[i,j]; values=[r[n] for n in names]
            ax.barh(np.arange(3), values, color=[GREEN,ORANGE,RED]); ax.invert_yaxis()
            ax.set_yticks(np.arange(3), labels); ax.set_xlim(0, max(values)*1.25+1)
            for k,v in enumerate(values): ax.text(v+2,k,str(v),va="center",fontsize=11)
            ax.set_title(f"{h} ngày · {'ca dương' if i==0 else 'ca âm'}")
    fig.suptitle("Đổi từ REF sang M1: sửa được ai, làm sai thêm ai?\nCả hai đều calibrated + threshold validation-only; cùng sample", y=1.03, fontsize=14)
    fig.tight_layout(); figsave(fig,out,"02_paired_errors")


def subgroup_plot(tables, out):
    g=tables["subgroups"]; labels=["Có prior-acute","Không ghi nhận prior-acute","1 encounter","2+ encounter","Không có labs","Có labs"]
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for j,h in enumerate(HORIZONS):
        a=g[g.model.eq("REF") & g.horizon.eq(h)].set_index("group").loc[labels]
        b=g[g.model.eq("M1") & g.horizon.eq(h)].set_index("group").loc[labels]
        delta=b.AUC-a.AUC; ax=axes[0,j]
        ax.barh(np.arange(len(labels)),delta,color=[GREEN if v>=0 else RED for v in delta]);ax.axvline(0,color="#789",lw=.8)
        ax.set_yticks(np.arange(len(labels)),labels if j==0 else [f"n={n}" for n in a.n]);ax.invert_yaxis();ax.set_title(f"{h}d · Δ AUROC (M1 − REF)")
        for i,v in enumerate(delta):ax.text(v+(.001 if v>=0 else -.001),i,f"{v:+.3f}",ha="left" if v>=0 else "right",va="center",fontsize=9)
        ax.set_xlim(min(-.03,float(delta.min())-.025),max(.07,float(delta.max())+.025))
        ax=axes[1,j]
        for i,label in enumerate(labels):
            x=(b.loc[label,"FPR"]-a.loc[label,"FPR"])*100;y=(b.loc[label,"Recall"]-a.loc[label,"Recall"])*100
            ax.scatter(x,y,s=70,c=GREEN if i==0 else BLUE);ax.annotate(str(i+1),(x,y),xytext=(4,3),textcoords="offset points")
        ax.axhline(0,color="#999",lw=.8);ax.axvline(0,color="#999",lw=.8)
        ax.set(xlabel="Δ FPR (điểm %)",ylabel="Δ Recall (điểm %)",title="Sau tuning: gain có kèm thêm false alarm?")
    fig.suptitle("Nhóm hưởng lợi không đồng đều · 1 prior / 2 no-prior / 3 one / 4 multi / 5 no-labs / 6 labs\nAUROC: mean-fold; Recall/FPR: pooled OOF; phân tích mô tả, chưa phải tác động nhân quả",y=1.04,fontsize=12)
    fig.tight_layout();figsave(fig,out,"03_subgroups_and_tradeoffs")


def calibration_plot(frames, metrics, out):
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for j,h in enumerate(HORIZONS):
        key=f"stroke_{h}d";ax=axes[0,j];ax.plot([0,1],[0,1],"--",color="#aaa")
        for model,variant,label,color in [("M1","RAW_05","M1 raw",ORANGE),("REF",POLICY,"REF calibrated",BLUE),("M1",POLICY,"M1 calibrated",GREEN)]:
            f=frames[model];d=f[f[f"mask_{key}"].eq(1)];s=d[f"{variant}_prob_{key}"].to_numpy();y=d[f"y_true_{key}"].to_numpy()
            # Descriptive pooled reliability of different fold-specific models.
            bins=np.minimum((s*10).astype(int),9);xs=[];ys=[];ns=[]
            for k in range(10):
                m=bins==k
                if m.sum()>=10:xs.append(s[m].mean());ys.append(y[m].mean());ns.append(m.sum())
            ax.plot(xs,ys,"o-",label=label,color=color,ms=4);ax.set(xlim=(0,1),ylim=(0,1),title=f"{h}d · reliability gộp (bin n≥10)",xlabel="Xác suất dự đoán",ylabel="Tỷ lệ event thực tế")
        if j==0:ax.legend(fontsize=8)
        d=metrics[metrics.model.eq("M1") & metrics.horizon.eq(key)];ax=axes[1,j]
        for k,variant in enumerate(VARIANTS):
            q=d[d.variant.eq(variant)];tp=q.TP.sum();fp=q.FP.sum()
            ax.bar(k,tp,color=GREEN,label="TP" if k==0 else None);ax.bar(k,fp,bottom=tp,color=ORANGE,label="FP" if k==0 else None)
            ax.text(k,tp+fp+8,f"{tp+fp}",ha="center",fontsize=10)
        ax.set_xticks(range(3),["Raw @0,5","Cal @0,5","Cal + val-F1"]);ax.set_ylabel("Số cảnh báo TP + FP");ax.set_title("Cùng M1: calibration ≠ threshold tuning")
        if j==0:ax.legend()
    fig.tight_layout();figsave(fig,out,"04_calibration_and_alerts")


def timing_plot(tables,out):
    d=tables['event_timing'];fig,axes=plt.subplots(2,3,figsize=(13,7));legend_handles=[];legend_labels=[]
    for j,h in enumerate(HORIZONS):
        for i,(groups,metric,colors) in enumerate([
            (['Event tại index','Event sau index'],'TP',[BLUE,GREEN]),
            (['Âm horizon, không ghi nhận event muộn','Âm horizon nhưng event muộn hơn'],'FP',[ORANGE,RED])]):
            ax=axes[i,j];bottom=np.zeros(2)
            for group,color in zip(groups,colors):
                values=[int(d.loc[d.model.eq(model)&d.horizon.eq(h)&d.group.eq(group),metric].iloc[0]) for model in RUNS]
                bars=ax.bar(range(2),values,bottom=bottom,label=group,color=color)
                if j==0:legend_handles.append(bars);legend_labels.append(group)
                for k,v in enumerate(values):
                    if v:ax.text(k,bottom[k]+(v/2 if v>=25 else v+8),str(v),ha='center',va='center',color='white' if v>=25 else color,fontsize=11)
                bottom+=values
            ax.set_xticks(range(2),list(RUNS));ax.set_title(f'{h}d · {metric} sau val-only tuning');ax.set_ylabel('Số mẫu')
            ax.set_ylim(0,max(bottom)*1.12)
    fig.legend(legend_handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=9)
    fig.suptitle('Tăng TP ở horizon ngắn chủ yếu đến từ event tại admission index, không phải delayed event\nFP vẫn phần lớn ở người chưa ghi nhận event muộn; follow-up ngoài hệ thống không được xác nhận',y=1.17,fontsize=12)
    fig.tight_layout(h_pad=3);figsave(fig,out,'07_event_timing')


def select_cases(frames, records, out, base=BASE):
    f=frames["REF"].copy();m=frames["M1"];used=set();cases=[]
    review_path=Path(base)/"m1_preflight/clinical_review_private.json"
    review=json.loads(review_path.read_text()) if review_path.exists() else []
    review_ids={str(x.get("visit_id")) for x in review if x.get("kind") == "stroke_definition_review"}
    episode_ids={str(x.get('visit_id')) for x in review if x.get('kind')=='close_acute_encounters'}
    def add(sid,h,label):
        if sid in used:return
        row=f.loc[f.sample_id.eq(sid)].iloc[0];r=records[sid];used.add(sid)
        cases.append({"case":chr(65+len(cases)),"selection":label,"sample_id":sid,"idx":int(row.idx),"fold":int(row.fold),
                      "horizon":h,"label":int(row[f"y_true_stroke_{h}d"]),"patient_id":str(row.patient_id),
                      "prior_acute":bool(row.prior_acute),"history_length":int(row.n_history),"gap_days":row.gap_days,
                      "event_days":row.event_days,"event_subtype":row.event_subtype,
                      "phenotype_review_flag":str(r['event'].get('first_event_visit_id')) in review_ids,
                      "episode_review_flag":str(r['event'].get('first_event_visit_id')) in episode_ids})
    for old,new,label in [(0,1,"FN → TP: M1 bắt thêm ca dương"),(1,0,"FP → TN: M1 giảm cảnh báo sai"),
                          (1,0,"TP → FN: M1 bỏ sót thêm"),(0,1,"TN → FP: M1 cảnh báo sai thêm")]:
        h=7;k=f"stroke_{h}d";y=1 if label.startswith(("FN","TP")) else 0
        keep=f[f"mask_{k}"].eq(1)&f[f"y_true_{k}"].eq(y)&f[f"{POLICY}_pred_{k}"].eq(old)&m[f"{POLICY}_pred_{k}"].eq(new)
        candidates=f.loc[keep].copy();candidates=candidates[~candidates.sample_id.isin(used)]
        candidates=candidates[candidates.sample_id.map(lambda sid:str(records[sid]['event'].get('first_event_visit_id')) not in review_ids)]
        # Illustrations only: prioritize large rank movement in the expected direction,
        # not a claim that these are representative samples or confirmed causes.
        ranks={n:x.groupby('fold')[f'raw_logit_{k}'].rank(pct=True) for n,x in frames.items()}
        candidates['rank_gain']=(ranks['M1']-ranks['REF']).loc[candidates.index]*(1 if y else -1)
        candidates=candidates.sort_values(['prior_acute','rank_gain'],ascending=[False,False])
        if len(candidates):add(candidates.iloc[0].sample_id,h,label)
    previous=Path(base)/"HACED_Internal_Admission_PhoBERT_F1ThresholdTuned_5Fold/error_analysis/cases_private.json"
    for c in json.loads(previous.read_text()):
        if c['case'] in ['Case 3','Case 5','Case 6']:
            add(str(c['sample_id']),int(c['horizon']),{'Case 3':'Ca FN cũ: prior stroke, event mới tại index',
                'Case 5':'Ca FP cũ: cảnh báo 7d nhưng event ngày 22','Case 6':'Ca FP cũ 90d: không event ghi nhận trong horizon'}[c['case']])
    for c in cases:
        key=f"stroke_{c['horizon']}d"
        r=records[c['sample_id']]
        text='\n'.join(str(v.get('notes_vi',{})) for v in r['input_visits']).lower()
        terms=['nhồi máu','di chứng','tái khám','tổn thương cũ','suy tim','bệnh cơ tim giãn',
               'không có dấu hiệu thần kinh khu trú','huyết khối','đái tháo đường',
               'xuất huyết não','chảy máu não','mổ phình mạch','tăng huyết áp','xơ gan','nói khó']
        c['history_literal_terms']=[term for term in terms if term in text]
        c['last_historical_vitals']={name:r['input_visits'][-1].get('vitals',{}).get(key)
            for name,key in [('SBP','bloodPressureMax'),('DBP','bloodPressureMin'),('Pulse','pulse'),('BMI','virBmi')]}
        for model,x in frames.items():
            row=x.loc[x.sample_id.eq(c['sample_id'])].iloc[0];obs=x[x.fold.eq(c['fold'])&x[f'mask_{key}'].eq(1)]
            rank=1+int((obs[f'raw_logit_{key}']>row[f'raw_logit_{key}']).sum())
            p=float(row[f'{POLICY}_prob_{key}']);threshold=float(row[f'threshold_{key}'])
            c[model]={"probability":p,"threshold":threshold,"prediction":int(p>=threshold),
                      "raw_logit":float(row[f'raw_logit_{key}']),"rank":rank,"rank_n":len(obs)}
    write_json(out/'cases_private.json',cases)
    return cases


def review_sensitivity(frames,records,out,base=BASE):
    path=Path(base)/'m1_preflight/clinical_review_private.json'
    if not path.exists():return
    flags=json.loads(path.read_text());rows=[]
    for kind in ['close_acute_encounters','stroke_definition_review']:
        ids={str(x['visit_id']) for x in flags if x['kind']==kind}
        a,b=frames['REF'],frames['M1']
        flagged=a.sample_id.map(lambda s:str(records[s]['event'].get('first_event_visit_id')) in ids)
        for h in HORIZONS:
            key=f'stroke_{h}d';obs=a[f'mask_{key}'].eq(1);y=a[f'y_true_{key}'].eq(1)
            old=a[f'{POLICY}_pred_{key}'].eq(1);new=b[f'{POLICY}_pred_{key}'].eq(1)
            rows.append({'review_kind':kind,'horizon':h,'positive_flagged_samples':int((obs&y&flagged).sum()),
                'FN_to_TP_flagged':int((obs&y&~old&new&flagged).sum()),
                'TP_to_FN_flagged':int((obs&y&old&~new&flagged).sum())})
    pd.DataFrame(rows).to_csv(out/'label_review_sensitivity.csv',index=False)


def case_plot(cases,out):
    fig,axes=plt.subplots(len(cases),2,figsize=(13,2.0*len(cases)),squeeze=False)
    for i,c in enumerate(cases):
        ax=axes[i,0]
        for j,model in enumerate(['REF','M1']):
            p=c[model]['probability'];t=c[model]['threshold'];ax.barh(j,p,color=BLUE if j==0 else GREEN,height=.5)
            ax.plot([t,t],[j-.35,j+.35],color='#222',lw=2)
            ax.text(min(p+.02,.95),j,f"p={p:.3f}; t={t:.3f}",va='center',fontsize=9)
        ax.set(xlim=(0,1.25),yticks=[0,1],yticklabels=['REF','M1']);ax.invert_yaxis()
        ax.set_title(f"{c['case']} · {c['selection']} · y={c['label']}, {c['horizon']}d",fontsize=10,loc='left')
        ax=axes[i,1]
        for j,model in enumerate(['REF','M1']):
            r=c[model];q=r['rank']/r['rank_n'];ax.scatter(q,j,c=BLUE if j==0 else GREEN,s=70)
            ax.annotate(f"hạng {r['rank']}/{r['rank_n']}",(q,j),xytext=(-8 if q>.7 else 8,0),
                        textcoords='offset points',ha='right' if q>.7 else 'left',va='center',fontsize=9)
        ax.axvline(.2,color='#999',ls='--');ax.set(xlim=(0,1.08),ylim=(1.5,-.5),yticks=[0,1],yticklabels=['REF','M1'])
        ax.set_title(f"Ưu tiên trong fold (trái = nguy cơ cao) · history={c['history_length']}, prior={int(c['prior_acute'])}",fontsize=9)
    axes[-1,0].set_xlabel('Xác suất calibrated; vạch đen = threshold của model/fold')
    axes[-1,1].set_xlabel('Phần thứ hạng từ đầu danh sách; nét đứt = top 20%')
    fig.tight_layout(h_pad=2);figsave(fig,out,'05_paired_case_studies')


def predict_cached(model,batch,hidden):
    import torch
    enc=model._encode_patient_state(batch,batch['time_intervals'],note_hidden=hidden)
    target=model.target_embedding(torch.zeros(enc['visit_fused'].size(0),dtype=torch.long,device=hidden.device))
    return model._predict_from_states(visit_states=enc['visit_fused'],base_state=enc['base_state'],
        visit_mask=batch['visit_mask'].bool(),recency_days=batch['time_intervals'].squeeze(-1),
        hist_features=batch.get('target_like_features'),target_embedding=target,
        hard_negative=batch.get('hard_negative'),has_any_note=batch.get('has_any_note'))


def run_case_xai(cases,records,params,out,base=BASE):
    """Exact 3-block Shapley inside M1; keeps all legacy inputs/time fixed.

    This is NOT the attribution of the REF→M1 performance difference: those
    models were trained separately. Zeroed feature blocks can be out of domain.
    """
    import gc
    import torch
    from transformers import AutoTokenizer
    from src.haced.benchmark import HACEDDataset,make_collate,build_haced_model,CANONICAL_RACE_CATEGORIES
    from src.haced.checkpoints import load_haced_checkpoint
    torch.set_num_threads(2)
    explain=[];checks=[];probe=[]
    groups={'time':slice(0,7),'vitals':slice(7,31),'lab_context':slice(31,91)}
    for fold in sorted({c['fold'] for c in cases}):
        contract=json.loads((Path(base)/RUNS['M1']/'results'/f'm1_contract_fold_{fold}.json').read_text())
        cfg=copy.deepcopy(contract['config']);cfg['model']['pretrained_kwargs']={'local_files_only':True}
        if len(contract['feature_names'])!=91:raise ValueError('Unexpected M1 feature schema.')
        tokenizer=AutoTokenizer.from_pretrained(cfg['model']['note_encoder_name'],local_files_only=True)
        collate=make_collate(tokenizer,max_reason_len=cfg['training'].get('max_reason_tokens',8),use_notes=True,
            max_note_len=cfg['training']['max_note_tokens'],note_mode='visit',max_note_chunks=cfg['training']['max_note_chunks'],
            note_word_segmenter=cfg['model']['note_word_segmenter'])
        selected=[c for c in cases if c['fold']==fold]; rr=[records[c['sample_id']] for c in selected]
        allkeys=cfg['data']['label_keys']
        common=dict(icd_codes=contract['icd_codes'],include_icd_other_bucket=contract['include_icd_other_bucket'],
            lab_names=contract['lab_names'],rationale_map={},max_visits=cfg['data']['max_visits'],use_rationale=False,
            lab_mean=contract['lab_mean'],lab_std=contract['lab_std'],normalize_labs=True,use_notes=True,
            note_sources=cfg['data']['note_sources'],note_char_per_visit=cfg['data'].get('note_char_per_visit'),
            note_text_key='notes_vi',note_mode='visit',horizon_days=[7,30,90,180,365],time_unit='days',
            visit_time_key=cfg['data'].get('visit_time_key','admit_time'),icd_source_prefix_size=cfg['data'].get('icd_source_prefix_size'),
            activate_other_for_residual_icd=cfg['data'].get('activate_other_for_residual_icd',False),
            m1_features='time_struct',m1_stats=contract['vital_stats'])
        ds=HACEDDataset(rr,[[r['labels'][k] for k in allkeys] for r in rr],[c['idx'] for c in selected],
            label_masks=[[r['label_masks'][k] for k in allkeys] for r in rr],**common)
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model=build_haced_model(cfg,len(contract['icd_codes'])+int(contract['include_icd_other_bucket']),
            len(contract['lab_names']),1+2+len(CANONICAL_RACE_CATEGORIES),output_dim=len(allkeys)).to(device)
        if tuple(model.m1_projection.weight.shape)!=(64,91) or model.m1_projection.weight.numel()!=5824:
            raise ValueError('Report architecture diagram must be updated for this adapter shape.')
        checkpoint=Path(base)/RUNS['M1']/'models'/f'haced_fold_{fold}_best.pth'
        if digest(checkpoint)!=params['M1',fold]['provenance']['checkpoint_sha256']:raise ValueError('Checkpoint changed.')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False);load_haced_checkpoint(model,saved,strict=True);del saved;model.eval()
        with torch.inference_mode():
            for i,c in enumerate(selected):
                b={k:v.to(device) if torch.is_tensor(v) else v for k,v in collate([ds[i]]).items()}
                hidden=model._encode_visit_notes(b['note_ids'],b['note_mask']);full=predict_cached(model,b,hidden)
                direct=model(b);hi=HORIZONS.index(c['horizon']);z=float(full['logits'][0,hi])
                if abs(z-c['M1']['raw_logit'])>2e-4:raise RuntimeError(f'Case {c["case"]}: archived logit reproduction failed.')
                if float((direct['logits']-full['logits']).abs().max())>2e-5:raise RuntimeError('Cached pathway mismatch.')
                # Calibrate all supported horizons before PAV: per-head mapping alone is not enough.
                probs=np.column_stack([apply_platt(full['logits'][0,j].cpu().numpy().reshape(1),params['M1',fold]['parameters'][f'stroke_{h}d']) for j,h in enumerate(HORIZONS)])
                reproduced=float(monotone_probabilities(probs)[0,hi])
                if abs(reproduced-c['M1']['probability'])>2e-5:raise RuntimeError('Calibrated case reproduction failed.')
                values={}
                for bits in range(8):
                    changed=dict(b);features=b['m1_features'].clone()
                    for j,section in enumerate(groups.values()):
                        if not bits&(1<<j):features[:,:,section]=0
                    changed['m1_features']=features;values[bits]=float(predict_cached(model,changed,hidden)['logits'][0,hi])
                attribution={}
                for j,name in enumerate(groups):
                    attribution[name]=sum(math.factorial(bits.bit_count())*math.factorial(2-bits.bit_count())/6 *
                        (values[bits|(1<<j)]-values[bits]) for bits in range(8) if not bits&(1<<j))
                error=abs(values[0]+sum(attribution.values())-values[7])
                if error>1e-5:raise RuntimeError('Shapley additivity failure.')
                # A note intervention contrasts added-feature effects with text reliance.
                no_note=dict(b);no_note['note_mask']=torch.zeros_like(b['note_mask']);no_note['has_any_note']=torch.zeros_like(b['has_any_note'])
                no_note_result=predict_cached(model,no_note,torch.zeros_like(hidden))
                no_note_z=float(no_note_result['logits'][0,hi])
                no_note_probs=np.column_stack([apply_platt(no_note_result['logits'][0,j].cpu().numpy().reshape(1),
                    params['M1',fold]['parameters'][f'stroke_{h}d']) for j,h in enumerate(HORIZONS)])
                no_note_p=float(monotone_probabilities(no_note_probs)[0,hi])
                explain.append({'case':c['case'],'fold':fold,'horizon':c['horizon'],'baseline_extra_features_zero_logit':values[0],
                    'full_logit':values[7],'shapley_extra_features':attribution,'additivity_error':error,
                    'delta_logit_if_notes_removed':no_note_z-values[7],
                    'calibrated_probability_if_notes_removed':no_note_p,
                    'prediction_if_notes_removed':int(no_note_p>=c['M1']['threshold'])})
                checks.append({'case':c['case'],'archived_logit_abs_difference':abs(z-c['M1']['raw_logit']),
                    'calibrated_probability_abs_difference':abs(reproduced-c['M1']['probability'])})
                shifted=copy.deepcopy(rr[i]);shifted['index_time']=(pd.Timestamp(shifted['index_time'])+pd.Timedelta(days=90)).isoformat()
                for mode in ['off','time_struct']:
                    options=dict(common,m1_features=mode);pdset=HACEDDataset([rr[i],shifted],np.zeros((2,5)),[0,1],label_masks=np.ones((2,5)),**options)
                    a,bb=pdset[0],pdset[1]
                    equal={k:bool(torch.equal(a[k],bb[k])) for k in ['time_intervals','elapsed_time','demo']}
                    if mode!='off':equal['m1_features']=bool(torch.equal(a['m1_features'],bb['m1_features']))
                    probe.append({'case':c['case'],'mode':mode,'index_shift_days':90,'equal_tensors':equal})
                print(f'Case XAI {c["case"]}: fold {fold}, strict replay passed',flush=True)
        del model,ds;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    explain.sort(key=lambda x:x['case'])
    write_json(out/'case_feature_xai.json',explain);write_json(out/'case_reproduction.json',checks);write_json(out/'index_time_probe.json',probe)
    write_json(out/'case_xai_manifest.json',{'cases_sha256':digest(out/'cases_private.json'),
        'checkpoint_hashes':{str(f):params['M1',f]['provenance']['checkpoint_sha256'] for f in sorted({c['fold'] for c in cases})}})
    fig,axes=plt.subplots(1,2,figsize=(13,max(5,len(explain)*.8)))
    for j,(name,color) in enumerate(zip(groups,[BLUE,GREEN,ORANGE])):
        axes[0].barh(np.arange(len(explain))+(j-1)*.22,[x['shapley_extra_features'][name] for x in explain],height=.22,label=name,color=color)
    axes[0].set_yticks(np.arange(len(explain)),[x['case'] for x in explain]);axes[0].axvline(0,c='#888');axes[0].invert_yaxis()
    axes[0].set(title='Exact Shapley: 3 khối feature M1 bổ sung',xlabel='Đóng góp logit so với 91 feature bằng zero');axes[0].legend(fontsize=9)
    axes[1].barh(np.arange(len(explain)),[x['delta_logit_if_notes_removed'] for x in explain],color=BLUE)
    axes[1].set_yticks(np.arange(len(explain)),[x['case'] for x in explain]);axes[1].axvline(0,c='#888');axes[1].invert_yaxis()
    axes[1].set(title='Can thiệp riêng: bỏ toàn bộ note Việt',xlabel='Δ logit khi bỏ note (khác game Shapley bên trái)')
    fig.suptitle('Giải thích computation của M1, không phải nguyên nhân bệnh hoặc attribution của Δ hiệu năng REF→M1\nGiữ các kênh cũ và corrected clocks khi zero feature; missing-input có thể ngoài phân bố',fontsize=11,y=1.03)
    fig.tight_layout();figsave(fig,out,'06_case_feature_xai')


class Report:
    def __init__(self,out):self.out=out;self.md=[];self.body=[]
    def heading(self,text,level=2):self.md.extend(['','#'*level+' '+text,'']);self.body.append(f'<h{level}>{html.escape(text)}</h{level}>')
    def paragraph(self,text):self.md.extend([text,'']);self.body.append('<p>'+html.escape(text)+'</p>')
    def table(self,frame):
        d=frame.copy();self.body.append('<div class="table">'+d.to_html(index=False,escape=True,border=0)+'</div>')
        self.md.extend(['| '+' | '.join(map(str,d.columns))+' |','|'+'|'.join(['---']*len(d.columns))+'|'])
        self.md.extend('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in d.itertuples(index=False,name=None));self.md.append('')
    def figure(self,name,caption):
        self.md.extend([f'![{caption}](figures/{name}.png)','',caption,''])
        blob=base64.b64encode((self.out/'figures'/f'{name}.png').read_bytes()).decode()
        self.body.append(f'<figure><img src="data:image/png;base64,{blob}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>')
    def save(self):
        (self.out/'report.md').write_text('\n'.join(self.md),encoding='utf-8')
        css='body{font:16px/1.65 system-ui,sans-serif;color:#203347;max-width:1450px;margin:36px auto;padding:0 24px;background:#f7fafc}h1{font-size:30px}h2{margin-top:45px;border-bottom:2px solid #d7e5ec;padding-bottom:9px}p{max-width:1200px}figure{margin:28px 0;padding:16px;background:white;border:1px solid #dde5ec;border-radius:10px}img{width:100%;height:auto}figcaption{font-size:14px;color:#496174}table{border-collapse:collapse;background:white;font-size:14px;width:100%}th,td{border-bottom:1px solid #dce4ec;text-align:left;padding:9px}.table{overflow-x:auto}th{background:#eaf1f5}h3{color:#126f67}'
        (self.out/'report.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HACED PhoBERT — M1 enhancement</title><style>'+css+'</style><body>'+''.join(self.body)+'</body></html>',encoding='utf-8')


def make_report(frames,tables,metrics,ci,cases,out,base=BASE):
    report=Report(out);report.heading('HACED–PhoBERT M1: cải thiện gì, sửa được ai, vẫn sai ở đâu?',1)
    report.paragraph(f'Đánh giá paired trên {len(frames["REF"]):,} mẫu / {frames["REF"].patient_id.nunique():,} bệnh nhân của 5 outer fold. Không training, không fit lại threshold/calibration, không sửa nhãn hoặc API. Report không đưa sample ID, patient ID hoặc nguyên văn hồ sơ vào HTML; mapping truy vết nằm ở cases_private.json, không dùng để chia sẻ công khai.')
    report.paragraph('Policy chính: Platt slope dương theo từng horizon/fold, sau đó PAV để giữ thứ tự cumulative risk, rồi threshold tối đa F1 đã chọn trên validation. REF và M1 đều dùng cùng policy này. Threshold không phải 0,5, không phải một ngưỡng chung của cả năm fold. Calibration không tạo thêm khả năng phân biệt; PAV có thể thay ranking nên báo raw discrimination riêng.')
    report.heading('1. M1 thực chất thay đổi gì so với framework HACED?')
    report.figure('00_what_changed','Xanh nhạt: thành phần HACED giữ nguyên. Xanh lá: time/input adapter M1. Vàng: post-processing, không phải lớp neural mới.')
    report.paragraph('Cũ đã có ICD, 15 labs cùng observation masks, demographics, note Việt–PhoBERT và temporal encoding. Nhưng recency trong implementation cũ neo tại encounter lịch sử cuối, không phải index đang dự đoán. M1 neo recency tại admission index thực, giữ fractional days, cập nhật tuổi tới index; không đổi thời điểm index hoặc định nghĩa outcome.')
    report.paragraph('91 feature bổ sung = 7 time + 4 vitals × 6 + 15 labs × 4. Vitals: SBP, DBP, pulse, BMI; mỗi loại có standardized value gần nhất, observed, available, age proxy, delta, has_delta. Labs không thêm 15 xét nghiệm mới: giữ value/mask cũ, bổ sung available, age proxy, delta và has_delta. Không có delta thật thì mask=0. Discharge chỉ là mốc proxy thông tin đã có, không phải timestamp đo được biết chắc. Stats fit trên train; vital stats đếm encounter lịch sử duy nhất.')
    report.paragraph('Có mở rộng kiến trúc nhỏ: residual projection không bias 91→64, thêm 5.824 tham số vào structured visit state 64 chiều trước note–structure attention/fusion. Sau fusion mới project sang HACED state 256 chiều; 256 không phải output dim của adapter M1. Không thay chronic GRU, acute residual, horizon-conditioned gate, BCE head hay loss nền. Không phải event-time head M2R. So với docs/method_haced.md, đây là biến thể HACED mở rộng input/time adapter; không gọi toàn bộ kiến trúc là giống hệt bản paper, nhưng cơ chế acute–chronic vẫn nguyên vẹn. PhoBERT thay encoder tiếng Anh là adaptation đã có từ REF, không phải cải tiến mới của M1.')
    report.paragraph('Đã đối chiếu bản thảo local docs/25893_HACED_Horizon_Aware_Acut.pdf và TechnicalSupplement.pdf: bản MIMIC dùng Clinical-Longformer frozen, truy vấn token-level, giới hạn 384 token/visit. Nhánh REF PhoBERT internal đã dùng encoder Việt mở 2 lớp cuối và tối đa 6 chunk × 256 token, mỗi chunk lấy CLS rồi attention theo structured query. Khác biệt encoder/chunking này có từ trước M1; không được tính là delta kiến trúc do M1. Bản paper mô tả temporal evidence tổng quát; vấn đề neo vào visit cuối là khác biệt implementation đã audit, không suy rằng khái niệm recency của framework paper bị sai. Bản thảo local không được upload hoặc đưa nguyên văn vào báo cáo.')
    time_run=Path(base)/'HACED_Internal_Admission_PhoBERT_M1_TIME_5Fold'
    if (time_run/'final_summary.json').exists():
        for fold in range(1,6):
            a=json.loads((time_run/'results'/f'm1_contract_fold_{fold}.json').read_text())
            b=json.loads((Path(base)/RUNS['M1']/'results'/f'm1_contract_fold_{fold}.json').read_text())
            if a['cohort_sha256']!=b['cohort_sha256'] or any(a[f'{part}_idx']!=b[f'{part}_idx'] for part in ['train','val','test']):
                raise ValueError('TIME-only ablation has different data/folds.')
        time_summary=json.loads((time_run/'final_summary.json').read_text())
        report.paragraph(f'Đối chứng TIME-only cùng cohort/fold: AUROC={time_summary["macro_AUC"]["mean"]:.4f}, AP={time_summary["macro_AUPRC"]["mean"]:.4f}. Chỉ sửa/bổ sung thời gian không tự làm metric cao hơn REF. TIME+STRUCT có point estimate tốt hơn, nhưng cần ablation/repeats để tách lợi ích vitals, lab context và biến động học; không kể câu chuyện rằng chỉ fix đồng hồ là giải quyết được prediction.')
    report.heading('2. So sánh công bằng: ranking, xác suất và quyết định là ba việc khác nhau')
    macro=metrics.groupby(['model','variant','fold'])[['AUC','AUPRC','Brier','ECE','F1','Precision','Recall']].mean().groupby(['model','variant']).mean()
    view=[]
    for model in RUNS:
        for variant in VARIANTS:
            r=macro.loc[(model,variant)];view.append({'Model':model,'Policy':{'RAW_05':'Raw @0,5','PLATT_PAV_05':'Cal @0,5',POLICY:'Cal + val-F1'}[variant],**{k:f'{r[k]:.4f}' for k in ['AUC','AUPRC','Brier','ECE','F1']}})
    report.table(pd.DataFrame(view));report.paragraph('Bảng này là mean-fold macro 7/30/90d. Confusion ở phần sau là counts gộp OOF: F1 tính từ confusion gộp không nhất thiết bằng F1 mean-fold. Chênh AP cực nhỏ sau calibration có thể do xử lý ties/rounding/PAV, không phải tri thức neural mới.')
    report.table(ci.assign(**{k:ci[k].map(lambda v:f'{v:+.4f}') for k in ['delta','CI_low','CI_high']})[['metric','delta','CI_low','CI_high']].rename(columns={'delta':'M1 − REF','CI_low':'95% low','CI_high':'95% high'}))
    report.paragraph('CI: paired patient bootstrap trong từng outer fold, cùng trọng số cho hai model và các horizon. AUC/AP trong bảng CI dùng true raw logits (tránh sigmoid-saturated ties), còn F1/Brier dùng policy calibrated+tuned. Do đó AP point estimate có thể lệch rất nhỏ với bảng policy có PAV phía trên. Checkpoint/calibrator/threshold cố định; không tính training-seed uncertainty hoặc uncertainty của fitting validation. Test đã được dùng nhiều vòng phát triển. Chênh lệch nhỏ chưa chứng minh M1 tốt hơn bền vững. Đặc biệt Brier M1 calibrated chỉ hơn REF calibrated rất ít; không quy toàn bộ giảm Brier so raw REF cho kiến trúc M1.')
    report.heading('3. Confusion matrix trước và sau tuning')
    report.figure('01_confusion_before_after','Bốn hàng: REF raw, M1 raw, REF calibrated+tuned, M1 calibrated+tuned. % và màu theo hàng nhãn thật, không che lệch prevalence. Chỉ label_mask=1.')
    o=tables['overall_pooled'];v=o[o.variant.eq(POLICY)].copy();cols=['model','horizon','TP','FP','FN','TN','Precision','Recall','F1','FPR','alert_rate']
    for k in ['Precision','Recall','F1','FPR','alert_rate']:v[k]=v[k].map(lambda x:f'{x:.3f}')
    report.table(v[cols])
    report.paragraph('Ở 90d, prevalence của phần quan sát được cao. Baseline luôn đoán dương đạt F1 gộp khoảng 0,706; không dùng F1 90d đơn độc để chứng minh discrimination. Ở horizon ngắn cần xem cả TP tăng, FP tăng và số cảnh báo, không chỉ recall.')
    report.heading('4. Cải thiện nằm ở ca nào? Có đánh đổi gì?')
    report.figure('02_paired_errors','Xanh: lỗi cũ được sửa; cam: đúng cũ thành sai mới; đỏ: lỗi cả hai cùng giữ. So sánh trên cùng mẫu và cùng protocol val-only.')
    report.table(tables['paired_transitions'].query("group == 'Tất cả'").drop(columns=['group','n']))
    report.figure('03_subgroups_and_tradeoffs','Hàng trên kiểm tra discrimination trong từng nhóm. Hàng dưới kiểm tra tăng recall có phải trả thêm FPR không. Nhóm mô tả bằng input lịch sử; không gọi prior-acute là recurrence đã được bác sĩ xác nhận.')
    g=tables['subgroups'].set_index(['model','horizon','group'])
    for h in HORIZONS:
        a=g.loc[('REF',h,'Có prior-acute')];b=g.loc[('M1',h,'Có prior-acute')]
        report.paragraph(f'Prior-acute {h}d: n={int(a.n)}, dương={int(a.positive)}; AUROC {a.AUC:.3f}→{b.AUC:.3f}; recall {a.Recall:.1%}→{b.Recall:.1%}; FPR {a.FPR:.1%}→{b.FPR:.1%}. Đây là đánh đổi cụ thể, không phải mọi horizon đều tăng sensitivity.')
        total_fn=int(tables['overall_pooled'].loc[tables['overall_pooled'].model.eq('M1')&tables['overall_pooled'].variant.eq(POLICY)&tables['overall_pooled'].horizon.eq(h),'FN'].iloc[0])
        report.paragraph(f'Nhóm prior-acute còn chiếm {int(b.FN)}/{total_fn} FN của M1 ({ratio(b.FN,total_fn):.1%}). Tuning F1 trên toàn validation mỗi horizon không bảo đảm recall đồng đều giữa các nhóm; ranking trong nhóm tốt hơn vẫn có thể đi cùng recall thấp hơn tại cutoff đã chọn.')
    cap=tables['same_budget'];report.table(cap[cap.group.eq('Tất cả')][['model','horizon','selected','TP','FP']])
    report.paragraph('Same-budget ở đây dùng top 20% theo true logit trong observed outer-test subset từng fold/horizon. Đây là kiểm tra capacity hồi cứu không chọn threshold bằng test, không phải operating point triển khai. M1 không thắng mọi budget/horizon; cải thiện mean AUROC không bảo đảm bắt nhiều TP hơn ở mọi cutoff.')
    report.figure('07_event_timing','Tách rõ phần gain do event-at-index và phần delayed event. Màu dưới tách FP có event về sau với FP chưa ghi nhận event muộn; không gọi nhóm sau là chắc chắn không bệnh ngoài bệnh viện.')
    report.table(tables['event_timing'][['model','horizon','group','n','TP','FP','FN','TN']])
    tt=tables['event_timing'].set_index(['model','horizon','group'])
    for h in (7,30):
        at=int(tt.loc[('M1',h,'Event tại index'),'TP']-tt.loc[('REF',h,'Event tại index'),'TP'])
        late=int(tt.loc[('M1',h,'Event sau index'),'TP']-tt.loc[('REF',h,'Event sau index'),'TP'])
        report.paragraph(f'Gain {h}d: TP tổng {at+late:+d} = event tại index {at:+d}, delayed {late:+d}.')
    report.paragraph('Gain horizon ngắn chủ yếu là cải thiện nhận diện ai có event ở admission index từ lịch sử có sẵn, chưa phải bằng chứng tăng khả năng dự báo event thật sự xảy ra muộn. Không diễn giải toàn bộ FP mới là báo sớm đúng bệnh nhân: xem số FP có event muộn và chưa ghi nhận event muộn trong bảng/hình.')
    review_path=out/'label_review_sensitivity.csv'
    if review_path.exists():
        report.table(pd.read_csv(review_path))
        report.paragraph('Review flag không có nghĩa nhãn đã sai: đây là candidate phạm vi stroke/đợt điều trị gần nhau từ audit có trước phân tích này. Một encounter được review có thể là outcome cho nhiều landmark. Chỉ đếm để nhận biết giới hạn ground truth; không relabel hay loại khỏi metric. Một phần ca được sửa thuộc nhóm episode cần review, nhưng không phải toàn bộ gain. Không dùng ca đó để tuyên bố đã dự báo tái phát độc lập được bác sĩ xác nhận.')
    report.heading('5. Calibration đã sửa gì và chưa sửa gì?')
    report.figure('04_calibration_and_alerts','Reliability là mô tả gộp các model fold-specific, không phải fitting trên test; bins ít hơn 10 mẫu không vẽ. Bảng metric vẫn mean-fold. Bên dưới tách tác động calibration với tuning cutoff lên số cảnh báo.')
    report.paragraph('Tuning cutoff chỉ đổi quyết định. Calibration điều chỉnh độ tin cậy xác suất nhưng không tự tạo thêm thông tin để phân biệt recurrence hoặc đặt đúng ngày event. Sau calibration, cutoff 0,5 vẫn bỏ sót nhiều positive; val-F1 chọn một đánh đổi khác và không phải ngưỡng lâm sàng đã được phê duyệt.')
    report.heading('6. Các ca đối chiếu trực tiếp, không chỉ metric tổng')
    report.figure('05_paired_case_studies','Cột trái: calibrated probability và threshold riêng của model/fold. Cột phải: ranking trong observed horizon cùng fold; không so raw score khác thang rồi gọi đó là cải thiện.')
    for c in cases:
        report.heading(f'Case {c["case"]}: {c["selection"]}',3)
        event='không có event ghi nhận trong dữ liệu follow-up' if pd.isna(c['event_days']) else f'event admission sau {c["event_days"]:.1f} ngày kể từ index'
        report.paragraph(f'Nhãn y={c["label"]}, horizon {c["horizon"]}d; history={c["history_length"]}, prior-acute={c["prior_acute"]}, gap sau discharge={c["gap_days"]:.1f}d; {event}. Không đưa triệu chứng/imaging tại index vào predictor. Ca được chọn có chủ đích minh họa transition hoặc lỗi cũ; không đại diện tỷ lệ trong quần thể.')
        report.paragraph('Các cụm literal xuất hiện trong note lịch sử: '+', '.join(c['history_literal_terms'])+'. Đây là chuỗi có trong source, không tự suy ra khẳng định chẩn đoán từ keyword; vẫn có thể nằm trong bệnh sử hoặc phủ định. Vitals encounter lịch sử cuối: '+', '.join(f'{k}={v}' for k,v in c['last_historical_vitals'].items())+'. Không lấy vitals của admission index.')
        report.table(pd.DataFrame([{'Model':model,'p calibrated':f'{c[model]["probability"]:.5f}','threshold':f'{c[model]["threshold"]:.5f}',
            'predict':c[model]['prediction'],'rank':f'{c[model]["rank"]}/{c[model]["rank_n"]}'} for model in RUNS]))
        if c['phenotype_review_flag']:report.paragraph('CA CẦN REVIEW PHENOTYPE: không coi nhãn hiện tại là ground truth đã được bác sĩ xác nhận.')
        if c['episode_review_flag']:report.paragraph('CA CẦN REVIEW EPISODE: event thuộc candidate acute encounters gần nhau (gap ≤7 ngày) trong audit trước. TP hiện tại là đúng theo nhãn cohort, chưa được dùng làm ví dụ đã chứng minh dự báo một đợt stroke tái phát độc lập; có thể còn điều trị/chuyển viện nối tiếp. Không tự sửa nhãn hoặc loại khỏi metric.')
        if 'event ngày 22' in c['selection']:report.paragraph('Đây là lỗi horizon: có event về sau không làm dự đoán dương 7d thành đúng. Nếu vẫn xếp cao sau M1, thêm time/structured features chưa giải quyết được đặt thời hạn cho trường hợp này.')
        elif c['selection'].startswith('Ca FN cũ'):report.paragraph('Lỗi khó vẫn còn nếu M1 xếp thấp: lịch sử đột quỵ có thể đi cùng tái khám ổn định lẫn một đợt mới. Không quy lỗi thành bỏ qua triệu chứng cấp mới vì triệu chứng đó chưa có trong input được phép. XAI bên dưới chỉ giải thích computation của checkpoint.')
        elif c['selection'].startswith('Ca FP cũ'):report.paragraph('Một dự đoán risk cao nhưng không có event được ghi nhận trong horizon vẫn là FP theo nhãn hiện tại. Không khẳng định chắc chắn không có event ngoài bệnh viện. Cần phân biệt bệnh/tổn thương lịch sử với biến cố mới, không tự xem một từ khóa stroke là bằng chứng nguy cơ ngắn hạn.')
        else:report.paragraph('So đồng thời decision và rank: transition có thể do ranking mới, cutoff khác hoặc cả hai. Một case đúng mới không chứng minh feature số cụ thể gây ra lợi ích; REF và M1 đã được huấn luyện riêng.')
        old,new=c['REF'],c['M1'];higher=new['rank']/new['rank_n']<old['rank']/old['rank_n']
        rank_better=higher if c['label'] else not higher
        if rank_better and old['prediction']==c['label'] and new['prediction']!=c['label']:
            report.paragraph('ĐIỂM QUAN TRỌNG: ranking đi đúng hướng cho nhãn thật nhưng decision lại sai thêm. Đây là failure ở operating point/đánh đổi của cutoff validation, không thể dùng riêng TP→FN hoặc TN→FP để kết luận representation xấu đi. Khoảng cách p tới cutoff của M1 = '+f'{new["probability"]-new["threshold"]:+.5f}'+'.')
        if (out/'case_feature_xai.json').exists():
            z=next(x for x in json.loads((out/'case_feature_xai.json').read_text()) if x['case']==c['case'])
            total=sum(z['shapley_extra_features'].values());delta=z['delta_logit_if_notes_removed']
            report.paragraph(f'Checkpoint XAI ca này: tổng đóng góp 3 extra-feature block so với zero-reference = {total:+.3f} logit; bỏ riêng note làm Δlogit={delta:+.3f}. Khi bỏ note, giữ nguyên calibrator/threshold, p={z["calibrated_probability_if_notes_removed"]:.3f}, predict={z["prediction_if_notes_removed"]}. Đây là can thiệp có thể ngoài phân bố, không khuyến nghị bỏ note khi triển khai.')
            if c['selection'].startswith('FN → TP') and total<0:
                report.paragraph('Ca được sửa không phải vì adapter trực tiếp đẩy risk lên: trong chính checkpoint này extra-feature contribution lại âm. Lợi ích REF→M1 gồm representation/weights học lại và time fix; không gán công cho một con số BP hay cho adapter riêng từ ca này.')
    if (out/'case_feature_xai.json').exists():
        report.heading('7. Kiểm tra checkpoint có dùng feature M1 thực sự không?')
        report.figure('06_case_feature_xai','Exact grouped Shapley của ba block M1 (8 coalitions) trên các ca được chọn. Reference: 91 extra feature về zero; vẫn giữ legacy modalities, corrected clock và tuổi. Biểu đồ bỏ note là can thiệp riêng, không cộng vào cùng game Shapley.')
        report.paragraph('Attribution cộng lại đúng chênh logit full so với reference. Đây là độ nhạy của computation, không là causal effect của huyết áp hoặc tác dụng training thêm vitals. Zero-input có thể ngoài phân bố. Không dùng độ lớn Shapley để tuyên bố một thành phần cải thiện AUROC: muốn kết luận đó cần retraining ablation.')
        x=json.loads((out/'case_feature_xai.json').read_text())
        report.table(pd.DataFrame([{'Case':z['case'],**{k:f'{v:+.3f}' for k,v in z['shapley_extra_features'].items()},'Δ logit bỏ note':f'{z["delta_logit_if_notes_removed"]:+.3f}'} for z in x]))
        report.paragraph('Index-time probe giữ nguyên toàn bộ history và dịch index +90d: input temporal/demographic legacy không đổi, còn M1 thay đổi clocks/age/features. Đây là kiểm tra khả năng biểu diễn độ cũ thông tin, không phải counterfactual lâm sàng với outcome được biết và không yêu cầu risk luôn giảm theo gap.')
    report.heading('8. Kết luận và những điểm chưa giải quyết')
    report.paragraph('Giữ M1 TIME+STRUCT làm ứng viên hiện tại vì point estimate mean AUROC và F1-tuned tốt hơn REF. Mức tăng AP nhỏ và CI còn bao gồm 0: chưa chứng minh bước nhảy bền vững. M1 không thay toàn bộ framework HACED; nó sửa time contract và bổ sung small residual feature adapter. Calibration/threshold là lớp quyết định ngoài model, không được tính toàn bộ lợi ích vào kiến trúc.')
    report.paragraph('Nút thắt còn lại: khó phân biệt trong nhóm prior-acute; sensitivity/specificity đánh đổi theo horizon; lỗi timing và lỗi phân biệt tổn thương cũ/đợt mới; nhiều lịch sử một visit và thiếu labs; event tại admission index chi phối nhãn; follow-up chỉ phản ánh quan sát trong hệ thống; review event/episode còn mở. Không suy rằng mọi lỗi đều sửa được chỉ bằng tăng độ phức tạp model.')
    report.paragraph('Từ XAI các ca được chọn: note có thể vừa kéo score thấp ở một ca có event mới, vừa kéo score cao ở ca FP có bệnh sử/tổn thương cũ. Phần feature M1 bổ sung có tác động thật nhưng chưa đủ sửa các ca này. Đây là bằng chứng case-level để đặt giả thuyết về contextual/temporal semantics của note, không phải kết luận toàn cohort hoặc causal clinical explanation. Hướng kiểm tra tiếp là stability nhiều seed và retraining ablation có kiểm soát, cộng semantic/episode review từ history hợp lệ; không chỉ thêm head phức tạp.')
    report.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=BASE)
    parser.add_argument('--cohort',type=Path,default=COHORT)
    parser.add_argument('--output-dir',type=Path,default=BASE/RUNS['M1']/'enhancement_analysis')
    parser.add_argument('--bootstrap',type=int,default=2000)
    parser.add_argument('--case-xai',action='store_true',help='Replay selected M1 checkpoints and compute exact 3-block feature Shapley locally.')
    args=parser.parse_args()
    if args.bootstrap<100:parser.error('--bootstrap must be at least 100')
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    frames,records,params,metrics,receipts=load_inputs(args.results_root,args.cohort)
    tables=summarize(frames,out);validate_tables(tables,metrics);metrics.to_csv(out/'metrics_by_fold.csv',index=False)
    ci=bootstrap(frames,args.bootstrap,out);cases=select_cases(frames,records,out,args.results_root)
    review_sensitivity(frames,records,out,args.results_root)
    architecture_plot(out);confusion_plot(tables,out);confusion_plot(tables,out,tuned_only=True);changes_plot(tables,out);subgroup_plot(tables,out)
    calibration_plot(frames,metrics,out);case_plot(cases,out);timing_plot(tables,out)
    if args.case_xai:run_case_xai(cases,records,params,out,args.results_root)
    elif (out/'case_feature_xai.json').exists():
        receipt=json.loads((out/'case_xai_manifest.json').read_text())
        hashes={str(f):params['M1',f]['provenance']['checkpoint_sha256'] for f in sorted({c['fold'] for c in cases})}
        if receipt!={'cases_sha256':digest(out/'cases_private.json'),'checkpoint_hashes':hashes}:
            raise RuntimeError('Stale case XAI: rerun with --case-xai.')
    make_report(frames,tables,metrics,ci,cases,out,args.results_root)
    write_json(out/'manifest.json',{'cohort_sha256':digest(args.cohort),'runs':RUNS,'policy':POLICY,
        'fit_new_calibrators_or_thresholds':False,'aggregation':{'confusion':'pooled OOF','AUC_AP':'mean within-fold'},
        'bootstrap':{'repeats':args.bootstrap,'unit':'patient within outer fold','fixed_models_and_validation_fits':True},
        'receipts':receipts,'case_xai_computed_this_run':args.case_xai,'case_ids':'local cases_private.json only'})
    print(ci.to_string(index=False));print('Report:',out/'report.html',flush=True)


if __name__=='__main__':main()
