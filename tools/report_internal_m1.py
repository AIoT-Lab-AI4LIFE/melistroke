#!/usr/bin/env python3
"""Compare completed M1 runs with PhoBERT REF on identical outer-test samples.

No threshold fitting. Subgroup confusion is at 0.5; AUROC/AP are averaged
within folds. This is an engineering comparison, not clinical adjudication.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.haced.clinical_features import days, file_sha, save_json, timestamp
from src.haced.multihorizon import _binary_horizon_metrics

RUNS = {
    "REF": "HACED_Internal_Admission_PhoBERT_Scratch_5Fold",
    "TIME": "HACED_Internal_Admission_PhoBERT_M1_TIME_5Fold",
    "TIME_STRUCT": "HACED_Internal_Admission_PhoBERT_M1_TIME_STRUCT_5Fold",
}
HORIZONS = ("stroke_7d", "stroke_30d", "stroke_90d")


def compare(results_root, cohort_path, output_dir, runs=None, title="M1 comparison"):
    runs = RUNS if runs is None else runs
    groups = {}
    with open(cohort_path) as handle:
        for line in handle:
            r = json.loads(line); visits = r["input_visits"]
            gap = days(timestamp(r["index_time"]), timestamp(visits[-1]["discharge_time"]))
            groups[str(r["sample_id"])] = {
                "all": True,
                "prior_acute": any(v.get("acute_stroke_admission") is True for v in visits),
                "no_prior_acute_recorded": not any(v.get("acute_stroke_admission") is True for v in visits),
                "one_history": len(visits) == 1, "two_plus_history": len(visits) >= 2,
                "no_labs": not any(v.get("labs") for v in visits),
                "has_labs": any(v.get("labs") for v in visits),
                "gap_le_7d": gap <= 7, "gap_7_to_30d": 7 < gap <= 30,
                "gap_30_to_90d": 30 < gap <= 90, "gap_gt_90d": gap > 90,
            }
    loaded = {}
    for name, run in runs.items():
        frames = []
        for fold in range(1, 6):
            path = Path(results_root) / run / "predictions" / f"preds_fold_{fold}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Run all 5 folds first: missing {path}")
            f = pd.read_csv(path, dtype={"sample_id": str}); f["fold"] = fold
            frames.append(f)
        frame = pd.concat(frames).sort_values("idx").reset_index(drop=True)
        if frame["sample_id"].duplicated().any() or frame["idx"].duplicated().any():
            raise ValueError("Duplicate outer-test samples.")
        loaded[name] = frame
    ref = loaded["REF"]
    required = ["idx", "sample_id", "patient_id", "fold"] + [
        f"{prefix}_{key}" for key in HORIZONS for prefix in ("y_true", "mask")]
    for name, frame in loaded.items():
        pd.testing.assert_frame_equal(ref[required], frame[required], check_dtype=False)
        if set(frame["sample_id"]) - groups.keys():
            raise ValueError("Prediction samples do not match cohort.")
        if name != "REF":
            for fold in range(1, 6):
                contract_path = Path(results_root) / runs[name] / "results" / f"m1_contract_fold_{fold}.json"
                contract = json.loads(contract_path.read_text())
                if contract["cohort_sha256"] != file_sha(cohort_path):
                    raise ValueError("M1 report cohort differs from training.")
    fold_rows, confusion_rows = [], []
    group_names = list(next(iter(groups.values())))
    for name, frame in loaded.items():
        for group in group_names:
            selected_group = np.asarray([groups[sid][group] for sid in frame["sample_id"]])
            for key in HORIZONS:
                selected = selected_group & frame[f"mask_{key}"].eq(1).to_numpy()
                data = frame.loc[selected]
                y = data[f"y_true_{key}"].to_numpy(dtype=int)
                prob = data[f"prob_{key}"].to_numpy(dtype=float)
                if not np.isfinite(prob).all():
                    raise ValueError("Nonfinite probabilities.")
                pred = prob >= .5
                tn, fp = int(((y == 0) & ~pred).sum()), int(((y == 0) & pred).sum())
                fn, tp = int(((y == 1) & ~pred).sum()), int(((y == 1) & pred).sum())
                confusion_rows.append({"model": name, "group": group, "horizon": key, "n": len(y),
                    "positive": int(y.sum()), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                    "Recall": tp / (tp + fn) if tp + fn else np.nan,
                    "FPR": fp / (fp + tn) if fp + tn else np.nan,
                    "Precision": tp / (tp + fp) if tp + fp else 0.,
                    "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                    "alert_fraction": (tp + fp) / len(y) if len(y) else np.nan})
                for fold, f in data.groupby("fold"):
                    metrics = _binary_horizon_metrics(f[f"y_true_{key}"].to_numpy(), f[f"prob_{key}"].to_numpy(), threshold=.5)
                    fold_rows.append({"model": name, "group": group, "horizon": key,
                                      "fold": int(fold), "n": len(f), **metrics})
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    by_fold = pd.DataFrame(fold_rows)
    by_fold.to_csv(out / "metrics_by_fold_group.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(out / "confusion_by_group.csv", index=False)
    summary = by_fold.groupby(["model", "group", "horizon"])[[
        "AUC", "AUPRC", "Brier", "ECE", "F1", "Precision", "Recall", "Recall_at_FPR_5",
        "Recall_at_FPR_10", "Recall_at_FPR_20"]].agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    table = summary.reset_index()
    baseline = table.loc[table.model.eq("REF"), ["group", "horizon", "AUC_mean", "AUPRC_mean"]]
    baseline = baseline.rename(columns={"AUC_mean": "REF_AUC", "AUPRC_mean": "REF_AP"})
    table = table.merge(baseline, on=["group", "horizon"], how="left")
    table["delta_AUC_vs_REF"] = table["AUC_mean"] - table["REF_AUC"]
    table["delta_AP_vs_REF"] = table["AUPRC_mean"] - table["REF_AP"]
    table.to_csv(out / "comparison_by_group.csv", index=False)
    report = [f"# {title}", "", "Same outer-test samples, patient IDs, labels and masks verified.",
              "AUC/AP: mean within folds; confusion counts: pooled OOF at threshold=0.5.",
              "No threshold fitting, patient-bootstrap CI or clinical adjudication is performed by this quick report.",
              "Do not call small differences conclusive; inspect group counts and supported-fold counts.", "",
              "| Model | Horizon | AUC | AP | Delta AP vs REF |", "|---|---|---:|---:|---:|"]
    for row in table.loc[table.group.eq("all")].itertuples():
        report.append(f"| {row.model} | {row.horizon} | {row.AUC_mean:.4f} | {row.AUPRC_mean:.4f} | {row.delta_AP_vs_REF:+.4f} |")
    (out / "report.md").write_text("\n".join(report) + "\n")
    save_json(out / "manifest.json", {"cohort_sha256": file_sha(cohort_path), "threshold": .5,
        "runs": runs, "notes": "Mean within-fold AUC/AP; pooled confusion. No threshold tuning or clinical validation."})
    print(summary.xs("all", level="group").to_string())
    print(f"Report: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", default="results/haced/stroke_internal_admission_v3")
    p.add_argument("--cohort", default="data/internal_stroke_admission_v3/patients_multihorizon.jsonl")
    p.add_argument("--output-dir", default="results/haced/stroke_internal_admission_v3/m1_comparison")
    args = p.parse_args()
    compare(args.results_root, args.cohort, args.output_dir)
