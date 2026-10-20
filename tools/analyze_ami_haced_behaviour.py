#!/usr/bin/env python3
"""Reproduce the post-hoc AMI HACED analysis, without changing model artifacts.

Run with the existing mimiciv conda Python. The feature cache contains identifiers
and stays under restricted/. Public report/figures use aggregates and case aliases.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/sequence_ami_v2_1_haced_rank/exp21_haced_rank_no_historical"
DATA = ROOT / "data/ami_prediction_standard_v2_1/patients_multihorizon.jsonl"
OUT = ROOT / "results/ami_haced_behaviour"
HORIZONS = [7, 30, 90, 180, 365]
SEED = 20261020


def log(message):
    print(message, flush=True)


def stamp(value):
    try:
        return datetime.fromisoformat(value) if value else None
    except (ValueError, TypeError):
        return None


def difference(a, b):
    return (a - b).total_seconds() / 86400 if a and b else np.nan


def disease_flags(visits):
    flags = dict(prior_ami=0, coronary_disease=0, ckd=0, diabetes=0, heart_failure=0, hypertension=0)
    codes = set()
    for visit in visits:
        for diagnosis in visit.get("diagnoses_icd", []):
            code = str(diagnosis.get("code", "")).replace(".", "").upper()
            codes.add(code)
            version, _, raw = code.partition(":")
            is10 = version == "10"
            is9 = version == "9"
            flags["prior_ami"] |= int((is10 and raw.startswith(("I21", "I22"))) or (is9 and raw.startswith("410")))
            flags["coronary_disease"] |= int((is10 and raw.startswith(("I20", "I24", "I25", "Z951", "Z955"))) or (is9 and raw.startswith(("411", "412", "413", "414", "V4581", "V4582"))))
            flags["ckd"] |= int((is10 and raw.startswith("N18")) or (is9 and raw.startswith("585")))
            flags["diabetes"] |= int((is10 and raw.startswith(("E08", "E09", "E10", "E11", "E13"))) or (is9 and raw.startswith("250")))
            flags["heart_failure"] |= int((is10 and raw.startswith("I50")) or (is9 and raw.startswith("428")))
            flags["hypertension"] |= int((is10 and raw.startswith(("I10", "I11", "I12", "I13", "I15"))) or (is9 and raw.startswith(("401", "402", "403", "404", "405"))))
    return flags, len(codes)


def extract_features(out):
    cache = out / "restricted/sample_features.pkl"
    if cache.exists():
        log(f"Using feature cache: {cache}")
        return pd.read_pickle(cache)
    rows = []
    split_subjects = {s: set() for s in ["train", "val", "test"]}
    counts = {"raw_rows": 0, "all_masked_rows": 0, "visit_time_violations": 0}
    with DATA.open("rb") as source:
        for line_no, line in enumerate(source, 1):
            record = json.loads(line)
            counts["raw_rows"] += 1
            split = record["split"]
            split_subjects[split].add(record["subject_id"])
            if not any(record["label_masks"].values()):
                counts["all_masked_rows"] += 1
                continue
            visits = record["input_visits"][-50:]
            last = visits[-1]
            demo = last.get("demographics", {})
            index = stamp(record["index_time"])
            flags, code_count = disease_flags(visits)
            note_available = [any(bool(x) for x in visit.get("notes", {}).values()) for visit in visits]
            last_labs = {x["name"]: x.get("value") for x in last.get("labs", [])}
            row = {
                "sample_id": record["sample_id"], "subject_id": record["subject_id"],
                "split": split, "history_length": len(visits),
                "age": demo.get("age", np.nan), "sex": demo.get("sex", "UNKNOWN"),
                "race": demo.get("race", "OTHER"), "unique_icd_count": code_count,
                "gap_days": difference(index, stamp(last["discharge_time"])),
                "history_span_days": difference(index, stamp(visits[0]["admit_time"])),
                "has_note": int(any(note_available)), "last_has_note": int(note_available[-1]),
                "note_visit_fraction": float(np.mean(note_available)),
                "last_lab_count": len(last_labs),
                "days_to_event": record["event"].get("days_to_event"),
                "first_event_visit_id": record["event"].get("first_event_visit_id"),
                "followup_days": difference(stamp(record["followup"].get("censor_time")), index),
                **flags,
            }
            for h in HORIZONS:
                row[f"y_{h}"] = record["labels"][f"ami_{h}d"]
                row[f"m_{h}"] = record["label_masks"][f"ami_{h}d"]
            for name in ["creatinine", "hemoglobin", "glucose", "white_blood_cells", "hba1c"]:
                row[f"last_{name}"] = last_labs.get(name, np.nan)
            if split == "test":
                counts["visit_time_violations"] += sum(stamp(v["discharge_time"]) >= index or stamp(v["admit_time"]) >= index for v in visits)
            rows.append(row)
            if line_no % 50000 == 0:
                log(f"Feature extraction: {line_no:,} raw samples; {len(rows):,} eligible")
    frame = pd.DataFrame(rows)
    frame.to_pickle(cache)
    counts["eligible_rows"] = len(frame)
    counts["subjects_by_split_raw"] = {s: len(x) for s, x in split_subjects.items()}
    counts["subject_overlap_train_val"] = len(split_subjects["train"] & split_subjects["val"])
    counts["subject_overlap_train_test"] = len(split_subjects["train"] & split_subjects["test"])
    counts["subject_overlap_val_test"] = len(split_subjects["val"] & split_subjects["test"])
    (out / "audit/extraction.json").write_text(json.dumps(counts, indent=2))
    log(f"Extracted {len(frame):,} eligible samples")
    return frame


def save_json(path, value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")


def binary_metrics(y, score):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return dict(n=len(y), positive=int(y.sum()), prevalence=float(y.mean()) if len(y) else np.nan,
                    AUC=np.nan, AUPRC=np.nan, R10=np.nan, Brier=np.nan)
    fpr, tpr, _ = roc_curve(y, score)
    return dict(n=len(y), positive=int(y.sum()), prevalence=float(y.mean()),
                AUC=roc_auc_score(y, score), AUPRC=average_precision_score(y, score),
                R10=float(np.interp(.1, fpr, tpr)),
                Brier=brier_score_loss(y, score) if np.all((score >= 0) & (score <= 1)) else np.nan)


def fpr_threshold(y, score, target=.1):
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    i = np.flatnonzero(fpr <= target)[-1]
    return float(thresholds[i])


def confusion(y, positive):
    y = np.asarray(y, dtype=bool)
    positive = np.asarray(positive, dtype=bool)
    tp, fp = int((y & positive).sum()), int((~y & positive).sum())
    fn, tn = int((y & ~positive).sum()), int((~y & ~positive).sum())
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                FPR=fp / (fp + tn) if fp + tn else np.nan,
                precision=tp / (tp + fp) if tp + fp else 0.,
                alert_rate=float(positive.mean()) if len(y) else np.nan,
                accuracy=(tp + tn) / len(y) if len(y) else np.nan)


def subgroup_definitions(frame):
    defs = []
    def add(category, name, label, mask):
        defs.append((category, name, label, np.asarray(mask, dtype=bool)))
    add("clinical", "prior_ami_yes", "Có AMI trong lịch sử", frame.prior_ami == 1)
    add("clinical", "prior_ami_no", "Chưa có AMI trong lịch sử", frame.prior_ami == 0)
    add("clinical", "cad_yes", "Có bệnh mạch vành liên quan", frame.coronary_disease == 1)
    add("clinical", "cad_no", "Không mã bệnh mạch vành liên quan", frame.coronary_disease == 0)
    for col, label in [("ckd", "Bệnh thận mạn"), ("diabetes", "Đái tháo đường"), ("heart_failure", "Suy tim"), ("hypertension", "Tăng huyết áp")]:
        add("clinical", col, label, frame[col] == 1)
    for name, label, mask in [
        ("history_1", "Lịch sử: 1 lần nhập viện", frame.history_length == 1),
        ("history_2_3", "Lịch sử: 2–3 lần", frame.history_length.between(2, 3)),
        ("history_4_9", "Lịch sử: 4–9 lần", frame.history_length.between(4, 9)),
        ("history_10_plus", "Lịch sử: ≥10 lần", frame.history_length >= 10),
        ("gap_0_7", "Xuất viện gần nhất: ≤7 ngày", frame.gap_days <= 7),
        ("gap_8_30", "Xuất viện gần nhất: 8–30 ngày", (frame.gap_days > 7) & (frame.gap_days <= 30)),
        ("gap_31_180", "Xuất viện gần nhất: 31–180 ngày", (frame.gap_days > 30) & (frame.gap_days <= 180)),
        ("gap_180_plus", "Xuất viện gần nhất: >180 ngày", frame.gap_days > 180),
        ("notes_yes", "Có ghi chú lịch sử", frame.has_note == 1),
        ("notes_no", "Không có ghi chú lịch sử", frame.has_note == 0),
    ]:
        add("availability", name, label, mask)
    for value, label in [("M", "Nam"), ("F", "Nữ")]:
        add("demographic", "sex_" + value, label, frame.sex == value)
    for name, label, mask in [
        ("age_lt50", "Tuổi lịch sử <50", frame.age < 50),
        ("age_50_64", "Tuổi lịch sử 50–64", frame.age.between(50, 64.999)),
        ("age_65_79", "Tuổi lịch sử 65–79", frame.age.between(65, 79.999)),
        ("age_80_plus", "Tuổi lịch sử ≥80", frame.age >= 80),
    ]:
        add("demographic", name, label, mask)
    for race in ["White", "Black", "Asian", "Hispanic/Latino", "Other/unknown"]:
        add("demographic", "race_" + str(race), "Nhóm race: " + str(race), frame.race_group == race)
    return defs


def fit_simple_probe(features, test, out):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    def design(frame):
        x = pd.DataFrame(index=frame.index)
        x["age"] = pd.to_numeric(frame.age, errors="coerce")
        x["female"] = (frame.sex == "F").astype(int)
        for col in ["history_length", "gap_days", "history_span_days", "unique_icd_count"]:
            x["log1p_" + col] = np.log1p(frame[col].clip(lower=0))
        for col in ["prior_ami", "coronary_disease", "ckd", "diabetes", "heart_failure", "hypertension", "has_note", "last_lab_count"]:
            x[col] = frame[col].astype(float)
        return x
    train = features[features.split == "train"]
    val = features[features.split == "val"]
    xtrain, xtest, xval = design(train), design(test), design(val)
    coefficients, results = [], []
    for h in HORIZONS:
        selected = train[f"m_{h}"] == 1
        probe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=1., max_iter=1000, solver="lbfgs", random_state=SEED))
        probe.fit(xtrain[selected], train.loc[selected, f"y_{h}"])
        test[f"probe_{h}"] = probe.predict_proba(xtest)[:, 1]
        for split, frame, design_frame in [("val", val, xval), ("test", test, xtest)]:
            mask = frame[f"m_{h}"] == 1
            score = probe.predict_proba(design_frame[mask])[:, 1]
            results.append(dict(horizon=h, split=split, model="Simple history logistic", **binary_metrics(frame.loc[mask, f"y_{h}"], score)))
        coefficients.extend(dict(horizon=h, feature=name, standardized_coefficient=float(coef))
                            for name, coef in zip(xtrain.columns, probe[-1].coef_[0]))
        log(f"Fitted train-only history probe, horizon {h}d")
    pd.DataFrame(coefficients).to_csv(out / "tables/probe_coefficients.csv", index=False)
    pd.DataFrame(results).to_csv(out / "tables/probe_validation_test_metrics.csv", index=False)
    return test, list(xtrain.columns)


def metric_bootstrap(frame, weights, patient_index):
    """Patient-cluster bootstrap, with score sorting and tie groups fixed once."""
    all_rows = []
    replicates = {}
    for h in HORIZONS:
        mask = frame[f"m_{h}"].to_numpy() == 1
        y = frame.loc[mask, f"y_{h}"].to_numpy(dtype=float)
        g = patient_index[mask]
        for model, column in [("HACED", f"prob_ami_{h}d"), ("Simple history logistic", f"probe_{h}")]:
            score = frame.loc[mask, column].to_numpy(dtype=float)
            order = np.argsort(-score, kind="stable")
            ys, gs, ss = y[order], g[order], score[order]
            ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
            values = np.empty((len(weights), 4))
            for b, cluster_weight in enumerate(weights):
                w = cluster_weight[gs]
                tp = np.cumsum(w * ys)[ends]
                fp = np.cumsum(w * (1 - ys))[ends]
                p, n = tp[-1], fp[-1]
                recall, fpr = tp / p, fp / n
                precision = tp / np.maximum(tp + fp, 1)
                auc = np.trapezoid(np.r_[0, recall], np.r_[0, fpr])
                ap = np.sum(np.diff(np.r_[0, recall]) * precision)
                values[b] = [auc, ap, float(np.interp(.1, np.r_[0, fpr], np.r_[0, recall])), ap / (p / (p + n))]
            replicates[(h, model)] = values
            point = binary_metrics(y, score)
            for j, metric in enumerate(["AUC", "AUPRC", "R10", "AP_lift"]):
                low, high = np.quantile(values[:, j], [.025, .975])
                estimate = point[metric] if metric != "AP_lift" else point["AUPRC"] / point["prevalence"]
                all_rows.append(dict(horizon=h, model=model, metric=metric, estimate=estimate, low=low, high=high))
        log(f"Patient-cluster bootstrap completed for {h}d")
    paired = []
    for h in HORIZONS:
        delta = replicates[(h, "HACED")] - replicates[(h, "Simple history logistic")]
        for j, metric in enumerate(["AUC", "AUPRC", "R10", "AP_lift"]):
            ci = np.quantile(delta[:, j], [.025, .975])
            paired.append(dict(horizon=h, metric=metric, difference_mean=float(delta[:, j].mean()), low=ci[0], high=ci[1]))
    return pd.DataFrame(all_rows), pd.DataFrame(paired)


def extract_xai(test, out):
    frames = []
    for h in HORIZONS:
        cache = out / f"restricted/xai_{h}.pkl"
        if cache.exists():
            frame = pd.read_pickle(cache)
        else:
            source = RUN / f"xai/fold_1/ami_{h}d/top_risk_fpr10/local_explanations.jsonl"
            rows = []
            with source.open() as f:
                for line in f:
                    d = json.loads(line)
                    row = {"idx": d["idx"], "xai_y": d["y_true"], "xai_score": d["pred_prob_horizon"]}
                    for modality, result in d.get("modality_ablation", {}).items():
                        row["without_" + modality] = result["ablate_prob"]
                        row["delta_" + modality] = result["delta"]
                        row["share_" + modality] = result["abs_share"]
                    for group, result in d.get("structured_group_ablation", {}).items():
                        row["without_" + group] = result["ablate_prob"]
                        row["delta_" + group] = result["delta"]
                    for stream in ["acute", "chronic"]:
                        a = np.asarray(d.get("model_extras", {}).get("attention_" + stream, []), dtype=float)
                        if len(a):
                            row[stream + "_last_attention"] = a[-1]
                            row[stream + "_first_attention"] = a[0]
                            row[stream + "_effective_visits"] = float(np.exp(-(a * np.log(a + 1e-12)).sum()))
                    rows.append(row)
            frame = pd.DataFrame(rows)
            frame.to_pickle(cache)
        frame["horizon"] = h
        frames.append(frame)
        log(f"Read saved XAI interventions: {h}d, {len(frame):,} observed samples")
    return pd.concat(frames, ignore_index=True)


def analyze(features, out, bootstrap, render=True):
    from scipy.stats import hypergeom
    from sklearn.metrics import average_precision_score, roc_auc_score
    predictions_path = RUN / "predictions/preds_fold_1.csv"
    prediction = pd.read_csv(predictions_path)
    assert prediction.sample_id.is_unique
    test = features.set_index("sample_id").loc[prediction.sample_id].reset_index()
    assert (test.split == "test").all()
    assert np.array_equal(test.subject_id, prediction.subject_id)
    assert set(test.sample_id) == set(features.loc[features.split == "test", "sample_id"])
    for name in prediction.columns:
        if name not in test:
            test[name] = prediction[name].to_numpy()
    test["race_group"] = test.race.fillna("UNKNOWN").map(
        lambda r: "White" if r.startswith("WHITE") else "Black" if r.startswith("BLACK")
        else "Asian" if r.startswith("ASIAN") else "Hispanic/Latino" if r.startswith("HISPANIC") else "Other/unknown")
    audit = {"prediction_rows": len(test), "test_subjects": test.subject_id.nunique(),
             "all_evaluated_samples_7d_observed": bool((test.m_7 == 1).all()),
             "summary_reproduced": True, "xai_checks": []}
    for h in HORIZONS:
        assert np.array_equal(test[f"y_{h}"], prediction[f"y_true_ami_{h}d"])
        assert np.array_equal(test[f"m_{h}"], prediction[f"mask_ami_{h}d_x"])
        assert np.array_equal(prediction[f"mask_ami_{h}d_x"], prediction[f"mask_ami_{h}d_y"])
    test, probe_features = fit_simple_probe(features, test, out)
    summary = json.loads((RUN / "results/test_metrics_fold_1.json").read_text())
    metrics, thresholds, budgets, calibration, timing, robustness, event_forecasts = [], {}, [], [], [], [], []
    train = features[features.split == "train"]
    for h in HORIZONS:
        observed = test[f"m_{h}"] == 1
        y = test.loc[observed, f"y_{h}"].to_numpy(dtype=int)
        score = test.loc[observed, f"prob_ami_{h}d"].to_numpy()
        point = binary_metrics(y, score)
        for metric, key in [("AUC", "AUC"), ("AUPRC", "AUPRC"), ("R10", "Recall_at_FPR_10"), ("Brier", "Brier")]:
            assert abs(point[metric] - summary["by_horizon"][HORIZONS.index(h)][key]) < 2e-6
        thresholds[h] = fpr_threshold(y, score)
        test[f"alert_{h}"] = test[f"prob_ami_{h}d"] >= thresholds[h]
        train_prevalence = float(train.loc[train[f"m_{h}"] == 1, f"y_{h}"].mean())
        constant_brier = float(np.mean((y - train_prevalence) ** 2))
        row = dict(horizon=h, model="HACED", **point, AP_lift=point["AUPRC"] / point["prevalence"],
                   threshold_test_descriptive=thresholds[h], mean_score=float(score.mean()),
                   max_score=float(score.max()), train_prevalence=train_prevalence,
                   Brier_constant_train=constant_brier, Brier_skill=1 - point["Brier"] / constant_brier,
                   **confusion(y, score >= thresholds[h]))
        fixed = confusion(y, score >= .5)
        row.update({"at_05_" + k: v for k, v in fixed.items()})
        metrics.append(row)
        for model, col in [("Simple history logistic", f"probe_{h}"), ("Prior AMI rule", "prior_ami"), ("History length rule", "history_length")]:
            metrics.append(dict(horizon=h, model=model, **binary_metrics(y, test.loc[observed, col])))
        rank = np.argsort(-score, kind="stable")
        for fraction in [.01, .02, .05, .1, .2, .3, .5, 1.]:
            k = int(math.ceil(len(y) * fraction))
            positive = np.zeros(len(y), dtype=bool)
            positive[rank[:k]] = True
            null = hypergeom.ppf([.025, .975], len(y), int(y.sum()), k)
            budgets.append(dict(horizon=h, fraction=fraction, n=len(y), positive=int(y.sum()), alerted=k,
                                random_expected_tp=k * y.mean(), random_capture_low=null[0] / y.sum(),
                                random_capture_high=null[1] / y.sum(), **confusion(y, positive)))
        for decile, positions in enumerate(np.array_split(rank[::-1], 10), 1):
            calibration.append(dict(horizon=h, decile=decile, n=len(positions), mean_score=score[positions].mean(),
                                    observed_rate=y[positions].mean(), positives=int(y[positions].sum())))
        event_days = test.days_to_event.to_numpy(dtype=float)
        definitions = [("At index (t=0)", event_days == 0), ("(0,7]d", (event_days > 0) & (event_days <= 7)),
                       ("(7,30]d", (event_days > 7) & (event_days <= 30)), ("(30,90]d", (event_days > 30) & (event_days <= 90)),
                       ("(90,180]d", (event_days > 90) & (event_days <= 180)), ("(180,365]d", (event_days > 180) & (event_days <= 365))]
        for label, event_mask in definitions:
            subset = observed.to_numpy() & (test[f"y_{h}"].to_numpy() == 1) & event_mask
            if subset.any():
                timing.append(dict(horizon=h, event_interval=label, positive=int(subset.sum()),
                                   detected=int(test.loc[subset, f"alert_{h}"].sum()),
                                   recall=float(test.loc[subset, f"alert_{h}"].mean()),
                                   median_score=float(test.loc[subset, f"prob_ami_{h}d"].median())))
        positives = test.loc[observed & (test[f"y_{h}"] == 1)]
        pre_event = positives[positives.days_to_event > 0]
        if len(pre_event):
            earliest = pre_event.loc[pre_event.groupby("first_event_visit_id").days_to_event.idxmax()]
            event_forecasts.append(dict(horizon=h, positive_samples=len(positives),
                                        unique_target_events=positives.first_event_visit_id.nunique(),
                                        pre_event_samples=len(pre_event),
                                        events_with_pre_event_opportunity=pre_event.first_event_visit_id.nunique(),
                                        detected_at_earliest_opportunity=int(earliest[f"alert_{h}"].sum()),
                                        earliest_opportunity_recall=float(earliest[f"alert_{h}"].mean()),
                                        median_available_lead_days=float(earliest.days_to_event.median())))
        for name, mask in [
            ("No prior AMI", observed & (test.prior_ami == 0)),
            ("Exclude index-time positives", observed & ~((test[f"y_{h}"] == 1) & (test.days_to_event == 0))),
            ("No prior AMI; exclude index-time positives", observed & (test.prior_ami == 0) & ~((test[f"y_{h}"] == 1) & (test.days_to_event == 0))),
        ]:
            part = test.loc[mask]
            robustness.append(dict(horizon=h, population=name,
                                   **binary_metrics(part[f"y_{h}"], part[f"prob_ami_{h}d"]),
                                   **confusion(part[f"y_{h}"], part[f"alert_{h}"])))
        part = test.loc[observed].sort_values("admittime").drop_duplicates("subject_id", keep="first")
        robustness.append(dict(horizon=h, population="Earliest evaluated index per patient", **binary_metrics(part[f"y_{h}"], part[f"prob_ami_{h}d"])))
        part = test.loc[observed]
        patient_weight = 1 / part.groupby("subject_id").subject_id.transform("size").to_numpy()
        robustness.append(dict(horizon=h, population="Equal total weight per patient", n=len(part), positive=int(part[f"y_{h}"].sum()),
                               AUC=roc_auc_score(part[f"y_{h}"], part[f"prob_ami_{h}d"], sample_weight=patient_weight),
                               AUPRC=average_precision_score(part[f"y_{h}"], part[f"prob_ami_{h}d"], sample_weight=patient_weight)))
    metrics, budgets, calibration, timing, robustness = map(pd.DataFrame, [metrics, budgets, calibration, timing, robustness])
    for name, frame in [("metrics", metrics), ("alert_budgets", budgets), ("calibration_deciles", calibration), ("event_timing", timing), ("robustness", robustness)]:
        frame.to_csv(out / f"tables/{name}.csv", index=False)
    pd.DataFrame(event_forecasts).to_csv(out / "tables/event_forecasting_opportunities.csv", index=False)
    test.to_pickle(out / "restricted/test_enriched.pkl")
    log("Core diagnostic tables saved")

    subjects, patient_index = np.unique(test.subject_id.to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), size=bootstrap).astype(np.float32)
    cis, paired = metric_bootstrap(test, weights, patient_index)
    cis.to_csv(out / "tables/patient_bootstrap_intervals.csv", index=False)
    paired.to_csv(out / "tables/paired_probe_differences.csv", index=False)
    groups = subgroup_definitions(test)
    subgroup_rows = []
    for h in HORIZONS:
        obs = test[f"m_{h}"].to_numpy() == 1
        yy = test[f"y_{h}"].to_numpy(dtype=bool)
        aa = test[f"alert_{h}"].to_numpy(dtype=bool)
        all_counts = []
        for _, _, _, group_mask in groups:
            eligible = obs & group_mask
            all_counts.extend(np.bincount(patient_index[cmask], minlength=len(subjects))
                              for cmask in [eligible & yy & aa, eligible & ~yy & aa, eligible & yy & ~aa, eligible & ~yy & ~aa])
        all_bcounts = (weights @ np.asarray(all_counts, dtype=np.float32).T).reshape(len(weights), len(groups), 4)
        for gi, (category, name, label, group_mask) in enumerate(groups):
            eligible = obs & group_mask
            result = confusion(yy[eligible], aa[eligible])
            bcounts = all_bcounts[:, gi, :]
            recalls = bcounts[:, 0] / np.maximum(bcounts[:, 0] + bcounts[:, 2], 1)
            fprs = bcounts[:, 1] / np.maximum(bcounts[:, 1] + bcounts[:, 3], 1)
            rlo, rhi = np.quantile(recalls, [.025, .975])
            flo, fhi = np.quantile(fprs, [.025, .975])
            subgroup_rows.append(dict(horizon=h, category=category, group=name, label=label,
                                      **binary_metrics(yy[eligible], test.loc[eligible, f"prob_ami_{h}d"]),
                                      **result, recall_low=rlo, recall_high=rhi, FPR_low=flo, FPR_high=fhi,
                                      share_all_FP=result["FP"] / max(1, int((obs & ~yy & aa).sum())),
                                      share_all_FN=result["FN"] / max(1, int((obs & yy & ~aa).sum()))))
    subgroups = pd.DataFrame(subgroup_rows)
    subgroups.to_csv(out / "tables/subgroups.csv", index=False)
    log("Subgroup error profiles and cluster intervals saved")

    xai = extract_xai(test, out)
    interventions, xai_profiles, xai_rows = [], [], []
    for h in HORIZONS:
        observed = test[test[f"m_{h}"] == 1]
        x = observed.merge(xai[xai.horizon == h], on="idx", how="left", validate="one_to_one")
        assert x.xai_score.notna().all()
        assert np.array_equal(x[f"y_{h}"], x.xai_y)
        max_diff = float(np.max(np.abs(x.xai_score - x[f"prob_ami_{h}d"])))
        audit["xai_checks"].append(dict(horizon=h, rows=len(x), max_abs_score_difference=max_diff))
        assert max_diff < 2e-5
        y = x[f"y_{h}"].to_numpy(dtype=bool)
        alert = x[f"alert_{h}"].to_numpy(dtype=bool)
        x["bucket"] = np.select([y & alert, ~y & alert, y & ~alert], ["TP", "FP", "FN"], default="TN")
        x["horizon"] = h
        xai_rows.append(x)
        for name in ["structured", "notes", "icd", "labs", "demo", "time"]:
            interventions.append(dict(horizon=h, intervention="without_" + name,
                                      **binary_metrics(y, x["without_" + name])))
        for bucket in ["TP", "FP", "FN", "TN"]:
            group = x[x.bucket == bucket]
            xai_profiles.append(dict(horizon=h, bucket=bucket, n=len(group),
                                      mean_score=group[f"prob_ami_{h}d"].mean(),
                                      mean_note_delta=group.delta_notes.mean(), median_note_delta=group.delta_notes.median(),
                                      note_delta_negative_fraction=(group.delta_notes < 0).mean(),
                                      note_threshold_cross_fraction=((group.without_notes >= thresholds[h]) != (group[f"prob_ami_{h}d"] >= thresholds[h])).mean(),
                                      mean_structured_delta=group.delta_structured.mean(),
                                      mean_structured_share=group.share_structured.mean(),
                                      mean_note_share=group.share_notes.mean()))
    interventions, xai_profiles = pd.DataFrame(interventions), pd.DataFrame(xai_profiles)
    enriched_xai = pd.concat(xai_rows, ignore_index=True)
    interventions.to_csv(out / "tables/input_interventions.csv", index=False)
    xai_profiles.to_csv(out / "tables/xai_error_profiles.csv", index=False)
    enriched_xai.to_pickle(out / "restricted/test_xai.pkl")

    gate_rows = []
    priors = [.2222, .2778, .4706, .6471, .7647]
    for h, prior in zip(HORIZONS, priors):
        c = test[f"gate_chronic_ami_{h}d"]
        gate_rows.append(dict(horizon=h, chronic_mean=c.mean(), chronic_std=c.std(), chronic_p05=c.quantile(.05),
                              chronic_p95=c.quantile(.95), prior=prior, mean_abs_distance_prior=(c - prior).abs().mean()))
    gates = pd.DataFrame(gate_rows)
    gates.to_csv(out / "tables/gate_behaviour.csv", index=False)
    scores = test[[f"prob_ami_{h}d" for h in HORIZONS]]
    correlations = scores.corr(method="spearman")
    correlations.columns = correlations.index = [str(h) for h in HORIZONS]
    correlations.to_csv(out / "tables/horizon_rank_correlation.csv")
    pair_violations, any_violations, eligible_pairs = 0, np.zeros(len(test), dtype=bool), 0
    strict = 0
    for a, b in zip(HORIZONS[:-1], HORIZONS[1:]):
        eligible = (test[f"m_{a}"] == 1) & (test[f"m_{b}"] == 1)
        delta = test[f"prob_ami_{a}d"] - test[f"prob_ami_{b}d"]
        strict += int((eligible & (delta > 0)).sum())
        pair_violations += int((eligible & (delta > .001)).sum())
        any_violations |= (eligible & (delta > .001)).to_numpy()
        eligible_pairs += int(eligible.sum())
    eligible_samples = (test[[f"m_{h}" for h in HORIZONS]].to_numpy()[:, :-1] * test[[f"m_{h}" for h in HORIZONS]].to_numpy()[:, 1:]).sum(axis=1) > 0
    monotonicity = dict(eligible_pairs=eligible_pairs, strict_pairs=strict,
                        strict_pair_rate=strict / eligible_pairs, tolerance_pair_rate=pair_violations / eligible_pairs,
                        tolerance_any_rate=float(any_violations[eligible_samples].mean()))
    save_json(out / "audit/monotonicity.json", monotonicity)
    audit["source_prediction_sha256"] = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    save_json(out / "audit/checks.json", audit)
    save_json(out / "analysis_protocol.json", dict(
        run=str(RUN.relative_to(ROOT)), cohort_source=str(DATA.relative_to(ROOT)), seed=SEED,
        bootstrap_replicates=bootstrap, bootstrap_unit="patient; index admissions within patients stay together",
        observation_masks="All horizon metrics use only m_h=1; no unobserved labels become negatives",
        error_threshold="Descriptive ROC threshold chosen on saved TEST predictions, FPR<=10%; not deployable validation-selected threshold",
        chance="AUROC=0.5, no-skill AP=observed prevalence; hypergeometric random capture at equal alert budgets",
        probe=dict(train_only=True, validation_tuning=False, features=probe_features, model="median imputation + scaling + L2 logistic C=1"),
        note_interventions="Saved checkpoint zero-input interventions, no retraining; sensitivity rather than causal attribution",
        event_timing="Event times used only for outcome-stratified analysis, never as predictors",
        uncertainty="Conditional on one saved trained checkpoint; excludes training-seed uncertainty and multiple exploratory comparisons",
    ))
    if render:
        create_figures(test, metrics, budgets, calibration, timing, robustness, cis, paired, subgroups,
                       interventions, xai_profiles, enriched_xai, gates, correlations, out)
        create_report(test, metrics, budgets, calibration, timing, robustness, cis, paired, subgroups,
                      interventions, xai_profiles, enriched_xai, gates, correlations, monotonicity, out)
        log(f"Completed report: {out / 'report.html'}")


def select_cases(test, enriched_xai, out):
    frame = enriched_xai[enriched_xai.horizon == 7].copy()
    threshold = float(pd.read_csv(out / "tables/metrics.csv").query("model == 'HACED' and horizon == 7").iloc[0].threshold_test_descriptive)
    selections, used = [], set()
    definitions = [
        ("TP-FIRST", "Đúng: AMI chưa có trong lịch sử", (frame.bucket == "TP") & (frame.prior_ami == 0), "median"),
        ("FP-BURDEN", "Báo nhầm: tiền sử AMI và bệnh thận mạn", (frame.bucket == "FP") & (frame.prior_ami == 1) & (frame.ckd == 1), "median"),
        ("FN-SPARSE", "Bỏ sót: ít lịch sử, chưa có AMI", (frame.bucket == "FN") & (frame.prior_ami == 0) & (frame.history_length <= 2), "median"),
        ("FN-NOTES", "Bỏ sót: điểm tăng khi bỏ ghi chú", (frame.bucket == "FN") & (frame.without_notes >= threshold), "median"),
        ("FP-WINDOW", "Báo nhầm 7 ngày; AMI xảy ra muộn hơn", (frame.bucket == "FP") & (frame.days_to_event > 7) & (frame.days_to_event <= 365), "median"),
        ("TN-PRIOR", "Đúng âm tính dù có tiền sử AMI", (frame.bucket == "TN") & (frame.prior_ami == 1) & (frame.m_365 == 1) & (frame.y_365 == 0), "median"),
    ]
    for alias, title, mask, _ in definitions:
        candidates = frame.loc[mask & ~frame.subject_id.isin(used)].sort_values("prob_ami_7d")
        if candidates.empty:
            continue
        chosen = candidates.iloc[len(candidates) // 2]
        used.add(int(chosen.subject_id))
        selections.append(dict(alias=alias, title=title, idx=int(chosen.idx), sample_id=chosen.sample_id,
                               subject_id=int(chosen.subject_id), bucket=chosen.bucket,
                               age=float(chosen.age), sex=chosen.sex, history_length=int(chosen.history_length),
                               gap_days=float(chosen.gap_days), score=float(chosen.prob_ami_7d),
                               without_notes=float(chosen.without_notes), without_structured=float(chosen.without_structured),
                               days_to_event=float(chosen.days_to_event) if pd.notna(chosen.days_to_event) else None,
                               prior_ami=int(chosen.prior_ami), coronary_disease=int(chosen.coronary_disease),
                               ckd=int(chosen.ckd), diabetes=int(chosen.diabetes), heart_failure=int(chosen.heart_failure),
                               index_time=chosen.admittime))
    wanted = {x["idx"]: x for x in selections}
    source = RUN / "xai/fold_1/ami_7d/top_risk_fpr10/local_explanations.jsonl"
    with source.open() as f:
        for line in f:
            d = json.loads(line)
            if d["idx"] in wanted:
                case = wanted[d["idx"]]
                index = stamp(case["index_time"])
                case["visits"] = [dict(relative_day=difference(stamp(v.get("admit_time")), index),
                                            diagnoses=v.get("top_diagnoses", []), has_note=v.get("has_note", False))
                                  for v in d.get("visit_summaries", [])]
                case["top_note_tokens"] = [x.get("token", "") for x in d.get("top_note_tokens", [])[:5]]
                case["acute_attention"] = d.get("model_extras", {}).get("attention_acute", [])
                case["chronic_attention"] = d.get("model_extras", {}).get("attention_chronic", [])
    save_json(out / "restricted/case_review_with_mapping.json", selections)
    safe = [{k: v for k, v in case.items() if k not in {"idx", "sample_id", "subject_id", "index_time"}} for case in selections]
    save_json(out / "case_examples.json", safe)
    return safe


def slice_control_analysis(test, out):
    cache = out / "tables/subgroup_probe_comparison.csv"
    if cache.exists():
        return pd.read_csv(cache)
    protocol = json.loads((out / "analysis_protocol.json").read_text())
    subjects, codes = np.unique(test.subject_id.to_numpy(), return_inverse=True)
    weights = np.random.default_rng(SEED).multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), size=protocol["bootstrap_replicates"]).astype(np.float32)
    slices = [
        ("all7", "7d · toàn test", 7, np.ones(len(test), dtype=bool)),
        ("all365", "365d · toàn test", 365, np.ones(len(test), dtype=bool)),
        ("prior7", "7d · có AMI trong lịch sử", 7, test.prior_ami == 1),
        ("prior365", "365d · có AMI trong lịch sử", 365, test.prior_ami == 1),
        ("delayed365", "365d · bỏ dương tính tại t=0", 365, ~((test.y_365 == 1) & (test.days_to_event == 0))),
        ("long365", "365d · lịch sử ≥10 visits", 365, test.history_length >= 10),
        ("nocad7", "7d · không mã mạch vành liên quan", 7, test.coronary_disease == 0),
        ("recent7", "7d · xuất viện gần nhất ≤7 ngày", 7, test.gap_days <= 7),
    ]
    rows = []
    for key, label, horizon, mask in slices:
        selected = np.asarray(mask) & (test[f"m_{horizon}"].to_numpy() == 1)
        y = test.loc[selected, f"y_{horizon}"].to_numpy(dtype=float)
        g = codes[selected]
        results, points = [], []
        for column in [f"prob_ami_{horizon}d", f"probe_{horizon}"]:
            score = test.loc[selected, column].to_numpy()
            points.append(binary_metrics(y, score))
            order = np.argsort(-score, kind="stable")
            yy, gg, ss = y[order], g[order], score[order]
            ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
            values = []
            for w in weights:
                tp = np.cumsum(w[gg] * yy)[ends]
                fp = np.cumsum(w[gg] * (1 - yy))[ends]
                recall = tp / tp[-1]
                precision = tp / np.maximum(tp + fp, 1)
                values.append([np.trapezoid(np.r_[0, recall], np.r_[0, fp / fp[-1]]), np.sum(np.diff(np.r_[0, recall]) * precision)])
            results.append(np.asarray(values))
        delta = results[0] - results[1]
        for j, metric in enumerate(["AUC", "AUPRC"]):
            low, high = np.quantile(delta[:, j], [.025, .975])
            rows.append(dict(slice=key, label=label, horizon=horizon, n=len(y), positive=int(y.sum()), metric=metric,
                             haced=points[0][metric], logistic=points[1][metric], difference=points[0][metric] - points[1][metric], low=low, high=high))
    frame = pd.DataFrame(rows)
    frame.to_csv(cache, index=False)
    log("Completed exploratory paired subgroup controls")
    return frame


def create_figures(test, metrics, budgets, calibration, timing, robustness, cis, paired, subgroups,
                   interventions, xai_profiles, enriched_xai, gates, correlations, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import PercentFormatter
    from sklearn.metrics import precision_recall_curve, roc_curve

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.labelsize": 10, "figure.titlesize": 16, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.grid": True, "grid.alpha": .16})
    colors = {7: "#2563eb", 30: "#0f766e", 90: "#8b5cf6", 180: "#d97706", 365: "#dc2626"}
    blue, teal, orange, red, grey = "#2563eb", "#0f766e", "#d97706", "#dc2626", "#64748b"
    haced = metrics[metrics.model == "HACED"].set_index("horizon")
    slice_controls = slice_control_analysis(test, out)
    catalog = []
    pdf = PdfPages(out / "discussion_figures.pdf")

    def save(fig, stem, title, caption, priority="main"):
        fig.text(.5, -.012, "HACED AMI exp21 · Test có nhãn quan sát · Phân tích hậu kiểm · FPR10 chọn trên test · CI 95% theo bệnh nhân (nếu có)",
                 ha="center", va="top", fontsize=7.5, color="#64748b")
        fig.savefig(out / f"figures/{stem}.png", bbox_inches="tight", facecolor="white")
        fig.savefig(out / f"figures/{stem}.svg", bbox_inches="tight", facecolor="white")
        fig.savefig(out / f"figures/{stem}.pdf", bbox_inches="tight", facecolor="white")
        pdf.savefig(fig, bbox_inches="tight", facecolor="white")
        catalog.append(dict(stem=stem, title=title, caption=caption, priority=priority))
        plt.close(fig)
        log(f"Rendered {stem}")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), layout="constrained")
    for h in [7, 365]:
        d = test[test[f"m_{h}"] == 1]
        y, s = d[f"y_{h}"], d[f"prob_ami_{h}d"]
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        axes[0].plot(fpr, tpr, color=colors[h], label=f"{h}d: AUC={haced.loc[h, 'AUC']:.3f}", lw=2)
        axes[1].plot(rec, prec, color=colors[h], label=f"{h}d: AP={haced.loc[h, 'AUPRC']:.3f}", lw=2)
        axes[1].axhline(y.mean(), color=colors[h], ls=":", alpha=.7, label=f"Ngẫu nhiên {h}d: {y.mean():.1%}")
    axes[0].plot([0, 1], [0, 1], "--", color=grey, label="Ngẫu nhiên: AUC=0,5")
    axes[0].set(title="Thứ tự nguy cơ có tín hiệu", xlabel="False-positive rate", ylabel="Recall", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(title="Precision–recall vượt mức nền", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, .7))
    for ax in axes[:2]:
        ax.legend(fontsize=8, loc="best")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    x = np.arange(5)
    lift = haced.loc[HORIZONS, "AP_lift"].to_numpy()
    low, high = [], []
    for h in HORIZONS:
        ci = cis[(cis.model == "HACED") & (cis.horizon == h) & (cis.metric == "AP_lift")].iloc[0]
        low.append(ci.low); high.append(ci.high)
    axes[2].bar(x, lift, color=[colors[h] for h in HORIZONS], alpha=.9)
    axes[2].errorbar(x, lift, yerr=[lift - low, np.asarray(high) - lift], fmt="none", ecolor="#111827", capsize=4)
    axes[2].axhline(1, color=grey, ls="--")
    axes[2].set(xticks=x, xticklabels=[f"{h}d" for h in HORIZONS], ylabel="AP / tỷ lệ dương tính quan sát", title="AP cao gấp bao nhiêu lần ngẫu nhiên?", ylim=(0, max(high) * 1.18))
    for a, b in zip(x, lift):
        axes[2].text(a, b + .08, f"{b:.2f}×", ha="center", weight="bold")
    fig.suptitle("01 · Mô hình phân biệt AMI tốt hơn một thứ tự ngẫu nhiên")
    save(fig, "figure_01_random_benchmark", "Có tín hiệu dự đoán ngoài ngẫu nhiên",
         "ROC/PR trên đúng các nhãn test có quan sát. AP ngẫu nhiên xấp xỉ tỷ lệ dương tính. Thanh sai số: bootstrap 500 lần theo bệnh nhân, có giữ các lần nhập viện cùng bệnh nhân trong một cụm.")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for h in HORIZONS:
        z = budgets[budgets.horizon == h]
        axes[0].plot(z.fraction, z.recall, marker="o", ms=4, color=colors[h], label=f"{h}d")
    axes[0].plot([0, 1], [0, 1], "--", color=grey, label="Xếp hạng ngẫu nhiên")
    axes[0].set(xlim=(0, .5), ylim=(0, 1), xlabel="Tỷ lệ hồ sơ được ưu tiên xem", ylabel="Tỷ lệ AMI được tìm thấy", title="Cùng khối lượng xem hồ sơ")
    axes[0].legend(fontsize=8)
    axes[0].xaxis.set_major_formatter(PercentFormatter(1)); axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    b = budgets[np.isclose(budgets.fraction, .1)].set_index("horizon").loc[HORIZONS]
    x = np.arange(5)
    axes[1].bar(x - .18, b.precision, .36, color=blue, label="Top 10% theo HACED")
    axes[1].bar(x + .18, haced.loc[HORIZONS, "prevalence"], .36, color="#cbd5e1", label="Chọn ngẫu nhiên 10%")
    axes[1].set(xticks=x, xticklabels=[f"{h}d" for h in HORIZONS], ylabel="Precision trong nhóm được ưu tiên", title="Một cảnh báo chứa bao nhiêu ca AMI?")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1)); axes[1].legend(fontsize=8)
    z = b.loc[7]; n = haced.loc[7, "n"]; prevalence = haced.loc[7, "prevalence"]
    model_tp = z.TP / n * 10000
    random_tp = .1 * prevalence * 10000
    values = np.array([[model_tp, 1000 - model_tp], [random_tp, 1000 - random_tp]])
    axes[2].barh([1, 0], values[:, 0], color=teal, label="Có AMI")
    axes[2].barh([1, 0], values[:, 1], left=values[:, 0], color="#fca5a5", label="Không có AMI trong 7 ngày")
    for i in range(2):
        if values[i, 0] < 70:
            axes[2].text(values[i, 0] + 12, 1 - i, f"{values[i, 0]:.0f}", ha="left", va="center", color="#111827", weight="bold")
        else:
            axes[2].text(values[i, 0] / 2, 1 - i, f"{values[i, 0]:.0f}", ha="center", va="center", color="white", weight="bold")
        axes[2].text(values[i, 0] + values[i, 1] / 2, 1 - i, f"{values[i, 1]:.0f}", ha="center", va="center")
    axes[2].set(yticks=[1, 0], yticklabels=["HACED", "Ngẫu nhiên"], xlabel="Trong 1.000 hồ sơ ưu tiên / 10.000 mẫu test tương đương", title=f"7 ngày: tìm thấy {model_tp / random_tp:.1f}× ca AMI với cùng ngân sách", xlim=(0, 1000), ylim=(-.7, 1.8))
    axes[2].legend(fontsize=8, loc="upper right")
    fig.suptitle("02 · Lợi ích thực tế khi chỉ có thể xem một phần hồ sơ")
    save(fig, "figure_02_alert_budget", "Lợi ích theo ngân sách cảnh báo",
         "Top-k chọn theo điểm số, không dùng nhãn để chọn hồ sơ. Quy đổi 10.000 mẫu giữ nguyên tỷ lệ dương tính của test; đây là minh họa trên các mẫu nhập viện, không phải 10.000 người độc lập. Phần lớn cảnh báo vẫn là âm tính.")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    at_zero = timing[timing.event_interval == "At index (t=0)"].set_index("horizon")
    share = at_zero.loc[HORIZONS, "positive"].to_numpy() / haced.loc[HORIZONS, "positive"].to_numpy()
    axes[0].bar(np.arange(5), share, color=[colors[h] for h in HORIZONS])
    axes[0].set(xticks=np.arange(5), xticklabels=[f"{h}d" for h in HORIZONS], ylim=(0, 1.12), ylabel="Trong các mẫu dương tính", title="AMI ở ngay lần nhập viện làm mốc")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    for i, s in enumerate(share): axes[0].text(i, s + .025, f"{s:.1%}", ha="center", weight="bold")
    z = timing[timing.horizon == 365].copy()
    axes[1].bar(np.arange(len(z)), z.recall, color=[grey] + [teal] * (len(z) - 1))
    axes[1].set(xticks=np.arange(len(z)), xticklabels=["t=0", "0–7", "8–30", "31–90", "91–180", "181–365"][:len(z)], ylabel="Recall ở ngưỡng hậu kiểm FPR≤10%", xlabel="Khoảng cách từ mốc tới sự kiện (ngày)", ylim=(0, 1), title="365 ngày: bắt được sự kiện vào lúc nào?")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for i, r in enumerate(z.itertuples()):
        axes[1].text(i, r.recall + .025, f"{r.recall:.0%}\nn={r.positive:,}", ha="center", fontsize=8)
    delayed = robustness[robustness.population == "Exclude index-time positives"].set_index("horizon")
    axes[2].plot(HORIZONS, haced.loc[HORIZONS, "AUC"], "o-", color=blue, label="Task gốc")
    axes[2].plot(HORIZONS, delayed.loc[HORIZONS, "AUC"], "s-", color=orange, label="Bỏ ca dương tính tại t=0")
    axes[2].axhline(.5, color=grey, ls="--")
    axes[2].set(xscale="log", xticks=HORIZONS, xticklabels=[str(h) for h in HORIZONS], xlabel="Horizon (ngày)", ylabel="AUC", title="Khả năng dự báo sự kiện sau mốc", ylim=(.45, .95))
    axes[2].legend(fontsize=8)
    fig.suptitle("03 · Tách nhận diện tại lần nhập viện mốc khỏi dự báo sự kiện về sau")
    save(fig, "figure_03_event_timing", "Thời điểm xảy ra sự kiện thay đổi cách hiểu kết quả",
         "Thời gian nhãn là thời điểm nhập viện có mã AMI, không phải giờ khởi phát lâm sàng. Task dùng [index_time, index_time+h]. Phân tích bỏ t=0 giữ nguyên âm tính và loại dương tính tại mốc; đó là đánh giá có điều kiện, không phải một cohort forecasting thiết kế trước. Nhóm sau mốc ở 7 ngày chỉ có 33 mẫu dương tính.")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for ax, h in zip(axes[:2], [7, 365]):
        z = calibration[calibration.horizon == h]
        ax.plot(z.decile, z.observed_rate, "o-", color=colors[h], label="Tỷ lệ AMI quan sát")
        ax.plot(z.decile, z.mean_score, "s--", color=grey, label="Điểm xác suất trung bình")
        ax.set(xlabel="Nhóm nguy cơ từ thấp tới cao (10 nhóm bằng số mẫu)", ylabel="Xác suất / tần suất", title=f"{h} ngày: thứ tự tăng đúng, mức xác suất quá thấp", xticks=[1, 3, 5, 7, 10])
        ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend(fontsize=8)
    skill = haced.loc[HORIZONS, "Brier_skill"]
    axes[2].bar(np.arange(5), skill, color=[red if x < 0 else teal for x in skill])
    axes[2].axhline(0, color=grey)
    axes[2].set(xticks=np.arange(5), xticklabels=[f"{h}d" for h in HORIZONS], ylabel="Brier skill so với xác suất hằng từ train", title="Xác suất thô kém baseline hằng nếu skill <0")
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("04 · Xác suất thô thấp hơn tần suất sự kiện thực tế")
    save(fig, "figure_04_calibration", "Học thứ tự nguy cơ, xác suất thô chưa đáng tin",
         "Baseline Brier luôn dự đoán tỷ lệ AMI của TRAIN ở từng horizon, rồi chấm trên TEST. Các nhóm decile được tạo bằng thứ tự điểm test, không fit calibrator. Ngưỡng 0,5 gần như không phát hiện AMI vì điểm số bị nén thấp.")

    def forest(groups, stem, title, caption, priority="main"):
        z = subgroups[subgroups.group.isin(groups)]
        fig, axes = plt.subplots(1, 2, figsize=(15.5, max(6, len(groups) * .48)), layout="constrained")
        for ax, metric, lo, hi, lim, xlabel in [
            (axes[0], "recall", "recall_low", "recall_high", (0, 1), "Recall trong những ca có AMI"),
            (axes[1], "FPR", "FPR_low", "FPR_high", (0, .65), "FPR trong những ca không có AMI"),
        ]:
            for offset, h in [(-.13, 7), (.13, 365)]:
                part = z[z.horizon == h].set_index("group").loc[groups]
                yy = np.arange(len(part)) + offset
                ax.errorbar(part[metric], yy, xerr=[part[metric] - part[lo], part[hi] - part[metric]],
                            fmt="o", color=colors[h], ms=5, capsize=2, label=f"{h}d")
            ax.set(xlim=lim, yticks=np.arange(len(groups)), yticklabels=z[z.horizon == 7].set_index("group").loc[groups, "label"], xlabel=xlabel)
            ax.invert_yaxis(); ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.legend(fontsize=9)
            ax.axvline(.1 if metric == "FPR" else haced.loc[7, "recall"], color=grey, ls="--", alpha=.7)
        axes[0].set_title("Nhóm nào dễ bị bỏ sót?"); axes[1].set_title("Nhóm nào dễ bị báo động nhầm?")
        fig.suptitle(title)
        save(fig, stem, title.split("·")[-1].strip(), caption, priority)

    forest(["prior_ami_yes", "prior_ami_no", "cad_yes", "cad_no", "ckd", "diabetes", "heart_failure",
            "history_1", "history_2_3", "history_10_plus", "gap_0_7", "gap_180_plus", "notes_no"],
           "figure_05_clinical_errors", "05 · Sai sót gắn với kiểu bệnh sử và mức độ dữ liệu",
           "Cùng một ngưỡng hậu kiểm theo toàn test cho mỗi horizon. Thanh sai số bootstrap theo bệnh nhân. Recall dùng mẫu dương tính làm mẫu số; FPR dùng mẫu âm tính. Các nhóm lâm sàng có thể chồng lấp; số lượng và tỷ lệ tuyệt đối có trong tables/subgroups.csv.")

    fig, axes = plt.subplots(2, 2, figsize=(17, 9), layout="constrained")
    axes = axes.flatten()
    for ax, metric, ylabel in [(axes[0], "AUC", "AUC"), (axes[1], "AUPRC", "AP"), (axes[2], "Brier", "Brier (thấp hơn tốt hơn)")]:
        for model, color, marker in [("HACED", blue, "o"), ("Simple history logistic", orange, "s")]:
            z = metrics[metrics.model == model].set_index("horizon").loc[HORIZONS]
            ax.plot(np.arange(5), z[metric], marker=marker, color=color, lw=2, label=model)
            if metric in ["AUC", "AUPRC"]:
                ci = cis[(cis.model == model) & (cis.metric == metric)].set_index("horizon").loc[HORIZONS]
                ax.fill_between(np.arange(5), ci.low, ci.high, color=color, alpha=.12)
        if metric == "AUC":
            z = metrics[metrics.model == "Prior AMI rule"].set_index("horizon").loc[HORIZONS]
            ax.plot(np.arange(5), z.AUC, ":", color=grey, label="Chỉ tiền sử AMI")
        ax.set(xticks=np.arange(5), xticklabels=[f"{h}d" for h in HORIZONS], ylabel=ylabel)
        ax.legend(fontsize=8)
    axes[0].set_title("Phân biệt vượt ngoài tiền sử AMI?")
    axes[1].set_title("AP so với logistic chỉ dùng 14 biến lịch sử")
    axes[2].set_title("Baseline đơn giản dự đoán xác suất thế nào?")
    slices = slice_controls[(slice_controls.metric == "AUPRC") & ~slice_controls.slice.isin(["nocad7", "recent7"])].copy()
    yy = np.arange(len(slices))
    axes[3].errorbar(slices.difference, yy, xerr=[slices.difference - slices.low, slices.high - slices.difference], fmt="o", color=blue, capsize=3)
    axes[3].axvline(0, color=grey, ls="--")
    axes[3].set(yticks=yy, yticklabels=slices.label, xlabel="AP HACED − AP logistic; CI paired theo bệnh nhân", title="Điểm mạnh có thể nằm trong những lát cắt cụ thể")
    axes[3].invert_yaxis()
    fig.suptitle("06 · Đối chứng với một mô hình lịch sử đơn giản, fit trên train")
    save(fig, "figure_06_simple_control", "HACED học thêm bao nhiêu ngoài bệnh sử đơn giản?",
         "Logistic L2 C=1 dùng 14 biến lịch sử; fit riêng từng horizon chỉ trên TRAIN có nhãn, không tune bằng test. Vùng mờ/whisker là CI bootstrap theo bệnh nhân. Panel lát cắt là phân tích khám phá sau khi xem dữ liệu, chưa hiệu chỉnh nhiều so sánh; giá trị >0 gợi ý HACED có AP tốt hơn trong lát cắt đó. Các đối chứng này là phân tích bổ sung, không phải kết quả công bố trong paper.")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), layout="constrained")
    names = ["without_notes", "without_icd", "without_labs", "without_demo", "without_time", "without_structured"]
    changes = np.array([[100 * (interventions[(interventions.horizon == h) & (interventions.intervention == n)].iloc[0].AUPRC / haced.loc[h, "AUPRC"] - 1) for h in HORIZONS] for n in names])
    vmax = max(10, np.nanmax(np.abs(changes)))
    im = axes[0].imshow(changes, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[0].set(xticks=np.arange(5), xticklabels=[f"{h}d" for h in HORIZONS], yticks=np.arange(6),
                yticklabels=["Bỏ notes", "Bỏ ICD", "Bỏ labs", "Bỏ demographics", "Bỏ time", "Bỏ structured"], title="AP thay đổi khi che một nhóm đầu vào")
    for i in range(6):
        for j in range(5):
            label = f"{changes[i,j]:+.1f}%" if abs(changes[i,j]) < 1 else f"{changes[i,j]:+.0f}%"
            axes[0].text(j, i, label, ha="center", va="center", color="white" if abs(changes[i,j]) > vmax * .6 else "#111827", fontsize=9)
    fig.colorbar(im, ax=axes[0], shrink=.6, label="Thay đổi AP tương đối (%)")
    for bucket, color in [("TP", teal), ("FP", orange), ("FN", red), ("TN", grey)]:
        z = xai_profiles[xai_profiles.bucket == bucket].set_index("horizon").loc[HORIZONS]
        axes[1].plot(np.arange(5), z.mean_note_delta * 100, "o-", color=color, label=bucket)
    axes[1].axhline(0, color=grey, ls="--")
    axes[1].set(xticks=np.arange(5), xticklabels=[f"{h}d" for h in HORIZONS], ylabel="Điểm gốc − điểm khi bỏ notes (điểm %)", title="Ghi chú nâng/hạ điểm ở từng nhóm đúng/sai")
    axes[1].legend(fontsize=8)
    functional = pd.read_csv(RUN / "functional_ablation/functional_ablation_summary.csv")
    values = functional.macro_AUPRC.to_numpy()
    axes[2].bar(np.arange(3), values, color=[blue, orange, teal])
    axes[2].set(xticks=np.arange(3), xticklabels=["Đầy đủ", "Zero acute", "Zero chronic"], ylabel="Macro-AP", title="Intervention lên hai stream tại inference", ylim=(0, max(values) * 1.2))
    for i, v in enumerate(values): axes[2].text(i, v + .004, f"{v:.4f}", ha="center", weight="bold")
    fig.suptitle("07 · Mô hình phụ thuộc đầu vào nào và các stream đóng góp ra sao?")
    save(fig, "figure_07_input_and_stream_interventions", "Bằng chứng phụ thuộc đầu vào và stream",
         "Tái sử dụng các intervention đã lưu của chính checkpoint; full stream đã được reproduction_check xác nhận trùng dự đoán gốc. Che đầu vào/zero stream không retrain và có thể tạo dữ liệu ngoài phân bố. Số liệu đo độ nhạy của checkpoint, không phải tác động nhân quả hay hiệu năng của mô hình đã train thiếu modality.")

    phenotypes = [("prior_ami", "Có AMI lịch sử"), ("coronary_disease", "Bệnh mạch vành"), ("ckd", "Bệnh thận mạn"),
                  ("diabetes", "Đái tháo đường"), ("heart_failure", "Suy tim"), ("history_10", "Lịch sử ≥10 lần"),
                  ("history_1", "Lịch sử 1 lần"), ("gap_180", "Lịch sử cách >180 ngày"), ("no_note", "Không có notes")]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7), layout="constrained")
    profiles = []
    for ax, h in zip(axes, [7, 365]):
        d = enriched_xai[enriched_xai.horizon == h].copy()
        d["history_10"] = d.history_length >= 10; d["history_1"] = d.history_length == 1
        d["gap_180"] = d.gap_days > 180; d["no_note"] = d.has_note == 0
        order = ["TP", "FP", "FN", "TN"]
        matrix = np.array([[100 * d.loc[d.bucket == b, col].mean() for b in order] for col, _ in phenotypes])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set(xticks=np.arange(4), xticklabels=[f"{b}\nn={(d.bucket == b).sum():,}" for b in order],
               yticks=np.arange(len(phenotypes)), yticklabels=[label for _, label in phenotypes], title=f"{h} ngày · tỷ lệ có đặc điểm trong từng nhóm (%)")
        for i in range(len(phenotypes)):
            for j, b in enumerate(order):
                ax.text(j, i, f"{matrix[i,j]:.0f}%", ha="center", va="center", color="white" if matrix[i,j] > 55 else "#111827")
                profiles.append(dict(horizon=h, bucket=b, feature=phenotypes[i][0], fraction=matrix[i,j] / 100))
    pd.DataFrame(profiles).to_csv(out / "tables/error_phenotypes.csv", index=False)
    fig.suptitle("08 · Chân dung các ca bắt đúng, báo nhầm, bỏ sót và âm tính đúng")
    save(fig, "figure_08_error_phenotypes", "Các ca đúng và sai có bệnh sử khác nhau thế nào?",
         "Mỗi ô dùng tổng số mẫu trong cột làm mẫu số. TP/FP/FN/TN dùng ngưỡng test hậu kiểm. Bảng là mô tả kiểu hình, cần đọc cùng tỷ lệ sai theo subgroup ở hình 05 để không nhầm nhóm phổ biến với nhóm có rủi ro sai cao.")

    forest(["sex_M", "sex_F", "age_lt50", "age_50_64", "age_65_79", "age_80_plus",
            "race_White", "race_Black", "race_Asian", "race_Hispanic/Latino", "race_Other/unknown"],
           "figure_09_demographic_errors", "09 · Khác biệt sai số theo nhân khẩu học",
           "Phân tích khám phá tại cùng ngưỡng toàn test; chưa hiệu chỉnh khác biệt bệnh nền và tỷ lệ bệnh. Tuổi lấy từ lần khám lịch sử cuối. Race được gộp theo tiền tố từ nhãn nguồn. Nhóm nhỏ có CI rộng; số ca dương tính có trong bảng CSV. Không diễn giải khác biệt thô thành tác động nhân quả của tuổi/giới/race.", "appendix")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    axes[0].plot(np.arange(5), gates.chronic_mean, "o-", color=teal, label="Gate chronic trung bình")
    axes[0].fill_between(np.arange(5), gates.chronic_p05, gates.chronic_p95, color=teal, alpha=.16, label="P5–P95 giữa các mẫu")
    axes[0].plot(np.arange(5), gates.prior, "x--", color=grey, label="Prior đã đặt trong loss")
    axes[0].set(xticks=np.arange(5), xticklabels=[f"{h}d" for h in HORIZONS], ylim=(0, 1), ylabel="Khối lượng gate chronic", title="Gate thay đổi theo horizon gần prior")
    axes[0].legend(fontsize=8)
    im = axes[1].imshow(correlations.to_numpy(), cmap="Blues", vmin=.8, vmax=1)
    axes[1].set(xticks=np.arange(5), yticks=np.arange(5), xticklabels=[f"{h}d" for h in HORIZONS], yticklabels=[f"{h}d" for h in HORIZONS], title="Horizon đổi thứ tự bệnh nhân bao nhiêu?")
    for i in range(5):
        for j in range(5): axes[1].text(j, i, f"{correlations.iloc[i,j]:.3f}", ha="center", va="center", color="white" if correlations.iloc[i,j] > .94 else "#111827")
    fig.colorbar(im, ax=axes[1], shrink=.6, label="Spearman")
    z = enriched_xai[(enriched_xai.horizon == 7) & (enriched_xai.history_length >= 3)]
    positions = ["acute_last_attention", "chronic_last_attention", "chronic_first_attention"]
    axes[2].boxplot([z[col].dropna() for col in positions], tick_labels=["Acute:\nlần cuối", "Chronic:\nlần cuối", "Chronic:\nlần đầu"], showfliers=False)
    axes[2].set(ylim=(0, 1.05), ylabel="Khối lượng attention", title=f"Phân bổ attention khi ≥3 visits (n={len(z):,})")
    fig.suptitle("10 · Cơ chế horizon: gate theo prior và mức độ đổi thứ tự nguy cơ")
    save(fig, "figure_10_horizon_behaviour", "Gate, thứ tự nguy cơ và recency",
         "Dải gate là phân vị giữa các mẫu nhập viện, không phải CI. Prior là thành phần được chủ động đưa vào huấn luyện. Correlation cao có thể phù hợp với nhãn tích lũy, nhưng chưa chứng minh model định vị tốt thời gian sự kiện. Attention mô tả routing; không thay thế visit-removal attribution, vốn chưa có trong run này.", "appendix")

    cases = select_cases(test, enriched_xai, out)
    fig, axes = plt.subplots(3, 2, figsize=(17, 12), layout="constrained")
    for ax, case in zip(axes.flat, cases):
        visits = case.get("visits", [])
        days = [x["relative_day"] for x in visits]
        weights_case = case.get("acute_attention", [])
        if len(weights_case) != len(days): weights_case = [0] * len(days)
        ax.scatter(days, np.zeros(len(days)), s=35 + 130 * np.asarray(weights_case), c=weights_case,
                   cmap="YlOrRd", vmin=0, vmax=1, edgecolor=grey, linewidth=.5, zorder=3)
        ax.axvline(0, color="#111827", lw=1.4)
        ax.axvspan(0, 7, color=blue, alpha=.08)
        if case["days_to_event"] is not None:
            ax.scatter([case["days_to_event"]], [.18], marker="*", s=130, color=red, zorder=4)
            ax.text(case["days_to_event"], .23, f"AMI: +{case['days_to_event']:.0f}d", ha="center", fontsize=8)
        ax.set_xscale("symlog", linthresh=7)
        ax.set(ylim=(-.65, .5), yticks=[], xlabel="Ngày so với mốc dự đoán (thang symlog)", title=f"{case['alias']} · {case['title']}")
        clinical = ", ".join(label for col, label in [("prior_ami", "AMI cũ"), ("coronary_disease", "bệnh mạch vành"), ("ckd", "CKD"), ("diabetes", "đái tháo đường"), ("heart_failure", "suy tim")] if case[col]) or "Chưa có các cờ bệnh sử trên"
        ax.text(.02, .05, f"{case['sex']}, tuổi lịch sử {case['age']:.0f}; {case['history_length']} visits; cách xuất viện {case['gap_days']:.0f} ngày\n{clinical}\nScore 7d={case['score']:.2%}; khi bỏ notes={case['without_notes']:.2%}", transform=ax.transAxes, fontsize=9, va="bottom")
        ax.grid(axis="y", visible=False)
    fig.suptitle("11 · Ví dụ có chủ đích để thảo luận các kiểu đúng/sai\nMốc t=0 ở đường đen; chấm là visit lịch sử; sao đỏ là AMI đích", fontsize=16)
    save(fig, "figure_11_case_timelines", "Ví dụ đúng/sai và diễn biến lịch sử",
         "Mỗi trường hợp là mẫu gần trung vị điểm của một kiểu hình đã định nghĩa, chọn khác bệnh nhân. Alias thay mã bệnh nhân. Kích thước/màu chấm biểu diễn attention acute, không phải tác động nhân quả. Đây là minh họa có chủ đích; tần suất các kiểu sai được báo bằng bảng toàn test.", "appendix")
    pdf.close()
    save_json(out / "figure_catalog.json", catalog)


def diagnostic_followups(test, enriched_xai, out):
    windows, disagreements, descriptors = [], [], []
    for h in HORIZONS:
        observed = test[test[f"m_{h}"] == 1].copy()
        if h < 365:
            negatives = observed[(observed[f"y_{h}"] == 0) & (observed.m_365 == 1)]
            for alert, bucket in [(True, "FP"), (False, "TN")]:
                z = negatives[negatives[f"alert_{h}"] == alert]
                windows.append(dict(horizon=h, bucket=bucket, known_365d_negatives=len(z),
                                    later_AMI=int(z.y_365.sum()), later_AMI_rate=float(z.y_365.mean())))
        k = int(math.ceil(.1 * len(observed)))
        haced_ids = observed.nlargest(k, f"prob_ami_{h}d", keep="first").index
        probe_ids = observed.nlargest(k, f"probe_{h}", keep="first").index
        ha = observed.index.isin(haced_ids)
        pa = observed.index.isin(probe_ids)
        yy = observed[f"y_{h}"].to_numpy() == 1
        recovered = observed.loc[yy & pa & ~ha]
        lost = observed.loc[yy & ha & ~pa]
        disagreements.append(dict(horizon=h, alerts_per_model=k, haced_tp=int((yy & ha).sum()),
                                   probe_tp=int((yy & pa).sum()), shared_tp=int((yy & ha & pa).sum()),
                                   probe_only_tp=len(recovered), haced_only_tp=len(lost),
                                   probe_only_no_prior_ami=float((recovered.prior_ami == 0).mean()),
                                   probe_only_female=float((recovered.sex == "F").mean()),
                                   probe_only_median_gap=float(recovered.gap_days.median())))
        x = enriched_xai[enriched_xai.horizon == h]
        for bucket in ["TP", "FP", "FN", "TN"]:
            z = x[x.bucket == bucket]
            for feature in ["age", "history_length", "gap_days", "last_lab_count", "last_creatinine", "last_hemoglobin", "last_glucose"]:
                a = pd.to_numeric(z[feature], errors="coerce").dropna()
                descriptors.append(dict(horizon=h, bucket=bucket, feature=feature, n_available=len(a),
                                        n_bucket=len(z), median=float(a.median()), p25=float(a.quantile(.25)), p75=float(a.quantile(.75))))
    pd.DataFrame(windows).to_csv(out / "tables/later_events_among_false_alerts.csv", index=False)
    pd.DataFrame(disagreements).to_csv(out / "tables/equal_budget_model_disagreement.csv", index=False)
    pd.DataFrame(descriptors).to_csv(out / "tables/error_group_continuous_features.csv", index=False)
    return pd.DataFrame(windows), pd.DataFrame(disagreements)


def create_report(test, metrics, budgets, calibration, timing, robustness, cis, paired, subgroups,
                  interventions, xai_profiles, enriched_xai, gates, correlations, monotonicity, out):
    windows, disagreements = diagnostic_followups(test, enriched_xai, out)
    h = metrics[metrics.model == "HACED"].set_index("horizon")
    p = metrics[metrics.model == "Simple history logistic"].set_index("horizon")
    b = budgets[np.isclose(budgets.fraction, .1)].set_index("horizon")
    source_audit = json.loads((out / "audit/extraction.json").read_text())
    catalog = json.loads((out / "figure_catalog.json").read_text())
    cases = json.loads((out / "case_examples.json").read_text())
    slice_controls = pd.read_csv(out / "tables/subgroup_probe_comparison.csv")
    delayed_control = slice_controls[(slice_controls.slice == "delayed365") & (slice_controls.metric == "AUPRC")].iloc[0]
    prior_control = slice_controls[(slice_controls.slice == "prior7") & (slice_controls.metric == "AUPRC")].iloc[0]
    recent_control = slice_controls[(slice_controls.slice == "recent7") & (slice_controls.metric == "AUPRC")].iloc[0]
    recent_auc = slice_controls[(slice_controls.slice == "recent7") & (slice_controls.metric == "AUC")].iloc[0]
    percent = lambda v, digits=1: f"{v * 100:.{digits}f}%"
    number = lambda v: f"{v:,.0f}".replace(",", ".")

    def subgroup(horizon, group):
        return subgroups[(subgroups.horizon == horizon) & (subgroups.group == group)].iloc[0]

    def ci(horizon, metric, model="HACED"):
        row = cis[(cis.horizon == horizon) & (cis.metric == metric) & (cis.model == model)].iloc[0]
        return f"{row.estimate:.3f} [{row.low:.3f}; {row.high:.3f}]"

    def table(frame, columns, formats=None):
        selected = frame[list(columns)].copy()
        for col, function in (formats or {}).items():
            selected[col] = selected[col].map(function)
        return '<div class="table-scroll">' + selected.rename(columns=columns).to_html(index=False, border=0, escape=True, na_rep="—") + "</div>"

    def figure(stem):
        entry = next(x for x in catalog if x["stem"] == stem)
        return f'''<figure><a href="figures/{stem}.png"><img src="figures/{stem}.svg" alt="{html.escape(entry['title'])}" loading="lazy"></a><figcaption><b>{html.escape(entry['title'])}.</b> {html.escape(entry['caption'])} <span class="downloads"><a href="figures/{stem}.png">PNG</a> · <a href="figures/{stem}.svg">SVG</a> · <a href="figures/{stem}.pdf">PDF</a></span></figcaption></figure>'''

    cohort = dict(test_samples=len(test), test_patients=int(test.subject_id.nunique()),
                  raw_test_samples=64394, raw_test_subjects=source_audit["subjects_by_split_raw"]["test"],
                  excluded_test_samples=64394 - len(test), observed_pairs=int(h.n.sum()))
    point = h.loc[7]
    top10 = b.loc[7]
    prior_yes, prior_no = subgroup(7, "prior_ami_yes"), subgroup(7, "prior_ami_no")
    cad_yes, cad_no = subgroup(7, "cad_yes"), subgroup(7, "cad_no")
    ckd = subgroup(7, "ckd")
    gap = subgroup(7, "gap_180_plus")
    male, female = subgroup(7, "sex_M"), subgroup(7, "sex_F")
    at0 = int(timing[(timing.horizon == 7) & (timing.event_interval == "At index (t=0)")].positive.iloc[0])
    delayed = robustness[(robustness.horizon == 365) & (robustness.population == "Exclude index-time positives")].iloc[0]
    fn_notes = xai_profiles[(xai_profiles.horizon == 7) & (xai_profiles.bucket == "FN")].iloc[0]
    tp_notes = xai_profiles[(xai_profiles.horizon == 7) & (xai_profiles.bucket == "TP")].iloc[0]
    without_notes_7 = interventions[(interventions.horizon == 7) & (interventions.intervention == "without_notes")].iloc[0]
    without_notes_365 = interventions[(interventions.horizon == 365) & (interventions.intervention == "without_notes")].iloc[0]
    attention = enriched_xai[(enriched_xai.horizon == 7) & (enriched_xai.history_length >= 3)]
    functional = pd.read_csv(RUN / "functional_ablation/functional_ablation_summary.csv").set_index("variant")
    late_fp = windows[(windows.horizon == 7) & (windows.bucket == "FP")].iloc[0]
    late_tn = windows[(windows.horizon == 7) & (windows.bucket == "TN")].iloc[0]
    insights = [
        f"HACED có tín hiệu xếp hạng vượt ngẫu nhiên: AUC {point.AUC:.3f} ở 7 ngày và {h.loc[365, 'AUC']:.3f} ở 365 ngày; AP cao gấp {h.AP_lift.min():.2f}–{h.AP_lift.max():.2f} lần mức nền theo từng horizon.",
        f"Cùng ngân sách ưu tiên 10% hồ sơ ở 7 ngày, HACED tìm được {int(top10.TP)} ca AMI so với kỳ vọng {top10.random_expected_tp:.0f} ca khi chọn ngẫu nhiên, tức {top10.TP / top10.random_expected_tp:.2f} lần; precision {percent(top10.precision)} và bỏ sót {percent(1 - top10.recall)} ca dương tính.",
        f"Đối chứng logistic 14 biến lịch sử chỉ fit trên train đạt AUC/AP 7 ngày {p.loc[7, 'AUC']:.3f}/{p.loc[7, 'AUPRC']:.3f}, cao hơn HACED {point.AUC:.3f}/{point.AUPRC:.3f}. CI paired theo bệnh nhân của chênh lệch AP loại 0 ở 7–180 ngày; 365 ngày còn bất định.",
        f"{at0}/{int(point.positive)} ({percent(at0 / point.positive)}) nhãn dương tính 7 ngày thuộc chính index admission. Task 7 ngày chủ yếu phân biệt đợt nhập viện mốc có mã AMI từ tiền sử; chỉ 33 mẫu có đợt nhập viện AMI bắt đầu sau mốc trong 7 ngày. Timestamp nhãn là giờ nhập viện, chưa phải giờ khởi phát AMI lâm sàng.",
        f"Xác suất thô dưới mức thực tế: score trung bình 7 ngày {percent(point.mean_score, 2)} so với tỷ lệ AMI {percent(point.prevalence, 2)}; Brier skill {percent(point.Brier_skill, 2)} so với baseline xác suất hằng fit từ train. Ngưỡng 0,5 bắt được 0 ca ở 7–180 ngày.",
        f"Sai số bám bệnh sử: recall 7 ngày có/không có AMI trong lịch sử {percent(prior_yes.recall)}/{percent(prior_no.recall)}. Nhóm chưa có AMI chiếm {percent(prior_no.share_all_FN)} FN; nhóm có bệnh mạch vành chiếm {percent(cad_yes.share_all_FP)} FP.",
        f"Trong các âm tính, FPR 7 ngày ở nhóm có bệnh mạch vành {percent(cad_yes.FPR)} so với {percent(cad_no.FPR)} khi không có; ở nhóm có AMI trong lịch sử là {percent(prior_yes.FPR)}. Mô hình dễ nâng điểm gánh nặng bệnh nền nhưng còn nhầm thời điểm sự kiện.",
        f"Notes có lợi tổng thể: che notes làm AP 7 ngày giảm {percent(1 - without_notes_7.AUPRC / point.AUPRC)} và AP 365 ngày giảm {percent(1 - without_notes_365.AUPRC / h.loc[365, 'AUPRC'])}. Tuy vậy, {percent(fn_notes.note_delta_negative_fraction)} FN 7 ngày bị notes hạ điểm; {percent(fn_notes.note_threshold_cross_fraction)} FN vượt ngưỡng hậu kiểm khi che notes.",
        f"Acute attention tập trung trên state visit cuối: median {percent(attention.acute_last_attention.median())} khi có ≥3 visits. State đã được contextualize nên điều này chưa chứng minh model chỉ dùng visit cuối. Zero acute giảm macro-AP từ {functional.loc['full', 'macro_AUPRC']:.4f} xuống {functional.loc['zero_acute', 'macro_AUPRC']:.4f}; zero chronic còn {functional.loc['zero_chronic', 'macro_AUPRC']:.4f}.",
        f"Gate có ít biến thiên giữa mẫu ở cùng horizon và đi sát prior; Spearman thứ tự 7–30 ngày {correlations.loc['7', '30']:.4f}, 7–365 ngày {correlations.loc['7', '365']:.4f}. Chưa đủ bằng chứng để quy cải thiện cho routing theo từng bệnh nhân hay định vị chính xác thời gian sự kiện.",
        f"Có lát cắt hứa hẹn: trong nhóm AMI lịch sử ở 7 ngày, AP HACED/logistic là {prior_control.haced:.3f}/{prior_control.logistic:.3f}; ở 365 ngày sau loại dương tính t=0 là {delayed_control.haced:.3f}/{delayed_control.logistic:.3f}, CI chênh lệch [{delayed_control.low:.4f}; {delayed_control.high:.4f}]. Đây là subgroup khám phá, chưa phải chứng minh forecasting trên một cohort được thiết kế trước.",
    ]
    save_json(out / "summary.json", dict(cohort=cohort, insights=insights, monotonicity=monotonicity,
                                         key_metrics=h.reset_index().to_dict(orient="records"),
                                         scope="One saved fixed-split checkpoint; all case errors at descriptive test-selected FPR<=10% unless explicitly stated"))
    (out / "insights_vi.txt").write_text("HACED AMI — PHÂN TÍCH HÀNH VI CHECKPOINT EXP21\n\n" + "\n\n".join(f"{i+1}. {s}" for i, s in enumerate(insights)) +
        "\n\nPhương pháp: nhãn có quan sát; bootstrap 500 lần theo bệnh nhân; logistic train-only; intervention có sẵn của checkpoint. R@FPR10 và ngưỡng XAI trong artifact là hậu kiểm trên test, không phải validation-selected. Chi tiết và giới hạn trong report.html.\n", encoding="utf-8")

    benchmark = pd.DataFrame([dict(horizon=day, n=int(h.loc[day, "n"]), positive=int(h.loc[day, "positive"]),
                                   AUC=ci(day, "AUC"), AP=ci(day, "AUPRC"), chance=h.loc[day, "prevalence"],
                                   lift=h.loc[day, "AP_lift"], top10_recall=b.loc[day, "recall"], top10_precision=b.loc[day, "precision"])
                              for day in HORIZONS])
    controls = pd.DataFrame([dict(horizon=day, haced=h.loc[day, "AUPRC"], logistic=p.loc[day, "AUPRC"],
                                  delta=h.loc[day, "AUPRC"] - p.loc[day, "AUPRC"],
                                  interval="[{:.4f}; {:.4f}]".format(*paired[(paired.horizon == day) & (paired.metric == "AUPRC")].iloc[0][["low", "high"]])) for day in HORIZONS])
    errors = subgroups[(subgroups.horizon == 7) & subgroups.group.isin(["prior_ami_yes", "prior_ami_no", "cad_yes", "cad_no", "ckd", "gap_180_plus", "sex_M", "sex_F"])].copy()
    fixed = h.reset_index()[["horizon", "prevalence", "mean_score", "at_05_TP", "at_05_FP", "Brier", "Brier_constant_train", "Brier_skill"]]

    sections = []
    sections.append(f'''<section id="verdict"><p class="eyebrow">Kết luận cần dùng khi thảo luận</p><h2>Có tín hiệu dự đoán; giá trị thêm của kiến trúc vẫn cần được chứng minh</h2>
      <p class="lead">Checkpoint này xếp hạng nguy cơ AMI tốt hơn ngẫu nhiên và sử dụng cả dữ liệu có cấu trúc lẫn ghi chú. Tuy nhiên, một logistic 14 biến lịch sử fit trên train vượt HACED ở AUC/AP point estimate của cả 5 horizon. Xác suất thô bị thấp đáng kể, còn task 7 ngày chủ yếu chứa sự kiện ngay tại lần nhập viện mốc.</p>
      <div class="cards"><div><strong>{point.AUC:.3f}</strong><span>AUC 7 ngày<br>CI theo bệnh nhân [{cis.query("model=='HACED' and horizon==7 and metric=='AUC'").iloc[0].low:.3f}; {cis.query("model=='HACED' and horizon==7 and metric=='AUC'").iloc[0].high:.3f}]</span></div><div><strong>{top10.TP / top10.random_expected_tp:.2f}×</strong><span>Số AMI tìm được so với chọn ngẫu nhiên<br>Cùng ngân sách 10% hồ sơ</span></div><div><strong>{percent(at0 / point.positive)}</strong><span>Dương tính 7 ngày xảy ra tại t=0<br>Cách hiểu task cần được nói rõ</span></div><div><strong>{p.loc[7, 'AUPRC']:.3f} &gt; {point.AUPRC:.3f}</strong><span>AP logistic lịch sử &gt; HACED ở 7 ngày<br>Baseline bổ sung fit trên train</span></div></div>
      <p><b>Quần thể thực sự được chấm:</b> {number(len(test))} mẫu từ {number(test.subject_id.nunique())} bệnh nhân. Raw test có 64.394 mẫu; 13.903 mẫu bị loại vì cả 5 nhãn đều không quan sát. Các horizon dài tiếp tục dùng mask riêng, nên mẫu số và quần thể đánh giá thay đổi theo horizon.</p>
      <div class="notice"><b>Hiệu chỉnh mô tả ở câu trả lời trước:</b> code của run tính R@FPR10 bằng nội suy ROC trên chính test; XAI chọn ngưỡng từ test. Phân tích TP/FP/FN/TN dưới đây là hậu kiểm ở cùng ngưỡng toàn test theo từng horizon. Nó chưa ước lượng hiệu năng của một ngưỡng đã chốt độc lập trên validation.</div></section>''')

    sections.append('''<section id="chance"><h2>1. Tốt hơn đoán ngẫu nhiên bao nhiêu?</h2>
      <p>AUC so với ngẫu nhiên kiểm tra thứ tự dương/âm; AP phải so với tỷ lệ AMI ở đúng horizon có nhãn. Với dữ liệu mất cân bằng, accuracy cao có thể đến từ việc luôn dự đoán âm tính. Ví dụ 7 ngày, luôn âm tính đã có accuracy 96,63% nhưng recall bằng 0.</p>''' +
      table(benchmark, {"horizon":"Ngày", "n":"Có nhãn", "positive":"AMI", "AUC":"AUC [CI 95%]", "AP":"AP [CI 95%]", "chance":"AP mức nền", "lift":"AP / mức nền", "top10_recall":"Recall top 10%", "top10_precision":"Precision top 10%"},
            {"n":number,"positive":number,"chance":percent,"lift":lambda x:f"{x:.2f}×","top10_recall":percent,"top10_precision":percent}) +
      figure("figure_01_random_benchmark") +
      f'''<p><b>So cùng lượng công việc:</b> ưu tiên {number(top10.alerted)} mẫu có score 7 ngày cao nhất tìm được {number(top10.TP)} AMI; chọn ngẫu nhiên cùng số mẫu kỳ vọng {top10.random_expected_tp:.0f} AMI. HACED tăng hiệu suất tìm ca {top10.TP / top10.random_expected_tp:.2f} lần. Nhưng {percent(1 - top10.precision)} hồ sơ được ưu tiên vẫn không có AMI trong 7 ngày, và {percent(1 - top10.recall)} ca dương tính chưa được tìm thấy.</p>''' +
      figure("figure_02_alert_budget") + '</section>')

    sections.append('''<section id="control"><h2>2. Có học thêm ngoài bệnh sử đơn giản?</h2>
      <p>HACED vượt rule chỉ đánh dấu tiền sử AMI, và trong nhóm chưa có mã AMI ở lịch sử vẫn có AUC 0,745 ở 7 ngày, cao hơn 0,5. Điều này chống lại cách giải thích rằng model chỉ sao chép một cờ AMI cũ. Tuy nhiên, đối chứng mạnh hơn là logistic L2 dùng 14 biến lịch sử, median imputation/scaling fit trên train, train riêng từng horizon có nhãn và không chọn siêu tham số bằng test.</p>''' +
      table(controls, {"horizon":"Ngày", "haced":"AP HACED", "logistic":"AP logistic", "delta":"HACED − logistic", "interval":"CI 95% paired của chênh lệch"},
            {"haced":lambda x:f"{x:.4f}", "logistic":lambda x:f"{x:.4f}","delta":lambda x:f"{x:+.4f}"}) +
      '<p>Ở 7–180 ngày, CI chênh lệch AP theo bệnh nhân nằm dưới 0; ở 365 ngày CI còn chứa 0. Các CI này có điều kiện trên checkpoint đã lưu và baseline đã fit; không đo bất định do train seed hay quá trình thử nhiều cấu hình. Đây là kết quả mới trên artifact hiện tại, không phải một hàng baseline được lấy từ paper.</p>' +
      figure("figure_06_simple_control") +
      f'''<p><b>HACED có một số lát cắt hứa hẹn:</b> khi chỉ xét nhóm có AMI trong lịch sử ở 7 ngày, AP là {prior_control.haced:.3f} so với logistic {prior_control.logistic:.3f}. Ở 365 ngày sau khi loại dương tính tại t=0, AP là {delayed_control.haced:.3f} so với {delayed_control.logistic:.3f}; chênh lệch {delayed_control.difference:+.4f}, CI paired [{delayed_control.low:+.4f}; {delayed_control.high:+.4f}]. CI của cả hai lát cắt đều chứa 0, nên chưa khẳng định được ưu thế. Chúng gợi ý hướng kiểm tra giá trị thêm trong nhóm nguy cơ cao và sự kiện về sau. Các lát cắt được khám phá sau khi xem dữ liệu, có lựa chọn theo outcome và chưa correction multiplicity, nên cần kiểm định bằng cohort/mục tiêu được chốt trước.</p>''' +
      '<p><b>Hàm ý:</b> kết quả hiện có hỗ trợ tín hiệu dự đoán hữu ích trong checkpoint, nhưng chưa hỗ trợ ưu thế của kiến trúc HACED so với một cách tóm tắt lịch sử phù hợp. Calibration đơn điệu có thể sửa thang xác suất; nó không tự làm tăng thứ tự AUC/AP để thu hẹp khoảng cách với logistic.</p></section>')

    sections.append(f'''<section id="time"><h2>3. Phân biệt AMI tại mốc và dự báo AMI về sau</h2>
      <p>Định nghĩa nhãn là khoảng <code>[index_time, index_time + horizon]</code>. Timestamp sự kiện là giờ bắt đầu đợt nhập viện có mã AMI, không phải giờ khởi phát AMI lâm sàng đã được xác nhận. Vì vậy, mã AMI ở chính lần nhập viện mốc được gán t=0, dù đầu vào chỉ có các lần nhập viện đã hoàn tất trước mốc; phân tích này không xác định AMI thực sự đã hiện diện lúc nhập viện hay phát sinh trong đợt nằm viện. Trong 1.703 dương tính 7 ngày có 1.670 thuộc index admission; chỉ 33 mẫu còn lại có đợt nhập viện AMI bắt đầu sau mốc. Ở 365 ngày có 2.982 mẫu dương tính nhưng chỉ đại diện cho 1.670 lần nhập viện AMI khác nhau; một sự kiện có thể gán dương tính cho nhiều mốc trước đó.</p>''' +
      figure("figure_03_event_timing") +
      f'''<p>Ở 365 ngày, sau khi bỏ dương tính tại t=0, còn {number(delayed.positive)} mẫu dương tính và AUC {delayed.AUC:.3f}, AP {delayed.AUPRC:.3f}, mức nền {percent(delayed.prevalence)}. Vẫn có tín hiệu forecasting, nhưng đây là phép chấm có điều kiện, không phải chứng minh khả năng dự báo ca AMI mới ngoài bệnh viện. Theo sự kiện độc lập, chỉ 598/1.670 sự kiện có ít nhất một mốc dự đoán sớm hơn trong 365 ngày; tại mốc sớm nhất của mỗi sự kiện đó, 230/598 được cảnh báo ở ngưỡng hậu kiểm.</p>
      <p><b>Một phần báo nhầm có tín hiệu dài hạn:</b> trong các âm tính 7 ngày có nhãn 365 ngày quan sát được, {percent(late_fp.later_AMI_rate)} FP có AMI sau ngày 7 và trước ngày 365, so với {percent(late_tn.later_AMI_rate)} TN. Các FP này vẫn là sai theo task 7 ngày; chúng gợi ý model nhận diện gánh nặng/nguy cơ dài hạn nhưng đặt sai cửa sổ thời gian.</p>
      <p>Khoảng nhãn dài hơn vừa gom thêm sự kiện vừa loại nhiều âm tính thiếu follow-up. Vì thế AP tăng từ 0,133 lên 0,302 chưa có nghĩa model giỏi hơn ở 365 ngày: AP lift so với mức nền thực tế giảm từ {h.loc[7, 'AP_lift']:.2f}× xuống {h.loc[365, 'AP_lift']:.2f}×.</p></section>''')

    sections.append('''<section id="calibration"><h2>4. Xác suất và quyết định ở ngưỡng hiện tại</h2>''' +
      table(fixed, {"horizon":"Ngày", "prevalence":"AMI quan sát", "mean_score":"Score TB", "at_05_TP":"TP tại 0,5", "at_05_FP":"FP tại 0,5", "Brier":"Brier HACED", "Brier_constant_train":"Brier hằng train", "Brier_skill":"Brier skill"},
            {"prevalence":lambda x:percent(x,2),"mean_score":lambda x:percent(x,2),"at_05_TP":number,"at_05_FP":number,"Brier":lambda x:f"{x:.4f}","Brier_constant_train":lambda x:f"{x:.4f}","Brier_skill":lambda x:percent(x,2)}) +
      figure("figure_04_calibration") +
      f'''<p>Điểm trung bình 7 ngày thấp hơn tần suất quan sát khoảng {point.prevalence / point.mean_score:.1f} lần. Tại ngưỡng 0,5, 7–180 ngày không có TP; ở 365 ngày chỉ có 4 TP và 3 FP trong 2.982 dương tính. F1 gần 0 trong summary chủ yếu mô tả hành vi của ngưỡng này, không phủ định khả năng xếp hạng.</p>
      <p><b>Hướng xử lý có căn cứ:</b> lấy dự đoán validation độc lập để fit calibrator và chốt threshold/budget trước khi chấm test. Các file được cung cấp có validation metric nhưng không có dự đoán từng mẫu validation; báo cáo giữ nguyên checkpoint và xác suất thô, chưa fit calibrator trên test.</p></section>''')

    sections.append('''<section id="errors"><h2>5. Ca đúng/sai tập trung ở đâu?</h2>''' +
      table(errors, {"label":"Nhóm, 7 ngày", "n":"Số mẫu", "positive":"AMI", "AUC":"AUC trong nhóm", "recall":"Recall", "FPR":"FPR", "share_all_FP":"% tổng FP thuộc nhóm", "share_all_FN":"% tổng FN thuộc nhóm"},
            {"n":number,"positive":number,"AUC":lambda x:f"{x:.3f}","recall":percent,"FPR":percent,"share_all_FP":percent,"share_all_FN":percent}) +
      figure("figure_05_clinical_errors") +
      f'''<p><b>Đúng nhiều ở nhóm có dấu ấn bệnh mạch vành:</b> recall 7 ngày đạt {percent(prior_yes.recall)} khi có AMI trong lịch sử, nhưng chỉ {percent(prior_no.recall)} khi chưa có. Trong nhóm chưa có cả mã bệnh mạch vành liên quan, recall chỉ {percent(cad_no.recall)}. Các TP thường có bệnh sử đã thể hiện rủi ro; dữ liệu lịch sử của người sắp có sự kiện đầu tiên có thể chưa bộc lộ dấu hiệu tương tự.</p>
      <p><b>FP tập trung ở gánh nặng tim–thận:</b> {percent(cad_yes.share_all_FP)} FP 7 ngày có bệnh mạch vành liên quan và {percent(ckd.share_all_FP)} có CKD. Đây không chỉ do nhóm đông: FPR trong nhóm bệnh mạch vành là {percent(cad_yes.FPR)}, so với {percent(cad_no.FPR)} ngoài nhóm; tiền sử AMI có FPR {percent(prior_yes.FPR)}. Cần ưu tiên review bằng chứng cấp tính có thực sự mới so với mức nền mạn tính.</p>
      <p><b>Khó phân biệt trong chính nhóm nguy cơ cao:</b> AUC toàn test là {point.AUC:.3f}, nhưng trong nhóm đã có AMI chỉ {prior_yes.AUC:.3f}, trong nhóm bệnh mạch vành là {cad_yes.AUC:.3f}. Một phần khả năng phân biệt toàn bộ cohort đến từ việc tách các kiểu bệnh sử nguy cơ khác nhau; tách người sẽ/không sẽ có AMI trong nhóm nguy cơ cao vẫn khó hơn.</p>
      <p><b>FN tập trung ở hồ sơ chưa có AMI và lịch sử xa:</b> nhóm chưa có AMI chiếm {percent(prior_no.share_all_FN)} FN 7 ngày. Nhóm lần xuất viện cuối cách mốc &gt;180 ngày chiếm {percent(gap.share_all_FN)} FN, recall {percent(gap.recall)}. Do mô hình không đọc xét nghiệm/ghi chú của index admission, những thay đổi chỉ xuất hiện trong lần nhập viện hiện tại không nằm trong thông tin đầu vào.</p>''' +
      f'<p><b>Khoảng trống rõ khi vừa xuất viện:</b> trong nhóm lần xuất viện cuối cách mốc ≤7 ngày, HACED có AUC {recent_auc.haced:.3f} và AP {recent_control.haced:.3f}; logistic có AUC {recent_auc.logistic:.3f} và AP {recent_control.logistic:.3f}. CI paired của chênh lệch AP là [{recent_control.low:+.3f}; {recent_control.high:+.3f}]. Đây là nhóm HACED đã phân tầng tốt nhưng đối chứng thời gian/bệnh sử đơn giản còn tốt hơn đáng kể; cần kiểm tra cách mã hóa recency và tổng hợp lịch sử. Nhóm không có notes không thể hiện mức suy giảm tương tự, nên thiếu ghi chú đơn thuần chưa giải thích được phần lớn sai số.</p>' +
      figure("figure_08_error_phenotypes") +
      f'''<p><b>Khác biệt giới chủ yếu xuất hiện ở operating point:</b> AUC 7 ngày nam/nữ {male.AUC:.3f}/{female.AUC:.3f} khá gần nhau, nhưng recall {percent(male.recall)}/{percent(female.recall)} và FPR {percent(male.FPR)}/{percent(female.FPR)} khác nhau tại cùng một threshold. Điều này hướng tới việc kiểm tra phân bố score, tỷ lệ bệnh và calibration theo nhóm. Chưa thể quy chênh lệch thô cho một nguyên nhân riêng, vì bệnh nền và tần suất AMI khác nhau.</p>
      <p><a href="tables/subgroups.csv">Bảng đầy đủ nhóm và CI theo bệnh nhân</a> · <a href="tables/error_group_continuous_features.csv">Tuổi, độ dài/độ gần lịch sử và xét nghiệm theo TP/FP/FN/TN</a></p></section>''')

    sections.append(f'''<section id="mechanism"><h2>6. Checkpoint đang sử dụng thông tin như thế nào?</h2>
      <p>Che notes làm AP giảm từ {point.AUPRC:.3f} xuống {without_notes_7.AUPRC:.3f} ở 7 ngày và từ {h.loc[365, 'AUPRC']:.3f} xuống {without_notes_365.AUPRC:.3f} ở 365 ngày. Che toàn structured làm AUC/AP giảm rõ hơn. Vì vậy model có phụ thuộc vào cả hai modality; kết quả không tương thích với một predictor chỉ trả về một xác suất hằng cho mọi bệnh nhân.</p>''' +
      figure("figure_07_input_and_stream_interventions") +
      f'''<p><b>Notes hữu ích về thứ tự nhưng đôi khi làm mất ca:</b> ở 7 ngày, {percent(fn_notes.note_delta_negative_fraction)} FN có score tăng khi che notes. Khoảng {int(round(fn_notes.n * fn_notes.note_threshold_cross_fraction))}/{int(fn_notes.n)} FN vượt threshold cũ sau can thiệp này; đồng thời khoảng {int(round(tp_notes.n * tp_notes.note_threshold_cross_fraction))}/{int(tp_notes.n)} TP lại rơi dưới threshold. Không nên gỡ notes toàn bộ chỉ vì thấy vài FN bị hạ điểm. Ở horizon dài, notes thường hạ cả điểm TP lẫn FP; tác dụng phân biệt có thể đến từ hạ FP nhiều hơn.</p>
      <p><b>Acute attention tập trung trên state visit cuối:</b> khi có ≥3 visits, median attention acute dành cho vị trí cuối là {percent(attention.acute_last_attention.median())}; số vị trí attention hiệu dụng theo entropy chỉ {attention.acute_effective_visits.median():.2f}, so với {attention.chronic_effective_visits.median():.2f} ở chronic. State visit đã được contextualize bởi encoder nên việc tập trung attention ở cuối không chứng minh model bỏ qua các visit trước. Zero acute giảm macro-AP {percent(1 - functional.loc['zero_acute','macro_AUPRC'] / functional.loc['full','macro_AUPRC'])}; zero chronic giảm {percent(1 - functional.loc['zero_chronic','macro_AUPRC'] / functional.loc['full','macro_AUPRC'])}. Dữ liệu ủng hộ hai đường có hành vi khác nhau, nhưng chưa đo được giá trị thêm của residual innovation so với một encoder chỉ dùng visit cuối.</p>
      <p>Zero chronic không làm giảm R@FPR10 trung bình: {functional.loc['zero_chronic','macro_Recall_at_FPR_10']:.4f} so với {functional.loc['full','macro_Recall_at_FPR_10']:.4f} ở model đầy đủ. Vì vậy chưa nên diễn giải hai stream là đóng góp ngang nhau hay có lợi cho mọi metric.</p>
      <p><b>Horizon routing gần như được neo bởi prior:</b> ví dụ ở 90 ngày, chronic gate có SD {gates.loc[gates.horizon == 90, 'chronic_std'].iloc[0]:.4f}, P5–P95 chỉ {gates.loc[gates.horizon == 90, 'chronic_p05'].iloc[0]:.3f}–{gates.loc[gates.horizon == 90, 'chronic_p95'].iloc[0]:.3f}. Thứ tự nguy cơ 7–30 ngày có Spearman {correlations.loc['7','30']:.4f}. Việc gate chuyển từ acute sang chronic theo horizon phù hợp với prior đã áp trong loss; chưa thể coi đó là khám phá độc lập của model. Prediction head còn nhận trực tiếp cả hai stream, nên gate không đại diện toàn bộ đóng góp.</p></section>''')

    cards = []
    for case in cases:
        diagnoses = case.get("visits", [])[-1].get("diagnoses", [])[:4] if case.get("visits") else []
        event_text = "Không thấy AMI đích trong dữ liệu theo dõi" if case["days_to_event"] is None else f"AMI đích tại +{case['days_to_event']:.1f} ngày"
        cards.append(f'''<article class="case"><span class="tag">{case['bucket']} · {case['alias']}</span><h3>{html.escape(case['title'])}</h3><p>{case['sex']}; tuổi ở visit lịch sử cuối {case['age']:.0f}; {case['history_length']} visits; cách lần xuất viện cuối {case['gap_days']:.0f} ngày.</p><p><b>Score 7 ngày:</b> {percent(case['score'],3)}; khi che notes {percent(case['without_notes'],3)}. {event_text}.</p><p class="small"><b>Mã/chẩn đoán ở visit cuối:</b> {html.escape('; '.join(diagnoses))}</p></article>''')
    sections.append('<section id="cases"><h2>7. Case để review trong buổi thảo luận</h2><p>Chọn một mẫu gần trung vị score trong mỗi kiểu hình định trước, không trùng bệnh nhân. Các case minh họa không đại diện cho tần suất; hình/bảng toàn test phía trên cung cấp mẫu số. Tên chẩn đoán là tên mã lịch sử, không phải chẩn đoán mới do mô hình suy ra.</p><div class="case-grid">' + ''.join(cards) + '</div>' +
                    figure("figure_11_case_timelines") + '</section>')

    sections.append('''<section id="next"><h2>8. Những việc cần ưu tiên từ các phát hiện này</h2>
      <ol><li><b>Chốt cách định nghĩa task khi trình bày:</b> gọi rõ history-to-index AMI risk có bao gồm t=0. Nếu mục tiêu là forecasting sau xuất viện hoặc AMI mới, cần một cohort/landmark và cửa sổ loại t=0 được thiết kế riêng; không đổi tên metric hiện tại thành forecasting thuần túy.</li>
      <li><b>Giữ baseline logistic trong mọi lần so sánh tiếp theo:</b> yêu cầu cải thiện AP và hiệu suất cùng ngân sách cảnh báo; không chỉ so với một LSTM yếu hoặc so với AUC 0,5.</li>
      <li><b>Xuất prediction validation và fit calibration/threshold độc lập:</b> báo song song discrimination thô và policy đã chốt trước test. Không chọn threshold tối đa F1/FPR trên test để công bố hiệu quả triển khai.</li>
      <li><b>Review hai lớp lỗi đối nghịch:</b> FP có CAD/AMI cũ/CKD cần phân biệt nền mạn với bằng chứng mới; FN chưa có AMI lịch sử hoặc lịch sử quá xa cần bổ sung tín hiệu trước mốc nếu có và kiểm tra tác động notes trong các ca này.</li>
      <li><b>Kiểm định giá trị longitudinal và routing:</b> thêm đối chứng chỉ visit cuối, đảo thứ tự visit, cố định gate theo prior, retrain thiếu từng modality; lặp seed. Intervention hiện có đo độ nhạy checkpoint, chưa thay thế các đối chứng huấn luyện đó.</li></ol>
      <p>Điểm số hiện tại có ích cho xếp hạng hậu kiểm, nhưng phần phân tầng tốt nhất chưa đủ chứng minh xác suất cá nhân đã đúng, giá trị thêm của kiến trúc hay hiệu quả của một quy trình cảnh báo dùng thực tế.</p></section>''')

    sections.append('<section id="appendix"><h2>Phụ lục: hành vi nhóm và horizon</h2>' + figure("figure_09_demographic_errors") + figure("figure_10_horizon_behaviour") +
      '''<p><b>Độ nhất quán cumulative:</b> xem <a href="audit/monotonicity.json">đếm vi phạm đơn điệu</a>; tolerance là 0,001 trên các cặp nhãn cùng quan sát. Một penalty mềm không bảo đảm mọi mẫu hoàn toàn đơn điệu.</p>
      <p><b>Phạm vi bằng chứng:</b> một checkpoint, một fixed patient split. std=0 trong final_summary phản ánh chỉ có một run/fold, không có nghĩa metric không có bất định. Bootstrap gom mọi lần nhập viện của cùng bệnh nhân; không coi 50.491 mẫu là 50.491 người độc lập. Không có người bệnh trùng giữa train/val/test trong JSONL và lần khám đầu vào test đều trước mốc. Kiểm tra này chưa xác nhận đầy đủ mọi khả năng rò rỉ, độ chính xác mã ICD hay khả năng tổng quát ngoài MIMIC.</p>
      <p><b>Các nhóm khám phá:</b> có thể chồng lấp và chưa hiệu chỉnh đầy đủ bệnh nền; nhiều phép so sánh, chưa correction multiplicity. Mẫu quan sát ở horizon dài chịu lựa chọn theo follow-up/outcome. AP giữa các nhóm/horizon phải đọc cùng prevalence. Case và ablation không chứng minh tác động nhân quả.</p>
      <p><b>XAI:</b> file gọi “top_risk_fpr10” trong run này thực tế chứa toàn bộ nhãn test có quan sát ở horizon, đã kiểm tra bằng idx và label. Dự đoán rerun XAI lệch tối đa ~1,6×10<sup>−5</sup> so với CSV gốc; phân nhóm lỗi của báo cáo dùng CSV gốc để tránh đổi bucket ở sát threshold. Phần hazard trong export bằng 0 là trường phụ của BCE head, không phải estimate nguy cơ bằng 0.</p>
      <p><b>Tái lập:</b> <code>OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/azureuser/anaconda3/envs/mimiciv/bin/python tools/analyze_ami_haced_behaviour.py --bootstrap 500</code>. Mã chỉ đọc dữ liệu/run gốc, fit đối chứng bổ sung và ghi vào thư mục phân tích mới.</p>
      <p><a href="analysis_protocol.json">Analysis protocol</a> · <a href="audit/checks.json">Metric/XAI checks + source hash</a> · <a href="audit/extraction.json">Split/time audit</a> · <a href="summary.json">Machine-readable summary</a></p></section>''')

    sources = '''<footer><h2>Nguồn và file để sử dụng</h2><p><a href="../sequence_ami_v2_1_haced_rank/exp21_haced_rank_no_historical/final_summary.json">Summary run gốc</a> · <a href="../sequence_ami_v2_1_haced_rank/exp21_haced_rank_no_historical/predictions/preds_fold_1.csv">Test predictions</a> · <a href="../sequence_ami_v2_1_haced_rank/exp21_haced_rank_no_historical/functional_ablation/functional_ablation_summary.csv">Stream intervention</a> · <a href="../../docs/25893_HACED_Horizon_Aware_Acut.pdf">Paper</a> · <a href="../../docs/TechnicalSupplement.pdf">Supplement</a></p><p><a href="discussion_figures.pdf">11 hình trong một PDF</a> · <a href="insights_vi.txt">Luận điểm thảo luận tiếng Việt</a> · <a href="figure_catalog.json">Danh mục hình</a> · <a href="tables/metrics.csv">Toàn bộ metric mới</a> · <a href="tables/paired_probe_differences.csv">Paired bootstrap với logistic</a> · <a href="tables/event_forecasting_opportunities.csv">Mốc dự báo trước sự kiện</a> · <a href="tables/equal_budget_model_disagreement.csv">Case tìm được khác nhau giữa hai model</a></p><p class="small">Các hình PNG/SVG/PDF dùng số liệu tổng hợp hoặc case alias. Mapping và cache làm việc nằm trong restricted/ để review tại máy.</p></footer>'''
    document = '''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HACED AMI — Insights và hành vi checkpoint exp21</title><style>
    :root{--ink:#142238;--muted:#52637b;--line:#dbe4ef;--blue:#2563eb}*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f2f5fa;font:16px/1.65 system-ui,-apple-system,Segoe UI,sans-serif}main{max-width:1450px;margin:auto;background:white;padding:36px 4vw 80px}header{padding:18px 0 26px;border-bottom:3px solid var(--ink)}h1{font-size:36px;line-height:1.2;max-width:1000px}h2{font-size:26px;line-height:1.3;margin:0 0 18px}h3{font-size:17px;line-height:1.4}.lead{font-size:20px;line-height:1.6;max-width:1150px}.eyebrow{font-size:13px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:700}nav{display:flex;flex-wrap:wrap;gap:9px 20px;padding:20px 0}a{color:#1d4ed8;text-decoration:none}a:hover{text-decoration:underline}section{padding:35px 0;border-bottom:1px solid var(--line);scroll-margin-top:20px}p{max-width:1200px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:28px 0}.cards>div{padding:22px;background:#eff6ff;border:1px solid #dbeafe;border-radius:10px}.cards strong{display:block;font-size:30px;color:#17419a;line-height:1.3;margin-bottom:10px}.cards span{font-size:13px;color:var(--muted);display:block}.notice{padding:20px;background:#fff7ed;border-left:4px solid #d97706;margin:24px 0}.table-scroll{overflow:auto;margin:24px 0}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th{text-align:left;background:#eaf0f8;padding:12px;white-space:nowrap}td{padding:11px;border-bottom:1px solid var(--line)}tr:nth-child(even){background:#f8fafc}figure{margin:28px 0 35px;border:1px solid var(--line);border-radius:8px;overflow:hidden}figure img{display:block;width:100%;height:auto;background:white}figcaption{font-size:13px;padding:16px 22px;background:#f8fafc;color:var(--muted)}.downloads{white-space:nowrap}.small{font-size:13px;color:var(--muted)}code{font-size:13px;background:#f1f5f9;padding:3px 5px;overflow-wrap:anywhere}.case-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.case{padding:22px;border:1px solid var(--line);border-radius:8px;background:#fbfdff}.tag{font-size:12px;font-weight:700;color:#1d4ed8;letter-spacing:.04em}footer{padding:35px 0}li{margin:14px 0;max-width:1100px}@media(max-width:850px){main{padding:22px 18px}.cards,.case-grid{grid-template-columns:1fr 1fr}h1{font-size:28px}}@media print{body,main{background:white}main{max-width:none;padding:0}nav{display:none}section{break-before:auto}figure{break-inside:avoid}h2{break-after:avoid}.cards>div{border:1px solid #bbb}a{color:inherit}}</style></head><body><main><header><p class="eyebrow">MIMIC-IV AMI · Held-out model analysis · exp21_haced_rank_no_historical</p><h1>Mô hình đã học gì, bắt đúng ai và sai ở đâu?</h1><p>Phân tích trực tiếp prediction, nhãn và lịch sử trước mốc; bổ sung đối chứng train-only, uncertainty theo bệnh nhân và intervention có sẵn của chính checkpoint.</p><p><a href="discussion_figures.pdf">Tải bộ hình PDF</a> · <a href="insights_vi.txt">Đọc nhanh các insight</a> · <a href="summary.json">Summary JSON</a></p></header><nav><a href="#verdict">Kết luận</a><a href="#chance">So với ngẫu nhiên</a><a href="#control">Baseline đơn giản</a><a href="#time">Thời điểm sự kiện</a><a href="#calibration">Calibration</a><a href="#errors">Ca sai / nhóm</a><a href="#mechanism">Hành vi / ablation</a><a href="#cases">Case review</a><a href="#next">Ưu tiên tiếp theo</a></nav>'''
    document += "\n".join(sections) + sources + "</main></body></html>"
    (out / "report.html").write_text(document, encoding="utf-8")


def render_cached(out, figures=True):
    names = ["metrics", "alert_budgets", "calibration_deciles", "event_timing", "robustness",
             "patient_bootstrap_intervals", "paired_probe_differences", "subgroups", "input_interventions", "xai_error_profiles", "gate_behaviour"]
    data = {name: pd.read_csv(out / f"tables/{name}.csv") for name in names}
    test = pd.read_pickle(out / "restricted/test_enriched.pkl")
    enriched = pd.read_pickle(out / "restricted/test_xai.pkl")
    correlations = pd.read_csv(out / "tables/horizon_rank_correlation.csv", index_col=0)
    correlations.index = correlations.index.astype(str)
    monotonicity = json.loads((out / "audit/monotonicity.json").read_text())
    args = [test, data["metrics"], data["alert_budgets"], data["calibration_deciles"], data["event_timing"],
            data["robustness"], data["patient_bootstrap_intervals"], data["paired_probe_differences"],
            data["subgroups"], data["input_interventions"], data["xai_error_profiles"], enriched,
            data["gate_behaviour"], correlations]
    if figures:
        create_figures(*args, out)
    create_report(*args, monotonicity, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    for sub in ["restricted", "tables", "figures", "audit"]:
        (args.output_dir / sub).mkdir(parents=True, exist_ok=True)
    if args.render_only or args.report_only:
        render_cached(args.output_dir, figures=not args.report_only)
        return
    features = extract_features(args.output_dir)
    if not args.extract_only:
        analyze(features, args.output_dir, args.bootstrap, render=not args.tables_only)


if __name__ == "__main__":
    main()
