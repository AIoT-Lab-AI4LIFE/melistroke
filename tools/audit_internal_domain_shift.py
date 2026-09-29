"""Reproducible descriptive audit of the saved admission-v3 predictions.

No training/cohort files are changed. Plots use real saved predictions; the
domain classifier diagnoses separability, not the cause of model errors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.haced.benchmark import _build_target_like_features, _visit_note_text

SOURCE = ROOT / "data/stroke_prediction_standard_v2_1"
TARGET = ROOT / "data/internal_stroke_admission_v3"
SOURCE_RUN = ROOT / "results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical"
TARGET_RUN = ROOT / "results/haced/stroke_internal_admission_v3"
HORIZONS = (7, 30, 90)
COLORS = {"MIMIC test": "#2474A6", "Bach Mai zero-shot": "#D45B43", "Bach Mai scratch": "#2C916C"}


def alias(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:12]


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def stamp(value):
    return datetime.fromisoformat(value) if value else None


def daydiff(a, b):
    return (stamp(a) - stamp(b)).total_seconds() / 86400 if a and b else np.nan


def predictions(path):
    df = pd.read_csv(path, dtype={"sample_id": str})
    assert df.sample_id.is_unique, f"Duplicate prediction sample: {path}"
    for h in HORIZONS:
        k = f"stroke_{h}d"
        if f"mask_{k}" not in df:
            assert (df[f"mask_{k}_x"] == df[f"mask_{k}_y"]).all()
            df[f"mask_{k}"] = df[f"mask_{k}_x"]
    return df.set_index("sample_id", drop=False)


def features(record, domain, active_codes, labs):
    visits = record["input_visits"][-50:]
    last = visits[-1]
    codes = [x["code"] for v in visits for x in v.get("diagnoses_icd", [])]
    matched = sum(c in active_codes for c in codes)
    model_texts = [_visit_note_text(v, ("discharge", "radiology"), 2000) for v in visits]
    r = {
        "sample_id": str(record["sample_id"]), "patient_key": domain + alias(record["patient_id"]),
        "domain": domain, "history_length": len(visits),
        "age": last.get("demographics", {}).get("age", np.nan),
        "male": float(last.get("demographics", {}).get("sex") == "M"),
        "race_other": float(last.get("demographics", {}).get("race", "OTHER") not in {"WHITE", "BLACK", "ASIAN", "HISPANIC"}),
        "gap_days": daydiff(record["index_time"], last.get("discharge_time")),
        "history_span_days": daydiff(last["admit_time"], visits[0]["admit_time"]),
        "followup_days": daydiff(record["followup"]["censor_time"], record["index_time"]),
        "event_days": record.get("event", {}).get("days_to_event"),
        "codes_total": len(codes), "code_coverage": matched / max(len(codes), 1),
        "no_known_icd": int(matched == 0),
        "icd9_fraction": sum(c.startswith("9:") for c in codes) / max(len(codes), 1),
        "note_chars_last": len(model_texts[-1]),
        "note_chars_raw_last": sum(len(str(last.get("notes", {}).get(k, ""))) for k in ("discharge", "radiology")),
        "no_notes": int(not any(t.strip() for t in model_texts)),
        "last_target_icd": int(any(x.get("is_target_stroke", False) for x in last.get("diagnoses_icd", []))),
        "any_target_icd": int(any(x.get("is_target_stroke", False) for v in visits for x in v.get("diagnoses_icd", []))),
        "last_semantic_acute": int(last.get("acute_stroke_admission", False)) if domain == "Bach Mai" else np.nan,
        "target_like_density": float(np.mean([np.any(_build_target_like_features(v, note_char_per_visit=2000)) for v in visits])),
    }
    present = set()
    for name in labs:
        vals = [float(x["value"]) for v in visits for x in v.get("labs", [])
                if x.get("name") == name and x.get("value") is not None and np.isfinite(float(x["value"]))]
        r[f"has_{name}"] = int(bool(vals))
        r[f"value_{name}"] = vals[-1] if vals else np.nan
        if vals:
            present.add(name)
    r["labs_observed"] = len(present)
    r["no_labs"] = int(not present)
    for h in HORIZONS:
        k = f"stroke_{h}d"
        r[f"label_{k}"] = int(record["labels"][k])
        r[f"mask_{k}"] = int(record["label_masks"][k])
    return r


def extract(path, domain, ids, active, labs):
    rows, small_records, counts = [], [], Counter()
    # All source lines are streamed. Parse only evaluated records, using the ID
    # at the beginning of each canonical JSON line; do not sample the first N.
    pattern = re.compile(rb'"sample_id"\s*:\s*"([^"]+)"')
    with path.open("rb") as handle:
        for n, line in enumerate(handle, 1):
            m = pattern.search(line[:1000])
            if not m:
                raise ValueError(f"No early sample_id at line {n}")
            if m[1].decode() not in ids:
                continue
            record = json.loads(line)
            rows.append(features(record, domain, active, labs))
            for v in record["input_visits"][-50:]:
                counts.update(x["code"] for x in v.get("diagnoses_icd", []))
            if len(small_records) < 12 and len(record["input_visits"]) <= 3:
                small_records.append(record)
            if len(rows) % 10000 == 0:
                print(f"  {domain}: {len(rows)} evaluated samples extracted", flush=True)
    df = pd.DataFrame(rows).set_index("sample_id", drop=False)
    assert set(df.index) == ids, (len(df), len(ids))
    return df, small_records, counts


def score(y, p):
    return {"n": len(y), "positive": int(np.sum(y)), "prevalence": float(np.mean(y)),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
            "ap": float(average_precision_score(y, p)) if np.sum(y) else np.nan,
            "mean_probability": float(np.mean(p)), "median_probability": float(np.median(p)),
            "brier": float(brier_score_loss(y, p))}


def cluster_auc_ci(df, h, repeats=400):
    k = f"stroke_{h}d"
    obs = df[df[f"mask_{k}"] == 1]
    groups, inverse = np.unique(obs.patient_key, return_inverse=True)
    rng = np.random.default_rng(42 + h)
    y, p = obs[f"y_true_{k}"].to_numpy(), obs[f"prob_{k}"].to_numpy()
    aucs = []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[inverse]
        if (weights * y).sum() and (weights * (1 - y)).sum():
            aucs.append(roc_auc_score(y, p, sample_weight=weights))
    return np.quantile(aucs, [0.025, 0.975]).tolist()


def domain_probe(source, target, labs):
    # Equal sample counts and patient-grouped outer folds. No outcomes, dates,
    # patient IDs, race, nationality or model scores are predictor features.
    a = source.sample(n=min(len(source), len(target)), random_state=42)
    x = pd.concat([a, target], ignore_index=True)
    cols = ["age", "male", "history_length", "history_span_days", "gap_days", "code_coverage",
            "codes_total", "note_chars_last", "labs_observed", "any_target_icd"] + [f"has_{n}" for n in labs]
    X = x[cols].copy()
    for c in ["history_length", "history_span_days", "gap_days", "codes_total", "note_chars_last"]:
        X[c] = np.log1p(X[c].clip(lower=0))
    y = (x.domain == "Bach Mai").astype(int).to_numpy()
    oof = np.zeros(len(x))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    fold_scores = []
    for train, test in cv.split(X, y, x.patient_key):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
        pipe.fit(X.iloc[train], y[train])
        oof[test] = pipe.predict_proba(X.iloc[test])[:, 1]
        fold_scores.append(roc_auc_score(y[test], oof[test]))
    return {"n": len(x), "features": cols, "oof_auc": roc_auc_score(y, oof), "fold_auc": fold_scores,
            "interpretation": "Domain separability only, not causal contribution or a stroke model."}


def semantic_sensitivity(target, pred):
    visits = defaultdict(list)
    confusion = np.zeros((2, 2), dtype=int)
    with (TARGET / "encounters.jsonl").open() as handle:
        for line in handle:
            v = json.loads(line)
            icd = any(d.get("is_target_stroke", False) for d in v["diagnoses_icd"])
            semantic = bool(v["acute_stroke_admission"])
            confusion[int(icd), int(semantic)] += 1
            visits[str(v["patient_id"])].append((stamp(v["admit_time"]), icd))
    changes = []
    ids = set(target.index)
    with (TARGET / "patients_multihorizon.jsonl").open() as handle:
        for line in handle:
            r = json.loads(line)
            sid = str(r["sample_id"])
            if sid not in ids:
                continue
            index = stamp(r["index_time"])
            future = [(t - index).total_seconds() / 86400 for t, icd in visits[str(r["patient_id"])] if icd and t >= index]
            days = min(future) if future else np.inf
            for h in HORIZONS:
                k = f"stroke_{h}d"
                if r["label_masks"][k]:
                    changes.append({"horizon": h, "semantic_y": r["labels"][k], "icd_y": int(days <= h),
                                    "prob": pred.loc[sid, f"prob_{k}"]})
    df = pd.DataFrame(changes)
    stats = []
    for h, g in df.groupby("horizon"):
        stats.append({"horizon": int(h), "n_changed": int((g.semantic_y != g.icd_y).sum()),
                      "icd_only_same_original_mask": score(g.icd_y, g.prob),
                      "semantic_original": score(g.semantic_y, g.prob)})
    return {"encounter_confusion_rows_icd_cols_semantic": confusion.tolist(), "horizons": stats,
            "caveat": "ICD-only relabeling sensitivity on original evaluated rows/masks, not a corrected clinical ground truth."}


def verify_checkpoint(out, small, preds, stats, active):
    """Small forward-pass regression against archived source and target scores."""
    import torch
    import yaml
    from transformers import AutoTokenizer
    from src.haced.benchmark import HACEDDataset, build_haced_model, make_collate
    from src.haced.checkpoints import load_haced_checkpoint

    cfg = yaml.safe_load((ROOT / "configs/haced_stroke_internal_admission.yaml").read_text())
    cfg["model"]["pretrained_kwargs"] = {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["clinical_longformer"], local_files_only=True)
    model = build_haced_model(config=cfg, num_icd_codes=257, num_lab_items=15, demo_input_dim=8, output_dim=5)
    checkpoint = torch.load(ROOT / cfg["mimic_checkpoint_path"], map_location="cpu", weights_only=False)
    report = {"compatibility": load_haced_checkpoint(model, checkpoint, strict=True), "domains": {}}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    torch.set_num_threads(4)
    collate = make_collate(tokenizer, max_reason_len=8, use_notes=True, max_note_len=384, note_mode="visit")
    for domain, records in small.items():
        labels = np.asarray([[r["labels"][f"stroke_{h}d"] for h in [7, 30, 90, 180, 365]] for r in records], dtype=np.float32)
        ds = HACEDDataset(records=records, labels=labels, label_masks=np.ones_like(labels),
            meta_idx=np.arange(len(records)), icd_codes=sorted(active, key=active.get), include_icd_other_bucket=True,
            lab_names=stats["lab_names"], rationale_map={}, max_visits=50, use_rationale=False,
            lab_mean=stats["mean"], lab_std=stats["std"], lab_value_key="value", normalize_labs=True,
            use_notes=True, note_sources=["discharge", "radiology"], note_char_per_visit=2000,
            note_mode="visit", horizon_days=[7, 30, 90, 180, 365], time_unit="days")
        obtained = []
        with torch.inference_mode():
            for i in range(0, len(ds), 2):
                batch = collate([ds[j] for j in range(i, min(i + 2, len(ds)))])
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                obtained.extend(model(batch)["probabilities"].cpu().numpy())
        p = preds["MIMIC test" if domain == "MIMIC" else "Bach Mai zero-shot"]
        expected = p.loc[[str(r["sample_id"]) for r in records], [f"prob_stroke_{h}d" for h in [7, 30, 90, 180, 365]]].to_numpy()
        diff = np.abs(np.asarray(obtained) - expected)
        report["domains"][domain] = {"n": len(ds), "max_abs_difference": float(diff.max()),
            "mean_abs_difference": float(diff.mean()), "matches_at_1e-5": bool(np.allclose(obtained, expected, atol=1e-5, rtol=1e-4))}
        before = ds[0]
        old_index = records[0]["index_time"]
        records[0]["index_time"] = "2099-01-01 00:00:00"
        after = ds[0]
        records[0]["index_time"] = old_index
        keys = ["icd_seq", "lab_seq", "lab_mask", "time_intervals", "elapsed_time", "demo", "target_like_features"]
        report["domains"][domain]["anchor_change_input_tensors_identical"] = all(torch.equal(before[k], after[k]) for k in keys)
    (out / "checkpoint_parity.json").write_text(json.dumps(report, indent=2))
    print("Checkpoint parity:", json.dumps(report), flush=True)
    return report


def figures(out, source, target, preds, labs, metrics, probe, sensitivity):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.titleweight": "bold"})
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    labels = ["MIMIC test", "Bach Mai zero-shot", "Bach Mai scratch"]
    for i, name in enumerate(labels):
        vals = [next(m["auc"] for m in metrics if m["model"] == name and m["horizon"] == h) for h in HORIZONS]
        bars = ax[0, 0].bar(np.arange(3) + (i - 1)*.25, vals, .24, color=COLORS[name], label=name)
        ax[0, 0].bar_label(bars, fmt="%.3f", fontsize=9)
    ax[0, 0].axhline(.5, color="grey", ls="--")
    ax[0, 0].set(xticks=range(3), xticklabels=["7d", "30d", "90d"], ylim=(0, .95), title="A. Ranking collapses: AUROC", ylabel="AUROC")
    ax[0, 0].legend(fontsize=9)
    for name in labels:
        df = preds[name]
        o = df[df.mask_stroke_7d == 1]
        fpr, tpr, _ = roc_curve(o.y_true_stroke_7d, o.prob_stroke_7d)
        ax[0, 1].plot(fpr, tpr, color=COLORS[name], label=name)
    ax[0, 1].plot([0, 1], [0, 1], "--", color="grey")
    ax[0, 1].set(title="B. 7-day ROC: threshold cannot restore ranking", xlabel="False-positive rate", ylabel="Sensitivity")
    for i, h in enumerate(HORIZONS):
        m = next(m for m in metrics if m["model"] == "Bach Mai zero-shot" and m["horizon"] == h)
        ax[1, 0].bar(i-.17, m["mean_probability"]*100, .32, color=COLORS["Bach Mai zero-shot"])
        ax[1, 0].bar(i+.17, m["prevalence"]*100, .32, color="#555970")
        ax[1, 0].text(i-.17, m["mean_probability"]*100+.6, f'{m["mean_probability"]*100:.2f}%', ha="center", fontsize=10)
        ax[1, 0].text(i+.17, m["prevalence"]*100+.6, f'{m["prevalence"]*100:.1f}%', ha="center", fontsize=10)
    ax[1, 0].set(title="C. Probabilities vs observed labels (Bach Mai)", xticks=range(3), xticklabels=["7d", "30d", "90d"], ylabel="Percent", ylim=(0, 65))
    ax[1, 0].legend(["Mean zero-shot probability", "Positive fraction among observed labels"], fontsize=9)
    for y, color in [(0, "#2474A6"), (1, "#D45B43")]:
        vals = preds["Bach Mai zero-shot"].query("mask_stroke_7d == 1 and y_true_stroke_7d == @y").prob_stroke_7d.to_numpy()
        vals = np.sort(vals)
        ax[1, 1].plot(vals, np.arange(1, len(vals)+1)/len(vals), color=color, label=f"True label = {y}")
    ax[1, 1].set(xscale="log", xlabel="Predicted 7-day probability (log scale)", ylabel="Cumulative fraction", title="D. Score overlap: positives are not ranked higher")
    ax[1, 1].legend()
    fig.suptitle("Same checkpoint, different behavior | MIMIC test vs Bach Mai 5-fold pooled predictions", fontsize=15)
    save(fig, "01_prediction_failure")

    fig, ax = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    n = len(labs); yy = np.arange(n)
    for df, offset, color, label in [(source, -.18, "#2474A6", "MIMIC test"), (target, .18, "#D45B43", "Bach Mai")]:
        ax[0, 0].barh(yy + offset, [df[f"has_{l}"].mean()*100 for l in labs], .35, color=color, label=label)
    ax[0, 0].set(yticks=yy, yticklabels=labs, xlim=(0, 105), xlabel="% samples with any historical measurement", title="A. Same lab keys, different availability")
    ax[0, 0].legend(fontsize=9)
    cols = ["code_coverage", "no_known_icd", "no_labs", "any_target_icd"]
    names = ["Exact ICD coverage\n(code occurrences)", "No known ICD\n(entire history)", "No labs\n(entire history)", "Historical stroke\nICD present"]
    for i, (df, color, label) in enumerate([(source, "#2474A6", "MIMIC"), (target, "#D45B43", "Bach Mai")]):
        values = [df[c].mean()*100 for c in cols]
        values[0] = np.average(df.code_coverage, weights=df.codes_total)*100
        bars = ax[0, 1].bar(np.arange(4)+(i-.5)*.36, values, .35, color=color, label=label)
        ax[0, 1].bar_label(bars, fmt="%.1f", fontsize=10)
    ax[0, 1].set(xticks=range(4), xticklabels=names, ylabel="Percent", ylim=(0, 110), title="B. Information reaching the checkpoint")
    ax[0, 1].tick_params(axis="x", labelsize=9)
    for df, name, color in [(source, "MIMIC", "#2474A6"), (target, "Bach Mai", "#D45B43")]:
        x = np.sort(df.gap_days.dropna().clip(lower=0))
        ax[1, 0].plot(x + .01, np.arange(1, len(x)+1)/len(x), color=color, label=f"{name}: median {np.median(x):.1f}d")
    ax[1, 0].set(xscale="log", xlabel="Days since last historical discharge (+0.01)", ylabel="Cumulative fraction", title="C. Workflow / timing differs")
    ax[1, 0].legend()
    ax[1, 1].axis("off")
    counts = sensitivity["encounter_confusion_rows_icd_cols_semantic"]
    ax[1, 1].text(.02, .97,
        f"D. Observable domain differences\n\n"
        f"Hospital classifier AUROC: {probe['oof_auc']:.3f}\n"
        "5 patient-grouped folds; no outcomes, race, IDs or dates.\n"
        "This demonstrates separability, NOT causation.\n\n"
        f"ICD-positive / semantic-negative encounters: {counts[1][0]:,}\n"
        f"ICD-negative / semantic-positive encounters: {counts[0][1]:,}\n\n"
        f"One history visit: {source.history_length.eq(1).mean():.1%} vs {target.history_length.eq(1).mean():.1%}\n"
        f"Median age: {source.age.median():.1f} vs {target.age.median():.1f}\n"
        f"Race encoded OTHER: {source.race_other.mean():.1%} vs {target.race_other.mean():.1%}\n\n"
        "Order above: MIMIC vs Bach Mai.\n"
        "Follow-up and event rules also differ in ascertainment.",
        va="top", linespacing=1.65, fontsize=12)
    fig.suptitle("Equal schema does not imply equal information or equal label measurement", fontsize=16)
    save(fig, "02_input_and_label_shift")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for a, h in zip(ax, [7, 90]):
        rows, names = [], []
        for flag in [0, 1]:
            for model in ["MIMIC test", "Bach Mai zero-shot", "Bach Mai scratch"]:
                df = preds[model]
                g = df[(df.last_target_icd == flag) & (df[f"mask_stroke_{h}d"] == 1)]
                if g[f"y_true_stroke_{h}d"].nunique() < 2:
                    continue
                rows.append((roc_auc_score(g[f"y_true_stroke_{h}d"], g[f"prob_stroke_{h}d"]), COLORS[model]))
                names.append(f"{model}\nlast history stroke ICD={'yes' if flag else 'no'} (n={len(g):,})")
        a.barh(range(len(rows)), [r[0] for r in rows], color=[r[1] for r in rows])
        a.set(yticks=range(len(rows)), yticklabels=names, xlim=(0, 1), xlabel="AUROC", title=f"{h}-day prediction by identical ICD subgroup rule")
        a.axvline(.5, color="grey", ls="--")
        for j, (v, _) in enumerate(rows):
            a.text(v+.01, j, f"{v:.3f}", va="center")
    fig.suptitle("Where does transfer fail? Subgroups use historical ICD, not an unverified recurrence label", fontsize=14)
    save(fig, "03_subgroup_failure")

    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for col, (name, df) in enumerate([(n, preds[n]) for n in ["MIMIC test", "Bach Mai zero-shot"]]):
        g = df[df.mask_stroke_7d == 1]
        observed = [g[g.last_target_icd == v].y_true_stroke_7d.mean()*100 for v in [0, 1]]
        predicted = [g[g.last_target_icd == v].prob_stroke_7d.mean()*100 for v in [0, 1]]
        bars = ax[0, col].bar(range(2), observed, color=["#9DABB6", COLORS[name]])
        ax[0, col].bar_label(bars, fmt="%.1f%%")
        ax[0, col].set(xticks=[0, 1], xticklabels=["History stroke ICD absent", "History stroke ICD present"],
                      ylabel="Observed 7-day event fraction (%)", ylim=(0, 30), title=f"{name}: observed labels")
        sec = ax[0, col].twinx()
        sec.plot([0, 1], predicted, "o--", color="#333333", label="Mean model probability")
        sec.set(ylabel="Mean model probability (%)", ylim=(0, 1.2))
        sec.legend(loc="upper left", fontsize=9)
    vals = []
    for h in HORIZONS:
        s, t = preds["MIMIC test"], preds["Bach Mai zero-shot"]
        k = f"stroke_{h}d"; s=s[s[f"mask_{k}"] == 1]; t=t[t[f"mask_{k}"] == 1]
        fpr, tpr, thresholds = roc_curve(s[f"y_true_{k}"], s[f"prob_{k}"])
        idx = np.where(fpr <= .10)[0][-1]; threshold = thresholds[idx]
        vals.append({"horizon": h, "threshold": float(threshold), "source_fpr": float(fpr[idx]),
            "source_sensitivity": float(tpr[idx]),
            "target_fpr": float((t.loc[t[f"y_true_{k}"] == 0, f"prob_{k}"] >= threshold).mean()),
            "target_sensitivity": float((t.loc[t[f"y_true_{k}"] == 1, f"prob_{k}"] >= threshold).mean())})
    pd.DataFrame(vals).to_csv(out / "illustrative_threshold_transport.csv", index=False)
    for i, (key, name, color) in enumerate([("source_fpr", "MIMIC", "#2474A6"), ("target_fpr", "Bach Mai", "#D45B43")]):
        bars=ax[1, 0].bar(np.arange(3)+(i-.5)*.35,[v[key]*100 for v in vals],.34,label=name,color=color)
        ax[1, 0].bar_label(bars,fmt="%.1f%%")
    ax[1, 0].set(xticks=range(3),xticklabels=["7d","30d","90d"],ylim=(0,80),ylabel="False-positive rate (%)",
                 title="Source ~10% FPR threshold transferred unchanged")
    ax[1, 0].legend()
    for i, (key,label,color) in enumerate([("semantic_original","Semantic labels","#D45B43"), ("icd_only_same_original_mask","ICD-only sensitivity","#9564A5")]):
        bars=ax[1, 1].bar(np.arange(3)+(i-.5)*.35,[v[key]["auc"] for v in sensitivity["horizons"]],.34,label=label,color=color)
        ax[1, 1].bar_label(bars,fmt="%.3f")
    ax[1, 1].axhline(.5,ls="--",color="grey")
    ax[1, 1].set(xticks=range(3),xticklabels=["7d","30d","90d"],ylim=(0,.8),ylabel="AUROC",title="Same predictions; changing labels does not rescue ranking")
    ax[1, 1].legend(fontsize=9)
    fig.suptitle("A learned association changes across cohorts (descriptive, not biological causation)", fontsize=14)
    fig.supxlabel("History = most recent completed encounter. Thresholds estimated on source test for illustration only; not deployment thresholds.",fontsize=10)
    save(fig, "04_association_reversal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/analysis/internal_admission_v3_domain_audit")
    parser.add_argument("--verify-checkpoint", action="store_true", help="Run 12 forward passes per domain against archived scores (GPU if available).")
    args = parser.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    active = {c: i for c, i in json.load((TARGET / "icd_vocab_mimic_source.json").open()).items() if i < 256}
    source_vocab = json.load((SOURCE / "icd_vocab.json").open())
    assert active == {c: i for c, i in source_vocab.items() if i < 256}
    stats = json.load((TARGET / "mimic_lab_stats.json").open()); labs = stats["lab_names"]
    preds = {"MIMIC test": predictions(SOURCE_RUN / "predictions/preds_fold_1.csv")}
    for name, run in [("Bach Mai zero-shot", "ZeroShot"), ("Bach Mai scratch", "Scratch")]:
        preds[name] = predictions(TARGET_RUN / f"HACED_Internal_Admission_{run}_5Fold/oof_predictions.csv")
    assert set(preds["Bach Mai zero-shot"].index) == set(preds["Bach Mai scratch"].index)
    data, small, counts = {}, {}, {}
    for domain, path, key in [("MIMIC", SOURCE, "MIMIC test"), ("Bach Mai", TARGET, "Bach Mai zero-shot")]:
        print(f"Extracting {domain} features from saved evaluated sample IDs", flush=True)
        data[domain], small[domain], counts[domain] = extract(path / "patients_multihorizon.jsonl", domain, set(preds[key].index), active, labs)
    source, target = data["MIMIC"], data["Bach Mai"]
    if args.verify_checkpoint:
        verify_checkpoint(out, small, preds, stats, active)
    for name, p in preds.items():
        f = source if name == "MIMIC test" else target
        f = f.loc[p.index]
        for h in HORIZONS:
            k = f"stroke_{h}d"
            assert (p[f"y_true_{k}"].to_numpy() == f[f"label_{k}"].to_numpy()).all()
            assert (p[f"mask_{k}"].to_numpy() == f[f"mask_{k}"].to_numpy()).all()
        preds[name] = p.join(f.drop(columns=[c for c in f if c in p]))
    print("Computing metrics, grouped uncertainty, domain separability and label sensitivity", flush=True)
    metrics, subgroups = [], []
    for name, df in preds.items():
        for h in HORIZONS:
            k = f"stroke_{h}d"; obs = df[df[f"mask_{k}"] == 1]
            m = {"model": name, "horizon": h, **score(obs[f"y_true_{k}"], obs[f"prob_{k}"])}
            if name == "Bach Mai zero-shot":
                m["auc_cluster_ci95"] = cluster_auc_ci(df, h)
            metrics.append(m)
            for feature in ["last_target_icd", "last_semantic_acute", "no_labs", "no_known_icd"]:
                for value, g in obs.groupby(feature):
                    subgroups.append({"model": name, "horizon": h, "feature": feature, "value": value,
                                      **score(g[f"y_true_{k}"], g[f"prob_{k}"])})
    probe = domain_probe(source, target, labs)
    sensitivity = semantic_sensitivity(target, preds["Bach Mai zero-shot"])
    summaries = {}
    for name, df in data.items():
        summaries[name] = {"n": len(df), "patients": df.patient_key.nunique(),
            "weighted_icd_coverage": np.average(df.code_coverage, weights=df.codes_total),
            "source_recognized_distinct_codes": sum(c in active for c in counts[name]),
            "source_icd9_slots": sum(c.startswith("9:") for c in active),
            "n_event_positive": int(df.event_days.notna().sum()),
            "n_event_day0": int(df.event_days.eq(0).sum()),
            "means": df.select_dtypes(include=np.number).mean().to_dict(),
            "medians": df.select_dtypes(include=np.number).median().to_dict(),
            "top_codes": [{"code": c, "occurrences": n, "source_slot": active.get(c)} for c, n in counts[name].most_common(20)]}
        anonymous = df.drop(columns="sample_id").copy()
        anonymous.index = [alias(f"{name}:{sid}") for sid in anonymous.index]
        anonymous.index.name = "sample_alias"
        anonymous.to_csv(out / f"features_{name.lower().replace(' ', '_')}.csv")
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(subgroups).to_csv(out / "subgroups.csv", index=False)
    summary = {"cohorts": summaries, "metrics": metrics, "domain_probe": probe, "label_sensitivity": sensitivity,
               "interpretation": "Descriptive audit; not a causal decomposition. Source fixed test; target pooled patient-grouped 5-fold predictions. Only 7/30/90d compared."}
    (out / "audit_summary.json").write_text(json.dumps(json_safe(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    figures(out, source, target, preds, labs, metrics, probe, sensitivity)
    print(json.dumps({"metrics": metrics, "domain_probe": probe, "label_sensitivity": sensitivity}, indent=2), flush=True)
    print(f"Completed: {out}", flush=True)


if __name__ == "__main__":
    main()
