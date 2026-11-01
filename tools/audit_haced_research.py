"""Read-only research audit of historical MIMIC HACED experiments.

Outputs aggregate CSV/JSON and private local metadata; never modifies old runs.
Run from the repository root. Dependencies: numpy, pandas, scipy, sklearn,
matplotlib, pyyaml. No GPU or model retraining is used in the inventory/cohort
stages. The compare stage fits a predefined small history-only logistic probe.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/haced_research_audit_20261029"
HORIZONS = (7, 30, 90, 180, 365)
TASKS = ("stroke", "ami", "aki")
RAW = ROOT / "data/raw/physionet.org/files/mimiciv/3.1/hosp"
FEATURES = [
    "age", "female", "log_history_length", "log_history_span_days",
    "log_gap_discharge_days", "log_diagnosis_count", "prior_stroke", "prior_ami",
    "prior_aki", "prior_coronary", "hypertension", "diabetes", "af_or_hf",
    "atherosclerosis", "renal_burden",
]


def log(message):
    print(message, flush=True)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def git_text(path, ref="main"):
    result = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, text=True, capture_output=True)
    return result.stdout if result.returncode == 0 else None


def inventory():
    import yaml

    rows, config_rows = [], []
    for root in sorted((ROOT / "results").glob("sequence_*")):
        match = re.match(r"sequence_(stroke|ami|aki)_v2_1_(.+)", root.name)
        if not match:
            continue
        task, family = match.groups()
        cfg_text = git_text(f"configs/sequence_{task}_v2_1_{family}_config.yaml")
        cfg = yaml.safe_load(cfg_text) if cfg_text else {}
        if cfg_text:
            destination = OUT / "source_configs" / f"{root.name}.yaml"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(cfg_text)
        for run in sorted(p for p in root.iterdir() if p.is_dir()):
            path = run / "final_summary.json"
            source_kind = "final_summary"
            if path.exists():
                data = json.loads(path.read_text())
            else:
                path = run / "results/test_metrics_fold_1.json"
                if not path.exists():
                    continue
                raw_metrics = json.loads(path.read_text())
                data = {key: {"mean": value, "std": None} for key, value in raw_metrics.get("macro", {}).items()}
                source_kind = "test_metrics_without_final_summary"
            row = {"task": task, "family": family, "run": run.name, "path": str(run.relative_to(ROOT))}
            row["summary_source"] = source_kind
            for key, value in data.items():
                if isinstance(value, dict) and "mean" in value:
                    row[key] = value["mean"]
                    row[key + "_stored_std"] = value.get("std")
            params, weights, logged_epochs = [], [], []
            for p in sorted((run / "logs").glob("*.log")):
                for line in p.read_text(errors="replace").splitlines():
                    m = re.search(r"Params: ([\d,]+) total \| ([\d,]+) trainable", line)
                    if m:
                        params.append(tuple(int(v.replace(",", "")) for v in m.groups()))
                    if "Train pos_weight=" in line:
                        weights.append(line.split("Train pos_weight=", 1)[1])
                    ep = re.search(r"\[Ep\s+(\d+)\]", line)
                    if ep:
                        logged_epochs.append(int(ep.group(1)))
            if params:
                row["total_parameters"], row["trainable_parameters"] = params[-1]
            resolved = dict((cfg or {}).get("experiments", {}).get(run.name, {}) or {})
            for group in ("model", "training", "loss"):
                part = resolved.get(group, {}) or {}
                for key, value in part.items():
                    if isinstance(value, (int, float, str, bool)):
                        row[f"{group}.{key}"] = value
                        config_rows.append({"task": task, "run": run.name, "group": group, "key": key, "value": value})
            history = list((run / "results").glob("history_fold_*.csv"))
            if history:
                h = pd.read_csv(history[0])
                row["saved_history_rows"] = len(h)
                val_column = "val_macro_AUPRC" if "val_macro_AUPRC" in h else "macro_AUPRC"
                if val_column in h:
                    row["best_val_macro_AUPRC_history"] = h[val_column].max()
            row["distinct_epochs_in_available_logs"] = len(set(logged_epochs))
            row["largest_epoch_in_available_logs"] = max(logged_epochs) if logged_epochs else None
            row["prediction_exists"] = (run / "predictions/preds_fold_1.csv").exists()
            row["has_config_in_main"] = bool(resolved)
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "all_runs.csv", index=False)
    pd.DataFrame(config_rows).to_csv(OUT / "experiment_settings.csv", index=False)
    save_json(OUT / "config_provenance.json", {
        "main_revision": subprocess.check_output(["git", "rev-parse", "main"], cwd=ROOT, text=True).strip(),
        "scope": "Historical configs recovered from main; not immutable per-run CLI/config snapshots. Actual run overrides must be checked against logs/checkpoints.",
    })
    log(f"Inventory: {len(frame)} historical completed runs")


def dates(series):
    return pd.to_datetime(series, format="mixed", errors="coerce")


def raw_cohort():
    cache = OUT / "restricted/cohort_base.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    log("Reading admission, patient and ICD tables; note text is not loaded")
    admissions = pd.read_csv(RAW / "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"])
    patients = pd.read_csv(RAW / "patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year", "dod"])
    for key in ("admittime", "dischtime", "deathtime"):
        admissions[key] = dates(admissions[key])
    patients["dod"] = dates(patients["dod"])
    diag = pd.read_csv(RAW / "diagnoses_icd.csv.gz", usecols=["subject_id", "hadm_id", "icd_code", "icd_version"], dtype={"icd_code": str})
    code = diag.icd_code.str.replace(".", "", regex=False).str.strip().str.upper()
    v9, v10 = diag.icd_version.eq(9), diag.icd_version.eq(10)
    def prefix(p9=(), p10=()):
        return (v9 & code.str.startswith(p9)) | (v10 & code.str.startswith(p10))
    ischemic9 = v9 & code.str.startswith(("433", "434")) & code.str[4].eq("1")
    diag["target_stroke"] = prefix(("430", "431", "432", "436"), ("I60", "I61", "I62", "I63", "I64")) | ischemic9
    diag["strict_stroke"] = prefix(("430", "431", "436"), ("I60", "I61", "I63", "I64")) | ischemic9
    diag["target_ami"] = prefix(("410",), ("I21", "I22"))
    diag["ami_without_subsequent9"] = (v9 & code.str.startswith("410") & ~code.str[4].eq("2")) | (v10 & code.str.startswith(("I21", "I22")))
    diag["target_aki"] = prefix(("584",), ("N17",))
    diag["prior_coronary"] = prefix(("411", "412", "413", "414", "V4581", "V4582"), ("I20", "I24", "I25", "Z951", "Z955"))
    diag["hypertension"] = prefix(("401", "402", "403", "404", "405"), ("I10", "I11", "I12", "I13", "I15", "I16"))
    diag["diabetes"] = prefix(("250",), ("E08", "E09", "E10", "E11", "E13"))
    diag["af_or_hf"] = prefix(("42731", "428"), ("I48", "I50"))
    diag["atherosclerosis"] = prefix(("410", "411", "412", "413", "414", "440", "4439"), ("I21", "I22", "I24", "I25", "I70", "I73"))
    diag["renal_burden"] = prefix(("584", "585", "586"), ("N17", "N18", "N19"))
    bool_cols = list(diag.columns[4:])
    flags = diag.groupby("hadm_id", sort=False)[bool_cols].max()
    flags["diagnosis_count"] = diag.groupby("hadm_id", sort=False).size()
    adm = admissions.merge(patients, on="subject_id", how="left").join(flags, on="hadm_id")
    adm[bool_cols] = adm[bool_cols].fillna(False).astype(bool)
    adm["diagnosis_count"] = adm.diagnosis_count.fillna(0)
    adm = adm.sort_values(["subject_id", "admittime", "hadm_id"])
    adm["last_contact"] = adm[["admittime", "dischtime", "deathtime"]].max(axis=1)
    adm["last_any_record"] = adm[["last_contact", "dod"]].max(axis=1)
    followup = adm.groupby("subject_id")[["last_contact", "last_any_record"]].max()
    tags = pd.read_csv(ROOT / "data/stroke_prediction_standard_v2_1/hard_negative_tags.csv", usecols=["sample_id", "patient_id", "index_visit_id", "split"])
    tags = tags.rename(columns={"patient_id": "subject_id", "index_visit_id": "hadm_id"})
    base = tags.merge(adm.drop(columns=["last_contact", "last_any_record"]), on=["subject_id", "hadm_id"], validate="one_to_one")
    base = base.join(followup, on="subject_id")
    base["followup_days"] = (base.last_any_record - base.admittime).dt.total_seconds() / 86400
    base["contact_followup_days"] = (base.last_contact - base.admittime).dt.total_seconds() / 86400
    for task in TASKS:
        for suffix, event_column in [("", f"target_{task}")] + ([("_strict", "strict_stroke")] if task == "stroke" else []):
            event_map = {
                int(pid): (group.admittime.to_numpy(dtype="datetime64[ns]"), group.hadm_id.to_numpy())
                for pid, group in adm[adm[event_column]].groupby("subject_id", sort=False)
            }
            times = np.full(len(base), np.datetime64("NaT"), dtype="datetime64[ns]")
            event_ids = np.full(len(base), -1, dtype=np.int64)
            for pid, indices in base.groupby("subject_id", sort=False).indices.items():
                if int(pid) not in event_map:
                    continue
                ev, ids = event_map[int(pid)]
                indices = np.asarray(indices)
                positions = np.searchsorted(ev, base.admittime.to_numpy()[indices], side="left")
                valid = positions < len(ev)
                times[indices[valid]] = ev[positions[valid]]
                event_ids[indices[valid]] = ids[positions[valid]]
            base[f"{task}{suffix}_event_time"] = times
            base[f"{task}{suffix}_event_hadm"] = event_ids
            base[f"{task}{suffix}_days_to_event"] = (base[f"{task}{suffix}_event_time"] - base.admittime).dt.total_seconds() / 86400
    log("Constructing pre-index history-only features with completed encounters and a 50-visit cap")
    features, history_end, history_start, counts_full = {}, {}, {}, {}
    wanted = set(base.hadm_id)
    feature_flags = ["target_stroke", "target_ami", "target_aki", "prior_coronary", "hypertension", "diabetes", "af_or_hf", "atherosclerosis", "renal_burden"]
    for _, g in adm.groupby("subject_id", sort=False):
        a, d = g.admittime.to_numpy(), g.dischtime.to_numpy()
        ids, f = g.hadm_id.to_numpy(), g[feature_flags].to_numpy(dtype=bool)
        nd = g.diagnosis_count.to_numpy()
        for i, hadm in enumerate(ids):
            if hadm not in wanted:
                continue
            available = np.flatnonzero((a[:i] < a[i]) & (d[:i] < a[i]))
            counts_full[hadm] = len(available)
            history = available[-50:]
            if not len(history):
                raise AssertionError("Indexed sample without completed history")
            last, first = history[-1], history[0]
            gap = float((a[i] - d[last]) / np.timedelta64(1, "D"))
            span = float((a[last] - a[first]) / np.timedelta64(1, "D"))
            age = min(90, max(0, float(g.anchor_age.iloc[i]) + g.admittime.iloc[i].year - float(g.anchor_year.iloc[i])))
            features[hadm] = [age, float(g.gender.iloc[i] == "F"), np.log1p(len(history)), np.log1p(span), np.log1p(max(0, gap)), np.log1p(nd[history].sum()), *f[history].any(axis=0).astype(float)]
            history_end[hadm], history_start[hadm] = d[last], a[first]
    feat = pd.DataFrame.from_dict(features, orient="index", columns=FEATURES)
    base = base.join(feat, on="hadm_id", rsuffix="_history")
    # Current-admission diagnosis flags above are labels only; history predictors
    # carry the *_history suffix where a raw diagnostic flag shares the name.
    for name in FEATURES:
        if name + "_history" in base:
            base[name + "_index_label"] = base[name]
            base[name] = base[name + "_history"]
            base = base.drop(columns=[name + "_history"])
    base["history_end_time"] = base.hadm_id.map(history_end)
    base["history_start_time"] = base.hadm_id.map(history_start)
    base["history_length_full"] = base.hadm_id.map(counts_full)
    base["gap_discharge_days"] = (base.admittime - base.history_end_time).dt.total_seconds() / 86400
    # Diagnosis-family scope audits use current-admission labels, not predictors.
    scope = {
        "stroke_target_admissions": int(adm.target_stroke.sum()),
        "stroke_target_admissions_only_I62_or_432": int((adm.target_stroke & ~adm.strict_stroke).sum()),
        "ami_target_admissions": int(adm.target_ami.sum()),
        "ami_target_admissions_only_subsequent_episode_410x2": int((adm.target_ami & ~adm.ami_without_subsequent9).sum()),
    }
    save_json(OUT / "target_code_scope.json", scope)
    cache.parent.mkdir(parents=True, exist_ok=True)
    base.to_pickle(cache)
    log(f"Cohort reconstructed: {len(base)} index samples, {base.subject_id.nunique()} patients")
    return base


def with_labels(base, task):
    frame = base.copy()
    tags = pd.read_csv(ROOT / f"data/{task}_prediction_standard_v2_1/hard_negative_tags.csv")
    # Historical AMI/AKI builders prefix sample IDs; the underlying admissions
    # and patient split are shared with the stroke cohort.
    if task != "stroke":
        frame["sample_id"] = task + "_" + frame.sample_id.astype(str)
    tag_columns = [c for c in tags if c not in ("patient_id", "index_visit_id", "split")]
    tags = tags[tag_columns].rename(columns={c: "hn_" + c for c in tag_columns if c not in ("sample_id", "hard_negative_candidate")})
    frame = frame.merge(tags, on="sample_id", validate="one_to_one")
    assert len(frame) == len(base), "Task-specific sample-ID alignment failed"
    for h in HORIZONS:
        positive = frame[f"{task}_days_to_event"].le(h)
        frame[f"y_{h}"] = positive.astype(int)
        frame[f"m_{h}"] = (positive | frame.followup_days.ge(h)).astype(int)
    return frame


def load_predictions(run, task):
    path = ROOT / run / "predictions/preds_fold_1.csv"
    df = pd.read_csv(path)
    if df.sample_id.duplicated().any():
        raise AssertionError(f"Duplicate prediction samples in {path}")
    rename = {}
    for h in HORIZONS:
        key = f"{task}_{h}d"
        mask = next(c for c in (f"mask_{key}", f"mask_{key}_x", f"{task}_mask_{key}", f"stroke_mask_{key}") if c in df)
        rename.update({f"y_true_{key}": f"y_{h}", mask: f"m_{h}", f"prob_{key}": f"score_{h}"})
    return df.rename(columns=rename)


def cohort_audit(base):
    rows, strata = [], []
    for task in TASKS:
        frame = with_labels(base, task)
        frame.to_pickle(OUT / f"restricted/cohort_{task}.pkl")
        main = load_predictions(f"results/sequence_{task}_v2_1_haced_rank/exp21_haced_rank_no_historical", task)
        aligned = frame.set_index("sample_id").loc[main.sample_id]
        for h in HORIZONS:
            assert np.array_equal(aligned[f"y_{h}"], main[f"y_{h}"]), (task, h, "labels do not reproduce")
            assert np.array_equal(aligned[f"m_{h}"], main[f"m_{h}"]), (task, h, "masks do not reproduce")
        if "history_length" in main:
            actual = np.minimum(aligned.history_length_full.to_numpy(), 50)
            assert np.array_equal(actual, main.history_length), "Historical availability mismatch"
        for split in ("all", "train", "val", "test"):
            part = frame if split == "all" else frame[frame.split.eq(split)]
            eligible = part[part[[f"m_{h}" for h in HORIZONS]].sum(axis=1).gt(0)]
            for h in HORIZONS:
                obs = part[part[f"m_{h}"].eq(1)]
                pos = obs[obs[f"y_{h}"].eq(1)]
                neg = obs[obs[f"y_{h}"].eq(0)]
                rows.append({
                    "task": task, "split": split, "horizon": h,
                    "index_samples": len(part), "model_eligible_samples": len(eligible),
                    "observed": len(obs), "positive": len(pos), "negative": len(neg),
                    "prevalence": len(pos) / len(obs),
                    "day0_positive": int(pos[f"{task}_days_to_event"].eq(0).sum()),
                    "index_stay_positive": int(pos[f"{task}_event_hadm"].eq(pos.hadm_id).sum()),
                    "genuinely_after_index_positive": int(pos[f"{task}_days_to_event"].gt(0).sum()),
                    "hard_negative": int(neg.hard_negative_candidate.sum()),
                    "death_only_extra_observed_negatives": int(neg.contact_followup_days.lt(h).sum()),
                    "prior_target_positive": int(pos[f"prior_{task}"].gt(0).sum()),
                    "gap_discharge_median_days": obs.gap_discharge_days.median(),
                    "gap_discharge_p90_days": obs.gap_discharge_days.quantile(.9),
                })
            for name, subset in (("day0", eligible[eligible[f"{task}_days_to_event"].eq(0)]),
                                 ("no_day0", eligible[~eligible[f"{task}_days_to_event"].eq(0)]),
                                 ("history_gap_over_180", eligible[eligible.gap_discharge_days.gt(180)])):
                strata.append({"task": task, "split": split, "stratum": name, "samples": len(subset), "fraction_eligible": len(subset) / len(eligible)})
        log(f"{task}: labels and masks match all saved HACED test predictions")
    pd.DataFrame(rows).to_csv(OUT / "cohort_horizons.csv", index=False)
    pd.DataFrame(strata).to_csv(OUT / "cohort_strata.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["inventory", "cohort", "compare", "all"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("inventory", "all"):
        inventory()
    if args.stage in ("cohort", "all"):
        cohort_audit(raw_cohort())
    if args.stage in ("compare", "all"):
        from audit_haced_research_compare import compare
        compare(OUT)
    save_json(OUT / "environment.json", {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")},
        "cohort_raw_inputs": [str(RAW / name) for name in ("admissions.csv.gz", "patients.csv.gz", "diagnoses_icd.csv.gz")],
        "no_original_run_mutations": True,
    })


if __name__ == "__main__":
    main()
