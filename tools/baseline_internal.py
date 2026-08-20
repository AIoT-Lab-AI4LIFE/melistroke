#!/usr/bin/env python
"""Trivial-feature baselines on the internal benchmark, on HACED's own folds.

Answers the first question any reviewer asks: does the sequence model beat
hand-crafted aggregates? The features here are deliberately shallow -- visit
counts, recency, comorbidity tallies -- and use exactly the same GroupKFold(5)
partition that src/haced/cv.py produces, so the numbers drop straight into the
same table as a HACED run.

Label-derived fields are excluded by construction: hard_negative_tags never
enter the feature matrix (see CLAUDE.md, "Label-hygiene invariants").
target_like_features do, because they are legitimate model input for HACED too.

    python tools/baseline_internal.py --dataset data/internal_recurrent_v1
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")          # shared server: never take every core

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZONS = ["stroke_7d", "stroke_30d", "stroke_90d"]
TARGET = ("I60", "I61", "I62", "I63", "I64")
VASCULAR = {"I10", "I11", "I12", "I13", "E10", "E11", "E12", "E13", "E14",
            "E78", "I48", "I50", "I70", "I25", "I20", "I65", "I67"}


def featurise(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        s = json.loads(line)
        index_time = datetime.strptime(s["index_time"], "%Y-%m-%d %H:%M:%S")
        hist = s["input_visits"]
        admits = [datetime.strptime(v["admit_time"], "%Y-%m-%d %H:%M:%S") for v in hist]
        dischs = [datetime.strptime(v["discharge_time"], "%Y-%m-%d %H:%M:%S") for v in hist]
        codes = [d["code"][3:] for v in hist for d in v["diagnoses_icd"]]
        los = [(d - a).total_seconds() / 86400 for a, d in zip(admits, dischs)]
        tlf = {k: max(float(v["target_like_features"][k]) for v in hist)
               for k in hist[0]["target_like_features"]}
        row = {
            "sample_id": s["sample_id"],
            "patient_id": s["patient_id"],
            "age": hist[-1]["demographics"]["age"] or 0.0,
            "sex_male": 1.0 if hist[-1]["demographics"]["sex"] == "M" else 0.0,
            "n_visits": len(hist),
            "days_since_last_discharge": (index_time - max(dischs)).total_seconds() / 86400,
            "history_span_days": (index_time - min(admits)).total_seconds() / 86400,
            "mean_inter_visit_days": float(np.mean(np.diff(sorted(a.timestamp() for a in admits)) / 86400))
                                     if len(hist) > 1 else -1.0,
            "mean_los": float(np.mean(los)),
            "max_los": float(np.max(los)),
            "n_codes": len(codes),
            "n_distinct_chapters": len({c[:3] for c in codes}),
            "n_target_codes": sum(c.startswith(TARGET) for c in codes),
            "n_vascular_codes": sum(c[:3] in VASCULAR for c in codes),
            "n_lab_values": sum(len(v["labs"]) for v in hist),
            "note_chars": sum(len(t) for v in hist for t in v["notes"].values()),
            **{f"tlf_{k}": v for k, v in tlf.items()},
        }
        for h in HORIZONS:
            row[f"y_{h}"] = s["labels"][h]
            row[f"m_{h}"] = s["label_masks"][h]
        rows.append(row)
    return pd.DataFrame(rows)


MODELS = {
    "logreg": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    ),
    "histgb": lambda: HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=4, random_state=0
    ),
    "prevalence": None,     # constant predictor; AUROC 0.5 by construction
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/internal_recurrent_v1")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--out", default=None, help="CSV path (default: <dataset>/baseline_metrics.csv)")
    args = ap.parse_args()

    root = Path(args.dataset)
    D = featurise(root / "patients_multihorizon.jsonl")
    feats = [c for c in D.columns
             if c not in ("sample_id", "patient_id") and not c.startswith(("y_", "m_"))]
    print(f"{len(D)} samples | {len(feats)} features")

    groups = D.patient_id.values
    folds = list(GroupKFold(n_splits=args.n_folds).split(
        np.zeros((len(D), 1)), np.zeros(len(D)), groups=groups))
    print(f"test fold sizes: {[len(t) for _, t in folds]}  "
          "(must match the HACED run's preds_fold_*.csv row counts)\n")

    X = D[feats].values
    out = []
    for name, factory in MODELS.items():
        for h in HORIZONS:
            score = np.full(len(D), np.nan)
            fold_id = np.full(len(D), -1)
            for k, (tr, te) in enumerate(folds):
                tr_m = tr[D[f"m_{h}"].values[tr] == 1]
                te_m = te[D[f"m_{h}"].values[te] == 1]
                if len(te_m) == 0:
                    continue
                y_tr = D[f"y_{h}"].values[tr_m]
                if factory is None:
                    score[te_m] = float(y_tr.mean())      # constant
                else:
                    if y_tr.sum() < 2:
                        continue
                    model = factory()
                    model.fit(X[tr_m], y_tr)
                    score[te_m] = model.predict_proba(X[te_m])[:, 1]
                fold_id[te_m] = k
            ok = ~np.isnan(score)
            Q = pd.DataFrame({"y": D[f"y_{h}"].values[ok], "s": score[ok], "f": fold_id[ok]})
            # Rank-normalise inside each fold before pooling: every fold is a
            # different fitted model, so raw scores are not on one scale.
            Q["r"] = Q.groupby("f")["s"].rank(pct=True)
            prev = Q.y.mean()
            auc = 0.5 if factory is None else roc_auc_score(Q.y, Q.r)
            ap_ = prev if factory is None else average_precision_score(Q.y, Q.r)
            out.append({"model": name, "horizon": h, "n": len(Q), "positive": int(Q.y.sum()),
                        "prevalence": prev, "AUROC": auc, "AUPRC": ap_, "lift": ap_ / prev})
    R = pd.DataFrame(out)
    dest = Path(args.out) if args.out else root / "baseline_metrics.csv"
    R.to_csv(dest, index=False)
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
