#!/usr/bin/env python3
"""Grouped-CV ablation excluding the current index time and all gaps to it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from run_bachmai_diagnosis import checked_splits, metrics, patient_bootstrap, save_json
from run_bachmai_history_prediction import arrays, load_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.bachmai_recurrence.io import digest


def features(x, lens, model):
    idx = np.arange(len(lens))
    last = x[idx, lens - 1]
    count = np.log1p(lens)[:, None]
    if model == "no_index_gap_last_lr":
        return np.column_stack((last, count))
    if model == "no_index_gap_last_mean_lr":
        mean = np.stack([x[i, :n].mean(axis=0) for i, n in enumerate(lens)])
        return np.column_stack((last, mean, count))
    raise ValueError("Unknown ablation")


def run(root, config):
    root = Path(root)
    cfg = yaml.safe_load(Path(config).read_text())
    out = root / "no_index_gap"
    restricted = out / "restricted"
    restricted.mkdir(parents=True, exist_ok=True, mode=0o700)
    restricted.chmod(0o700)
    parent = json.loads((root / "run_identity.json").read_text())
    meta = json.loads((root / "restricted/embeddings.json").read_text())
    cache = root / "restricted/embeddings.npz"
    if (
        parent["config"] != cfg
        or meta["run_id"] != parent["run_id"]
        or digest(cache) != meta["sha256"]
        or meta["truncated_visits"] != 0
    ):
        raise ValueError("Parent configuration or embeddings mismatch")
    identity = {
        "parent_run_id": parent["run_id"],
        "code_sha256": digest(Path(__file__)),
        "dataset_manifest_sha256": digest(
            Path(cfg["dataset"]) / "dataset_manifest.json"
        ),
        "selection": "3 grouped inner folds AP; no index-gap input",
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    p = out / "run_identity.json"
    if p.exists() and json.loads(p.read_text())["run_id"] != key:
        raise ValueError("Incompatible ablation output")
    save_json(p, {"run_id": key, **identity})
    save_json(
        out / "status.json", {"run_id": key, "status": "running", "completed_folds": 0}
    )
    texts, seq, gaps, y, groups, ids = load_data(cfg["dataset"])
    vec = np.load(cache)["vectors"]
    if len(texts) != len(vec):
        raise ValueError("Embedding coverage mismatch")
    x, _, lens = arrays(seq, gaps, vec)
    assignment = pd.read_csv(root / "restricted/fold_assignments.csv").set_index(
        "sample_id"
    )
    folds = assignment.loc[ids, "fold"].to_numpy()
    if (
        not np.array_equal(assignment.loc[ids, "patient_id"].to_numpy(), groups)
        or assignment.groupby("patient_id").fold.nunique().max() != 1
    ):
        raise ValueError("Patient fold mismatch")
    rows = []
    oof = []
    models = ("no_index_gap_last_lr", "no_index_gap_last_mean_lr")
    with threadpool_limits(limits=cfg["threads"]):
        for name in models:
            value = features(x, lens, name)
            allscores = np.full(len(y), np.nan)
            for fold in range(cfg["outer_folds"]):
                train = np.flatnonzero(folds != fold)
                test = np.flatnonzero(folds == fold)
                path = restricted / f"{name}_fold{fold}.joblib"
                if path.exists():
                    obj = joblib.load(path)
                    if obj["run_id"] != key or obj["test_ids"] != ids[test].tolist():
                        raise ValueError("Checkpoint mismatch")
                    print("Reusing", name, fold + 1, flush=True)
                else:
                    inner = checked_splits(
                        y[train],
                        groups[train],
                        cfg["inner_folds"],
                        cfg["seed"] + fold + 100,
                    )
                    trials = []
                    start = time.monotonic()
                    for c in cfg["models"]["last_visit_lr"]["C"]:
                        aps = []
                        for tr, va in inner:
                            tr = train[tr]
                            va = train[va]
                            scale = StandardScaler().fit(value[tr])
                            m = LogisticRegression(
                                C=c,
                                class_weight="balanced",
                                max_iter=3000,
                                random_state=cfg["seed"],
                            )
                            m.fit(scale.transform(value[tr]), y[tr])
                            aps.append(
                                float(
                                    average_precision_score(
                                        y[va],
                                        m.predict_proba(scale.transform(value[va]))[
                                            :, 1
                                        ],
                                    )
                                )
                            )
                        trials.append(
                            {
                                "C": c,
                                "inner_average_precision": float(np.mean(aps)),
                                "fold_average_precision": aps,
                            }
                        )
                    best = max(trials, key=lambda z: z["inner_average_precision"])
                    scale = StandardScaler().fit(value[train])
                    model = LogisticRegression(
                        C=best["C"],
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=cfg["seed"],
                    )
                    model.fit(scale.transform(value[train]), y[train])
                    score = model.predict_proba(scale.transform(value[test]))[:, 1]
                    obj = {
                        "run_id": key,
                        "test_ids": ids[test].tolist(),
                        "score": score,
                        "prediction": (score >= 0.5).astype(int),
                        "selected_C": best["C"],
                        "trials": trials,
                        "estimator": model,
                        "scaler": scale,
                        "seconds": time.monotonic() - start,
                    }
                    temp = path.with_suffix(".tmp")
                    joblib.dump(obj, temp, compress=3)
                    os.replace(temp, path)
                allscores[test] = obj["score"]
                m = metrics(y[test], obj["score"], obj["prediction"])
                rows.append(
                    {
                        "model": name,
                        "fold": fold + 1,
                        **m,
                        "selected_C": obj["selected_C"],
                        "seconds": obj["seconds"],
                    }
                )
                print(
                    "Completed no-index-gap",
                    name,
                    "fold",
                    fold + 1,
                    "AUROC",
                    round(m["auroc"], 4),
                    "AP",
                    round(m["average_precision"], 4),
                    flush=True,
                )
                save_json(
                    out / "status.json",
                    {
                        "run_id": key,
                        "status": "running",
                        "completed_folds": len(rows),
                        "total_folds": len(models) * cfg["outer_folds"],
                    },
                )
            if not np.isfinite(allscores).all():
                raise ValueError("Incomplete ablation predictions")
            for i in range(len(y)):
                oof.append(
                    {
                        "model": name,
                        "sample_id": ids[i],
                        "patient_id": groups[i],
                        "fold": int(folds[i] + 1),
                        "label": int(y[i]),
                        "score": float(allscores[i]),
                        "prediction": int(allscores[i] >= 0.5),
                        "history_length": int(lens[i]),
                    }
                )
    o = pd.DataFrame(oof)
    f = pd.DataFrame(rows)
    o.to_csv(restricted / "oof_predictions.csv", index=False)
    f.to_csv(out / "fold_metrics.csv", index=False)
    result = []
    for name, g in o.groupby("model", sort=False):
        m = metrics(g.label.to_numpy(), g.score.to_numpy(), g.prediction.to_numpy())
        fg = f[f.model == name]
        ci = patient_bootstrap(
            g.label.to_numpy(),
            g.score.to_numpy(),
            g.patient_id.to_numpy(),
            cfg["bootstrap_iterations"],
            cfg["seed"],
        )
        result.append(
            {
                "model": name,
                **m,
                **ci,
                "fold_auroc_mean": float(fg.auroc.mean()),
                "fold_auroc_sd": float(fg.auroc.std(ddof=1)),
                "fold_ap_mean": float(fg.average_precision.mean()),
                "fold_ap_sd": float(fg.average_precision.std(ddof=1)),
            }
        )
    pd.DataFrame(result).to_csv(out / "model_summary.csv", index=False)
    save_json(
        out / "summary.json",
        {
            "run_id": key,
            "status": "complete",
            "models": result,
            "interpretation": "No time-to-current-encounter or target clinical features in predictors; labels still condition on an observed subsequent encounter, not fixed-horizon prospective risk.",
        },
    )
    save_json(
        out / "status.json",
        {
            "run_id": key,
            "status": "complete",
            "completed_folds": len(rows),
            "total_folds": len(models) * cfg["outer_folds"],
        },
    )
    print("No-index-gap ablation complete:", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_history_prediction_v1")
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    a = p.parse_args()
    run(a.output, a.config)
