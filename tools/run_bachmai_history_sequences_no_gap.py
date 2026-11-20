#!/usr/bin/env python3
"""Train sequential models using only relative times within observed history."""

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
from run_bachmai_history_prediction import arrays, fit_neural, load_data
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.bachmai_recurrence.io import digest


def historical_gaps(gaps):
    """Days from each completed visit to most recent completed visit, not index."""
    return [[max(0.0, g - row[-1]) for g in row] for row in gaps]


def run(root, config):
    root = Path(root)
    out = root / "history_only_sequences"
    restricted = out / "restricted"
    restricted.mkdir(parents=True, exist_ok=True, mode=0o700)
    restricted.chmod(0o700)
    cfg = yaml.safe_load(Path(config).read_text())
    parent = json.loads((root / "run_identity.json").read_text())
    meta = json.loads((root / "restricted/embeddings.json").read_text())
    cache = root / "restricted/embeddings.npz"
    if (
        parent["config"] != cfg
        or meta["run_id"] != parent["run_id"]
        or digest(cache) != meta["sha256"]
        or meta["truncated_visits"] != 0
        or any(digest(Path(p)) != h for p, h in parent["source_hashes"].items())
    ):
        raise ValueError("Parent configuration, source, or embeddings mismatch")
    identity = {
        "parent_run_id": parent["run_id"],
        "code_sha256": digest(Path(__file__)),
        "dataset_manifest_sha256": digest(
            Path(cfg["dataset"]) / "dataset_manifest.json"
        ),
        "time_input": "days between past encounter discharges; index time excluded",
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    p = out / "run_identity.json"
    if p.exists() and json.loads(p.read_text())["run_id"] != key:
        raise ValueError("Incompatible output")
    save_json(p, {"run_id": key, **identity})
    save_json(
        out / "status.json", {"run_id": key, "status": "running", "completed_folds": 0}
    )
    texts, seq, gaps, y, groups, ids = load_data(cfg["dataset"])
    vectors = np.load(cache)["vectors"]
    if len(texts) != len(vectors):
        raise ValueError("Embedding coverage mismatch")
    x, t, lens = arrays(seq, historical_gaps(gaps), vectors)
    assignment = pd.read_csv(root / "restricted/fold_assignments.csv").set_index(
        "sample_id"
    )
    folds = assignment.loc[ids, "fold"].to_numpy()
    if (
        not np.array_equal(assignment.loc[ids, "patient_id"], groups)
        or assignment.groupby("patient_id").fold.nunique().max() != 1
    ):
        raise ValueError("Fold/patient mismatch")
    rows = []
    oof = []
    models = ("gru", "lstm", "retain", "hitanet")
    with threadpool_limits(limits=cfg["threads"]):
        for name in models:
            scores = np.full(len(y), np.nan)
            for fold in range(cfg["outer_folds"]):
                train, test = (
                    np.flatnonzero(folds != fold),
                    np.flatnonzero(folds == fold),
                )
                path = restricted / f"{name}_fold{fold}.joblib"
                if path.exists():
                    obj = joblib.load(path)
                    if obj["run_id"] != key or obj["test_ids"] != ids[test].tolist():
                        raise ValueError("Checkpoint mismatch")
                    print("Reusing", name, "fold", fold + 1, flush=True)
                else:
                    inner = checked_splits(
                        y[train],
                        groups[train],
                        cfg["inner_folds"],
                        cfg["seed"] + fold + 100,
                    )
                    trials = []
                    start = time.monotonic()
                    print("Fitting history-only", name, "fold", fold + 1, flush=True)
                    for hidden in cfg["models"][name]["hidden"]:
                        aps = []
                        for k, (tr, va) in enumerate(inner):
                            pred, _ = fit_neural(
                                name,
                                hidden,
                                x,
                                t,
                                lens,
                                y,
                                train[tr],
                                train[va],
                                cfg,
                                cfg["seed"] + fold * 100 + k,
                            )
                            aps.append(
                                float(average_precision_score(y[train[va]], pred))
                            )
                        trials.append(
                            {
                                "hidden": hidden,
                                "inner_average_precision": float(np.mean(aps)),
                                "fold_average_precision": aps,
                            }
                        )
                    best = max(trials, key=lambda z: z["inner_average_precision"])
                    score, model = fit_neural(
                        name,
                        best["hidden"],
                        x,
                        t,
                        lens,
                        y,
                        train,
                        test,
                        cfg,
                        cfg["seed"] + fold * 100 + 99,
                    )
                    obj = {
                        "run_id": key,
                        "test_ids": ids[test].tolist(),
                        "score": score,
                        "prediction": (score >= 0.5).astype(int),
                        "selected_hidden": best["hidden"],
                        "trials": trials,
                        "model": model,
                        "seconds": time.monotonic() - start,
                    }
                    tmp = path.with_suffix(".tmp")
                    joblib.dump(obj, tmp, compress=3)
                    os.replace(tmp, path)
                scores[test] = obj["score"]
                m = metrics(y[test], obj["score"], obj["prediction"])
                rows.append(
                    {
                        "model": name,
                        "fold": fold + 1,
                        **m,
                        "selected_hidden": obj["selected_hidden"],
                        "seconds": obj["seconds"],
                    }
                )
                print(
                    "Completed history-only",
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
            if not np.isfinite(scores).all():
                raise ValueError("Incomplete OOF scores")
            for i in range(len(y)):
                oof.append(
                    {
                        "model": name,
                        "sample_id": ids[i],
                        "patient_id": groups[i],
                        "fold": int(folds[i] + 1),
                        "label": int(y[i]),
                        "score": float(scores[i]),
                        "prediction": int(scores[i] >= 0.5),
                        "history_length": int(lens[i]),
                    }
                )
    frame = pd.DataFrame(oof)
    fold = pd.DataFrame(rows)
    frame.to_csv(restricted / "oof_predictions.csv", index=False)
    fold.to_csv(out / "fold_metrics.csv", index=False)
    result = []
    strata = []
    for name, g in frame.groupby("model", sort=False):
        m = metrics(g.label.to_numpy(), g.score.to_numpy(), g.prediction.to_numpy())
        fg = fold[fold.model == name]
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
        for label, sub in [
            ("one_visit", g[g.history_length == 1]),
            ("multiple_visits", g[g.history_length >= 2]),
        ]:
            if sub.label.nunique() == 2:
                strata.append(
                    {
                        "model": name,
                        "history_group": label,
                        **metrics(
                            sub.label.to_numpy(),
                            sub.score.to_numpy(),
                            sub.prediction.to_numpy(),
                        ),
                    }
                )
    pd.DataFrame(result).to_csv(out / "model_summary.csv", index=False)
    pd.DataFrame(strata).to_csv(out / "history_length_metrics.csv", index=False)
    save_json(
        out / "summary.json",
        {
            "run_id": key,
            "status": "complete",
            "models": result,
            "interpretation": "Only past encounter content and past inter-visit times; labels condition on an observed next encounter, not fixed-horizon risk.",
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
    print("History-only sequence experiments complete:", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_history_prediction_v1")
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    a = p.parse_args()
    run(a.output, a.config)
