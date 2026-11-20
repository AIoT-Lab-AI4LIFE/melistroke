#!/usr/bin/env python3
"""Independently replay the grouped-CV no-index-time ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from run_bachmai_diagnosis import checked_splits, metrics, save_json
from run_bachmai_history_no_gap import features
from run_bachmai_history_prediction import arrays, load_data
from threadpoolctl import threadpool_limits

from src.bachmai_recurrence.io import digest


def audit(root, config):
    root = Path(root)
    out = root / "no_index_gap"
    cfg = yaml.safe_load(Path(config).read_text())
    parent = json.loads((root / "run_identity.json").read_text())
    run = json.loads((out / "run_identity.json").read_text())
    status = json.loads((out / "status.json").read_text())
    meta = json.loads((root / "restricted/embeddings.json").read_text())
    cache = root / "restricted/embeddings.npz"
    if (
        status["status"] != "complete"
        or status["run_id"] != run["run_id"]
        or run["parent_run_id"] != parent["run_id"]
        or parent["config"] != cfg
        or run["code_sha256"] != digest(Path("tools/run_bachmai_history_no_gap.py"))
        or run["dataset_manifest_sha256"]
        != digest(Path(cfg["dataset"]) / "dataset_manifest.json")
        or meta["run_id"] != parent["run_id"]
        or meta["sha256"] != digest(cache)
    ):
        raise ValueError("Run identity, input, or completion mismatch")
    texts, seq, gaps, y, groups, ids = load_data(cfg["dataset"])
    vectors = np.load(cache)["vectors"]
    if len(texts) != len(vectors):
        raise ValueError("Embedding coverage mismatch")
    x, _, lens = arrays(seq, gaps, vectors)
    assignment = pd.read_csv(root / "restricted/fold_assignments.csv").set_index(
        "sample_id"
    )
    folds = assignment.loc[ids, "fold"].to_numpy()
    if assignment.groupby("patient_id").fold.nunique().max() != 1 or not np.array_equal(
        assignment.loc[ids, "patient_id"], groups
    ):
        raise ValueError("Patient isolation failed")
    oof = pd.read_csv(out / "restricted/oof_predictions.csv")
    summary = pd.read_csv(out / "model_summary.csv").set_index("model")
    models = ("no_index_gap_last_lr", "no_index_gap_last_mean_lr")
    if set(oof.model) != set(models) or oof.duplicated(["model", "sample_id"]).any():
        raise ValueError("OOF model or coverage mismatch")
    hashes = {}
    with threadpool_limits(limits=cfg["threads"]):
        for name in models:
            g = oof[oof.model == name].set_index("sample_id").loc[ids]
            if (
                not np.array_equal(g.label, y)
                or not np.array_equal(g.patient_id, groups)
                or not np.array_equal(g.fold, folds + 1)
                or not np.array_equal(g.history_length, lens)
            ):
                raise ValueError("OOF data mismatch")
            m = metrics(y, g.score.to_numpy(), g.prediction.to_numpy())
            if not all(
                np.isclose(m[k], summary.loc[name, k])
                for k in ("auroc", "average_precision", "f1", "recall", "specificity")
            ):
                raise ValueError("Summary metrics mismatch")
            a = features(x, lens, name)
            for fold in range(cfg["outer_folds"]):
                train, test = (
                    np.flatnonzero(folds != fold),
                    np.flatnonzero(folds == fold),
                )
                checked_splits(
                    y[train],
                    groups[train],
                    cfg["inner_folds"],
                    cfg["seed"] + fold + 100,
                )
                p = out / "restricted" / f"{name}_fold{fold}.joblib"
                obj = joblib.load(p)
                trials = obj["trials"]
                best = max(t["inner_average_precision"] for t in trials)
                if (
                    obj["run_id"] != run["run_id"]
                    or obj["test_ids"] != ids[test].tolist()
                    or not np.allclose(obj["scaler"].mean_, a[train].mean(axis=0))
                    or not any(
                        t["C"] == obj["selected_C"]
                        and np.isclose(t["inner_average_precision"], best)
                        and np.isclose(
                            t["inner_average_precision"],
                            np.mean(t["fold_average_precision"]),
                        )
                        for t in trials
                    )
                ):
                    raise ValueError(
                        "Checkpoint, train-only scaling, or tuning mismatch"
                    )
                scores = obj["estimator"].predict_proba(
                    obj["scaler"].transform(a[test])
                )[:, 1]
                if (
                    not np.allclose(scores, obj["score"], rtol=1e-7, atol=1e-8)
                    or not np.allclose(scores, g.iloc[test].score, rtol=1e-7, atol=1e-8)
                    or not np.array_equal(scores >= 0.5, g.iloc[test].prediction)
                ):
                    raise ValueError("Prediction replay mismatch")
                hashes[p.name] = digest(p)
    save_json(
        out / "validation.json",
        {
            "status": "passed",
            "run_id": run["run_id"],
            "checkpoints_replayed": len(hashes),
            "patients": len(set(groups)),
            "samples": len(y),
            "index_time_and_gap_in_predictors": False,
            "checkpoint_hashes": hashes,
        },
    )
    print("No-index-gap audit passed:", len(hashes), "checkpoints", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_history_prediction_v1")
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    a = p.parse_args()
    audit(a.output, a.config)
