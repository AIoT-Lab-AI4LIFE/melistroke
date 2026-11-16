#!/usr/bin/env python3
"""Independently check source-holdout groups, saved predictions and metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from run_bachmai_diagnosis import (
    checked_splits,
    load_data,
    metrics,
    model_spec,
    patient_bootstrap,
    save_json,
)
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.bachmai_recurrence.io import digest, read_jsonl


def audit(root, config):
    root = Path(root)
    cfg = yaml.safe_load(Path(config).read_text())
    out = root / "source_shift"
    identity = json.loads((out / "run_identity.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    if summary["status"] != "complete" or identity[
        "source_shift_code_sha256"
    ] != digest(Path("tools/run_bachmai_source_shift.py")):
        raise ValueError("Source shift is incomplete or code fingerprint changed")
    x, y, groups, ids = load_data(cfg["dataset"])
    source = {
        r["encounter_id"]: r["batches"]
        for r in read_jsonl(
            Path(cfg["dataset"]) / "audit/restricted/source_metadata.jsonl"
        )
    }
    samples = list(
        read_jsonl(
            Path(cfg["dataset"]) / "tasks/current_encounter_diagnosis/samples.jsonl"
        )
    )
    mapping = {r["sample_id"]: source[r["target_encounter_id"]] for r in samples}
    batches = np.array([mapping[i] for i in ids])
    results = pd.read_csv(out / "metrics.csv")
    ci = []
    hashes = {}
    with threadpool_limits(limits=cfg["threads"]):
        for source_batch, target_batch in [("BN2", "BN3"), ("BN3", "BN2")]:
            test = np.flatnonzero(batches == target_batch)
            target_groups = set(groups[test])
            train = np.array(
                [
                    i
                    for i in np.flatnonzero(batches == source_batch)
                    if groups[i] not in target_groups
                ],
                dtype=int,
            )
            if set(groups[train]) & target_groups:
                raise ValueError("Patient overlap")
            checked_splits(
                y[train], groups[train], cfg["inner_folds"], cfg["seed"] + 400
            )
            for name in ("word_tfidf_lr", "word_char_svm"):
                file = (
                    out
                    / "restricted"
                    / f"{source_batch}_to_{target_batch}_{name}.joblib"
                )
                obj = joblib.load(file)
                if (
                    obj["run_id"] != identity["run_id"]
                    or obj["test_ids"] != ids[test].tolist()
                ):
                    raise ValueError("Holdout checkpoint identity mismatch")
                est = obj["estimator"]
                score = (
                    est.decision_function(x.iloc[test])
                    if hasattr(est, "decision_function")
                    else est.predict_proba(x.iloc[test])[:, 1]
                )
                if not np.allclose(score, obj["score"]) or not np.array_equal(
                    est.predict(x.iloc[test]), obj["prediction"]
                ):
                    raise ValueError("Saved predictions cannot be reproduced")
                _, grid = model_spec(name, cfg)
                if obj["best_params"] not in list(ParameterGrid(grid)):
                    raise ValueError("Hyperparameters outside configured grid")
                row = results[
                    (results.train_batch == source_batch)
                    & (results.test_batch == target_batch)
                    & (results.model == name)
                ]
                if (
                    len(row) != 1
                    or int(row.iloc[0].train_samples) != len(train)
                    or int(row.iloc[0]["n"]) != len(test)
                ):
                    raise ValueError("Train/test size mismatch")
                m = metrics(y[test], score, obj["prediction"])
                if not all(
                    np.isclose(float(row.iloc[0][k]), m[k])
                    for k in (
                        "auroc",
                        "average_precision",
                        "f1",
                        "recall",
                        "specificity",
                    )
                ):
                    raise ValueError("Metrics do not match predictions")
                c = patient_bootstrap(
                    y[test],
                    score,
                    groups[test],
                    cfg["bootstrap_iterations"],
                    cfg["seed"],
                )
                ci.append(
                    {
                        "train_batch": source_batch,
                        "test_batch": target_batch,
                        "model": name,
                        **c,
                    }
                )
                hashes[file.name] = digest(file)
    pd.DataFrame(ci).to_csv(out / "uncertainty.csv", index=False)
    save_json(
        out / "validation.json",
        {
            "status": "passed",
            "directions": 2,
            "models": 2,
            "patient_disjoint": True,
            "inner_patient_disjoint": True,
            "saved_predictions_reproduced": True,
            "metrics_recomputed": True,
            "hyperparameters_in_grid": True,
            "checkpoint_sha256": hashes,
        },
    )
    print("Source holdout validation passed:", len(hashes), "checkpoints")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_current_diagnosis_v3")
    p.add_argument("--config", default="configs/bachmai_current_diagnosis.yaml")
    a = p.parse_args()
    audit(a.output, a.config)
