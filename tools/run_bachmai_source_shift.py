#!/usr/bin/env python3
"""Exploratory BN2-only/BN3-only holdout with strict patient exclusion."""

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
from run_bachmai_diagnosis import (
    checked_splits,
    load_data,
    metrics,
    model_spec,
    save_json,
)
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

from src.bachmai_recurrence.io import digest, read_jsonl


def run(root, config):
    root = Path(root)
    cfg = yaml.safe_load(Path(config).read_text())
    out = root / "source_shift"
    restricted = out / "restricted"
    restricted.mkdir(parents=True, exist_ok=True, mode=0o700)
    restricted.chmod(0o700)
    main = json.loads((root / "run_identity.json").read_text())
    if main["config"] != cfg or main["code_sha256"] != digest(
        Path("tools/run_bachmai_diagnosis.py")
    ):
        raise ValueError("Configuration or runner differs from the parent experiment")
    identity = {
        "parent_run_id": main["run_id"],
        "source_shift_code_sha256": digest(Path(__file__)),
        "runner_code_sha256": digest(Path("tools/run_bachmai_diagnosis.py")),
        "dataset_manifest_sha256": digest(
            Path(cfg["dataset"]) / "dataset_manifest.json"
        ),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    id_path = out / "run_identity.json"
    if id_path.exists() and json.loads(id_path.read_text())["run_id"] != key:
        raise ValueError("Existing source-shift run has a different identity")
    save_json(id_path, {"run_id": key, **identity})
    x, y, groups, ids = load_data(cfg["dataset"])
    batchmap = {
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
    by_id = {r["sample_id"]: batchmap[r["target_encounter_id"]] for r in samples}
    batches = np.array([by_id[s] for s in ids])
    rows = []
    with threadpool_limits(limits=cfg["threads"]):
        for source, target in [("BN2", "BN3"), ("BN3", "BN2")]:
            test = np.flatnonzero(batches == target)
            target_patients = set(groups[test])
            initial = np.flatnonzero(batches == source)
            train = np.array(
                [i for i in initial if groups[i] not in target_patients], dtype=int
            )
            if set(groups[train]) & target_patients:
                raise ValueError("Source-shift patient overlap")
            split = checked_splits(
                y[train], groups[train], cfg["inner_folds"], cfg["seed"] + 400
            )
            print(
                "Source shift",
                source,
                "to",
                target,
                "train",
                len(train),
                "test",
                len(test),
                "excluded training visits",
                len(initial) - len(train),
                flush=True,
            )
            for name in ("word_tfidf_lr", "word_char_svm"):
                file = restricted / f"{source}_to_{target}_{name}.joblib"
                if file.exists():
                    obj = joblib.load(file)
                    if obj["run_id"] != key or obj["test_ids"] != ids[test].tolist():
                        raise ValueError("Incompatible source-shift checkpoint")
                else:
                    start = time.monotonic()
                    pipe, grid = model_spec(name, cfg)
                    search = GridSearchCV(
                        pipe,
                        grid,
                        cv=split,
                        scoring=cfg["selection_metric"],
                        refit=True,
                        n_jobs=1,
                        error_score="raise",
                    )
                    search.fit(x.iloc[train], y[train])
                    est = search.best_estimator_
                    xx = x.iloc[test]
                    score = (
                        est.decision_function(xx)
                        if hasattr(est, "decision_function")
                        else est.predict_proba(xx)[:, 1]
                    )
                    obj = {
                        "run_id": key,
                        "test_ids": ids[test].tolist(),
                        "score": score,
                        "prediction": est.predict(xx),
                        "best_params": search.best_params_,
                        "inner_average_precision": float(search.best_score_),
                        "estimator": est,
                        "seconds": time.monotonic() - start,
                    }
                    tmp = file.with_suffix(".tmp")
                    joblib.dump(obj, tmp, compress=3)
                    os.replace(tmp, file)
                m = metrics(y[test], obj["score"], obj["prediction"])
                rows.append(
                    {
                        "train_batch": source,
                        "test_batch": target,
                        "model": name,
                        "train_samples": len(train),
                        "train_patients": len(set(groups[train])),
                        "train_positive": int(y[train].sum()),
                        "train_negative": int(len(train) - y[train].sum()),
                        "excluded_train_patient_overlap": len(initial) - len(train),
                        **m,
                        "test_patients": len(set(groups[test])),
                        "best_params": json.dumps(obj["best_params"], sort_keys=True),
                        "inner_average_precision": obj["inner_average_precision"],
                    }
                )
                print(
                    "Completed source shift",
                    source,
                    "to",
                    target,
                    name,
                    "AUROC",
                    round(m["auroc"], 4),
                    "AP",
                    round(m["average_precision"], 4),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    save_json(
        out / "summary.json",
        {
            "run_id": key,
            "status": "complete",
            "analysis": "Exploratory internal source-delivery holdout; exact single-batch records only; patients in target excluded from training; not an external validation. Small negative/positive groups are unstable.",
            "rows": rows,
        },
    )
    print("Source shift complete:", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_current_diagnosis_v3")
    p.add_argument("--config", default="configs/bachmai_current_diagnosis.yaml")
    a = p.parse_args()
    run(a.output, a.config)
