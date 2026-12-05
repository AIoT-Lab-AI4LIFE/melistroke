"""Isolated benchmark orchestration with fold-local transforms and checkpoints."""

from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.bachmai_internal.data import build_note_cache, save_json, source_data
from src.bachmai_internal.training import calibrate, fit, prepare
from src.bachmai_recurrence.io import digest
from tools.run_bachmai_diagnosis import checked_splits

GLOBAL = {}


def signature(f):
    return {
        "train_samples": f.train_samples.tolist(),
        "train_patients": f.train_patients,
        "train_visits": f.train_visits,
        "codes": f.codes,
        "numeric": f.numeric,
        "mean": f.mean.tolist(),
        "std": f.std.tolist(),
        "feature_names": f.feature_names,
    }


def atomic_joblib(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    joblib.dump(value, tmp, compress=3)
    os.replace(tmp, path)


def initialize(packet, cfg, identity, out):
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available() and cfg["device"] == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"])
    GLOBAL.update(joblib.load(packet))
    GLOBAL.update(cfg=cfg, run_id=identity, out=Path(out))


def run_job(job):
    cfg = GLOBAL["cfg"]
    data = GLOBAL["data"]
    cache = GLOBAL["cache"]
    meta = GLOBAL["meta"]
    key = GLOBAL["run_id"]
    root = GLOBAL["out"]
    name, mode, fold = job
    stem = f"{mode}__{name}__fold{fold}"
    directory = root / "restricted/stages" / stem
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = root / "restricted/jobs" / f"{stem}.joblib"
    if target.exists():
        obj = joblib.load(target)
        if obj["run_id"] != key:
            raise ValueError("Incompatible finished checkpoint")
        return {"model": name, "mode": mode, "fold": fold, "reused": True}
    splits = GLOBAL["outer"]
    train, test = splits[fold]
    y = data["y"]
    groups = data["groups"]
    inner = checked_splits(
        y[train], groups[train], cfg["inner_folds"], cfg["seed"] + fold + 100
    )
    parameters = (
        [{"C": c} for c in cfg["lr_C"]]
        if name.endswith("_lr")
        else [{"hidden": h} for h in cfg["hidden_sizes"]]
    )
    if cfg.get("smoke"):
        parameters = parameters[:1]
    trials = []
    inner_features = {}
    with threadpool_limits(limits=cfg["threads"]):
        for pi, param in enumerate(parameters):
            scores = np.full(len(train), np.nan)
            epochs = []
            aps = []
            for k, (tr, va) in enumerate(inner):
                path = directory / f"candidate{pi}_inner{k}.joblib"
                tr0, va0 = train[tr], train[va]
                if path.exists():
                    result = joblib.load(path)
                    if (
                        result["run_id"] != key
                        or result["train_ids"] != data["sample_ids"][tr0].tolist()
                        or result["test_ids"] != data["sample_ids"][va0].tolist()
                    ):
                        raise ValueError("Inner checkpoint identity mismatch")
                else:
                    if k not in inner_features:
                        inner_features[k] = prepare(data, cache, meta, tr0, cfg, name)
                    f = inner_features[k]
                    result = fit(
                        f,
                        name,
                        mode,
                        tr0,
                        va0,
                        param,
                        cfg,
                        cfg["seed"] + 100 * fold + k,
                        tune=True,
                    )
                    result.update(
                        run_id=key,
                        train_ids=data["sample_ids"][tr0].tolist(),
                        test_ids=data["sample_ids"][va0].tolist(),
                        preprocessor=signature(f),
                        param=param,
                    )
                    atomic_joblib(path, result)
                scores[va] = result["logit"]
                epochs.append(result["epoch"])
                aps.append(float(average_precision_score(y[va0], result["logit"])))
            if not np.isfinite(scores).all():
                raise ValueError("Missing inner OOF scores")
            trials.append(
                {
                    "param": param,
                    "inner_average_precision": float(np.mean(aps)),
                    "inner_fold_ap": aps,
                    "epochs": epochs,
                    "inner_logits": scores,
                }
            )
        selected = max(trials, key=lambda z: z["inner_average_precision"])
        param = {
            **selected["param"],
            "epochs": max(1, int(np.median(selected["epochs"]))),
        }
        calibration = calibrate(selected["inner_logits"], y[train])
        inner_features.clear()
        f = prepare(data, cache, meta, train, cfg, name)
        final = []
        seeds = cfg["seeds"] if not name.endswith("_lr") else cfg["seeds"][:1]
        for seed in seeds:
            path = directory / f"final_seed{seed}.joblib"
            if path.exists():
                result = joblib.load(path)
                if (
                    result["run_id"] != key
                    or result["test_ids"] != data["sample_ids"][test].tolist()
                    or result["param"] != param
                ):
                    raise ValueError("Final checkpoint identity mismatch")
            else:
                result = fit(f, name, mode, train, test, param, cfg, seed + fold * 100)
                result.update(
                    run_id=key,
                    train_ids=data["sample_ids"][train].tolist(),
                    test_ids=data["sample_ids"][test].tolist(),
                    param=param,
                    preprocessor=signature(f),
                )
                atomic_joblib(path, result)
            result["seed"] = seed
            final.append(result)
        obj = {
            "run_id": key,
            "model": name,
            "mode": mode,
            "fold": fold,
            "train": train,
            "test": test,
            "selected_param": param,
            "trials": trials,
            "calibration": calibration,
            "final": final,
            "preprocessor": signature(f),
        }
        atomic_joblib(target, obj)
        raw = np.mean([r["logit"] for r in final], 0)
        return {
            "model": name,
            "mode": mode,
            "fold": fold,
            "ap": round(float(average_precision_score(y[test], raw)), 4),
            "epochs": param["epochs"],
            "parameters": final[0]["parameters"],
        }


def run(cfg, out, models=None, smoke=False, prepare_only=False):
    out = Path(out)
    (out / "restricted/jobs").mkdir(parents=True, exist_ok=True, mode=0o700)
    (out / "restricted").chmod(0o700)
    if smoke:
        cfg = {
            **cfg,
            "smoke": True,
            "outer_folds": 2,
            "inner_folds": 2,
            "epochs": 2,
            "ethos_pretrain_epochs": 1,
            "seeds": cfg["seeds"][:1],
        }
    sources = [
        *Path("src/bachmai_internal").glob("*.py"),
        *Path("src/baselines").glob("*.py"),
        *Path("src/haced").glob("*.py"),
        Path("src/bachmai_recurrence/io.py"),
        Path("tools/run_bachmai_diagnosis.py"),
        Path("tools/run_bachmai_internal.py"),
    ]
    sources = [p for p in sources if p.name not in {"report.py", "audit.py"}]
    identity = {
        "config": cfg,
        "sources": {str(p): digest(p) for p in sources},
        "dataset_manifest": digest(Path(cfg["dataset"]) / "dataset_manifest.json"),
        "python": sys.version,
        "packages": {
            p: importlib.metadata.version(p)
            for p in ["torch", "numpy", "scikit-learn", "transformers"]
        },
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    p = out / "run_identity.json"
    if p.exists() and json.loads(p.read_text())["run_id"] != key:
        raise ValueError(
            "Existing output belongs to another experiment; use a new output directory"
        )
    save_json(p, {"run_id": key, **identity})
    save_json(out / "status.json", {"run_id": key, "status": "preparing"})
    data = source_data(cfg["dataset"])
    # Cache always covers complete source history; smoke only filters samples.
    cache, meta = build_note_cache(data, cfg, cfg["cache"])
    if smoke:
        rng = np.random.default_rng(cfg["seed"])
        selected = rng.choice(
            np.unique(data["groups"]),
            size=min(250, len(set(data["groups"]))),
            replace=False,
        )
        keep = np.flatnonzero(np.isin(data["groups"], selected))
        for k in ["sequences", "times", "samples", "innovation_masks"]:
            data[k] = [data[k][i] for i in keep]
        for k in ["y", "groups", "sample_ids"]:
            data[k] = data[k][keep]
    outer = checked_splits(data["y"], data["groups"], cfg["outer_folds"], cfg["seed"])
    if not smoke:
        # Retain exactly the patient folds from the previous task-2 benchmark.
        prior = pd.read_csv(
            Path(cfg["previous_run"]) / "restricted/fold_assignments.csv"
        ).set_index("sample_id")
        for fold, (_, test) in enumerate(outer):
            if not (
                prior.loc[data["sample_ids"][test], "fold"].to_numpy() == fold
            ).all():
                raise ValueError("Patient folds differ from existing benchmark")
    pd.DataFrame(
        {
            "sample_id": data["sample_ids"],
            "patient_id": data["groups"],
            "label": data["y"],
            "fold": np.array(
                [
                    next(i for i, (_, test) in enumerate(outer) if j in test)
                    for j in range(len(data["y"]))
                ]
            ),
        }
    ).to_csv(out / "restricted/fold_assignments.csv", index=False)
    packet = out / "restricted/worker_inputs.joblib"
    atomic_joblib(packet, {"data": data, "cache": cache, "meta": meta, "outer": outer})
    save_json(
        out / "input_summary.json",
        {
            "samples": len(data["y"]),
            "patients": len(set(data["groups"])),
            "positive": int(data["y"].sum()),
            "negative": int((1 - data["y"]).sum()),
            "unique_input_visits": len({e for s in data["sequences"] for e in s}),
            "note_cache_key": meta["key"],
            "note_segments": meta["segments"],
            "truncated_visits": 0,
            "current_visit_time_in_inputs": False,
            "clinical_validation": "pending",
        },
    )
    if prepare_only:
        save_json(out / "status.json", {"run_id": key, "status": "prepared"})
        return
    jobs = []
    for mode in cfg["modalities"]:
        for name in cfg["models"] + (cfg["ablations"] if mode == "multimodal" else []):
            if models and name not in models:
                continue
            jobs.extend((name, mode, fold) for fold in range(cfg["outer_folds"]))
    done = 0
    failures = []
    save_json(
        out / "status.json",
        {
            "run_id": key,
            "status": "running",
            "jobs_completed": 0,
            "jobs_total": len(jobs),
        },
    )
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=cfg["workers"],
        mp_context=ctx,
        initializer=initialize,
        initargs=(packet, cfg, key, out),
    ) as executor:
        futures = {executor.submit(run_job, j): j for j in jobs}
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                done += 1
                print("Completed", done, "/", len(jobs), json.dumps(result), flush=True)
            except Exception as e:  # noqa: BLE001 -- persist every worker failure for resumable runs
                import traceback

                failures.append({"job": list(job), "error": repr(e)})
                traceback.print_exc()
                print("FAILED", job, repr(e), flush=True)
            save_json(
                out / "status.json",
                {
                    "run_id": key,
                    "status": "running",
                    "jobs_completed": done,
                    "jobs_total": len(jobs),
                    "failures": failures,
                },
            )
    save_json(
        out / "status.json",
        {
            "run_id": key,
            "status": "failed" if failures else "complete",
            "jobs_completed": done,
            "jobs_total": len(jobs),
            "failures": failures,
            "filtered_models": models,
        },
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} experiment jobs failed; compatible stage checkpoints are resumable"
        )
    print("All requested experiments completed:", out, flush=True)
