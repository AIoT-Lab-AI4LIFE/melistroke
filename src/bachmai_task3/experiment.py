"""Patient-grouped nested cross-validation with independent, resumable fold jobs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import multiprocessing as mp
import time
import traceback
from concurrent import futures
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from src.bachmai_internal.data import FoldFeatures, build_note_cache, save_json
from src.bachmai_internal.experiment import atomic_joblib, signature
from src.bachmai_internal.native import prepare_native
from src.bachmai_recurrence.io import digest, disjoint_output
from src.haced.calibration import apply_platt, fit_positive_platt

from .experiment_data import index_only, load_release, split_rows
from .experiment_training import (
    BASELINES,
    HACED,
    NATIVE,
    SIMPLE,
    fit_neural,
    fit_simple,
    grid,
    macro_ap,
)
from .ranking import candidate_pools

STATE = {}
MODELS = SIMPLE | BASELINES | HACED | {"haced_internal"}
INDEX_ONLY = {"index_lr", "haced_index_only"}


def init_worker(packet, cfg, out, run_id):
    threadpool_limits(cfg["threads"])
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    if cfg["device"] == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    STATE.update(joblib.load(packet, mmap_mode="r"))
    STATE.update(cfg=cfg, out=Path(out), run_id=run_id)


def threshold_and_calibration(raw, y, mask):
    fits = []
    for i in range(y.shape[1]):
        labels = y[mask[:, i], i]
        scores = raw[mask[:, i], i].astype(float)
        fit = fit_positive_platt(scores, labels)
        probs = apply_platt(scores, fit)
        precision, recall, thresholds = precision_recall_curve(labels, probs)
        f1 = (
            2
            * precision[:-1]
            * recall[:-1]
            / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        )
        # On equal F1 prefer a stricter threshold.
        fit["f1_threshold"] = float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])
        # Strict comparison handles ties at the validation negative quantile.
        fit["fpr10_logit_threshold"] = float(
            np.quantile(scores[labels == 0], 0.9, method="higher")
        )
        fits.append(fit)
    return fits


def score_with_fit(logits, calibration):
    calibrated = np.column_stack(
        [apply_platt(logits[:, i], p) for i, p in enumerate(calibration)]
    )
    f1_class = calibrated >= [p["f1_threshold"] for p in calibration]
    fpr_class = logits > [p["fpr10_logit_threshold"] for p in calibration]
    return calibrated, f1_class, fpr_class


def job_name(name, fold):
    return f"{name}__fold{fold + 1:02}"


def job_path(out, name, fold):
    return out / "restricted" / "jobs" / f"{job_name(name, fold)}.joblib"


def run_job(job):
    name, fold = job
    cfg, out, run_id = (STATE[k] for k in ("cfg", "out", "run_id"))
    target = job_path(out, name, fold)
    if target.exists():
        previous = joblib.load(target)
        if previous["run_id"] != run_id or previous["job"] != job:
            raise ValueError("Incompatible fold checkpoint")
        return {"model": name, "fold": fold + 1, "reused": True}
    start = time.monotonic()
    original = STATE["data"]
    data = index_only(original) if name in INDEX_ONLY else original
    y, mask, groups = (data[k] for k in ("y", "mask", "groups"))
    train_all, test = STATE["outer"][fold]
    train = train_all[mask[train_all].any(1)]
    inner = STATE["inner"][fold]
    seed = cfg["seed"] + 1000 * (fold + 1)
    choice = grid(name, cfg)
    if cfg["smoke"]:
        choice = choice[:1]
    inner_logits = [np.full(y.shape, np.nan, dtype=np.float64) for _ in choice]
    tuning = [[] for _ in choice]

    def prepare(train_part):
        features = FoldFeatures(data, STATE["cache"], STATE["meta"], train_part, cfg)
        if name in NATIVE:
            prepare_native(features, name)
        pools = (
            candidate_pools(data, features, train_part, cfg, seed)
            if name == "haced"
            else {}
        )
        return features, pools

    for inner_fold, (a, b) in enumerate(inner, 1):
        check_partitions(a, b, test, groups)
        f, pool = prepare(a)
        for c, param in enumerate(choice):
            if name in SIMPLE:
                result = fit_simple(name, f, data, a, b, param, cfg, seed + inner_fold)
            else:
                result = fit_neural(
                    name, f, data, a, b, param, cfg, seed + inner_fold, pool
                )
            logits = result["logits"]
            inner_logits[c][b] = logits
            tuning[c].append(
                {
                    "inner_fold": inner_fold,
                    "validation_macro_ap": macro_ap(y[b], mask[b], logits),
                    "epoch": result["epoch"],
                    "training_trace": result["trace"],
                }
            )

    scores = [
        np.mean([entry["validation_macro_ap"] for entry in trial]) for trial in tuning
    ]
    selected = int(np.argmax(scores))
    calibration = threshold_and_calibration(
        inner_logits[selected][train], y[train], mask[train]
    )
    epochs = sorted(x["epoch"] for x in tuning[selected])[len(inner) // 2]
    f, pool = prepare(train)
    if name in SIMPLE:
        result = fit_simple(name, f, data, train, test, choice[selected], cfg, seed)
    else:
        result = fit_neural(
            name, f, data, train, test, choice[selected], cfg, seed, pool, epochs
        )
    calibrated, f1_class, fpr_class = score_with_fit(result["logits"], calibration)
    atomic_joblib(
        target,
        {
            "run_id": run_id,
            "job": job,
            "train": train,
            "test": test,
            "inner": inner,
            "inner_oof_logits": inner_logits[selected][train],
            "tuning": [
                {"parameter": param, "mean_macro_ap": float(score), "folds": detail}
                for param, score, detail in zip(choice, scores, tuning, strict=True)
            ],
            "selected": selected,
            "param": choice[selected],
            "calibration": calibration,
            "preprocessing": signature(f),
            "training_trace": result["trace"],
            "epoch": result["epoch"],
            "trainable_parameters": result["parameters"],
            "logits": result["logits"],
            "probability": calibrated,
            "pred_f1": f1_class,
            "pred_fpr10": fpr_class,
            "state": result["state"],
            "seconds": time.monotonic() - start,
        },
    )
    return {
        "model": name,
        "fold": fold + 1,
        "selected": choice[selected],
        "epochs": epochs,
        "seconds": round(time.monotonic() - start, 1),
    }


def check_partitions(train, val, test, groups):
    train_g, val_g, test_g = (set(groups[r]) for r in (train, val, test))
    if train_g & val_g or train_g & test_g or val_g & test_g:
        raise ValueError("Patient leakage between training, tuning and testing")


def validate_config(cfg):
    models = cfg["models"]
    if len(set(models)) != len(models) or not models or set(models) - MODELS:
        raise ValueError("Invalid or duplicate model names")
    if (
        cfg["outer_folds"] != 5
        or cfg["inner_folds"] < 2
        or cfg["batch_size"] < 2
        or cfg["epochs"] < 1
        or cfg["bootstrap_iterations"] < 1
    ):
        raise ValueError(
            "Expected five outer folds, nested tuning and valid batch size"
        )
    if cfg["device"] not in {"cuda", "cpu"} or (
        cfg["device"] == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("The configured training device is unavailable")
    if not cfg["hidden_sizes"] or any(w < 8 or w % 2 for w in cfg["hidden_sizes"]):
        raise ValueError("Neural widths must be even and >= 8")
    if not 0 <= cfg["rank_mining_quantile"] < 1:
        raise ValueError("Invalid rank mining quantile")


def config_identity(cfg, data, meta):
    code_dirs = [
        Path(__file__).parent.parent / d
        for d in ("bachmai_task3", "bachmai_internal", "haced", "baselines")
    ]
    hashes = {
        f"{d.name}/{p.name}": digest(p)
        for d in code_dirs
        for p in sorted(d.glob("*.py"))
    }
    identity = {
        "config": {
            k: v
            for k, v in cfg.items()
            if k not in {"workers", "output", "cache", "gpu_memory_fraction"}
        },
        "dataset_sha256": data["manifest_sha256"],
        "note_cache_sha256": meta["sha256"],
        "note_cache_key": meta["key"],
        "code_sha256": hashes,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {"run_id": key, **identity}


def setup(cfg):
    validate_config(cfg)
    torch.set_num_threads(cfg["threads"])
    data = load_release(cfg)
    if not cfg["smoke"]:
        y, m = data["y"], data["mask"]
        counts = np.minimum((y * m).sum(0), ((1 - y) * m).sum(0))
        if min(counts) < cfg["min_patients_per_class"]:
            raise ValueError(
                "Selected cohort/profile does not meet the registered class support screen"
            )
    if cfg["device"] == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            max(0.08, cfg["gpu_memory_fraction"])
        )
    cache, meta = build_note_cache(data, cfg, cfg["cache"])
    return data, cache, meta


def run(cfg, *, models=None, smoke=False):
    cfg = {**cfg, "smoke": smoke}
    if smoke:
        cfg.update(epochs=1, ethos_pretrain_epochs=1, tree_estimators=10)
    out = Path(cfg["output"])
    disjoint_output(out, cfg["dataset"], cfg["cache"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(cfg, out, models)


def run_locked(cfg, out, models):
    data, cache, meta = setup(cfg)
    manifest = config_identity(cfg, data, meta)
    run_id = manifest["run_id"]
    path = out / "run_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Run identity changed. Use a fresh output path.")
    save_json(path, manifest)
    y, m, groups = (data[k] for k in ("y", "mask", "groups"))
    outer = split_rows(y, m, groups, cfg["outer_folds"], cfg["seed"])
    inner = []
    for fold, (train, _) in enumerate(outer):
        a = train[m[train].any(1)]
        parts = split_rows(
            y[a], m[a], groups[a], cfg["inner_folds"], cfg["seed"] + 100 + fold
        )
        inner.append([(a[t], a[v]) for t, v in parts])
    restricted = out / "restricted"
    restricted.mkdir(exist_ok=True, mode=0o700)
    packet = restricted / "worker_inputs.joblib"
    if not packet.exists():
        temp = packet.with_suffix(".tmp")
        joblib.dump(
            {
                "data": data,
                "cache": cache,
                "meta": meta,
                "outer": outer,
                "inner": inner,
            },
            temp,
        )
        temp.replace(packet)
    selected = models or cfg["models"]
    if set(selected) - set(cfg["models"]) or len(set(selected)) != len(selected):
        raise ValueError("Requested methods must be unique members of the config")
    jobs = [(name, fold) for fold in range(len(outer)) for name in selected]
    errors = []
    done = 0

    def status(state):
        save_json(
            out / "status.json",
            {
                "run_id": run_id,
                "status": state,
                "jobs_completed": done,
                "jobs_requested": len(jobs),
                "failures": errors,
            },
        )

    status("running")
    print(
        f"Starting {len(jobs)} fold jobs with {cfg['workers']} workers, {len(data['groups'])} patients",
        flush=True,
    )
    with futures.ProcessPoolExecutor(
        max_workers=cfg["workers"],
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=(packet, cfg, out, run_id),
    ) as pool:
        submitted = {pool.submit(run_job, job): job for job in jobs}
        for future in futures.as_completed(submitted):
            try:
                result = future.result()
                done += 1
                print(f"[{done}/{len(jobs)}] {result}", flush=True)
            except Exception as error:  # noqa: BLE001 - log every independent fold failure
                errors.append({"job": list(submitted[future]), "error": repr(error)})
                traceback.print_exc()
            status("running")
    status("failed" if errors else "complete")
    if errors:
        raise RuntimeError(f"{len(errors)} fold jobs failed")
