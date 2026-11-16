#!/usr/bin/env python3
"""Patient-grouped nested-CV benchmarks on the vetted diagnosis input view."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.bachmai_recurrence.dataset import iter_samples
from src.bachmai_recurrence.io import digest, read_jsonl

TASK = "current_encounter_diagnosis"
RUN_STARTED = False


class ExperimentInterrupted(BaseException):
    """Escape training libraries that catch KeyboardInterrupt internally."""

    def __init__(self, signum):
        self.signum = signum


def interrupt_handler(signum, _frame):
    raise ExperimentInterrupted(signum)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    os.replace(temp, path)


def extract_input(sample):
    enc = sample["inputs"]["encounters"][0]
    notes = []
    seen = set()
    for block in ("clinical_history", "clinical_notes"):
        for rec in enc[block].get("records", []):
            text = (rec.get("text") or "").strip()
            if text and text not in seen:
                notes.append(text)
                seen.add(text)
    demo = enc["demographics"]
    age = demo.get("age_at_encounter_years")
    return {
        "text": "\n".join(notes),
        "age": float(age) if age is not None else np.nan,
        "sex": demo.get("recorded_sex") or "unknown",
    }


def load_data(dataset):
    xs = []
    ys = []
    groups = []
    ids = []
    for sample in iter_samples(dataset, TASK):
        xs.append(extract_input(sample))
        ys.append(sample["label"])
        groups.append(sample["metadata"]["cv_group_id"])
        ids.append(sample["metadata"]["sample_id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample id")
    return (
        pd.DataFrame(xs),
        np.asarray(ys, dtype=int),
        np.asarray(groups),
        np.asarray(ids),
    )


def checked_splits(y, groups, folds, seed):
    splits = list(
        StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y, groups
        )
    )
    test_count = np.zeros(len(y), dtype=int)
    for train, test in splits:
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Patient leakage across folds")
        if set(y[train]) != {0, 1} or set(y[test]) != {0, 1}:
            raise ValueError("Missing class in a split")
        test_count[test] += 1
    if not np.all(test_count == 1):
        raise ValueError("Fold assignment does not partition samples")
    return splits


def model_spec(name, cfg):
    age = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    sex = OneHotEncoder(handle_unknown="ignore")
    word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=cfg["max_word_features"],
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=cfg["max_char_features"],
        sublinear_tf=True,
        dtype=np.float32,
    )
    if name.startswith("vihealthbert_"):
        prep = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
    else:
        parts = []
        if name in ("word_tfidf_lr", "word_char_svm", "word_char_demographics_lr"):
            parts.append(("word", word, "text"))
        if name in ("word_char_svm", "word_char_demographics_lr"):
            parts.append(("char", char, "text"))
        if name in ("demographics_lr", "word_char_demographics_lr"):
            parts.extend([("age", age, ["age"]), ("sex", sex, ["sex"])])
        prep = ColumnTransformer(parts, sparse_threshold=1.0)
    if name == "word_char_svm":
        estimator = LinearSVC(
            class_weight="balanced", random_state=cfg["seed"], max_iter=10000
        )
    elif name == "vihealthbert_mlp":
        estimator = MLPClassifier(
            max_iter=cfg["mlp_max_iter"],
            early_stopping=False,
            random_state=cfg["seed"],
            batch_size=128,
            learning_rate_init=0.001,
            tol=cfg["mlp_tolerance"],
        )
    else:
        estimator = LogisticRegression(
            class_weight="balanced", max_iter=3000, random_state=cfg["seed"]
        )
    pipe = Pipeline([("features", prep), ("classifier", estimator)])
    grid = {
        "classifier__" + k: [tuple(v) if isinstance(v, list) else v for v in values]
        for k, values in cfg["models"][name].items()
    }
    return pipe, grid


def embeddings(texts, cfg, out, run_id):
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    snapshot = Path(
        snapshot_download(
            cfg["pretrained_model"],
            revision=cfg["model_revision"],
            local_files_only=True,
        )
    )
    checkpoint_hashes = {p.name: digest(p) for p in snapshot.iterdir() if p.is_file()}
    cache = out / "restricted" / "embeddings.npz"
    meta = out / "restricted" / "embeddings.json"
    if cache.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if (
            m["run_id"] != run_id
            or digest(cache) != m["sha256"]
            or m["checkpoint_hashes"] != checkpoint_hashes
        ):
            raise ValueError("Incompatible embedding cache")
        return np.load(cache)["vectors"]
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    name = cfg["pretrained_model"]
    print("Loading pretrained encoder:", name, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    parts = []
    trunc = 0
    with torch.inference_mode():
        for start in range(0, len(texts), cfg["embedding_batch_size"]):
            batch = texts[start : start + cfg["embedding_batch_size"]]
            lengths = tokenizer(
                batch, add_special_tokens=True, truncation=False, verbose=False
            )["input_ids"]
            trunc += sum(len(z) > cfg["max_length"] for z in lengths)
            tok = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=cfg["max_length"],
                return_tensors="pt",
            )
            tok = {k: v.to(device) for k, v in tok.items()}
            output = model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1)
            parts.append(
                ((output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1))
                .cpu()
                .numpy()
                .astype("float32")
            )
            if (start // cfg["embedding_batch_size"]) % 20 == 0:
                print(
                    "Embedding",
                    min(start + len(batch), len(texts)),
                    "/",
                    len(texts),
                    flush=True,
                )
    vec = np.concatenate(parts)
    tmp = cache.with_name("embeddings.tmp.npz")
    np.savez_compressed(tmp, vectors=vec)
    os.replace(tmp, cache)
    save_json(
        meta,
        {
            "run_id": run_id,
            "sha256": digest(cache),
            "model": name,
            "revision": cfg["model_revision"],
            "checkpoint_hashes": checkpoint_hashes,
            "max_length": cfg["max_length"],
            "truncated_samples": trunc,
            "samples": len(texts),
            "device": device,
            "pooling": "attention-masked mean, frozen encoder",
        },
    )
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return vec


def metrics(y, score, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "positive": int(sum(y)),
        "auroc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def patient_bootstrap(y, score, groups, iterations, seed):
    """Conditional OOF uncertainty, resampling patients with all their visits."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    by_group = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    values = []
    for _ in range(iterations):
        take = rng.integers(0, len(by_group), size=len(by_group))
        indices = np.concatenate([by_group[i] for i in take])
        if len(np.unique(y[indices])) < 2:
            continue
        values.append(
            (
                roc_auc_score(y[indices], score[indices]),
                average_precision_score(y[indices], score[indices]),
            )
        )
    if len(values) < int(iterations * 0.95):
        raise ValueError("Too few valid bootstrap replicates")
    a = np.asarray(values)
    return {
        "auroc_ci_low": float(np.quantile(a[:, 0], 0.025)),
        "auroc_ci_high": float(np.quantile(a[:, 0], 0.975)),
        "ap_ci_low": float(np.quantile(a[:, 1], 0.025)),
        "ap_ci_high": float(np.quantile(a[:, 1], 0.975)),
    }


def run(cfg, output, smoke=False):
    global RUN_STARTED
    out = Path(output)
    restricted = out / "restricted"
    restricted.mkdir(parents=True, exist_ok=True, mode=0o700)
    restricted.chmod(0o700)
    (restricted / "folds").mkdir(exist_ok=True, mode=0o700)
    manifest = Path(cfg["dataset"]) / "dataset_manifest.json"
    version = {
        "config": cfg,
        "dataset_manifest_sha256": digest(manifest),
        "code_sha256": digest(Path(__file__)),
        "smoke": smoke,
        "python": sys.version,
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "scikit-learn",
                "numpy",
                "pandas",
                "torch",
                "transformers",
                "huggingface-hub",
            )
        },
    }
    run_id = hashlib.sha256(json.dumps(version, sort_keys=True).encode()).hexdigest()
    identity = out / "run_identity.json"
    if identity.exists() and json.loads(identity.read_text())["run_id"] != run_id:
        raise ValueError(
            "Existing output belongs to a different configuration or code version"
        )
    save_json(identity, {"run_id": run_id, **version})
    RUN_STARTED = True
    save_json(
        out / "status.json",
        {
            "run_id": run_id,
            "status": "running",
            "completed_folds": 0,
            "total_folds": len(cfg["models"]) * cfg["outer_folds"],
        },
    )
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    x, y, groups, ids = load_data(cfg["dataset"])
    if smoke:
        rng = np.random.default_rng(cfg["seed"])
        group_sample = rng.choice(
            np.unique(groups), size=min(300, len(np.unique(groups))), replace=False
        )
        keep = np.isin(groups, group_sample)
        x = x.loc[keep].reset_index(drop=True)
        y = y[keep]
        groups = groups[keep]
        ids = ids[keep]
    outer = checked_splits(y, groups, cfg["outer_folds"], cfg["seed"])
    print(
        "Dataset:",
        len(y),
        "samples,",
        len(set(groups)),
        "patients;",
        int(y.sum()),
        "positive",
        flush=True,
    )
    assignments = np.empty(len(y), dtype=int)
    for f, (_, test) in enumerate(outer):
        assignments[test] = f
    pd.DataFrame({"sample_id": ids, "patient_id": groups, "fold": assignments}).to_csv(
        out / "restricted/fold_assignments.csv", index=False
    )
    vec = (
        embeddings(x["text"].tolist(), cfg, out, run_id)
        if any(k.startswith("vihealthbert_") for k in cfg["models"])
        else None
    )
    if vec is not None and (len(vec) != len(y) or not np.isfinite(vec).all()):
        raise ValueError("Invalid embeddings")
    rows = []
    oof_rows = []
    with threadpool_limits(limits=cfg["threads"]):
        for name in cfg["models"]:
            xx = (
                np.column_stack(
                    (
                        vec,
                        x["age"].to_numpy(),
                        (x["sex"] == "male").to_numpy(dtype=float),
                        (x["sex"] == "female").to_numpy(dtype=float),
                    )
                )
                if name.startswith("vihealthbert_")
                else x
            )
            score_all = np.full(len(y), np.nan)
            pred_all = np.full(len(y), -1)
            for fold, (train, test) in enumerate(outer):
                filename = out / "restricted" / "folds" / f"{name}_fold{fold}.joblib"
                if filename.exists():
                    obj = joblib.load(filename)
                    if obj["run_id"] != run_id or obj["test_ids"] != ids[test].tolist():
                        raise ValueError(
                            "Invalid checkpoint identity or held-out samples"
                        )
                    print("Reusing", name, "fold", fold + 1, flush=True)
                else:
                    start = time.monotonic()
                    inner = checked_splits(
                        y[train],
                        groups[train],
                        cfg["inner_folds"],
                        cfg["seed"] + 100 + fold,
                    )
                    pipe, grid = model_spec(name, cfg)
                    if smoke:
                        grid = {k: v[:1] for k, v in grid.items()}
                    print(
                        "Fitting",
                        name,
                        "fold",
                        fold + 1,
                        "candidates",
                        len(list(ParameterGrid(grid))),
                        flush=True,
                    )
                    search = GridSearchCV(
                        pipe,
                        grid,
                        cv=inner,
                        scoring=cfg["selection_metric"],
                        refit=True,
                        n_jobs=1,
                        error_score="raise",
                        return_train_score=False,
                    )
                    xt = xx[train] if isinstance(xx, np.ndarray) else xx.iloc[train]
                    xv = xx[test] if isinstance(xx, np.ndarray) else xx.iloc[test]
                    search.fit(xt, y[train])
                    estimator = search.best_estimator_
                    score = (
                        estimator.decision_function(xv)
                        if hasattr(estimator, "decision_function")
                        else estimator.predict_proba(xv)[:, 1]
                    )
                    pred = estimator.predict(xv)
                    obj = {
                        "run_id": run_id,
                        "test_ids": ids[test].tolist(),
                        "score": np.asarray(score),
                        "prediction": np.asarray(pred),
                        "best_params": search.best_params_,
                        "inner_average_precision": float(search.best_score_),
                        "inner_candidates": [
                            {"params": p, "mean_average_precision": float(v)}
                            for p, v in zip(
                                search.cv_results_["params"],
                                search.cv_results_["mean_test_score"],
                            )
                        ],
                        "seconds": time.monotonic() - start,
                        "estimator": estimator,
                    }
                    tmp = filename.with_suffix(".tmp")
                    joblib.dump(obj, tmp, compress=3)
                    os.replace(tmp, filename)
                score_all[test] = obj["score"]
                pred_all[test] = obj["prediction"]
                m = metrics(y[test], obj["score"], obj["prediction"])
                rows.append(
                    {
                        "model": name,
                        "fold": fold + 1,
                        **m,
                        "best_params": json.dumps(obj["best_params"], sort_keys=True),
                        "inner_average_precision": obj["inner_average_precision"],
                        "seconds": obj["seconds"],
                    }
                )
                print(
                    "Completed",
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
                        "run_id": run_id,
                        "status": "running",
                        "completed_folds": len(rows),
                        "total_folds": len(cfg["models"]) * len(outer),
                    },
                )
            if not np.isfinite(score_all).all() or np.any(pred_all < 0):
                raise ValueError("Incomplete out-of-fold predictions")
            for i in range(len(y)):
                oof_rows.append(
                    {
                        "model": name,
                        "sample_id": ids[i],
                        "patient_id": groups[i],
                        "fold": int(assignments[i] + 1),
                        "label": int(y[i]),
                        "score": float(score_all[i]),
                        "prediction": int(pred_all[i]),
                    }
                )
    folds = pd.DataFrame(rows)
    oof = pd.DataFrame(oof_rows)
    folds.to_csv(out / "fold_metrics.csv", index=False)
    oof.to_csv(out / "restricted/oof_predictions.csv", index=False)
    aggregate = []
    for name, g in oof.groupby("model", sort=False):
        m = metrics(g.label.to_numpy(), g.score.to_numpy(), g.prediction.to_numpy())
        fg = folds[folds.model == name]
        ci = patient_bootstrap(
            g.label.to_numpy(),
            g.score.to_numpy(),
            g.patient_id.to_numpy(),
            cfg["bootstrap_iterations"],
            cfg["seed"],
        )
        aggregate.append(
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
    pd.DataFrame(aggregate).to_csv(out / "model_summary.csv", index=False)
    labels = {
        r["label_id"]: r
        for r in read_jsonl(Path(cfg["dataset"]) / "encounter_labels.jsonl")
    }
    sample_labels = {
        r["sample_id"]: labels[r["label_id"]]
        for r in read_jsonl(Path(cfg["dataset"]) / "tasks" / TASK / "samples.jsonl")
    }
    by = []
    for name, g in oof.groupby("model", sort=False):
        for subtype in ("first_ever", "stable_followup", "nonstroke_encounter"):
            subset = g[
                g.sample_id.map(
                    lambda s, subtype=subtype: (
                        sample_labels[s].get("negative_subtype") == subtype
                    )
                )
            ]
            positive = g[g.label == 1]
            comparison = pd.concat([positive, subset])
            by.append(
                {
                    "model": name,
                    "negative_subtype": subtype,
                    "n": len(subset),
                    "predicted_positive": int(subset.prediction.sum()),
                    "false_positive_rate": float(subset.prediction.mean())
                    if len(subset)
                    else None,
                    "auroc_vs_positive": float(
                        roc_auc_score(comparison.label, comparison.score)
                    )
                    if len(subset)
                    else None,
                }
            )
    pd.DataFrame(by).to_csv(out / "negative_subtype_metrics.csv", index=False)
    save_json(
        out / "summary.json",
        {
            "run_id": run_id,
            "scope": "smoke" if smoke else "full",
            "samples": len(y),
            "patients": len(set(groups)),
            "outer_folds": cfg["outer_folds"],
            "inner_folds": cfg["inner_folds"],
            "models": aggregate,
            "clinical_adjudication": "pending",
            "caveat": "Automatically extracted labels; negative class largely stable follow-up/nonstroke. Missing item timestamps preclude certification of admission-time availability.",
            "selection": "Inner patient-grouped average precision; fixed classifier default decision threshold; no held-out fold used for tuning.",
        },
    )
    save_json(
        out / "status.json",
        {
            "run_id": run_id,
            "status": "complete",
            "completed_folds": len(rows),
            "total_folds": len(cfg["models"]) * len(outer),
        },
    )
    print("All experiments complete:", out, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/bachmai_current_diagnosis.yaml")
    p.add_argument("--output")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = a.output or cfg["output"]
    if a.smoke:
        if not a.output:
            p.error("--smoke requires a separate --output")
        cfg["outer_folds"] = 2
        cfg["inner_folds"] = 2
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(2, "ERROR: another experiment is using this output directory\n")
        previous_handlers = {
            s: signal.signal(s, interrupt_handler)
            for s in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            run(cfg, out, a.smoke)
        except ExperimentInterrupted as exc:
            if RUN_STARTED:
                status_path = output / "status.json"
                status = (
                    json.loads(status_path.read_text()) if status_path.exists() else {}
                )
                save_json(
                    status_path,
                    {**status, "status": "interrupted", "signal": exc.signum},
                )
            print(
                "Experiment interrupted; completed checkpoints can be resumed.",
                file=sys.stderr,
            )
            raise SystemExit(128 + exc.signum) from None
        except Exception as exc:
            if RUN_STARTED:
                status_path = output / "status.json"
                status = (
                    json.loads(status_path.read_text()) if status_path.exists() else {}
                )
                save_json(
                    status_path,
                    {**status, "status": "failed", "error_type": type(exc).__name__},
                )
            raise
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    main()
