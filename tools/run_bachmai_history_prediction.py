#!/usr/bin/env python3
"""Five-fold grouped nested CV for history-to-current recurrence, without HACED."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.bachmai_longitudinal.models import SequenceModel
from src.bachmai_recurrence.dataset import iter_samples
from src.bachmai_recurrence.io import digest, instant, read_jsonl
from tools.run_bachmai_diagnosis import (
    checked_splits,
    metrics,
    patient_bootstrap,
    save_json,
)

TASK = "history_to_current_recurrence"


def token_chunks(ids, budget):
    if budget < 1:
        raise ValueError("Invalid token budget")
    return [ids[i : i + budget] for i in range(0, len(ids), budget)] or [[]]


def visit_embeddings(texts, cfg, out, run_id):
    """Encode every token in disjoint chunks and pool per complete visit."""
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
    cache = out / "restricted/embeddings.npz"
    meta = out / "restricted/embeddings.json"
    if cache.exists() and meta.exists():
        info = json.loads(meta.read_text())
        if (
            info["run_id"] != run_id
            or info["sha256"] != digest(cache)
            or info["checkpoint_hashes"] != checkpoint_hashes
        ):
            raise ValueError("Incompatible visit embeddings")
        return np.load(cache)["vectors"]
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    budget = cfg["max_length"] - tokenizer.num_special_tokens_to_add(pair=False)
    if budget < 1:
        raise ValueError("Invalid token budget")
    chunks = []
    lengths = []
    for i, text in enumerate(texts):
        ids = tokenizer(
            text, add_special_tokens=False, truncation=False, verbose=False
        )["input_ids"]
        lengths.append(len(ids))
        for piece in token_chunks(ids, budget):
            chunks.append(
                (
                    i,
                    max(len(piece), 1),
                    tokenizer.build_inputs_with_special_tokens(piece),
                )
            )
    totals = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
    weights = np.zeros(len(texts), dtype=np.int64)
    print(
        "Embedding", len(texts), "complete visits in", len(chunks), "chunks", flush=True
    )
    with torch.inference_mode():
        for start in range(0, len(chunks), cfg["embedding_batch_size"]):
            batch = chunks[start : start + cfg["embedding_batch_size"]]
            tok = tokenizer.pad(
                {"input_ids": [c[2] for c in batch]}, padding=True, return_tensors="pt"
            )
            tok = {k: v.to(device) for k, v in tok.items()}
            hidden = model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1)
            vec = (
                ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1))
                .cpu()
                .numpy()
            )
            for (visit, weight, _), vector in zip(batch, vec, strict=True):
                totals[visit] += vector * weight
                weights[visit] += weight
            if (start // cfg["embedding_batch_size"]) % 100 == 0:
                print(
                    "Encoded",
                    min(start + len(batch), len(chunks)),
                    "/",
                    len(chunks),
                    "chunks",
                    flush=True,
                )
    if (weights == 0).any():
        raise ValueError("Missing visit embeddings")
    vectors = (totals / weights[:, None]).astype(np.float32)
    tmp = cache.with_name("embeddings.tmp.npz")
    np.savez_compressed(tmp, vectors=vectors)
    os.replace(tmp, cache)
    save_json(
        meta,
        {
            "run_id": run_id,
            "sha256": digest(cache),
            "model": cfg["pretrained_model"],
            "revision": cfg["model_revision"],
            "checkpoint_hashes": checkpoint_hashes,
            "max_length": cfg["max_length"],
            "samples": len(texts),
            "total_chunks": len(chunks),
            "token_counts": {
                "median": float(np.median(lengths)),
                "max": int(max(lengths)),
                "visits_over_one_chunk": int(sum(n > budget for n in lengths)),
            },
            "truncated_visits": 0,
            "device": device,
            "pooling": "Token-count-weighted mean of independent chunk embeddings; no truncation",
        },
    )
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return vectors


def visit_text(enc):
    """Use clinical facts from a completed prior visit, never identifiers or target."""
    demo = enc.get("demographics", {})
    parts = [
        f"Age: {demo.get('age_at_encounter_years')} Sex: {demo.get('recorded_sex')}"
    ]
    seen = set()
    for block in (
        "diagnoses",
        "clinical_history",
        "clinical_notes",
        "neurological_assessments",
        "vital_signs_and_anthropometrics",
        "medications",
        "procedures_and_interventions",
        "lifestyle_and_function",
        "imaging",
        "laboratory_results",
        "electrocardiography",
    ):
        for record in enc.get(block, {}).get("records", []):
            text = " | ".join(
                f"{k}: {record[k]}"
                for k in (
                    "name",
                    "codes",
                    "display_text",
                    "text",
                    "report_text",
                    "status",
                    "value",
                    "unit",
                )
                if record.get(k) not in (None, "", [])
            )
            if text and text not in seen:
                parts.append(f"{block}: {text}")
                seen.add(text)
    return "\n".join(parts)


def load_data(path):
    samples = list(iter_samples(path, TASK))
    raw = list(read_jsonl(Path(path) / "tasks" / TASK / "samples.jsonl"))
    visits = {
        r["encounter_id"]: r for r in read_jsonl(Path(path) / "encounters.jsonl.gz")
    }
    if len(samples) != len(raw):
        raise ValueError("Mismatch in sample count")
    unique = {}
    texts = []
    sequences = []
    gaps = []
    labels = []
    groups = []
    ids = []
    for sample, row in zip(samples, raw):
        meta = sample["metadata"]
        index = instant(row["index_time"])
        if (
            meta["sample_id"] != row["sample_id"]
            or row["target_encounter_id"] in row["input_encounter_ids"]
            or not index
        ):
            raise ValueError("Invalid target or index")
        seq = []
        last = None
        for eid, view, gap in zip(
            row["input_encounter_ids"],
            sample["inputs"]["encounters"],
            sample["inputs"]["days_before_index"],
            strict=True,
        ):
            rec = visits[eid]
            end = instant(rec["encounter"]["end_time"])
            start = instant(rec["encounter"]["start_time"])
            if (
                rec["patient_id"] != row["patient_id"]
                or not end
                or not start
                or not start <= end < index
            ):
                raise ValueError("History unavailable before target")
            if abs((index - end).total_seconds() / 86400 - gap) > 1e-8 or (
                last and start < last
            ):
                raise ValueError("Incorrect sequence times")
            last = start
            text = visit_text(view)
            key = hashlib.sha256(text.encode()).hexdigest()
            if key not in unique:
                unique[key] = len(texts)
                texts.append(text)
            seq.append(unique[key])
        if not seq or len(seq) != len(sample["inputs"]["days_before_index"]):
            raise ValueError("Missing prior visit")
        sequences.append(seq)
        gaps.append(sample["inputs"]["days_before_index"])
        labels.append(sample["label"])
        groups.append(meta["cv_group_id"])
        ids.append(meta["sample_id"])
    return texts, sequences, gaps, np.array(labels), np.array(groups), np.array(ids)


def arrays(sequences, gaps, vectors):
    maxlen = max(map(len, sequences))
    n = len(sequences)
    d = vectors.shape[1]
    x = np.zeros((n, maxlen, d), dtype=np.float32)
    t = np.zeros((n, maxlen), dtype=np.float32)
    lens = np.array([len(z) for z in sequences])
    for i, (seq, gap) in enumerate(zip(sequences, gaps, strict=True)):
        x[i, : len(seq)] = vectors[seq]
        t[i, : len(seq)] = gap
    return x, t, lens


def baseline(x, t, lens, kind):
    ix = np.arange(len(lens))
    last = x[ix, lens - 1]
    mean = np.stack([x[i, :n].mean(axis=0) for i, n in enumerate(lens)])
    time = np.stack([np.log1p(t[ix, lens - 1]), np.log1p(lens)], axis=1)
    return (
        time
        if kind == "time_only_lr"
        else np.column_stack((last, time))
        if kind == "last_visit_lr"
        else np.column_stack((last, mean, time))
    )


def fit_neural(kind, hidden, x, t, lens, y, train, test, cfg, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["threads"])
    scaler = StandardScaler().fit(np.concatenate([x[i, : lens[i]] for i in train]))
    z = np.zeros_like(x, dtype=np.float32)
    for i in np.concatenate([train, test]):
        z[i, : lens[i]] = scaler.transform(x[i, : lens[i]])
    z = np.concatenate((z, (np.log1p(t) / 6.0)[:, :, None]), axis=2).astype(np.float32)
    model = SequenceModel(kind, z.shape[2], hidden, x.shape[1])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["neural_learning_rate"], weight_decay=0.001
    )
    weights = torch.tensor(
        float((len(train) - y[train].sum()) / y[train].sum()), dtype=torch.float32
    )
    lossfn = nn.BCEWithLogitsLoss(pos_weight=weights)
    dataset = TensorDataset(
        torch.from_numpy(z[train]),
        torch.from_numpy(lens[train]),
        torch.from_numpy(t[train]),
        torch.from_numpy(y[train].astype(np.float32)),
    )
    batches = DataLoader(
        dataset,
        batch_size=cfg["neural_batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    for _ in range(cfg["neural_epochs"]):
        for xb, lb, tb, yb in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = lossfn(model(xb, lb, tb), yb)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite neural loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(test), cfg["neural_batch_size"]):
            ii = test[start : start + cfg["neural_batch_size"]]
            chunks.append(
                torch.sigmoid(
                    model(
                        torch.from_numpy(z[ii]),
                        torch.from_numpy(lens[ii]),
                        torch.from_numpy(t[ii]),
                    )
                ).numpy()
            )
    return np.concatenate(chunks), {
        "state_dict": model.state_dict(),
        "scaler": scaler,
        "kind": kind,
        "hidden": hidden,
        "input_dim": z.shape[2],
        "max_visits": x.shape[1],
    }


def fit_lr(kind, c, x, t, lens, y, train, test, cfg):
    v = baseline(x, t, lens, kind)
    scaler = StandardScaler().fit(v[train])
    model = LogisticRegression(
        C=c, class_weight="balanced", max_iter=3000, random_state=cfg["seed"]
    )
    model.fit(scaler.transform(v[train]), y[train])
    return model.predict_proba(scaler.transform(v[test]))[:, 1], {
        "estimator": model,
        "scaler": scaler,
        "kind": kind,
    }


def run(cfg, out, smoke):
    out = Path(out)
    restricted = out / "restricted"
    restricted.mkdir(parents=True, exist_ok=True, mode=0o700)
    restricted.chmod(0o700)
    (restricted / "folds").mkdir(exist_ok=True, mode=0o700)
    files = [
        Path(__file__),
        Path("src/bachmai_longitudinal/models.py"),
        Path("src/baselines/lstm.py"),
        Path("src/baselines/hitanet.py"),
        Path("tools/run_bachmai_diagnosis.py"),
    ]
    identity = {
        "config": cfg,
        "source_hashes": {str(p): digest(p) for p in files},
        "dataset_manifest_sha256": digest(
            Path(cfg["dataset"]) / "dataset_manifest.json"
        ),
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
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = out / "run_identity.json"
    if path.exists() and json.loads(path.read_text())["run_id"] != key:
        raise ValueError("Output contains a different run")
    save_json(path, {"run_id": key, **identity})
    save_json(
        out / "status.json", {"run_id": key, "status": "running", "completed_folds": 0}
    )
    texts, seq, gaps, y, groups, ids = load_data(cfg["dataset"])
    if smoke:
        rng = np.random.default_rng(cfg["seed"])
        keep = np.isin(
            groups,
            rng.choice(
                np.unique(groups), size=min(300, len(set(groups))), replace=False
            ),
        )
        seq = [s for s, k in zip(seq, keep) if k]
        gaps = [s for s, k in zip(gaps, keep) if k]
        y = y[keep]
        groups = groups[keep]
        ids = ids[keep]
        used = sorted({j for s in seq for j in s})
        mapping = {a: i for i, a in enumerate(used)}
        texts = [texts[i] for i in used]
        seq = [[mapping[j] for j in s] for s in seq]
    outer = checked_splits(y, groups, cfg["outer_folds"], cfg["seed"])
    folds = np.empty(len(y), int)
    for f, (_, test) in enumerate(outer):
        folds[test] = f
    pd.DataFrame({"sample_id": ids, "patient_id": groups, "fold": folds}).to_csv(
        restricted / "fold_assignments.csv", index=False
    )
    print(
        "Dataset:",
        len(y),
        "samples,",
        len(set(groups)),
        "patients;",
        int(y.sum()),
        "positive; unique visits",
        len(texts),
        flush=True,
    )
    vectors = visit_embeddings(texts, cfg, out, key)
    x, t, lens = arrays(seq, gaps, vectors)
    if not np.isfinite(x).all() or not np.isfinite(t).all():
        raise ValueError("Non-finite features")
    rows = []
    oof = []
    with threadpool_limits(limits=cfg["threads"]):
        for name, grid in cfg["models"].items():
            allscores = np.full(len(y), np.nan)
            for fold, (train, test) in enumerate(outer):
                file = restricted / "folds" / f"{name}_fold{fold}.joblib"
                if file.exists():
                    obj = joblib.load(file)
                    if obj["run_id"] != key or obj["test_ids"] != ids[test].tolist():
                        raise ValueError("Incompatible checkpoint")
                    print("Reusing", name, fold + 1, flush=True)
                else:
                    inner = checked_splits(
                        y[train],
                        groups[train],
                        cfg["inner_folds"],
                        cfg["seed"] + fold + 100,
                    )
                    param = next(iter(grid))
                    candidates = grid[param][:1] if smoke else grid[param]
                    trials = []
                    start = time.monotonic()
                    print(
                        "Fitting",
                        name,
                        "fold",
                        fold + 1,
                        "candidates",
                        len(candidates),
                        flush=True,
                    )
                    for value in candidates:
                        aps = []
                        for innerfold, (tr, va) in enumerate(inner):
                            tr = train[tr]
                            va = train[va]
                            seed = cfg["seed"] + fold * 100 + innerfold
                            result, _ = (
                                fit_lr(name, value, x, t, lens, y, tr, va, cfg)
                                if name.endswith("_lr")
                                else fit_neural(
                                    name, value, x, t, lens, y, tr, va, cfg, seed
                                )
                            )
                            aps.append(float(average_precision_score(y[va], result)))
                        trials.append(
                            {
                                "value": value,
                                "mean_average_precision": float(np.mean(aps)),
                                "fold_average_precision": aps,
                            }
                        )
                    selected = max(trials, key=lambda z: z["mean_average_precision"])
                    value = selected["value"]
                    score, model = (
                        fit_lr(name, value, x, t, lens, y, train, test, cfg)
                        if name.endswith("_lr")
                        else fit_neural(
                            name,
                            value,
                            x,
                            t,
                            lens,
                            y,
                            train,
                            test,
                            cfg,
                            cfg["seed"] + fold * 100 + 99,
                        )
                    )
                    obj = {
                        "run_id": key,
                        "test_ids": ids[test].tolist(),
                        "score": score,
                        "prediction": (score >= 0.5).astype(int),
                        "trials": trials,
                        "selected_parameter": {param: value},
                        "model": model,
                        "seconds": time.monotonic() - start,
                    }
                    tmp = file.with_suffix(".tmp")
                    joblib.dump(obj, tmp, compress=3)
                    os.replace(tmp, file)
                allscores[test] = obj["score"]
                m = metrics(y[test], obj["score"], obj["prediction"])
                rows.append(
                    {
                        "model": name,
                        "fold": fold + 1,
                        **m,
                        "selected_parameter": json.dumps(obj["selected_parameter"]),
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
                        "run_id": key,
                        "status": "running",
                        "completed_folds": len(rows),
                        "total_folds": len(cfg["models"]) * len(outer),
                    },
                )
            if not np.isfinite(allscores).all():
                raise ValueError("Incomplete out-of-fold predictions")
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
    f = pd.DataFrame(rows)
    o = pd.DataFrame(oof)
    f.to_csv(out / "fold_metrics.csv", index=False)
    o.to_csv(restricted / "oof_predictions.csv", index=False)
    aggregate = []
    strata = []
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
        for label, part in [
            ("one_visit", g[g.history_length == 1]),
            ("multiple_visits", g[g.history_length >= 2]),
        ]:
            if len(part) and part.label.nunique() == 2:
                strata.append(
                    {
                        "model": name,
                        "history_group": label,
                        **metrics(
                            part.label.to_numpy(),
                            part.score.to_numpy(),
                            part.prediction.to_numpy(),
                        ),
                    }
                )
    pd.DataFrame(aggregate).to_csv(out / "model_summary.csv", index=False)
    pd.DataFrame(strata).to_csv(out / "history_length_metrics.csv", index=False)
    save_json(
        out / "summary.json",
        {
            "run_id": key,
            "scope": "smoke" if smoke else "full",
            "samples": len(y),
            "patients": len(set(groups)),
            "positive": int(y.sum()),
            "unique_input_visits": len(texts),
            "outer_folds": cfg["outer_folds"],
            "inner_folds": cfg["inner_folds"],
            "models": aggregate,
            "clinical_validation": "pending",
            "task": "Observed current visit recurrence, conditioned on current visit/index time; not future horizon risk",
            "availability": "Completed-visit proxy; item timestamps and later edits not verified",
        },
    )
    save_json(
        out / "status.json",
        {
            "run_id": key,
            "status": "complete",
            "completed_folds": len(rows),
            "total_folds": len(cfg["models"]) * len(outer),
        },
    )
    print("All experiments complete:", out, flush=True)


class Interrupted(BaseException):
    pass


def handler(sig, _frame):
    raise Interrupted(sig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    p.add_argument("--output")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(a.output or cfg["output"])
    if a.smoke:
        if not a.output:
            p.error("--smoke requires separate --output")
        cfg["outer_folds"] = 2
        cfg["inner_folds"] = 2
        cfg["neural_epochs"] = 2
        cfg["bootstrap_iterations"] = 50
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(2, "Output directory is in use\n")
        previous = {
            s: signal.signal(s, handler) for s in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            run(cfg, out, a.smoke)
        except Interrupted as e:
            status = out / "status.json"
            if status.exists():
                save_json(
                    status, {**json.loads(status.read_text()), "status": "interrupted"}
                )
            raise SystemExit(128 + e.args[0]) from None
        except Exception as e:
            status = out / "status.json"
            if (
                status.exists()
                and json.loads(status.read_text()).get("status") != "complete"
            ):
                save_json(
                    status,
                    {
                        **json.loads(status.read_text()),
                        "status": "failed",
                        "error_type": type(e).__name__,
                    },
                )
            raise
        finally:
            for s, h in previous.items():
                signal.signal(s, h)


if __name__ == "__main__":
    main()
