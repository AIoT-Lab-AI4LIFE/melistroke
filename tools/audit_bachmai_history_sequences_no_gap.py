#!/usr/bin/env python3
"""Replay every held-out history-only sequence checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from run_bachmai_diagnosis import checked_splits, metrics, save_json
from run_bachmai_history_prediction import arrays, load_data
from run_bachmai_history_sequences_no_gap import historical_gaps
from threadpoolctl import threadpool_limits

from src.bachmai_longitudinal.models import SequenceModel
from src.bachmai_recurrence.io import digest


def audit(root, config):
    root = Path(root)
    out = root / "history_only_sequences"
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
        or run["code_sha256"]
        != digest(Path("tools/run_bachmai_history_sequences_no_gap.py"))
        or run["dataset_manifest_sha256"]
        != digest(Path(cfg["dataset"]) / "dataset_manifest.json")
        or meta["run_id"] != parent["run_id"]
        or meta["sha256"] != digest(cache)
        or any(digest(Path(p)) != h for p, h in parent["source_hashes"].items())
    ):
        raise ValueError("Run identity or input mismatch")
    texts, seq, gaps, y, groups, ids = load_data(cfg["dataset"])
    vectors = np.load(cache)["vectors"]
    if len(texts) != len(vectors):
        raise ValueError("Embedding coverage mismatch")
    past = historical_gaps(gaps)
    shifted = historical_gaps([[g + 1234 for g in row] for row in gaps])
    if not all(
        np.allclose(a, b, atol=1e-8) and np.isclose(a[-1], 0)
        for a, b in zip(past, shifted, strict=True)
    ):
        raise ValueError("Relative time depends on target index")
    x, t, lens = arrays(seq, past, vectors)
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
    models = ("gru", "lstm", "retain", "hitanet")
    if set(oof.model) != set(models) or oof.duplicated(["model", "sample_id"]).any():
        raise ValueError("OOF coverage mismatch")
    hashes = {}
    torch.set_num_threads(cfg["threads"])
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
                best = max(q["inner_average_precision"] for q in obj["trials"])
                state = obj["model"]
                scaler = state["scaler"]
                if (
                    obj["run_id"] != run["run_id"]
                    or obj["test_ids"] != ids[test].tolist()
                    or not np.allclose(
                        scaler.mean_,
                        np.concatenate([x[i, : lens[i]] for i in train]).mean(axis=0),
                        atol=1e-5,
                    )
                    or not any(
                        q["hidden"] == obj["selected_hidden"]
                        and np.isclose(q["inner_average_precision"], best)
                        and np.isclose(
                            q["inner_average_precision"],
                            np.mean(q["fold_average_precision"]),
                        )
                        for q in obj["trials"]
                    )
                ):
                    raise ValueError("Checkpoint, scaler or tuning mismatch")
                z = np.zeros_like(x, dtype=np.float32)
                for i in test:
                    z[i, : lens[i]] = scaler.transform(x[i, : lens[i]])
                z = np.concatenate((z, (np.log1p(t) / 6.0)[:, :, None]), axis=2).astype(
                    np.float32
                )
                model = SequenceModel(
                    state["kind"],
                    state["input_dim"],
                    state["hidden"],
                    state["max_visits"],
                )
                model.load_state_dict(state["state_dict"])
                model.eval()
                predictions = []
                with torch.inference_mode():
                    for start in range(0, len(test), cfg["neural_batch_size"]):
                        ix = test[start : start + cfg["neural_batch_size"]]
                        predictions.append(
                            torch.sigmoid(
                                model(
                                    torch.from_numpy(z[ix]),
                                    torch.from_numpy(lens[ix]),
                                    torch.from_numpy(t[ix]),
                                )
                            ).numpy()
                        )
                score = np.concatenate(predictions)
                if (
                    not np.allclose(score, obj["score"], rtol=1e-5, atol=1e-6)
                    or not np.allclose(score, g.iloc[test].score, rtol=1e-5, atol=1e-6)
                    or not np.array_equal(score >= 0.5, g.iloc[test].prediction)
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
            "current_index_time_and_gap_in_predictors": False,
            "checkpoint_hashes": hashes,
        },
    )
    print("History-only sequence audit passed:", len(hashes), "checkpoints", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_history_prediction_v1")
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    a = p.parse_args()
    audit(a.output, a.config)
