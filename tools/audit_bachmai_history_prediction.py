#!/usr/bin/env python3
"""Replay held-out predictions and verify chronological patient-grouped CV."""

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
from run_bachmai_history_prediction import TASK, arrays, baseline, load_data
from threadpoolctl import threadpool_limits

from src.bachmai_longitudinal.models import SequenceModel
from src.bachmai_recurrence.io import digest, instant, read_jsonl


def audit(root, config):
    root = Path(root)
    cfg = yaml.safe_load(Path(config).read_text())
    status = json.loads((root / "status.json").read_text())
    identity = json.loads((root / "run_identity.json").read_text())
    if (
        status["status"] != "complete"
        or identity["config"] != cfg
        or identity["dataset_manifest_sha256"]
        != digest(Path(cfg["dataset"]) / "dataset_manifest.json")
    ):
        raise ValueError("Incomplete or mismatched experiment")
    if any(digest(Path(p)) != h for p, h in identity["source_hashes"].items()):
        raise ValueError("Training source code changed")
    cache = root / "restricted/embeddings.npz"
    meta = json.loads((root / "restricted/embeddings.json").read_text())
    if (
        meta["run_id"] != identity["run_id"]
        or meta["sha256"] != digest(cache)
        or meta["truncated_visits"] != 0
    ):
        raise ValueError("Embedding cache mismatch or truncation")
    texts, seq, gaps, y, groups, ids = load_data(cfg["dataset"])
    vectors = np.load(cache)["vectors"]
    x, t, lens = arrays(seq, gaps, vectors)
    if len(texts) != len(vectors):
        raise ValueError("Embedding and visit mismatch")
    raw = list(read_jsonl(Path(cfg["dataset"]) / "tasks" / TASK / "samples.jsonl"))
    enc = {
        r["encounter_id"]: r
        for r in read_jsonl(Path(cfg["dataset"]) / "encounters.jsonl.gz")
    }
    for r in raw:
        index = instant(r["index_time"])
        if r["target_encounter_id"] in r["input_encounter_ids"]:
            raise ValueError("Target in inputs")
        for eid, gap in zip(
            r["input_encounter_ids"],
            r["days_from_history_discharge_to_index"],
            strict=True,
        ):
            v = enc[eid]
            start = instant(v["encounter"]["start_time"])
            end = instant(v["encounter"]["end_time"])
            if (
                v["patient_id"] != r["patient_id"]
                or not start
                or not end
                or not index
                or not start <= end < index
                or abs((index - end).total_seconds() / 86400 - gap) > 1e-8
            ):
                raise ValueError("Invalid history chronology")
    assignment = pd.read_csv(root / "restricted/fold_assignments.csv").set_index(
        "sample_id"
    )
    folds = assignment.loc[ids, "fold"].to_numpy()
    if (
        set(ids) != set(assignment.index)
        or not np.array_equal(assignment.loc[ids, "patient_id"].to_numpy(), groups)
        or assignment.groupby("patient_id").fold.nunique().max() != 1
        or set(folds) != set(range(cfg["outer_folds"]))
    ):
        raise ValueError("Fold/patient mismatch")
    oof = pd.read_csv(root / "restricted/oof_predictions.csv")
    summary = pd.read_csv(root / "model_summary.csv").set_index("model")
    if (
        oof.duplicated(["model", "sample_id"]).any()
        or not np.isfinite(oof.score).all()
        or set(oof.model) != set(cfg["models"])
    ):
        raise ValueError("Invalid OOF coverage")
    hashes = {}
    replays = []
    with threadpool_limits(limits=cfg["threads"]):
        torch.set_num_threads(cfg["threads"])
        for name, g in oof.groupby("model", sort=False):
            if set(g.sample_id) != set(ids):
                raise ValueError("Incomplete predictions")
            calc = metrics(
                g.label.to_numpy(), g.score.to_numpy(), g.prediction.to_numpy()
            )
            if not all(
                np.isclose(calc[k], summary.loc[name, k])
                for k in ("auroc", "average_precision", "f1", "recall", "specificity")
            ):
                raise ValueError("Aggregate metrics mismatch")
            group = g.set_index("sample_id").loc[ids]
            if (
                not np.array_equal(group.label.to_numpy(), y)
                or not np.array_equal(group.patient_id.to_numpy(), groups)
                or not np.array_equal(group.fold.to_numpy(), folds + 1)
                or not np.array_equal(group.history_length.to_numpy(), lens)
            ):
                raise ValueError("OOF labels, fold or history mismatch")
            for fold in range(cfg["outer_folds"]):
                train = np.flatnonzero(folds != fold)
                test = np.flatnonzero(folds == fold)
                checked_splits(
                    y[train],
                    groups[train],
                    cfg["inner_folds"],
                    cfg["seed"] + fold + 100,
                )
                p = root / "restricted/folds" / f"{name}_fold{fold}.joblib"
                saved = joblib.load(p)
                if (
                    saved["run_id"] != identity["run_id"]
                    or saved["test_ids"] != ids[test].tolist()
                ):
                    raise ValueError("Checkpoint identity mismatch")
                if not np.allclose(
                    group.iloc[test].score.to_numpy(), saved["score"]
                ) or not np.array_equal(
                    group.iloc[test].prediction.to_numpy(), saved["prediction"]
                ):
                    raise ValueError("Saved score mismatch")
                trial = saved["trials"]
                best = max(t["mean_average_precision"] for t in trial)
                if not any(
                    t["value"] == next(iter(saved["selected_parameter"].values()))
                    and np.isclose(t["mean_average_precision"], best)
                    and np.isclose(
                        t["mean_average_precision"],
                        np.mean(t["fold_average_precision"]),
                    )
                    for t in trial
                ):
                    raise ValueError("Inner tuning mismatch")
                state = saved["model"]
                scaler = state["scaler"]
                if name.endswith("_lr"):
                    a = baseline(x, t, lens, name)
                    if not np.allclose(scaler.mean_, a[train].mean(axis=0)):
                        raise ValueError("Baseline scaler uses wrong population")
                    score = state["estimator"].predict_proba(scaler.transform(a[test]))[
                        :, 1
                    ]
                else:
                    if not np.allclose(
                        scaler.mean_,
                        np.concatenate([x[i, : lens[i]] for i in train]).mean(axis=0),
                        atol=1e-5,
                    ):
                        raise ValueError("Visit scaler uses wrong population")
                    z = np.zeros_like(x, dtype=np.float32)
                    for i in test:
                        z[i, : lens[i]] = scaler.transform(x[i, : lens[i]])
                    z = np.concatenate(
                        (z, (np.log1p(t) / 6.0)[:, :, None]), axis=2
                    ).astype(np.float32)
                    model = SequenceModel(
                        state["kind"],
                        state["input_dim"],
                        state["hidden"],
                        state["max_visits"],
                    )
                    model.load_state_dict(state["state_dict"])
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
                    score = np.concatenate(chunks)
                if not np.allclose(score, saved["score"], rtol=1e-5, atol=1e-6):
                    raise ValueError("Model failed held-out prediction replay")
                hashes[p.name] = digest(p)
                replays.append({"model": name, "fold": fold + 1, "samples": len(test)})
    if len(hashes) != len(cfg["models"]) * cfg["outer_folds"]:
        raise ValueError("Missing fold checkpoint")
    save_json(root / "audit/checkpoint_hashes.json", hashes)
    # Screen exact repeated histories across different outer folds, ignoring
    # gaps; repeated generic text is a flag, not proof of identity leakage.
    history_keys = [tuple(s) for s in seq]
    cross = np.zeros(len(y), dtype=bool)
    for fold in range(cfg["outer_folds"]):
        train_keys = {history_keys[i] for i in np.flatnonzero(folds != fold)}
        for i in np.flatnonzero(folds == fold):
            cross[i] = history_keys[i] in train_keys
    flags = pd.DataFrame(
        {
            "sample_id": ids,
            "patient_id": groups,
            "fold": folds + 1,
            "label": y,
            "history_length": lens,
            "exact_content_other_fold": cross,
        }
    )
    flags.to_csv(root / "restricted/history_overlap_screen.csv", index=False)
    oof = oof.merge(
        flags[["sample_id", "exact_content_other_fold"]],
        on="sample_id",
        validate="many_to_one",
    )
    sensitivity = []
    for name, group in oof.groupby("model", sort=False):
        filtered = group[~group.exact_content_other_fold]
        if len(filtered) and filtered.label.nunique() == 2:
            sensitivity.append(
                {
                    "model": name,
                    "subset": "exclude_exact_history_content",
                    "excluded": int(group.exact_content_other_fold.sum()),
                    **metrics(
                        filtered.label.to_numpy(),
                        filtered.score.to_numpy(),
                        filtered.prediction.to_numpy(),
                    ),
                }
            )
    pd.DataFrame(sensitivity).to_csv(
        root / "audit/overlap_sensitivity.csv", index=False
    )
    source = {
        r["encounter_id"]: r["batches"]
        for r in read_jsonl(
            Path(cfg["dataset"]) / "audit/restricted/source_metadata.jsonl"
        )
    }
    source_by_sample = {r["sample_id"]: source[r["target_encounter_id"]] for r in raw}
    source_data = pd.DataFrame(
        {"source_batches": [source_by_sample[i] for i in ids], "label": y}
    )
    source_data.groupby(["source_batches", "label"]).size().reset_index(
        name="samples"
    ).to_csv(root / "audit/source_batch_counts.csv", index=False)
    batch_metrics = []
    for name, group in oof.groupby("model", sort=False):
        for batch, part in group.groupby(
            group.sample_id.map(source_by_sample), sort=False
        ):
            if part.label.nunique() == 2:
                batch_metrics.append(
                    {
                        "model": name,
                        "source_batches": batch,
                        **metrics(
                            part.label.to_numpy(),
                            part.score.to_numpy(),
                            part.prediction.to_numpy(),
                        ),
                    }
                )
    pd.DataFrame(batch_metrics).to_csv(
        root / "audit/source_batch_metrics.csv", index=False
    )
    save_json(
        root / "audit/validation.json",
        {
            "status": "passed",
            "samples": len(y),
            "patients": len(set(groups)),
            "models": len(cfg["models"]),
            "folds_per_model": cfg["outer_folds"],
            "checkpoints_replayed": len(replays),
            "outer_and_inner_patient_disjoint": True,
            "target_excluded_and_chronology_verified": True,
            "index_gap_verified": True,
            "train_only_scalers_verified": True,
            "model_predictions_reproduced": True,
            "inner_selection_verified": True,
            "embedding_checksum_verified": True,
            "truncated_visits": 0,
            "exact_history_content_other_fold": int(cross.sum()),
            "overlap_note": "Identical clinical history text, ignoring time gaps, is a screening flag and not proof of the same patient.",
            "clinical_validation": "pending",
        },
    )
    print(
        "Independent audit passed:",
        len(replays),
        "checkpoints,",
        len(y),
        "samples",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_history_prediction_v1")
    p.add_argument("--config", default="configs/bachmai_history_prediction.yaml")
    a = p.parse_args()
    audit(a.output, a.config)
