#!/usr/bin/env python3
"""Post-hoc overlap screen; does not fit or alter predictive models."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from run_bachmai_diagnosis import checked_splits, load_data, metrics, save_json
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from src.bachmai_analysis.cleaning import folded
from src.bachmai_recurrence.io import digest, read_jsonl


def audit(root, config):
    root = Path(root)
    cfg = yaml.safe_load(Path(config).read_text())
    x, y, groups, ids = load_data(cfg["dataset"])
    assignment = pd.read_csv(root / "restricted/fold_assignments.csv").set_index(
        "sample_id"
    )
    if set(ids) != set(assignment.index):
        raise ValueError("Fold assignment mismatch")
    folds = assignment.loc[ids, "fold"].to_numpy()
    if not np.array_equal(assignment.loc[ids, "patient_id"].to_numpy(), groups):
        raise ValueError("Patient mapping mismatch")
    if assignment.groupby("patient_id")["fold"].nunique().max() != 1 or set(
        folds
    ) != set(range(cfg["outer_folds"])):
        raise ValueError(
            "Outer folds split patients or do not cover the expected folds"
        )
    hashes = np.array([hashlib.sha256(t.encode()).hexdigest() for t in x.text])
    exact = np.zeros(len(y), dtype=bool)
    nearest = np.zeros(len(y), dtype=float)
    nearest_label = np.full(len(y), -1, dtype=int)
    with threadpool_limits(limits=2):
        matrix = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=40000,
            dtype=np.float32,
        ).fit_transform(x.text)
        for fold in np.unique(folds):
            tr = np.flatnonzero(folds != fold)
            te = np.flatnonzero(folds == fold)
            exact[te] = np.isin(hashes[te], hashes[tr])
            similarities = (matrix[te] @ matrix[tr].T).tocsr()
            for j, i in enumerate(te):
                row = similarities.getrow(j)
                if row.nnz:
                    best = np.argmax(row.data)
                    nearest[i] = float(row.data[best])
                    nearest_label[i] = y[tr[row.indices[best]]]
    flags = pd.DataFrame(
        {
            "sample_id": ids,
            "patient_id": groups,
            "fold": folds + 1,
            "label": y,
            "exact_cross_fold": exact,
            "nearest_cross_fold_similarity": nearest,
            "nearest_cross_fold_label": nearest_label,
        }
    )
    (root / "audit").mkdir(exist_ok=True)
    flags.to_csv(root / "restricted/overlap_screen.csv", index=False)
    result = {
        "samples": len(y),
        "patients": len(set(groups)),
        "exact_cross_fold_duplicates": int(exact.sum()),
        "nearest_similarity_at_least_0_95": int((nearest >= 0.95).sum()),
        "nearest_similarity_at_least_0_90": int((nearest >= 0.90).sum()),
        "at_least_0_95_opposite_labels": int(
            ((nearest >= 0.95) & (y != nearest_label)).sum()
        ),
        "positive_at_least_0_95": int(((nearest >= 0.95) & (y == 1)).sum()),
        "method": "Post-hoc character TF-IDF (fit to all inputs for similarity screening only), maximum similarity across other patient-grouped folds. Screening flags are not proof of leakage; models are not refitted.",
    }
    save_json(root / "audit/overlap_screen.json", result)
    signals = {
        "follow_up_words": r"\btai kham\b|\bkham lai\b",
        "stroke_words": r"\bdot qu[yi]\b|\bnhoi mau nao\b|\bchay mau nao\b|\bxuat huyet nao\b|\btbmmn\b|\bnmn\b",
        "sudden_onset_words": r"\bdot ngot\b|\bkhoi phat\b",
        "recurrence_words": r"\btai phat\b",
    }
    text = [folded(t) for t in x.text]
    signal_rows = []
    for name, pattern in signals.items():
        present = np.array([bool(re.search(pattern, t)) for t in text])
        for label in (0, 1):
            signal_rows.append(
                {
                    "signal": name,
                    "label": label,
                    "n": int(sum(y == label)),
                    "documented": int(sum(present & (y == label))),
                }
            )
    pd.DataFrame(signal_rows).to_csv(root / "audit/text_signal_counts.csv", index=False)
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
    source_counts = (
        pd.DataFrame(
            {
                "source_batches": [source[r["target_encounter_id"]] for r in samples],
                "label": [r["label"] for r in samples],
            }
        )
        .groupby(["source_batches", "label"])
        .size()
        .reset_index(name="samples")
    )
    source_counts.to_csv(root / "audit/source_batch_counts.csv", index=False)
    sample_source = {r["sample_id"]: source[r["target_encounter_id"]] for r in samples}
    oof_path = root / "restricted/oof_predictions.csv"
    if oof_path.exists():
        save_json(root / "audit/validation.json", {"status": "running"})
        oof = pd.read_csv(oof_path)
        joined = oof.merge(
            flags[
                [
                    "sample_id",
                    "patient_id",
                    "fold",
                    "label",
                    "exact_cross_fold",
                    "nearest_cross_fold_similarity",
                ]
            ],
            on="sample_id",
            validate="many_to_one",
            suffixes=("", "_expected"),
        )
        if len(joined) != len(oof):
            raise ValueError("Overlap screening did not match all OOF samples")
        if oof.duplicated(["model", "sample_id"]).any() or not all(
            (joined[k] == joined[k + "_expected"]).all()
            for k in ("patient_id", "fold", "label")
        ):
            raise ValueError("OOF label, patient, fold, or sample uniqueness mismatch")
        if not np.isfinite(oof.score).all() or not oof.prediction.isin([0, 1]).all():
            raise ValueError("Invalid OOF scores or predictions")
        checkpoint_hashes = {}
        identity = json.loads((root / "run_identity.json").read_text())
        embedding_file = root / "restricted/embeddings.npz"
        embedding_meta = json.loads((root / "restricted/embeddings.json").read_text())
        if (
            embedding_meta["run_id"] != identity["run_id"]
            or digest(embedding_file) != embedding_meta["sha256"]
        ):
            raise ValueError("Embedding cache identity or checksum mismatch")
        vectors = np.load(embedding_file)["vectors"]
        dense = np.column_stack(
            (
                vectors,
                x["age"].to_numpy(),
                (x["sex"] == "male").to_numpy(dtype=float),
                (x["sex"] == "female").to_numpy(dtype=float),
            )
        )
        model_summary = pd.read_csv(root / "model_summary.csv").set_index("model")
        for name, group in oof.groupby("model", sort=False):
            if set(group.sample_id) != set(ids):
                raise ValueError("Each model must predict every sample exactly once")
            calculated = metrics(
                group.label.to_numpy(),
                group.score.to_numpy(),
                group.prediction.to_numpy(),
            )
            if not all(
                np.isclose(calculated[k], model_summary.loc[name, k])
                for k in ("auroc", "average_precision", "f1", "recall", "specificity")
            ):
                raise ValueError("Aggregate metrics do not match OOF predictions")
            for fold in range(cfg["outer_folds"]):
                train = np.flatnonzero(folds != fold)
                checked_splits(
                    y[train],
                    groups[train],
                    cfg["inner_folds"],
                    cfg["seed"] + 100 + fold,
                )
                checkpoint = root / "restricted/folds" / f"{name}_fold{fold}.joblib"
                saved = joblib.load(checkpoint)
                expected_ids = ids[folds == fold].tolist()
                if (
                    saved["run_id"] != identity["run_id"]
                    or saved["test_ids"] != expected_ids
                ):
                    raise ValueError(
                        "Fold checkpoint identity or held-out set mismatch"
                    )
                actual = group.set_index("sample_id").loc[expected_ids]
                if not np.allclose(
                    actual.score.to_numpy(), saved["score"]
                ) or not np.array_equal(
                    actual.prediction.to_numpy(), saved["prediction"]
                ):
                    raise ValueError(
                        "OOF scores do not match the saved model checkpoint"
                    )
                estimator = saved["estimator"]
                heldout = (
                    dense[folds == fold]
                    if name.startswith("vihealthbert_")
                    else x.iloc[np.flatnonzero(folds == fold)]
                )
                with threadpool_limits(limits=2):
                    reproduced = (
                        estimator.decision_function(heldout)
                        if hasattr(estimator, "decision_function")
                        else estimator.predict_proba(heldout)[:, 1]
                    )
                    predicted = estimator.predict(heldout)
                if not np.allclose(reproduced, saved["score"]) or not np.array_equal(
                    predicted, saved["prediction"]
                ):
                    raise ValueError("Checkpoint cannot reproduce held-out predictions")
                candidates = saved["inner_candidates"]
                if not candidates or not np.isclose(
                    saved["inner_average_precision"],
                    max(c["mean_average_precision"] for c in candidates),
                ):
                    raise ValueError(
                        "Selected hyperparameter does not maximize inner AP"
                    )
                selected = [
                    c["mean_average_precision"]
                    for c in candidates
                    if c["params"] == saved["best_params"]
                ]
                if not selected or not np.isclose(
                    selected[0], saved["inner_average_precision"]
                ):
                    raise ValueError(
                        "Selected hyperparameters do not correspond to the best inner score"
                    )
                checkpoint_hashes[checkpoint.name] = digest(checkpoint)
        if (
            set(oof.model) != set(cfg["models"])
            or len(checkpoint_hashes) != len(cfg["models"]) * cfg["outer_folds"]
        ):
            raise ValueError("Incomplete model or fold coverage")
        save_json(root / "audit/checkpoint_hashes.json", checkpoint_hashes)
        validation = {
            "status": "passed",
            "outer_patient_disjoint": True,
            "inner_patient_disjoint": True,
            "one_held_out_prediction_per_sample_and_model": True,
            "oof_label_patient_fold_consistent": True,
            "checkpoint_identities_match": True,
            "checkpoint_predictions_reproduced": True,
            "aggregate_metrics_recomputed": True,
            "embedding_cache_checksum_verified": True,
            "inner_selection_maximizes_average_precision": True,
            "models": len(cfg["models"]),
            "folds_per_model": cfg["outer_folds"],
            "checkpoints": len(checkpoint_hashes),
        }
        rows = []
        for name, group in joined.groupby("model", sort=False):
            for subset, keep in (
                ("all", np.ones(len(group), dtype=bool)),
                ("exclude_exact", ~group.exact_cross_fold),
                (
                    "exclude_similarity_ge_0.95",
                    group.nearest_cross_fold_similarity < 0.95,
                ),
            ):
                g = group.loc[keep]
                rows.append(
                    {
                        "model": name,
                        "subset": subset,
                        **metrics(
                            g.label.to_numpy(),
                            g.score.to_numpy(),
                            g.prediction.to_numpy(),
                        ),
                    }
                )
            followup_ids = set(
                ids[
                    np.array(
                        [bool(re.search(signals["follow_up_words"], t)) for t in text]
                    )
                ]
            )
            g = group[~group.sample_id.isin(followup_ids)]
            rows.append(
                {
                    "model": name,
                    "subset": "exclude_follow_up_words",
                    **metrics(
                        g.label.to_numpy(), g.score.to_numpy(), g.prediction.to_numpy()
                    ),
                }
            )
        pd.DataFrame(rows).to_csv(root / "audit/overlap_sensitivity.csv", index=False)
        joined["source_batches"] = joined.sample_id.map(sample_source)
        per_source = []
        for (name, batch), group in joined.groupby(
            ["model", "source_batches"], sort=False
        ):
            if set(group.label) == {0, 1}:
                per_source.append(
                    {
                        "model": name,
                        "source_batches": batch,
                        **metrics(
                            group.label.to_numpy(),
                            group.score.to_numpy(),
                            group.prediction.to_numpy(),
                        ),
                    }
                )
        pd.DataFrame(per_source).to_csv(
            root / "audit/source_batch_metrics.csv", index=False
        )
        save_json(root / "audit/validation.json", validation)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/bachmai_current_diagnosis_v3")
    p.add_argument("--config", default="configs/bachmai_current_diagnosis.yaml")
    a = p.parse_args()
    audit(a.output, a.config)
