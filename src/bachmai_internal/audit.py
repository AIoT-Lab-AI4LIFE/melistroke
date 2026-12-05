"""Independent replay and leakage checks for completed internal experiments."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.bachmai_internal.data import save_json, source_data
from src.bachmai_internal.experiment import signature
from src.bachmai_internal.models import build_model
from src.bachmai_internal.original import ORIGINAL_BINARY
from src.bachmai_internal.training import (
    baseline_features,
    calibrate,
    infer,
    minibatch,
    prepare,
)
from src.bachmai_recurrence.io import digest
from tools.run_bachmai_diagnosis import checked_splits


def check_training_trace(saved, epochs, *, tune):
    history = saved["history"]
    if len(history) != epochs or [r["epoch"] for r in history] != list(
        range(1, epochs + 1)
    ):
        raise ValueError("Incomplete supervised training trace")
    losses = np.array([r["train_loss"] for r in history])
    if not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Invalid supervised training loss")
    expected_epoch = epochs
    if tune:
        scores = np.array([r["validation_ap"] for r in history])
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1 + 1e-12)).any():
            raise ValueError("Invalid inner validation trace")
        expected_epoch = int(scores.argmax()) + 1
    if saved["epoch"] != expected_epoch:
        raise ValueError("Saved checkpoint epoch disagrees with training trace")


def last_observed_reference(anchors, observed, fallback):
    """Last observed coordinate in a strict historical prefix; train mean if absent."""
    steps = torch.arange(len(anchors), device=anchors.device)[:, None]
    last = torch.where(observed.bool(), steps, -1).max(0).values
    value = anchors[
        last.clamp_min(0), torch.arange(anchors.shape[1], device=anchors.device)
    ]
    return torch.where(last >= 0, value, fallback)


def mechanism_checks(model, f, test, mode, cfg, device, fold, seed):
    interventions = []
    reference = []
    seen = set()
    train_anchor = f.visit_anchor[f.train_visits].copy()
    train_valid = f.visit_anchor_valid[f.train_visits].copy()
    if mode == "structured":
        train_valid[:, -cfg["note_dim"] :] = 0
    mean = (train_anchor * train_valid).sum(0) / train_valid.sum(0).clip(1)
    with torch.inference_mode():
        for start in range(0, len(test), cfg["batch_size"]):
            ii = test[start : start + cfg["batch_size"]]
            b = minibatch(f, ii, mode, device)
            base = model(b)
            for label, kwargs in [
                ("gate_state", {"gate_override": 1}),
                ("gate_innovation", {"gate_override": 0}),
                ("zero_state", {"zero_stream": "state"}),
                ("zero_innovation", {"zero_stream": "innovation"}),
            ]:
                other = model(b, **kwargs)["logits"]
                change = (base["logits"] - other).abs()
                interventions.append(
                    {
                        "mode": mode,
                        "fold": fold + 1,
                        "seed": seed,
                        "intervention": label,
                        "samples": len(ii),
                        "sum_absolute_logit_change": float(change.sum()),
                        "sum_available_logit_change": float(
                            change[base["innovation_available"]].sum()
                        ),
                        "available": int(base["innovation_available"].sum()),
                    }
                )
            for row, i in enumerate(ii):
                for t in range(1, len(f.sequences[i])):
                    pair = tuple(f.sequences[i][t - 1 : t + 1])
                    if not f.innovation_masks[i][t] or pair in seen:
                        continue
                    seen.add(pair)
                    target = b["anchor"][row, t]
                    valid = b["anchor_valid"][row, t]
                    den = valid.sum().clamp_min(1)
                    mu = torch.as_tensor(mean, device=device)
                    expected = base["expected"][row, t]
                    previous = b["anchor"][row, t - 1]
                    carry = last_observed_reference(
                        b["anchor"][row, :t], b["anchor_valid"][row, :t], mu
                    )
                    errors = {
                        name: float(
                            (
                                torch.nn.functional.smooth_l1_loss(
                                    pred, target, reduction="none"
                                )
                                * valid
                            ).sum()
                            / den
                        )
                        for name, pred in [
                            ("model", expected),
                            ("train_mean", mu),
                            ("previous_visit", previous),
                            ("carry_forward", carry),
                        ]
                    }
                    reference.append(
                        {"mode": mode, "fold": fold + 1, "seed": seed, **errors}
                    )
            if b["mask"].shape[1] >= 2:
                changed = {k: v.clone() for k, v in b.items()}
                for key in ["struct", "chunks", "anchor"]:
                    changed[key][:, -1] += 111
                before = model.prefix_states(b)
                after = model.prefix_states(changed)
                if any(
                    not torch.allclose(x[:, :-1], y[:, :-1], atol=2e-5, rtol=1e-4)
                    for x, y in zip(before, after, strict=True)
                ):
                    raise ValueError(
                        "Trained HACED prefix depends on later encounter content"
                    )
    return interventions, reference


def audit(out, partial=False, limit=None):
    out = Path(out)
    run = json.loads((out / "run_identity.json").read_text())
    cfg = run["config"]
    status = json.loads((out / "status.json").read_text())
    if (not partial and status["status"] != "complete") or status.get(
        "filtered_models"
    ) is not None:
        raise ValueError("Not a complete unfiltered experiment")
    if any(digest(Path(p)) != h for p, h in run["sources"].items()):
        raise ValueError("Training sources changed")
    if (
        digest(Path(cfg["dataset"]) / "dataset_manifest.json")
        != run["dataset_manifest"]
    ):
        raise ValueError("Source dataset changed")
    packet = joblib.load(out / "restricted/worker_inputs.joblib")
    data = packet["data"]
    cache = packet["cache"]
    meta = packet["meta"]
    if digest(Path(cfg["cache"]) / "notes.npz") != meta["sha256"]:
        raise ValueError("Note cache checksum mismatch")
    fresh = source_data(cfg["dataset"])
    if (
        not np.array_equal(fresh["sample_ids"], data["sample_ids"])
        or not np.array_equal(fresh["y"], data["y"])
        or not np.array_equal(fresh["groups"], data["groups"])
        or fresh["sequences"] != data["sequences"]
        or fresh["times"] != data["times"]
        or fresh["innovation_masks"] != data["innovation_masks"]
    ):
        raise ValueError("Historical input reconstruction mismatch")
    canonical_outer = checked_splits(
        data["y"], data["groups"], cfg["outer_folds"], cfg["seed"]
    )
    for saved_split, canonical_split in zip(
        packet["outer"], canonical_outer, strict=True
    ):
        if any(
            not np.array_equal(a, b)
            for a, b in zip(saved_split, canonical_split, strict=True)
        ):
            raise ValueError("Cached outer split differs from canonical patient folds")
    previous = pd.read_csv(
        Path(cfg["previous_run"]) / "restricted/fold_assignments.csv"
    ).set_index("sample_id")
    for fold, (_, test) in enumerate(canonical_outer):
        if not (
            previous.loc[data["sample_ids"][test], "fold"].to_numpy() == fold
        ).all():
            raise ValueError("Outer folds differ from previous task-2 benchmark")
    torch.set_num_threads(cfg["threads"])
    device = "cuda" if torch.cuda.is_available() and cfg["device"] == "cuda" else "cpu"
    files = list((out / "restricted/jobs").glob("*.joblib"))
    expected = (
        sum(
            len(cfg["models"]) + (len(cfg["ablations"]) if mode == "multimodal" else 0)
            for mode in cfg["modalities"]
        )
        * cfg["outer_folds"]
    )
    if not partial and len(files) != expected:
        raise ValueError("Missing model/fold results")
    files = sorted(files)[:limit] if limit else sorted(files)
    if not files:
        raise ValueError("No completed checkpoints to audit")
    expected_jobs = {
        (mode, model, fold)
        for mode in cfg["modalities"]
        for model in cfg["models"] + (cfg["ablations"] if mode == "multimodal" else [])
        for fold in range(cfg["outer_folds"])
    }
    audited_jobs = set()
    final_replays = 0
    inner_checks = 0
    inner_replays = 0
    training_traces = 0
    hashes = {}
    rows = []
    interventions = []
    reference = []
    for pos, path in enumerate(sorted(files)):
        obj = joblib.load(path)
        name = obj["model"]
        mode = obj["mode"]
        fold = obj["fold"]
        key = (mode, name, fold)
        if key not in expected_jobs or key in audited_jobs:
            raise ValueError("Unexpected or duplicate model/mode/fold identity")
        if path.stem != f"{mode}__{name}__fold{fold}":
            raise ValueError("Checkpoint filename and model identity disagree")
        audited_jobs.add(key)
        train = obj["train"]
        test = obj["test"]
        expected_train, expected_test = canonical_outer[fold]
        if not np.array_equal(train, expected_train) or not np.array_equal(
            test, expected_test
        ):
            raise ValueError("Job used a noncanonical outer split")
        y = data["y"]
        groups = data["groups"]
        if obj["run_id"] != run["run_id"] or set(groups[train]) & set(groups[test]):
            raise ValueError("Run identity or patient split mismatch")
        inner = checked_splits(
            y[train], groups[train], cfg["inner_folds"], cfg["seed"] + fold + 100
        )
        selected = max(obj["trials"], key=lambda x: x["inner_average_precision"])
        if any(obj["selected_param"][k] != v for k, v in selected["param"].items()):
            raise ValueError("Hyperparameter selection mismatch")
        if obj["selected_param"]["epochs"] != max(
            1, int(np.median(selected["epochs"]))
        ):
            raise ValueError("Final epoch used held-out information")
        checkcal = calibrate(selected["inner_logits"], y[train])
        if checkcal != obj["calibration"]:
            raise ValueError("Calibration reconstruction mismatch")
        inner_features = {}
        for pi, trial in enumerate(obj["trials"]):
            pieces = np.full(len(train), np.nan)
            aps = []
            for k, (tr, va) in enumerate(inner):
                stage = (
                    out
                    / "restricted/stages"
                    / f"{mode}__{name}__fold{fold}"
                    / f"candidate{pi}_inner{k}.joblib"
                )
                saved = joblib.load(stage)
                if not name.endswith("_lr"):
                    check_training_trace(saved, cfg["epochs"], tune=True)
                    training_traces += 1
                tr0, va0 = train[tr], train[va]
                if (
                    saved["run_id"] != run["run_id"]
                    or saved["train_ids"] != data["sample_ids"][tr0].tolist()
                    or saved["test_ids"] != data["sample_ids"][va0].tolist()
                    or set(groups[tr0]) & set(groups[va0])
                ):
                    raise ValueError("Inner split mismatch")
                # Independently recompute train-only transforms; native view code
                # is label-free and is fitted using this same training subset.
                if k not in inner_features:
                    inner_features[k] = prepare(data, cache, meta, tr0, cfg, name)
                f = inner_features[k]
                if signature(f) != saved["preprocessor"]:
                    raise ValueError("Inner preprocessing population mismatch")
                if name == ORIGINAL_BINARY:
                    model = build_model(
                        name, f, cfg, trial["param"]["hidden"], mode=mode
                    ).to(device)
                    model.load_state_dict(saved["state"], strict=True)
                    logits, gates, _ = infer(model, f, va0, mode, cfg, device)
                    if not np.allclose(
                        logits, saved["logit"], rtol=1e-4, atol=2e-5
                    ) or not np.allclose(gates, saved["gate"], rtol=1e-4, atol=2e-5):
                        raise ValueError(
                            "Original HACED inner prediction replay mismatch"
                        )
                    inner_replays += 1
                    del model
                pieces[va] = saved["logit"]
                aps.append(float(average_precision_score(y[va0], saved["logit"])))
                inner_checks += 1
                hashes[str(stage.relative_to(out))] = digest(stage)
            if not np.allclose(pieces, trial["inner_logits"]) or not np.isclose(
                np.mean(aps), trial["inner_average_precision"]
            ):
                raise ValueError("Inner OOF scores do not reproduce tuning")
        inner_features.clear()
        f = prepare(data, cache, meta, train, cfg, name)
        if signature(f) != obj["preprocessor"]:
            raise ValueError("Outer train-only transform mismatch")
        seed_expected = cfg["seeds"][:1] if name.endswith("_lr") else cfg["seeds"]
        if [r["seed"] for r in obj["final"]] != seed_expected:
            raise ValueError("Missing final seed")
        for saved in obj["final"]:
            if not name.endswith("_lr"):
                check_training_trace(saved, obj["selected_param"]["epochs"], tune=False)
                training_traces += 1
            if saved["test_ids"] != data["sample_ids"][test].tolist() or saved[
                "preprocessor"
            ] != signature(f):
                raise ValueError("Final checkpoint population mismatch")
            if name.endswith("_lr"):
                scores = saved["state"].decision_function(
                    baseline_features(f, mode, name)[test]
                )
                gate = np.full(len(test), np.nan)
            else:
                model = build_model(
                    name, f, cfg, obj["selected_param"]["hidden"], mode=mode
                ).to(device)
                model.load_state_dict(saved["state"], strict=True)
                scores, gate, available = infer(model, f, test, mode, cfg, device)
                if not np.allclose(
                    gate, saved["gate"], rtol=1e-4, atol=2e-5, equal_nan=True
                ) or not np.array_equal(available, saved["available"]):
                    raise ValueError("Gate/availability replay mismatch")
                if name == "haced-internal" and not partial:
                    intervention, ref = mechanism_checks(
                        model, f, test, mode, cfg, device, fold, saved["seed"]
                    )
                    interventions.extend(intervention)
                    reference.extend(ref)
                del model
            if not np.allclose(scores, saved["logit"], rtol=1e-4, atol=2e-5):
                raise ValueError(f"Final replay mismatch: {name} {mode} fold {fold}")
            final_replays += 1
        hashes[str(path.relative_to(out))] = digest(path)
        rows.append(
            {
                "mode": mode,
                "model": name,
                "fold": fold + 1,
                "replayed_seeds": len(seed_expected),
            }
        )
        print(
            "Audited",
            pos + 1,
            "/",
            len(files),
            mode,
            name,
            "fold",
            fold + 1,
            flush=True,
        )
    if not partial:
        if audited_jobs != expected_jobs:
            raise ValueError("Incomplete model/mode/fold coverage")
        if interventions:
            pd.DataFrame(interventions).to_csv(
                out / "audit/gate_interventions.csv", index=False
            )
        if reference:
            pd.DataFrame(reference).to_csv(
                out / "audit/reference_prediction.csv", index=False
            )
    pd.DataFrame(rows).to_csv(out / "audit/replay_counts.csv", index=False)
    save_json(out / "audit/checkpoint_hashes.json", hashes)
    result = {
        "status": "partial_passed" if partial else "passed",
        "run_id": run["run_id"],
        "model_fold_jobs": len(files),
        "final_models_replayed": final_replays,
        "inner_fit_checks": inner_checks,
        "inner_models_replayed": inner_replays,
        "neural_training_traces_verified": training_traces,
        "patient_disjoint_inner_outer": True,
        "canonical_outer_coverage_verified": True,
        "target_excluded": True,
        "chronology_reconstructed": True,
        "unique_train_visit_transforms_verified": True,
        "inner_only_calibration_verified": True,
        "truncated_visits": meta["truncated_visits"],
        "reordered_history_samples": data.get("reordered_by_completion", 0),
        "clinical_validation": "pending",
    }
    save_json(
        out / ("audit/partial_validation.json" if partial else "audit/validation.json"),
        result,
    )
    print(json.dumps(result), flush=True)
