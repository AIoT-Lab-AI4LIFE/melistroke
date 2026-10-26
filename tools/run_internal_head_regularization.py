#!/usr/bin/env python3
"""M2H follow-up: stronger regularization, using verified full caches read-only.

Fit TRAIN only, choose one common C on VAL macro AP, then evaluate TEST.
No backbone construction/extraction, new features, weighting or resampling.
The original M2H head is replayed as a fixed reference, not re-selected.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
import logging
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# This import sets BLAS thread limits before importing numpy/sklearn.
from tools.run_internal_head_probe import (
    FrozenLinearHead, _partition_indices, extract_fold, file_sha, load_npz,
    prediction_frame, run_fold, save_json, summarize,
)
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
import yaml


def resolve_settings(raw):
    base = deepcopy(raw["head_probe"])
    experiment = deepcopy(raw["head_probe_regularization"])
    allowed = {"run_name", "reference_run", "folds", "c_grid", "max_iter", "tolerance", "selection"}
    if set(experiment) - allowed:
        raise ValueError(f"Unsupported regularization settings: {sorted(set(experiment)-allowed)}")
    settings = {**base, **{k: v for k, v in experiment.items() if k != "reference_run"}}
    grid = np.asarray(settings["c_grid"], float)
    original = np.asarray(base["c_grid"], float)
    if not len(grid) or not np.isfinite(grid).all() or (grid <= 0).any():
        raise ValueError("Positive finite c_grid required.")
    if not set(original).issubset(grid) or grid.min() >= original.min() or grid.max() > original.max():
        raise ValueError("Extend the original grid toward smaller C only; retain every original C.")
    if settings.get("selection") != "validation_macro_AUPRC" or settings.get("class_weight") is not None:
        raise ValueError("Use validation_macro_AUPRC with no class/group weighting.")
    if int(settings["max_iter"]) < 1 or not np.isfinite(settings["tolerance"]) or settings["tolerance"] <= 0:
        raise ValueError("Positive max_iter/tolerance required.")
    reference = Path(experiment["reference_run"])
    return settings, (ROOT/reference).resolve()


def preflight_reference(reference, base_settings):
    status = json.loads((reference/"status.json").read_text())
    manifest = json.loads((reference/"run_manifest.json").read_text())
    if status.get("complete_5fold") is not True or status.get("smoke") is not False or status.get("completed_folds") != [1, 2, 3, 4, 5]:
        raise ValueError("A completed, non-smoke five-fold original M2H run is required.")
    if manifest.get("settings") != base_settings or manifest.get("smoke") is not False:
        raise ValueError("Original M2H settings differ from head_probe; restore the original settings.")
    for fold in range(1, 6):
        for part in ("train", "val", "test"):
            for suffix in ("npz", "json"):
                path = reference/f"representation_cache/fold_{fold}/{part}.{suffix}"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing read-only cache: {path}; no encoder fallback is permitted.")
        for suffix in ("npz", "json"):
            if not (reference/f"models/linear_head_fold_{fold}.{suffix}").is_file():
                raise FileNotFoundError(f"Missing original M2H head/receipt, fold {fold}.")


def load_reference_head(reference, fold, signature, parts, keys):
    path = reference/f"models/linear_head_fold_{fold}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["source"] != signature or receipt["state_sha256"] != file_sha(path):
        raise ValueError("Original probe state/checkpoint/cache provenance changed.")
    if (receipt.get("fit_partition") != "train" or receipt.get("selection_partition") != "val"
            or receipt.get("test_used_for_selection") is not False or receipt.get("backbone_updated") is not False):
        raise ValueError("Invalid original probe training provenance.")
    head = FrozenLinearHead.from_arrays(load_npz(path))
    if head.C != receipt["selected_C"] or not head.supported.all():
        raise ValueError("Original C/support metadata inconsistent.")
    for part in ("val", "test"):
        expected = pd.read_csv(reference/f"calibration_diagnostic/exports/{part}/preds_fold_{fold}.csv",
                               dtype={"sample_id": str, "patient_id": str})
        actual = prediction_frame(parts[part], head.decision_function(parts[part]["features"]), keys)
        identity = ["idx", "sample_id", "patient_id", "prior_acute", "history_length", "has_labs"]
        identity += [f"{prefix}_{key}" for key in keys for prefix in ("y_true", "mask")]
        pd.testing.assert_frame_equal(actual[identity], expected[identity], check_dtype=False)
        for prefix in ("logit", "prob"):
            columns = [f"{prefix}_{key}" for key in keys]
            np.testing.assert_allclose(actual[columns], expected[columns], atol=1e-11, rtol=1e-11)
    return head, receipt


def smoke_subset(parts, count, fold):
    out = {}
    for j, (name, part) in enumerate(parts.items()):
        indices = _partition_indices(np.arange(len(part["idx"])), count, 42+fold*10+j)
        out[name] = {key: value[indices] for key, value in part.items()}
    return out


def check_reference_calibration(reference, output, fold):
    """Full-data replay must reproduce the archived baseline decisions too."""
    old = reference/"calibration_diagnostic"
    new = output/"original_probe_calibration"
    a = json.loads((old/f"calibrator_fold_{fold}.json").read_text())
    b = json.loads((new/f"calibrator_fold_{fold}.json").read_text())
    if a["parameters"] != b["parameters"] or a["validation_thresholds"] != b["validation_thresholds"]:
        raise ValueError("Original M2H validation calibration/threshold replay changed.")
    pd.testing.assert_frame_equal(
        pd.read_csv(old/f"calibrated_predictions_fold_{fold}.csv"),
        pd.read_csv(new/f"calibrated_predictions_fold_{fold}.csv"), rtol=1e-11, atol=1e-11)


def partition_diagnostics(parts, keys, new_head, original_head, fold):
    rows = []
    for partition, part in parts.items():
        for model, head in (("SOURCE_M1", None), ("ORIGINAL_PROBE", original_head), ("LINEAR_PROBE", new_head)):
            logits = part["source_logits"] if head is None else head.decision_function(part["features"])
            for j, key in enumerate(keys):
                observed = part["masks"][:, j].astype(bool)
                y, z = part["labels"][observed, j], logits[observed, j]
                two_classes = np.unique(y).size == 2
                rows.append({"fold": fold, "partition": partition, "model": model, "horizon": key,
                    "n": len(y), "positive": int(y.sum()), "C": head.C if head else np.nan,
                    "coef_L2": float(np.linalg.norm(head.coef[j])) if head else np.nan,
                    "AUC": roc_auc_score(y, z) if two_classes else np.nan,
                    "AUPRC": average_precision_score(y, z) if two_classes else np.nan,
                    "NLL": float(np.mean(np.logaddexp(0., z)-y*z)) if len(y) else np.nan,
                    "Brier_raw": float(np.mean((expit(z)-y)**2)) if len(y) else np.nan})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/haced_stroke_internal_admission.yaml")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=24)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    raw = yaml.safe_load(config_path.read_text())
    settings, reference = resolve_settings(raw)
    folds = sorted(args.folds if args.folds is not None else settings["folds"])
    if not folds or len(folds) != len(set(folds)) or any(f not in range(1, 6) for f in folds):
        parser.error("Unique folds 1..5 required.")
    if args.smoke_samples < 4:
        parser.error("--smoke-samples must be >=4")
    preflight_reference(reference, raw["head_probe"])
    from tools.evaluate_multihorizon_checkpoint import _load_config
    cfg, _ = _load_config(str(config_path), settings["source_experiment"], None, None, "five_fold")
    output = args.output_dir or Path(cfg["paths"]["root_output_dir"])/settings["run_name"]
    if args.smoke:
        output = output.with_name(output.name+"_smoke")
    output = output.resolve()
    source = (ROOT/Path(settings["checkpoint_template"].format(fold=folds[0]))).resolve().parent.parent
    for protected in (reference, source):
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError("Output must be separate from original M1/M2H runs and their parents.")
    receipt = {"version": "m2h_stronger_regularization_v1", "config_sha256": file_sha(config_path),
        "settings": settings, "reference_run": str(reference), "smoke": args.smoke,
        "smoke_samples": args.smoke_samples if args.smoke else 0,
        "code_sha256": {str(p.relative_to(ROOT)): file_sha(p) for p in (
            Path(__file__).resolve(), ROOT/"tools/run_internal_head_probe.py", ROOT/"src/haced/head_probe.py")},
        "reference_manifest_sha256": file_sha(reference/"run_manifest.json"),
        "reference_heads": {str(f): file_sha(reference/f"models/linear_head_fold_{f}.npz") for f in range(1, 6)}}
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("head_regularization"); logger.setLevel(logging.INFO); logger.propagate = False
    with (output/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another regularization process owns {output}") from exc
        manifest = output/"run_manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != receipt:
            raise ValueError("Config/code/reference changed; use a new output directory.")
        save_json(manifest, receipt)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.StreamHandler(), logging.FileHandler(output/"run.log")):
            handler.setFormatter(formatter); logger.addHandler(handler)
        try:
            started = time.perf_counter()
            save_json(output/"status.json", {"state": "running", "complete_5fold": False, "smoke": args.smoke})
            logger.info("READ-ONLY full cache: %s | C grid=%s | no GPU/model extraction", reference, settings["c_grid"])
            for fold in folds:
                logger.info("[Fold %d/5] Validate full cache, source replay and original probe", fold)
                parts, keys, signature, replay = extract_fold(cfg, settings, fold, reference, 0, logger, require_cache=True)
                original, original_receipt = load_reference_head(reference, fold, signature, parts, keys)
                if args.smoke:
                    parts = smoke_subset(parts, args.smoke_samples, fold)
                logger.info("[Fold %d/5] Fit TRAIN only; select common C using VAL macro AP", fold)
                run_fold(parts, keys, settings, fold, output, signature, replay,
                         reference_head=original, reference_receipt=original_receipt)
                if not args.smoke:
                    check_reference_calibration(reference, output, fold)
                state = output/f"models/linear_head_fold_{fold}.npz"
                head = FrozenLinearHead.from_arrays(load_npz(state))
                partition_diagnostics(parts, keys, head, original, fold).to_csv(
                    output/f"results/partition_diagnostics_fold_{fold}.csv", index=False)
                selection = json.loads(state.with_suffix(".json").read_text())
                selected = next(row for row in selection["search"] if row["selected"])
                save_json(output/f"results/regularization_complete_fold_{fold}.json", {
                    "fold": fold, "original_C": original.C, "selected_C": head.C,
                    "selected_at_grid_min": head.C == min(settings["c_grid"]),
                    "selected_at_grid_max": head.C == max(settings["c_grid"]),
                    "validation_macro_AUPRC": selected["validation_macro_AUPRC"],
                    "cache_recomputed": False, "test_used_for_selection": False})
                logger.info("[Fold %d/5] Complete | original C=%g | new C=%g | validation AP=%.5f",
                            fold, original.C, head.C, selected["validation_macro_AUPRC"])
                del parts
            completed = sorted(int(p.stem.split("_")[-1]) for p in (output/"results").glob("regularization_complete_fold_*.json"))
            summarize(output, completed, args.smoke, include_original=True)
            pd.concat([pd.read_csv(output/f"results/partition_diagnostics_fold_{f}.csv") for f in completed]).to_csv(
                output/"partition_diagnostics.csv", index=False)
            selections = [json.loads((output/f"results/regularization_complete_fold_{f}.json").read_text()) for f in completed]
            pd.DataFrame(selections).to_csv(output/"regularization_selection_by_fold.csv", index=False)
            status = json.loads((output/"status.json").read_text())
            status.update(state="complete", reference_run=str(reference), cache_recomputed=False,
                          elapsed_seconds=time.perf_counter()-started)
            save_json(output/"status.json", status)
            logger.info("Complete folds=%s | full_5fold=%s | elapsed=%.1fs | report=%s",
                        completed, status["complete_5fold"], status["elapsed_seconds"], output/"report.html")
        except Exception:
            save_json(output/"status.json", {"state": "failed", "complete_5fold": False, "smoke": args.smoke})
            logger.exception("Failed; original run untouched. Rerun the same command after resolving the error.")
            raise
        finally:
            for handler in list(logger.handlers):
                handler.close(); logger.removeHandler(handler)


if __name__ == "__main__":
    main()
