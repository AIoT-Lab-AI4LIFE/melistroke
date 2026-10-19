#!/usr/bin/env python3
"""Export true logits, fit on validation only, diagnose on untouched fold test.

Existing checkpoints/predictions are never overwritten. This is exploratory
calibration evaluation, not a clinical threshold recommendation or deployment.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.haced.calibration import apply_platt, fit_positive_platt, monotone_probabilities
from src.haced.clinical_features import file_sha, save_json
from src.haced.multihorizon import _binary_horizon_metrics, resolve_horizon_keys
from tools.evaluate_multihorizon_checkpoint import _load_config, evaluate_haced_fold
from tools.tune_haced_f1_thresholds import _choose_f1_threshold


def plot_calibration_summary(summary, target, folds, keys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("Brier", "ECE")):
        for i, (variant, label, color) in enumerate([
                ("RAW_05", "Original", "#42688e"), ("PLATT_PAV_05", "Validation calibration + PAV", "#1d946e")]):
            data = summary.xs(variant).reindex(keys)
            x = np.arange(len(data)) + (i - .5) * .35
            ax.bar(x, data[(metric, "mean")], width=.35,
                   yerr=data[(metric, "std")].fillna(0), capsize=3, label=label, color=color)
            ax.set_xticks(np.arange(len(data)), [k.replace("stroke_", "") for k in data.index])
        ax.set_title(f"{metric} (lower is better)")
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Calibration on outer test: {len(folds)} fold(s); fit uses validation only")
    fig.tight_layout()
    fig.savefig(target / "calibration.png", dpi=160)
    plt.close(fig)


def score_fold(val, test, keys):
    for frame in (val, test):
        if frame.idx.duplicated().any():
            raise ValueError("Duplicate calibration sample indices.")
        for key in keys:
            for prefix in ("y_true", "mask"):
                if not frame[f"{prefix}_{key}"].isin([0,1]).all():
                    raise ValueError("Invalid calibration labels/masks.")
            if not np.isfinite(frame[[f"prob_{key}", f"logit_{key}"]].to_numpy(float)).all():
                raise ValueError("Nonfinite calibration probabilities/logits.")
    if set(val.idx) & set(test.idx) or set(val.patient_id.astype(str)) & set(test.patient_id.astype(str)):
        raise ValueError("Calibration validation/test leakage.")
    parameters, rows, thresholds = {}, [], {}
    matrices = {}
    for name, frame in (("val", val), ("test", test)):
        matrices[name] = np.column_stack([frame[f"prob_{k}"].to_numpy(float) for k in keys])
        if not all(f"logit_{k}" in frame for k in keys):
            raise ValueError("True logits required: do not invert rounded/saturated probabilities.")
    cal_val, cal_test = [], []
    for key in keys:
        observed = val[f"mask_{key}"].eq(1)
        parameters[key] = fit_positive_platt(val.loc[observed, f"logit_{key}"], val.loc[observed, f"y_true_{key}"])
        cal_val.append(apply_platt(val[f"logit_{key}"], parameters[key]))
        cal_test.append(apply_platt(test[f"logit_{key}"], parameters[key]))
    cal_val, cal_test = np.column_stack(cal_val), np.column_stack(cal_test)
    variants = {
        "RAW_05": (matrices["val"], matrices["test"], False),
        "PLATT_05": (cal_val, cal_test, False),
        "PLATT_PAV_05": (monotone_probabilities(cal_val), monotone_probabilities(cal_test), False),
        "RAW_VAL_F1": (matrices["val"], matrices["test"], True),
        "PLATT_PAV_VAL_F1": (monotone_probabilities(cal_val), monotone_probabilities(cal_test), True),
    }
    predictions = test[[c for c in test if c in {"idx", "sample_id", "patient_id"} or
                             c.startswith(("y_true_", "mask_"))]].copy()
    for name, (vp, tp, tune_f1) in variants.items():
        for h, key in enumerate(keys):
            vm, tm = val[f"mask_{key}"].eq(1), test[f"mask_{key}"].eq(1)
            yv, yt = val.loc[vm, f"y_true_{key}"].to_numpy(int), test.loc[tm, f"y_true_{key}"].to_numpy(int)
            threshold = _choose_f1_threshold(yv, vp[vm, h])[0] if tune_f1 and np.unique(yv).size == 2 else .5
            thresholds[f"{name}/{key}"] = float(threshold)
            metric = _binary_horizon_metrics(yt, tp[tm, h], threshold)
            raw_z = test.loc[tm, f"logit_{key}"].to_numpy(float)
            if np.unique(yt).size == 2:
                metric["raw_logit_AUC"] = float(roc_auc_score(yt, raw_z))
                metric["raw_logit_AUPRC"] = float(average_precision_score(yt, raw_z))
            pred, y = tp[tm, h] >= threshold, yt.astype(bool)
            rows.append({"variant": name, "horizon": key, "threshold": threshold,
                         "TN": int((~pred & ~y).sum()), "FP": int((pred & ~y).sum()),
                         "FN": int((~pred & y).sum()), "TP": int((pred & y).sum()), **metric,
                         "cumulative_violation_rate": float((np.diff(tp, axis=1) < -1e-10).any(1).mean())})
            predictions[f"{name}_prob_{key}"] = tp[:, h]
            predictions[f"{name}_pred_{key}"] = (tp[:, h] >= threshold).astype(int)
    return rows, parameters, thresholds, predictions


def run(config_path, experiments, folds, output_dir=None):
    logger = logging.getLogger("calibration")
    for experiment in experiments:
        config, name = _load_config(config_path, experiment, None, None, "five_fold")
        source = Path(config["paths"]["root_output_dir"]) / name
        target = (Path(output_dir) / name if output_dir else source / "calibration_diagnostic")
        target.mkdir(parents=True, exist_ok=True)
        keys = [k for k in resolve_horizon_keys(config) if k in [f"stroke_{d}d" for d in config["task"]["primary_horizons_days"]]]
        all_rows, manifests = [], []
        for fold in folds:
            checkpoint = source / "models" / f"haced_fold_{fold}_best.pth"
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            signature = {"checkpoint_sha256": file_sha(checkpoint),
                         "cohort_sha256": file_sha(config["data"]["patients_jsonl"]),
                         "config": config, "export_version": 1, "fold": fold}
            frames = {}
            for partition in ("val", "test"):
                directory = target / "exports" / partition
                path = directory / f"preds_fold_{fold}.csv"
                receipt = directory / f"export_fold_{fold}.json"
                cached = json.loads(receipt.read_text()) if receipt.exists() else {}
                cache_matches = path.exists() and cached.get("signature", cached) == signature
                if cache_matches and "csv_sha256" in cached:
                    cache_matches = file_sha(path) == cached["csv_sha256"]
                if not cache_matches:
                    cfg = deepcopy(config)
                    cfg["_evaluation"] = {"export_logits": True, "log_every_batches": 100}
                    logger.info(f"{name} fold={fold} exporting {partition} true logits")
                    evaluate_haced_fold(config=cfg, exp_name=name, fold_id=fold, checkpoint_path=checkpoint,
                        output_dir=target / "evaluation" / partition, logger=logger,
                        save_val_from_checkpoint=False, prediction_partition=partition,
                        prediction_output_dir=directory)
                    save_json(receipt, {"signature": signature, "csv_sha256": file_sha(path)})
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                frames[partition] = pd.read_csv(path, dtype={"sample_id": str, "patient_id": str})
                if "csv_sha256" not in cached:
                    save_json(receipt, {"signature": signature, "csv_sha256": file_sha(path)})
            original_path = source / "predictions" / f"preds_fold_{fold}.csv"
            if original_path.exists():
                original = pd.read_csv(original_path, dtype={"sample_id": str, "patient_id": str}).sort_values("idx")
                exported = frames["test"].sort_values("idx")
                identity = ["idx", "sample_id", "patient_id"] + [f"{p}_{k}" for k in keys for p in ("y_true", "mask")]
                pd.testing.assert_frame_equal(original[identity].reset_index(drop=True),
                                              exported[identity].reset_index(drop=True), check_dtype=False)
                np.testing.assert_allclose(original[[f"prob_{k}" for k in keys]],
                                           exported[[f"prob_{k}" for k in keys]], atol=1e-7, rtol=1e-6)
            rows, parameters, thresholds, predictions = score_fold(frames["val"], frames["test"], keys)
            for row in rows:
                row["fold"] = fold
            all_rows.extend(rows)
            predictions.to_csv(target / f"calibrated_predictions_fold_{fold}.csv", index=False)
            save_json(target / f"calibrator_fold_{fold}.json", {"parameters": parameters,
                "validation_thresholds": thresholds, "provenance": signature,
                "fit_partition": "val", "test_used_for_fitting": False})
            manifests.append(signature)
            pd.DataFrame(all_rows).to_csv(target / "metrics_by_fold.csv", index=False)
        frame = pd.DataFrame(all_rows)
        metrics = ["AUC", "AUPRC", "Brier", "ECE", "F1", "Precision", "Recall", "Recall_at_FPR_20"]
        summary = frame.groupby(["variant", "horizon"])[metrics].agg(["mean", "std"])
        summary.to_csv(target / "summary_by_horizon.csv")
        plot_calibration_summary(summary, target, folds, keys)
        macro = frame.groupby(["variant", "fold"])[metrics].mean().groupby("variant").agg(["mean", "std"])
        macro.to_csv(target / "summary_macro.csv")
        save_json(target / "manifest.json", {"experiment": experiment, "folds": folds,
                  "complete_5fold": sorted(folds) == [1,2,3,4,5], "exports": manifests})
        (target / "report.md").write_text(
            "# Validation-only calibration diagnostic\n\n" + macro.to_string() +
            "\n\nPositive-slope Platt is fitted separately within each validation fold; "
            "F1 thresholds also use validation only. RAW_05 is the untouched model at 0.5. "
            "PAV projects cumulative 7/30/90d probabilities without labels and may change ranking. "
            "True-logit AUC/AP are also saved to distinguish numerical recovery of sigmoid-saturated "
            "score ties from genuine model improvement. "
            "F1 changes after threshold tuning are not evidence of better representation. "
            "Small validation sets, previously inspected test data and non-independent repeated encounters "
            "limit conclusions. Not a clinically approved operating point.\n")
        print(f"\n{name}\n{macro.to_string()}\nArtifacts: {target}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/haced_stroke_internal_admission.yaml")
    p.add_argument("--experiments", nargs="+", default=["scratch_phobert", "m1_time", "m1_time_struct"])
    p.add_argument("--folds", nargs="+", type=int, default=[1,2,3,4,5])
    p.add_argument("--output-dir")
    args = p.parse_args()
    if len(set(args.folds)) != len(args.folds) or any(f not in range(1,6) for f in args.folds):
        p.error("--folds must be unique values 1..5")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.config, args.experiments, args.folds, args.output_dir)
