#!/usr/bin/env python3
"""Tune per-horizon HACED thresholds on fold validation, score on outer test.

Thresholds are chosen independently for each active horizon by maximizing
validation F1, then frozen and evaluated on that fold's untouched test split.
The tool also writes a comparison table retaining only original/tuned PhoBERT
among HACED variants, alongside learned baselines and risk calculators.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.haced.multihorizon import _binary_horizon_metrics


HORIZONS = ("stroke_7d", "stroke_30d", "stroke_90d")
PHOBERT_RUN = "HACED_Internal_Admission_PhoBERT_Scratch_5Fold"
METRICS = (
    "F1",
    "Precision",
    "Recall",
    "AUC",
    "AUPRC",
    "Brier",
    "ECE",
    "Recall_at_FPR_5",
    "Recall_at_FPR_10",
    "Recall_at_FPR_20",
)


def _read_fold(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    frame = pd.read_csv(path)
    required = {"idx", "sample_id", "patient_id"}
    for horizon in HORIZONS:
        required.update(
            {
                f"y_true_{horizon}",
                f"mask_{horizon}",
                f"prob_{horizon}",
            }
        )
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if frame["idx"].duplicated().any():
        raise ValueError(f"Duplicate sample indices in {path}")
    return frame


def _choose_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Return the best validation F1 threshold; ties prefer fewer alerts."""
    y_true = np.asarray(y_true, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    if y_true.size == 0 or np.unique(y_true).size != 2:
        raise ValueError("Threshold tuning requires both classes in validation labels.")
    if not np.isfinite(score).all():
        raise ValueError("Non-finite validation scores encountered.")

    # A cutoff at the minimum predicts all positive; nextafter(max, +inf)
    # supplies the all-negative option. Testing unique scores is equivalent to
    # sweeping every distinct binary prediction set under score >= threshold.
    candidates = np.unique(score)
    candidates = np.append(candidates, np.nextafter(candidates[-1], np.inf))
    best_f1 = -1.0
    best_threshold = float(candidates[0])
    for threshold in candidates:
        prediction = (score >= threshold).astype(np.int64)
        value = float(f1_score(y_true, prediction, zero_division=0))
        if value > best_f1 + 1e-12 or (
            abs(value - best_f1) <= 1e-12 and threshold > best_threshold
        ):
            best_f1 = value
            best_threshold = float(threshold)
    return best_threshold, best_f1


def _metric_summary(rows: list[dict]) -> dict:
    frame = pd.DataFrame(rows)
    summary: dict[str, dict[str, float]] = {}
    for column in frame.columns:
        if column == "fold":
            continue
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        summary[column] = {
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "std": float(np.std(finite)) if finite.size else float("nan"),
        }
    return summary


def _load_summary(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing experiment summary: {path}")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def build_comparison(results_root: Path, tuned_summary: dict, output_path: Path) -> None:
    rows = []
    original_summary = None
    for summary_path in sorted(results_root.glob("*/final_summary.json")):
        run = summary_path.parent.name
        if run.startswith("HACED_") and run != PHOBERT_RUN:
            continue
        summary = _load_summary(summary_path)
        if run == PHOBERT_RUN:
            original_summary = summary
            display_name = "HACED PhoBERT (threshold=0.5)"
        elif run.startswith("Baseline_"):
            display_name = run.removeprefix("Baseline_Internal_AdmissionV3_").removesuffix("_5Fold")
            display_name = f"Baseline {display_name}"
        elif run.startswith("RiskCalc_"):
            display_name = run.removeprefix("RiskCalc_Internal_AdmissionV3_").removesuffix("_5Fold")
            display_name = f"RiskCalc {display_name}"
        else:
            continue
        row = {"experiment": display_name}
        for metric in METRICS:
            value = summary.get(f"macro_{metric}", {})
            row[f"macro_{metric}_mean"] = value.get("mean", float("nan"))
            row[f"macro_{metric}_std"] = value.get("std", float("nan"))
        sample_value = summary.get("samples", {})
        row["samples_mean"] = sample_value.get("mean", float("nan"))
        row["samples_std"] = sample_value.get("std", float("nan"))
        rows.append(row)

    if original_summary is None:
        raise FileNotFoundError(
            f"Could not find {PHOBERT_RUN}/final_summary.json under {results_root}"
        )

    tuned_row = {"experiment": "HACED PhoBERT (F1-tuned on validation)"}
    for metric in METRICS:
        # Ranking/calibration metrics do not depend on the binary cutoff.
        source = original_summary.get(f"macro_{metric}", {})
        tuned = tuned_summary.get(f"macro_{metric}", {})
        if metric in {"F1", "Precision", "Recall"}:
            source = tuned
        tuned_row[f"macro_{metric}_mean"] = source.get("mean", float("nan"))
        tuned_row[f"macro_{metric}_std"] = source.get("std", float("nan"))
    tuned_row["samples_mean"] = original_summary.get("samples", {}).get("mean", float("nan"))
    tuned_row["samples_std"] = original_summary.get("samples", {}).get("std", float("nan"))

    # Place tuned PhoBERT next to its fixed-0.5 reference.
    phobert_index = next(i for i, row in enumerate(rows) if row["experiment"] == "HACED PhoBERT (threshold=0.5)")
    rows.insert(phobert_index + 1, tuned_row)
    pd.DataFrame(rows).to_csv(output_path, index=False)


def tune_and_evaluate(validation_dir: Path, test_dir: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds_rows: list[dict] = []
    test_metric_rows: list[dict] = []
    test_horizon_rows: list[dict] = []
    tuned_oof_rows: list[pd.DataFrame] = []

    for fold_id in range(1, 6):
        val = _read_fold(validation_dir / f"preds_fold_{fold_id}.csv")
        test = _read_fold(test_dir / "predictions" / f"preds_fold_{fold_id}.csv")
        if set(val["idx"].astype(int)) & set(test["idx"].astype(int)):
            raise ValueError(f"Fold {fold_id}: validation and test sample indices overlap.")
        if "patient_id" in val and "patient_id" in test:
            overlap = set(val["patient_id"].dropna()) & set(test["patient_id"].dropna())
            if overlap:
                raise ValueError(f"Fold {fold_id}: validation and test patients overlap.")

        fold_metric_values: dict[str, list[float]] = {metric: [] for metric in METRICS}
        tuned_test = test.copy()
        for horizon in HORIZONS:
            mask_val = val[f"mask_{horizon}"].to_numpy(dtype=bool)
            y_val = val.loc[mask_val, f"y_true_{horizon}"].to_numpy(dtype=np.int64)
            s_val = val.loc[mask_val, f"prob_{horizon}"].to_numpy(dtype=np.float64)
            threshold, val_f1 = _choose_f1_threshold(y_val, s_val)

            mask_test = test[f"mask_{horizon}"].to_numpy(dtype=bool)
            y_test = test.loc[mask_test, f"y_true_{horizon}"].to_numpy(dtype=np.int64)
            s_test = test.loc[mask_test, f"prob_{horizon}"].to_numpy(dtype=np.float64)
            metrics = _binary_horizon_metrics(y_test, s_test, threshold)
            test_horizon_rows.append(
                {
                    "fold": fold_id,
                    "horizon": horizon,
                    "threshold": threshold,
                    "validation_best_F1": val_f1,
                    **{metric: metrics.get(metric, float("nan")) for metric in METRICS},
                }
            )
            for metric in METRICS:
                fold_metric_values[metric].append(float(metrics.get(metric, float("nan"))))
            thresholds_rows.append(
                {
                    "fold": fold_id,
                    "horizon": horizon,
                    "n_validation": int(mask_val.sum()),
                    "validation_positives": int(y_val.sum()),
                    "threshold": threshold,
                    "validation_best_F1": val_f1,
                    "n_test": int(mask_test.sum()),
                }
            )
            tuned_test[f"threshold_{horizon}"] = threshold
            tuned_test[f"y_pred_tuned_{horizon}"] = (
                tuned_test[f"prob_{horizon}"].to_numpy(dtype=np.float64) >= threshold
            ).astype(np.int64)
        fold_metrics = {"fold": fold_id}
        for metric, values in fold_metric_values.items():
            finite = np.asarray(values, dtype=np.float64)
            finite = finite[np.isfinite(finite)]
            fold_metrics[f"macro_{metric}"] = (
                float(finite.mean()) if finite.size else float("nan")
            )
        test_metric_rows.append(fold_metrics)
        tuned_oof_rows.append(tuned_test)

    thresholds_frame = pd.DataFrame(thresholds_rows)
    thresholds_frame.to_csv(output_dir / "thresholds_by_fold.csv", index=False)
    pd.DataFrame(test_horizon_rows).to_csv(
        output_dir / "test_metrics_by_horizon.csv", index=False
    )

    fold_frame = pd.DataFrame(test_metric_rows)
    fold_frame.to_csv(output_dir / "tuned_test_metrics_by_fold.csv", index=False)
    summary = _metric_summary(test_metric_rows)
    (output_dir / "tuned_test_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8"
    )
    pd.concat(tuned_oof_rows, ignore_index=True).to_csv(
        output_dir / "tuned_test_predictions.csv", index=False
    )

    # Include the original fixed-threshold score as a sanity check, then make
    # the requested comparative table from all existing five-fold summaries.
    build_comparison(
        test_dir.parent,
        summary,
        output_dir / "comparison_5fold.csv",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-pred-dir",
        type=Path,
        default=Path(
            "results/haced/stroke_internal_admission_v3/"
            "HACED_Internal_Admission_PhoBERT_Scratch_5Fold/threshold_validation_predictions"
        ),
    )
    parser.add_argument(
        "--test-run-dir",
        type=Path,
        default=Path(
            "results/haced/stroke_internal_admission_v3/"
            "HACED_Internal_Admission_PhoBERT_Scratch_5Fold"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/haced/stroke_internal_admission_v3/"
            "HACED_Internal_Admission_PhoBERT_F1ThresholdTuned_5Fold"
        ),
    )
    args = parser.parse_args()
    summary = tune_and_evaluate(args.validation_pred_dir, args.test_run_dir, args.output_dir)
    print(f"Wrote threshold-tuned results under {args.output_dir}")
    for metric in ("macro_F1", "macro_Precision", "macro_Recall", "macro_AUC", "macro_AUPRC"):
        item = summary[metric]
        print(f"{metric}: {item['mean']:.4f} ± {item['std']:.4f}")


if __name__ == "__main__":
    main()
