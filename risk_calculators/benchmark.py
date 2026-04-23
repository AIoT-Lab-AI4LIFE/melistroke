from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from risk_calculators.factory import CalculatorFactory
from risk_calculators.feature_extractor import extract_formula_features, load_patient_records
from risk_calculators.metrics import compute_binary_metrics
from src.sequence.benchmark_cv import (
    iter_grouped_cv_splits,
    save_metric_summary,
    save_test_metrics_and_confusion_matrix,
)


def run_formula_benchmark(config: dict, experiment: str, logger) -> dict:
    exp_cfg = config["experiments"][experiment]
    calc_type = exp_cfg["calculator"]["type"]
    calculator = CalculatorFactory.create(calc_type)

    patients_path = config["data"]["patients_jsonl"]
    records = load_patient_records(patients_path)
    feature_df = pd.DataFrame(extract_formula_features(rec) for rec in records)
    y = feature_df["y_true"].to_numpy(dtype=np.int64)
    groups = feature_df["patient_id"].to_numpy(dtype=np.int64)

    output_dir = Path(config["paths"]["root_output_dir"]) / experiment
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    _save_protocol_snapshot(
        output_dir=output_dir,
        config=config,
        experiment=experiment,
        calculator_type=calc_type,
        patients_path=patients_path,
    )

    fold_metrics: list[dict] = []
    cv_cfg = config["cv"]
    splits = iter_grouped_cv_splits(
        y=y,
        groups=groups,
        n_folds=int(cv_cfg["n_folds"]),
        val_ratio=float(cv_cfg["val_ratio"]),
        random_state=int(cv_cfg["random_state"]),
        strategy=str(cv_cfg.get("strategy", "stratified")),
    )

    for fold in splits:
        fold_dir = output_dir / f"fold_{fold.fold_id}"
        pred_dir = fold_dir / "predictions"
        res_dir = fold_dir / "results"
        pred_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)

        val_df = _score_split(feature_df.iloc[fold.val_idx].copy(), calculator)
        test_df = _score_split(feature_df.iloc[fold.test_idx].copy(), calculator)

        val_scorable = val_df[val_df["scorable"]].copy()
        test_scorable = test_df[test_df["scorable"]].copy()
        test_metrics = compute_binary_metrics(
            test_scorable["y_true"].to_numpy(dtype=np.int64),
            test_scorable["risk_score"].to_numpy(dtype=np.float32),
            test_scorable["pred_label"].to_numpy(dtype=np.int64),
        )

        eligible_count = int(test_df["eligible"].sum())
        scorable_count = int(test_df["scorable"].sum())
        total_count = int(len(test_df))
        fold_summary = {
            **test_metrics,
            "Coverage": float(scorable_count / total_count) if total_count else 0.0,
            "EligibleFraction": float(eligible_count / total_count) if total_count else 0.0,
            "ScorableRateWithinEligible": (
                float(scorable_count / eligible_count) if eligible_count else 0.0
            ),
            "EligibleCount": eligible_count,
            "ScorableCount": scorable_count,
            "TotalCount": total_count,
            "ValScorableCount": int(len(val_scorable)),
        }
        fold_metrics.append(fold_summary)

        save_test_metrics_and_confusion_matrix(
            fold_summary,
            fold_id=fold.fold_id,
            fold_res_dir=str(res_dir),
            task_num_classes=2,
        )
        _save_prediction_split(pred_dir / f"val_predictions_fold_{fold.fold_id}.csv", val_df)
        _save_prediction_split(
            pred_dir / f"test_predictions_fold_{fold.fold_id}.csv",
            test_df,
        )

        logger.info(
            "Fold %s | %s | val_scorable=%s | test_scorable=%s/%s | "
            "AUC=%.4f | F1=%.4f | Acc=%.4f | Precision=%.4f | Recall=%.4f | Coverage=%.4f",
            fold.fold_id,
            calculator.get_name(),
            len(val_scorable),
            scorable_count,
            total_count,
            fold_summary["AUC"],
            fold_summary["F1"],
            fold_summary["Accuracy"],
            fold_summary["Precision"],
            fold_summary["Recall"],
            fold_summary["Coverage"],
        )

    summary = save_metric_summary(fold_metrics, str(output_dir))
    logger.info("Saved final summary to %s", output_dir / "final_summary.json")
    return summary


def _score_split(split_df: pd.DataFrame, calculator) -> pd.DataFrame:
    rows = []
    for row in split_df.to_dict(orient="records"):
        result = calculator.calculate_result(row)
        rows.append(
            {
                **row,
                "calculator_name": result.name,
                "eligible": bool(result.eligible),
                "scorable": bool(result.eligible and result.scorable),
                "score": result.score,
                "risk_score": result.risk_score,
                "pred_label": result.default_pred,
                "missing_fields": "|".join(result.missing_fields),
                "assumptions": "|".join(result.assumptions),
                "components_json": json.dumps(result.components, sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def _save_prediction_split(path: Path, frame: pd.DataFrame) -> None:
    export_cols = [
        "patient_id",
        "label_visit_id",
        "y_true",
        "eligible",
        "scorable",
        "score",
        "risk_score",
        "pred_label",
        "age",
        "sex",
        "systolic_bp",
        "diastolic_bp",
        "bmi",
        "hba1c",
        "total_cholesterol",
        "ldl_c",
        "hypertension_treatment",
        "hypertension",
        "heart_failure",
        "diabetes",
        "atrial_fibrillation",
        "prior_stroke_tia",
        "vascular_disease",
        "cardiovascular_disease",
        "lvh",
        "smoking_status",
        "missing_fields",
        "assumptions",
        "components_json",
    ]
    available_cols = [col for col in export_cols if col in frame.columns]
    frame.loc[:, available_cols].to_csv(path, index=False)


def _save_protocol_snapshot(
    output_dir: Path,
    config: dict,
    experiment: str,
    calculator_type: str,
    patients_path: str,
) -> None:
    payload = {
        "experiment": experiment,
        "calculator_type": calculator_type,
        "patients_jsonl": patients_path,
        "cv": config.get("cv", {}),
        "protocol": {
            "snapshot_anchor": "label_visit_vn_for_measurements",
            "history_scope": "input_visits_only_for_chronic_flags",
            "measurement_fallback": "carry_forward_latest_history_value",
            "threshold_selection": "no_tuning_default_formula_rule",
            "test_metrics_scope": "eligible_and_scorable_subset_only",
            "default_decision_rules": {
                "framingham": "risk_score >= 0.5",
                "brain_care": "risk_score >= 0.5",
                "cha2ds2_vasc": "male >= 2, female >= 3",
            },
        },
    }
    with (output_dir / "protocol.json").open("w") as handle:
        json.dump(payload, handle, indent=2)
