#!/usr/bin/env python
"""Evaluate clinical stroke-risk scores on an internal HACED cohort.

The scores require no training. They nevertheless use the exact cohort,
history truncation, label masks, patient-grouped five-fold test partitions and
metric implementation used by HACED and the learned baselines.

    python run_risk_calculators.py --selftest
    python run_risk_calculators.py --config configs/baselines_stroke_internal_admission_v3.yaml
    python run_risk_calculators.py --config configs/baselines_stroke_internal_postdischarge_v3_1.yaml --calculator framingham

The formulas do not estimate the present task's 7/30/90-day probability:
Framingham is a 10-year primary-prevention score, CHA2DS2-VASc is an AF-only
point score, and the available Brain Care implementation is an observed-item
proxy. Consequently only discrimination/ranking metrics are valid here;
calibration and a universal 0.5-threshold classification are deliberately
written as NaN and documented in each run's calculator_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "4")

import numpy as np
import pandas as pd
import yaml

from src.risk_calculators.factory import CalculatorFactory
from src.risk_calculators.feature_extractor import extract_history_only_features
from src.risk_calculators.internal_adapter import (
    adapt_record,
    has_documented_antihypertensive_treatment,
    resolve_vietnamese_smoking,
)


CALCULATORS = ("framingham", "cha2ds2_vasc", "brain_care")
RISK_SCALE = {"cha2ds2_vasc": 9.0}
FORMULA_FEATURES = (
    "age", "sex", "systolic_bp", "diastolic_bp", "bmi", "hba1c",
    "total_cholesterol", "ldl_c", "hypertension_treatment", "hypertension",
    "heart_failure", "diabetes", "atrial_fibrillation", "prior_stroke_tia",
    "prior_stroke", "prior_tia",
    "vascular_disease", "cardiovascular_disease", "lvh", "smoking_status",
)
NONCOMPARABLE_METRICS = ("Brier", "ECE", "F1", "Precision", "Recall")

DEFAULT_SPECS = {
    "framingham": {
        "factory_name": "framingham",
        "run_name": "RiskCalc_Internal_Framingham_5Fold",
        "original_target": "10-year first-stroke risk",
        "intended_population": "age 55-84 and stroke-free at baseline",
        "score_interpretation": "rank_only_for_7d_30d_90d",
        "calibration_meaningful": False,
    },
    "cha2ds2_vasc": {
        "factory_name": "cha2ds2_vasc",
        "run_name": "RiskCalc_Internal_CHA2DS2VASc_5Fold",
        "original_target": "thromboembolic-risk point score in atrial fibrillation",
        "intended_population": "patients with documented atrial fibrillation",
        "score_interpretation": "rank_only_for_7d_30d_90d",
        "calibration_meaningful": False,
    },
    "brain_care": {
        "factory_name": "brain_care",
        "run_name": "RiskCalc_Internal_BrainCareObservedProxy_5Fold",
        "original_target": "modifiable brain-health score, not an event probability",
        "intended_population": "observed-component proxy; incomplete versus the 12-component score",
        "score_interpretation": "rank_only_for_7d_30d_90d",
        "calibration_meaningful": False,
    },
}


def resolve_specs(config: dict) -> dict[str, dict]:
    configured = config.get("risk_calculators") or {}
    return {
        name: {**DEFAULT_SPECS[name], **dict(configured.get(name) or {})}
        for name in CALCULATORS
    }


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str, _seen: set[Path] | None = None) -> dict:
    """Load a YAML config with optional relative ``extends`` support."""
    config_path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if config_path in seen:
        raise ValueError(f"Config inheritance cycle detected at {config_path}")
    seen.add(config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    parent_name = raw.pop("extends", None)
    if not parent_name:
        return raw
    parent_path = Path(str(parent_name))
    if not parent_path.is_absolute():
        parent_path = config_path.parent / parent_path
    return _deep_merge(load_config(str(parent_path), seen), raw)


def patient_features(record: dict) -> dict:
    """Adapt an internal record, then use the leakage-safe history extractor."""
    adapted = adapt_record(record)
    features = extract_history_only_features(adapted)
    status = resolve_vietnamese_smoking(record, features.get("smoking_status"))
    features["smoking_status"] = status
    features["current_smoker"] = (
        True if status == "current" else False if status == "former_or_never" else None
    )
    features["hypertension_treatment_documented"] = (
        has_documented_antihypertensive_treatment(record)
    )
    visits = list(adapted.get("input_visits", []) or [])
    latest_medications = visits[-1].get("medications", []) if visits else []
    features["hypertension_treatment_inferred_from_note"] = any(
        medication.get("source") == "history_note_exact_name"
        for medication in latest_medications
    )
    return features


def score_all(
    records: list[dict],
    horizon_keys: list[str],
    specs: dict[str, dict] | None = None,
) -> pd.DataFrame:
    specs = specs or DEFAULT_SPECS
    rows = []
    for idx, record in enumerate(records):
        features = patient_features(record)
        row = {
            "idx": idx,
            "sample_id": str(record["sample_id"]),
            "patient_id": int(record["patient_id"]),
            "history_length": int(features.get("history_length") or 0),
        }
        for horizon in horizon_keys:
            row[f"y_true_{horizon}"] = int(record["labels"][horizon])
            row[f"mask_{horizon}"] = int(record["label_masks"][horizon])
        for key in FORMULA_FEATURES:
            row[f"feature_{key}"] = features.get(key)
        for name, spec in specs.items():
            result = CalculatorFactory.create(str(spec.get("factory_name", name))).calculate_result(features)
            risk = result.risk_score
            if risk is not None:
                risk = float(risk) / RISK_SCALE.get(name, 1.0)
            row[f"{name}_risk"] = risk
            row[f"{name}_raw_score"] = result.score
            row[f"{name}_eligible"] = bool(result.eligible)
            row[f"{name}_scorable"] = bool(result.scorable)
            row[f"{name}_missing_fields"] = json.dumps(result.missing_fields, ensure_ascii=False)
            row[f"{name}_assumptions"] = json.dumps(result.assumptions, ensure_ascii=False)
            row[f"{name}_components"] = json.dumps(result.components, ensure_ascii=False)
        rows.append(row)
    return pd.DataFrame(rows)


def _invalidate_probability_metrics(metrics: dict) -> dict:
    """Retain comparable rank metrics, but never imply short-horizon calibration."""
    for row in metrics.get("by_horizon", []):
        for key in NONCOMPARABLE_METRICS:
            row[key] = float("nan")
    for key in NONCOMPARABLE_METRICS:
        metrics.get("macro", {})[f"macro_{key}"] = float("nan")
    return metrics


def _feature_coverage(scored: pd.DataFrame) -> dict:
    coverage = {"n_samples": int(len(scored)), "features": {}}
    for key in FORMULA_FEATURES:
        series = scored[f"feature_{key}"]
        known = series.notna()
        item = {"known_n": int(known.sum()), "known_fraction": float(known.mean())}
        nonnull = series[known]
        if len(nonnull) and all(isinstance(value, (bool, np.bool_)) for value in nonnull):
            item["positive_n"] = int(nonnull.astype(bool).sum())
        coverage["features"][key] = item
    return coverage


def evaluate(
    scored: pd.DataFrame,
    name: str,
    spec: dict,
    horizon_keys: list[str],
    folds,
    output_dir: Path,
    metric_fns,
) -> dict:
    (
        compute_multihorizon_metrics,
        save_multihorizon_metrics,
        save_multihorizon_summary,
        save_oof_summary,
    ) = metric_fns
    eligible = scored[f"{name}_eligible"].astype(bool)
    scorable = scored[f"{name}_scorable"].astype(bool)
    usable = scored[eligible & scorable].copy()
    print(
        f"  {name:<14} eligible={int(eligible.sum()):>5} "
        f"scorable={len(usable):>5} / {len(scored)} "
        f"({len(usable) / max(len(scored), 1) * 100:.1f}% coverage)"
    )

    prediction_dir = output_dir / "predictions"
    result_dir = output_dir / "results"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    assumption_counts: Counter[str] = Counter()
    for value in usable[f"{name}_assumptions"]:
        assumption_counts.update(json.loads(value))

    for fold in folds:
        test_idx = set(int(index) for index in fold.test_idx)
        part = usable[usable["idx"].isin(test_idx)].copy()
        labels = part[[f"y_true_{horizon}" for horizon in horizon_keys]].to_numpy(dtype=np.float32)
        masks = part[[f"mask_{horizon}" for horizon in horizon_keys]].to_numpy(dtype=np.float32)
        one_score = part[f"{name}_risk"].to_numpy(dtype=np.float32)
        if one_score.size and (one_score.min() < 0.0 or one_score.max() > 1.0):
            raise ValueError(
                f"{name}: transformed rank score outside [0,1]: "
                f"{one_score.min():.3f}..{one_score.max():.3f}"
            )
        scores = np.repeat(one_score[:, None], len(horizon_keys), axis=1)
        metrics = _invalidate_probability_metrics(
            compute_multihorizon_metrics(labels, masks, scores, horizon_keys)
        )
        save_multihorizon_metrics(metrics, str(result_dir), prefix="test", fold_id=fold.fold_id)
        all_metrics.append(metrics)

        output = part[["idx", "sample_id", "patient_id"]].copy()
        for horizon_idx, horizon in enumerate(horizon_keys):
            output[f"y_true_{horizon}"] = labels[:, horizon_idx].astype(int)
            output[f"mask_{horizon}"] = masks[:, horizon_idx].astype(int)
            output[f"prob_{horizon}"] = scores[:, horizon_idx]
        output[f"{name}_raw_score"] = part[f"{name}_raw_score"].to_numpy()
        output.to_csv(prediction_dir / f"preds_fold_{fold.fold_id}.csv", index=False)

    summary = save_multihorizon_summary(all_metrics, str(output_dir))
    oof_metrics = save_oof_summary(str(prediction_dir), str(output_dir), horizon_keys, len(folds))
    oof_metrics = _invalidate_probability_metrics(oof_metrics)
    (output_dir / "oof_metrics.json").write_text(
        json.dumps(oof_metrics, indent=2, allow_nan=True), encoding="utf-8"
    )
    pd.DataFrame(oof_metrics.get("by_horizon", [])).to_csv(
        output_dir / "oof_metrics_by_horizon.csv", index=False
    )

    eligibility = {
        "calculator": name,
        "n_cohort": int(len(scored)),
        "n_eligible": int(eligible.sum()),
        "n_scorable": int(len(usable)),
        "coverage_fraction": float(len(usable) / max(len(scored), 1)),
        "sample_ids": sorted(usable["sample_id"].tolist()),
        "assumption_counts_among_scorable": dict(sorted(assumption_counts.items())),
    }
    (output_dir / "eligibility.json").write_text(
        json.dumps(eligibility, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "calculator": name,
        **spec,
        "evaluated_horizons": horizon_keys,
        "same_cohort_masks_and_test_folds_as_haced": True,
        "valid_metrics": [
            "AUC", "AUPRC", "Recall_at_FPR_5", "Recall_at_FPR_10", "Recall_at_FPR_20"
        ],
        "invalidated_metrics": list(NONCOMPARABLE_METRICS),
        "warning": (
            "The score is not a calibrated 7/30/90-day event probability. "
            "Compare discrimination only and account for formula-specific coverage."
        ),
    }
    (output_dir / "calculator_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"fold_summary": summary, "oof": oof_metrics}


def selftest() -> None:
    checks: list[tuple[str, bool, object, object]] = []

    def check(label, got, want, tol=1e-6):
        okay = (got is None and want is None) or (
            got is not None and want is not None and abs(float(got) - float(want)) <= tol
        )
        checks.append((label, okay, got, want))

    cha = CalculatorFactory.create("cha2ds2_vasc")
    result = cha.calculate_result({"atrial_fibrillation": False, "age": 80, "sex": "male"})
    check("CHA2DS2-VASc non-AF is ineligible", int(not result.eligible), 1)
    result = cha.calculate_result({
        "atrial_fibrillation": True, "age": 80, "sex": "female",
        "hypertension": True, "diabetes": True, "prior_stroke_tia": True,
    })
    check("CHA2DS2-VASc points", result.score, 7)

    framingham = CalculatorFactory.create("framingham")
    result = framingham.calculate_result({"age": 70, "sex": "male", "systolic_bp": 150})
    check("Framingham male untreated", result.score, 0.10)
    result = framingham.calculate_result({
        "age": 70, "sex": "male", "systolic_bp": 150,
        "hypertension_treatment": True, "hypertension_treatment_documented": True,
    })
    check("Framingham male treated", result.score, 0.13)
    result = framingham.calculate_result({
        "age": 55, "sex": "female", "systolic_bp": 90, "atrial_fibrillation": True,
    })
    check("Framingham female AF adds six points", result.components.get("total_points"), 6)
    result = framingham.calculate_result({
        "age": 70, "sex": "male", "systolic_bp": 150, "prior_stroke_tia": True,
    })
    check("Framingham prior stroke is ineligible", int(not result.eligible), 1)
    result = framingham.calculate_result({"age": 54, "sex": "male", "systolic_bp": 150})
    check("Framingham age below official range is ineligible", int(not result.eligible), 1)

    brain = CalculatorFactory.create("brain_care")
    result = brain.calculate_result({
        "systolic_bp": 110, "diastolic_bp": 70, "hba1c": 5.0,
        "total_cholesterol": 150,
    })
    check("Brain Care observed proxy best", result.risk_score, 0.0)
    result = brain.calculate_result({})
    check("Brain Care no observed components is unscorable", int(not result.scorable), 1)

    record = {
        "patient_id": 1,
        "sample_id": "1_1",
        "input_visits": [{
            "visit_id": 1,
            "admit_time": "2026-01-01 00:00:00",
            "discharge_time": "2026-01-02 00:00:00",
            "demographics": {"age": 70, "sex": "M", "race": "OTHER"},
            "diagnoses_icd": [{"code": "10:I10"}, {"code": "10:I48"}],
            "labs": [{"name": "total_cholesterol", "value": 177.0, "unit": "mg/dL"}],
            "vitals": {"bloodPressureMax": 150, "bloodPressureMin": 95, "virBmi": 22},
            "notes": {"discharge": "No smoking. Amlodipine 5 mg daily."},
            "notes_vi": {"discharge": "Bệnh nhân không hút thuốc."},
        }],
        "labels": {},
        "label_masks": {},
    }
    features = patient_features(record)
    check("adapter admission-v3 systolic BP", features["systolic_bp"], 150)
    check("adapter admission-v3 BMI", features["bmi"], 22)
    check("adapter keeps explicit mg/dL", features["total_cholesterol"], 177)
    check("adapter finds antihypertensive", int(features["hypertension_treatment"]), 1)
    check("adapter documents treatment", int(features["hypertension_treatment_documented"]), 1)
    check("adapter ICD AF", int(features["atrial_fibrillation"]), 1)

    config_path = Path("configs/baselines_stroke_internal_admission_v3.yaml")
    if config_path.exists():
        from src.haced.benchmark import load_haced_bundle
        from src.haced.multihorizon import compute_multihorizon_metrics

        config = yaml.safe_load(config_path.read_text())
        config["data"]["max_samples"] = 200
        bundle = load_haced_bundle(config)
        records = [bundle.records[index] for index in range(len(bundle.records))]
        scored = score_all(records, list(config["data"]["label_keys"]), resolve_specs(config))
        check("real-data score rows match HACED bundle", len(scored), len(bundle.records))
        for name in CALCULATORS:
            values = scored[f"{name}_risk"].dropna()
            low = float(values.min()) if len(values) else 0.0
            high = float(values.max()) if len(values) else 0.0
            checks.append((f"{name} transformed score in [0,1]", 0 <= low <= high <= 1,
                           f"{low:.3f}..{high:.3f}", "0..1"))
            usable = scored[scored[f"{name}_eligible"] & scored[f"{name}_scorable"]]
            if usable.empty:
                continue
            keys = list(config["data"]["label_keys"])
            labels = usable[[f"y_true_{key}" for key in keys]].to_numpy(np.float32)
            masks = usable[[f"mask_{key}" for key in keys]].to_numpy(np.float32)
            one = usable[f"{name}_risk"].to_numpy(np.float32)
            try:
                compute_multihorizon_metrics(labels, masks, np.repeat(one[:, None], len(keys), 1), keys)
                okay, got = True, "no exception"
            except Exception as error:  # pragma: no cover - diagnostic detail
                okay, got = False, f"{type(error).__name__}: {error}"
            checks.append((f"{name} shared metrics", okay, got, "no exception"))

    width = max(len(item[0]) for item in checks)
    failed = 0
    for label, okay, got, want in checks:
        print(f"  {'OK' if okay else 'FAIL':<4} {label:<{width}} got={got!r} want={want!r}")
        failed += int(not okay)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/baselines_stroke_internal_admission_v3.yaml")
    parser.add_argument("--calculator", choices=list(CALCULATORS))
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return

    from src.haced.benchmark import load_haced_bundle
    from src.haced.cv import iter_grouped_cv_splits
    from src.haced.multihorizon import (
        compute_multihorizon_metrics,
        save_multihorizon_metrics,
        save_multihorizon_summary,
        save_oof_summary,
    )

    config = load_config(args.config)
    specs = resolve_specs(config)
    bundle = load_haced_bundle(config)
    if bundle.y_masks is None:
        raise SystemExit("Risk calculators require multi-horizon label masks.")
    horizon_keys = list(bundle.label_keys)
    records = [bundle.records[index] for index in range(len(bundle.records))]
    scored = score_all(records, horizon_keys, specs)
    if not np.array_equal(
        scored[[f"mask_{key}" for key in horizon_keys]].to_numpy(np.int64), bundle.y_masks
    ):
        raise RuntimeError("Risk-calculator masks do not match the HACED bundle.")
    print(
        f"{len(scored)} samples / {scored.patient_id.nunique()} patients from "
        f"{bundle.patients_path}"
    )

    strategy = str(config["cv"].get("strategy", "grouped")).lower()
    stratified_grouped = strategy == "stratified_grouped"
    folds = list(iter_grouped_cv_splits(
        y=bundle.y_raw if stratified_grouped else bundle.y_raw[:, -1],
        groups=bundle.groups,
        n_folds=int(config["cv"]["n_folds"]),
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=strategy,
        split_path=config["cv"].get("split_path"),
        masks=bundle.y_masks if stratified_grouped else None,
    ))
    print(f"test fold sizes: {[len(fold.test_idx) for fold in folds]}")

    root = Path(config["paths"]["root_output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    scored.to_csv(root / "risk_calculator_scores_and_features.csv", index=False)
    (root / "risk_calculator_feature_coverage.json").write_text(
        json.dumps(_feature_coverage(scored), indent=2), encoding="utf-8"
    )

    targets = [args.calculator] if args.calculator else list(CALCULATORS)
    metric_fns = (
        compute_multihorizon_metrics,
        save_multihorizon_metrics,
        save_multihorizon_summary,
        save_oof_summary,
    )
    print("coverage:")
    summaries = {}
    for name in targets:
        output_dir = root / str(specs[name]["run_name"])
        summaries[name] = evaluate(
            scored, name, specs[name], horizon_keys, folds, output_dir, metric_fns
        )

    print()
    for name, result in summaries.items():
        macro = result["oof"]["macro"]
        print(
            f"{specs[name]['run_name']:<60} "
            f"OOF AUC={macro['macro_AUC']:.4f} "
            f"AUPRC={macro['macro_AUPRC']:.4f} "
            f"R@FPR10={macro['macro_Recall_at_FPR_10']:.4f}"
        )
    print(f"\nResults: {root}")


if __name__ == "__main__":
    main()
