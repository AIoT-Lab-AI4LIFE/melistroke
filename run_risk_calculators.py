#!/usr/bin/env python
"""Score the clinician's stroke-risk formulas on the internal cohort.

The formulas need no training, so this is an evaluation-only run. What it does
guarantee is that they are judged exactly like every model in the comparison:
the same JSONL, the same GroupKFold(5) test folds, the same observation masks,
the same metric code, and output written to the same directory layout.

    python run_risk_calculators.py --selftest
    python run_risk_calculators.py --config configs/haced_internal.yaml
    python run_risk_calculators.py --config configs/haced_internal.yaml --calculator framingham

A calculator produces one risk score per patient, not one per horizon, so that
single score is evaluated against each horizon's labels in turn. All three are
oriented so a larger value means more risk, which is what the ranking metrics
need: Framingham returns a 10-year probability, CHA2DS2-VASc returns points, and
Brain Care returns 1 - normalised score.

Coverage is not the same for all three and the table must say so.
CHA2DS2-VASc is defined only for atrial fibrillation, so it is scored on that
subgroup alone. Framingham needs age, sex and a systolic blood pressure. Brain
Care needs at least one of its five observed components. Rows are therefore
computed on different denominators; each run reports its own n, and
`eligibility.json` lists the sample_ids so a model row can be restricted to the
identical subset for a like-for-like comparison.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# src.haced.cv and src.haced.multihorizon pull in matplotlib and sklearn, which
# cost far more to import than the formulas themselves. They load inside main()
# so --selftest stays instant.
from src.risk_calculators.factory import CalculatorFactory
from src.risk_calculators.feature_extractor import extract_history_only_features
from src.risk_calculators.internal_adapter import adapt_record, resolve_vietnamese_smoking

CALCULATORS = ("framingham", "cha2ds2_vasc", "brain_care")
RUN_NAME = {"framingham": "RC_framingham", "cha2ds2_vasc": "RC_cha2ds2_vasc", "brain_care": "RC_brain_care"}

# Framingham returns a probability and Brain Care returns 1 - normalised score,
# both already in [0, 1]. CHA2DS2-VASc returns raw points, and the shared metric
# code calls brier_score_loss, which rejects anything above 1. Dividing by the
# maximum attainable point total is a monotone rescaling, so AUROC, AUPRC and
# Recall@FPR are identical to what the raw points give. Brier and ECE for that
# row are NOT calibration: nothing claims a 9-point patient carries 100% risk.
# Max points = heart failure 1 + hypertension 1 + age>=75 2 + diabetes 1
#            + prior stroke/TIA 2 + vascular disease 1 + female 1 = 9.
RISK_SCALE = {"cha2ds2_vasc": 9.0}
CALIBRATION_MEANINGFUL = {"framingham": True, "cha2ds2_vasc": False, "brain_care": False}


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def patient_features(record: dict) -> dict:
    """Adapter, then the untouched MIMIC-IV extractor, then the smoking fallback."""
    adapted = adapt_record(record)
    features = extract_history_only_features(adapted)
    status = resolve_vietnamese_smoking(record, features.get("smoking_status"))
    features["smoking_status"] = status
    features["current_smoker"] = (
        True if status == "current" else False if status == "former_or_never" else None
    )
    return features


def score_all(records: list[dict], horizon_keys: list[str]) -> pd.DataFrame:
    rows = []
    for record in records:
        features = patient_features(record)
        row = {
            "sample_id": record["sample_id"],
            "patient_id": int(record["patient_id"]),
            "history_length": record.get("history_length"),
        }
        for h in horizon_keys:
            row[f"y_true_{h}"] = int(record["labels"][h])
            row[f"mask_{h}_x"] = int(record["label_masks"][h])
        for name in CALCULATORS:
            result = CalculatorFactory.create(name).calculate_result(features)
            risk = result.risk_score
            if risk is not None:
                risk = float(risk) / RISK_SCALE.get(name, 1.0)
            row[f"{name}_risk"] = risk
            row[f"{name}_raw_score"] = result.score
            row[f"{name}_eligible"] = bool(result.eligible)
            row[f"{name}_scorable"] = bool(result.scorable)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(scored: pd.DataFrame, name: str, horizon_keys: list[str],
             folds, output_dir: Path, logger_print, metric_fns) -> dict:
    compute_multihorizon_metrics, save_multihorizon_metrics, save_multihorizon_summary = metric_fns
    usable = scored[scored[f"{name}_eligible"] & scored[f"{name}_scorable"]].copy()
    logger_print(
        f"  {name:<14} eligible={int(scored[f'{name}_eligible'].sum()):>5} "
        f"scorable={len(usable):>5} / {len(scored)}  "
        f"({len(usable) / max(len(scored), 1) * 100:.1f}% phủ)"
    )
    if usable.empty:
        return {}

    (output_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)
    positions = {sid: i for i, sid in enumerate(scored.sample_id)}
    all_metrics = []
    for fold in folds:
        test_ids = set(scored.sample_id.iloc[fold.test_idx])
        part = usable[usable.sample_id.isin(test_ids)]
        if part.empty:
            continue
        labels = part[[f"y_true_{h}" for h in horizon_keys]].to_numpy(dtype=np.float32)
        masks = part[[f"mask_{h}_x" for h in horizon_keys]].to_numpy(dtype=np.float32)
        # One score per patient, repeated across horizons.
        score = part[f"{name}_risk"].to_numpy(dtype=np.float32)
        if score.size and (score.min() < 0.0 or score.max() > 1.0):
            raise ValueError(
                f"{name}: risk scores must lie in [0, 1] before scoring "
                f"(got {score.min():.3f}..{score.max():.3f}). Add an entry to RISK_SCALE."
            )
        scores = np.repeat(score[:, None], len(horizon_keys), axis=1)
        metrics = compute_multihorizon_metrics(labels, masks, scores, horizon_keys)
        save_multihorizon_metrics(metrics, str(output_dir / "results"), prefix="test", fold_id=fold.fold_id)
        all_metrics.append(metrics)

        out = part[["sample_id", "patient_id"]].copy()
        for h_idx, h in enumerate(horizon_keys):
            out[f"y_true_{h}"] = labels[:, h_idx].astype(int)
            out[f"mask_{h}_x"] = masks[:, h_idx].astype(int)
            out[f"prob_{h}"] = scores[:, h_idx]
        out["idx"] = [positions[s] for s in out.sample_id]
        out.to_csv(output_dir / "predictions" / f"preds_fold_{fold.fold_id}.csv", index=False)

    summary = save_multihorizon_summary(all_metrics, str(output_dir))
    (output_dir / "eligibility.json").write_text(json.dumps({
        "calculator": name,
        "n_total": int(len(scored)),
        "n_eligible": int(scored[f"{name}_eligible"].sum()),
        "n_scorable": int(len(usable)),
        "sample_ids": sorted(usable.sample_id.tolist()),
    }, indent=2), encoding="utf-8")
    return summary


def selftest() -> None:
    """Hand-computed cases against the untouched formulas and the adapter."""
    checks = []

    def check(label, got, want, tol=1e-6):
        ok = got is None and want is None or (
            got is not None and want is not None and abs(float(got) - float(want)) <= tol
        )
        checks.append((label, ok, got, want))

    cha = CalculatorFactory.create("cha2ds2_vasc")
    # No atrial fibrillation: outside the score's definition.
    r = cha.calculate_result({"atrial_fibrillation": False, "age": 80, "sex": "male"})
    check("CHA2DS2-VASc non-AF -> not eligible", 0 if r.eligible else 1, 1)
    # 80-year-old woman, hypertension, diabetes, prior stroke:
    # age>=75 = 2, female = 1, hypertension = 1, diabetes = 1, prior stroke = 2 -> 7.
    r = cha.calculate_result({"atrial_fibrillation": True, "age": 80, "sex": "female",
                              "hypertension": True, "diabetes": True, "prior_stroke_tia": True})
    check("CHA2DS2-VASc = 7", r.score, 7)
    # 60-year-old man, nothing else: 0 points, below the male threshold of 2.
    r = cha.calculate_result({"atrial_fibrillation": True, "age": 60, "sex": "male"})
    check("CHA2DS2-VASc = 0", r.score, 0)
    check("CHA2DS2-VASc pred = 0", r.default_pred, 0)

    fram = CalculatorFactory.create("framingham")
    # 70-year-old man, untreated SBP 150: age 5 + SBP 5 = 10 points -> 0.10.
    r = fram.calculate_result({"age": 70, "sex": "male", "systolic_bp": 150})
    check("Framingham male 10 points -> 0.10", r.score, 0.10)
    # Same man on treatment: the treated table gives SBP 150 7 points -> 12 -> 0.13.
    r = fram.calculate_result({"age": 70, "sex": "male", "systolic_bp": 150,
                               "hypertension_treatment": True})
    check("Framingham treated 12 points -> 0.13", r.score, 0.13)
    # Missing systolic blood pressure: unscorable, not merely zero.
    r = fram.calculate_result({"age": 70, "sex": "male"})
    check("Framingham no SBP -> not scorable", 0 if r.scorable else 1, 1)
    check("Framingham no SBP -> missing lists systolic_bp",
          1 if "systolic_bp" in r.missing_fields else 0, 1)

    brain = CalculatorFactory.create("brain_care")
    # Every observed item at its best: 3 + 2 + 1 = 6 of 6 -> risk 0.
    r = brain.calculate_result({"systolic_bp": 110, "diastolic_bp": 70, "hba1c": 5.0,
                                "total_cholesterol": 150})
    check("Brain Care all-best -> risk 0", r.risk_score, 0.0)
    # Every observed item at its worst -> risk 1.
    r = brain.calculate_result({"systolic_bp": 160, "diastolic_bp": 95, "hba1c": 8.0,
                                "total_cholesterol": 240})
    check("Brain Care all-worst -> risk 1", r.risk_score, 1.0)
    # Nothing observed: unscorable rather than a default score.
    r = brain.calculate_result({})
    check("Brain Care nothing observed -> not scorable", 0 if r.scorable else 1, 1)

    # Adapter: vitals become an OMR entry the extractor can read.
    record = {
        "patient_id": 1, "sample_id": "1_1",
        "input_visits": [{
            "visit_id": 1, "admit_time": "2026-01-01 00:00:00",
            "discharge_time": "2026-01-02 00:00:00",
            "demographics": {"age": 70, "sex": "M", "race": "OTHER"},
            "diagnoses_icd": [{"code": "10:I10", "raw_code": "I10"},
                              {"code": "10:I48", "raw_code": "I48"}],
            "labs": [{"name": "vital_sbp", "value": 150.0},
                     {"name": "vital_dbp", "value": 95.0},
                     {"name": "vital_bmi", "value": 22.0},
                     {"name": "total_cholesterol", "value": 5.0}],
            "notes": {"summary": "bệnh_nhân không hút_thuốc", "exam": ""},
        }],
        "labels": {}, "label_masks": {},
    }
    features = patient_features(record)
    check("adapter: systolic_bp", features["systolic_bp"], 150.0)
    check("adapter: diastolic_bp", features["diastolic_bp"], 95.0)
    check("adapter: bmi", features["bmi"], 22.0)
    # 5.0 mmol/L * 38.67 = 193.35 mg/dL, which is above the 190 threshold.
    check("adapter: cholesterol mmol/L -> mg/dL", features["total_cholesterol"], 5.0 * 38.67, 1e-4)
    check("adapter: ICD I10 -> hypertension", 1 if features["hypertension"] else 0, 1)
    check("adapter: ICD I48 -> atrial fibrillation", 1 if features["atrial_fibrillation"] else 0, 1)
    checks.append(("adapter: Vietnamese non-smoker detected",
                   features["smoking_status"] == "former_or_never",
                   features["smoking_status"], "former_or_never"))
    # 5.0 mmol/L converts above 190, so the cholesterol component must score 0.
    r = brain.calculate_result(features)
    check("Brain Care uses converted cholesterol", r.components.get("cholesterol"), 0.0)

    # End-to-end over real records. The earlier checks exercise the formulas and
    # the adapter only; the first run of this script still crashed inside
    # brier_score_loss because CHA2DS2-VASc emits raw points and the shared
    # metric code rejects anything above 1. Everything below covers that path.
    jsonl = Path("data/internal_recurrent_v1/patients_multihorizon.jsonl")
    if jsonl.exists():
        from src.haced.multihorizon import compute_multihorizon_metrics

        sample = load_records(jsonl)[:200]
        horizon_keys = list(sample[0]["labels"])
        scored = score_all(sample, horizon_keys)
        for name in CALCULATORS:
            col = scored[f"{name}_risk"].dropna()
            lo = float(col.min()) if len(col) else 0.0
            hi = float(col.max()) if len(col) else 0.0
            checks.append((f"{name}: risk trong [0,1]", 0.0 <= lo and hi <= 1.0,
                           f"{lo:.3f}..{hi:.3f}", "0..1"))
            usable = scored[scored[f"{name}_eligible"] & scored[f"{name}_scorable"]]
            if usable.empty:
                continue
            labels = usable[[f"y_true_{h}" for h in horizon_keys]].to_numpy(dtype=np.float32)
            masks = usable[[f"mask_{h}_x" for h in horizon_keys]].to_numpy(dtype=np.float32)
            one = usable[f"{name}_risk"].to_numpy(dtype=np.float32)
            scores = np.repeat(one[:, None], len(horizon_keys), axis=1)
            try:
                metrics = compute_multihorizon_metrics(labels, masks, scores, horizon_keys)
                ok, got = True, f"macro_AUC={metrics['macro']['macro_AUC']:.3f}"
            except Exception as exc:
                ok, got = False, f"{type(exc).__name__}: {exc}"
            checks.append((f"{name}: metric chạy được", ok, got, "no exception"))
    else:
        print(f"  (bỏ qua phần end-to-end: chưa có {jsonl})")

    width = max(len(c[0]) for c in checks)
    failed = 0
    for label, ok, got, want in checks:
        mark = "OK  " if ok else "FAIL"
        print(f"  {mark} {label:<{width}}  got={got!r} want={want!r}")
        failed += 0 if ok else 1
    print(f"\n{len(checks) - failed}/{len(checks)} kiểm tra đạt")
    if failed:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/haced_internal.yaml",
                    help="read the JSONL path, horizons and CV settings from the HACED config "
                         "so the folds are provably the same partition")
    ap.add_argument("--calculator", default=None, choices=list(CALCULATORS))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    from src.haced.cv import iter_grouped_cv_splits
    from src.haced.multihorizon import (
        compute_multihorizon_metrics,
        save_multihorizon_metrics,
        save_multihorizon_summary,
    )

    config = yaml.safe_load(open(args.config))
    horizon_keys = list(config["data"]["label_keys"])
    jsonl = Path(config["data"]["patients_jsonl"])
    root = Path(config["paths"]["root_output_dir"])

    records = load_records(jsonl)
    print(f"{len(records)} sample từ {jsonl}")
    scored = score_all(records, horizon_keys)

    y = scored[[f"y_true_{h}" for h in horizon_keys]].to_numpy(dtype=np.int64)
    groups = scored.patient_id.to_numpy(dtype=np.int64)
    folds = list(iter_grouped_cv_splits(
        y=y[:, -1], groups=groups,
        n_folds=int(config["cv"]["n_folds"]),
        val_ratio=float(config["cv"]["val_ratio"]),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"]["strategy"]),
        split_path=config["cv"].get("split_path"),
    ))
    print(f"fold test sizes: {[len(f.test_idx) for f in folds]}\n")

    targets = [args.calculator] if args.calculator else list(CALCULATORS)
    print("độ phủ:")
    summaries = {}
    for name in targets:
        out_dir = root / RUN_NAME[name]
        summaries[name] = evaluate(
            scored, name, horizon_keys, folds, out_dir, print,
            (compute_multihorizon_metrics, save_multihorizon_metrics, save_multihorizon_summary),
        )

    print()
    for name, summary in summaries.items():
        if summary:
            print(f"{RUN_NAME[name]:<20} macro_AUC={summary['macro_AUC']['mean']:.4f} "
                  f"macro_AUPRC={summary['macro_AUPRC']['mean']:.4f} "
                  f"macro_R@FPR10={summary['macro_Recall_at_FPR_10']['mean']:.4f}")
    print(f"\nkết quả ghi dưới {root}/RC_*")


if __name__ == "__main__":
    main()
