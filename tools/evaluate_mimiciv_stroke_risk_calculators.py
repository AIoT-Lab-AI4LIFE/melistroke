#!/usr/bin/env python3
"""Evaluate fixed clinical scores against the paper's saved HACED MIMIC-IV run."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.haced.metrics import recall_at_fpr
from src.risk_calculators.factory import CalculatorFactory
from src.risk_calculators.feature_extractor import (
    ANTIHYPERTENSIVE_KEYWORDS,
    _infer_smoking_status,
    _split_code,
    extract_history_only_features,
)

DATA = Path("data/stroke_prediction_standard_v2_1")
HACED = Path(
    "results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical/"
    "predictions/preds_fold_1.csv"
)
PRESCRIPTIONS = Path(
    "data/raw/physionet.org/files/mimiciv/3.1/hosp/prescriptions.csv.gz"
)
OUTPUT = Path("results/mimiciv_stroke_clinical_scores_v1")
HORIZONS = (7, 30, 90, 180, 365)
HORIZON_KEYS = tuple(f"stroke_{h}d" for h in HORIZONS)
SCORES = ("framingham", "cha2ds2_vasc", "brain_care")
METRICS = ("auroc", "auprc", "recall_at_fpr10_test_roc")
SAMPLE_ID = re.compile(rb'"sample_id"\s*:\s*"([^"]+)"')
ORAL_ROUTE = re.compile(r"^(?:PO\b|ORAL\b)", re.IGNORECASE)
ANTIHYPERTENSIVE = re.compile(
    r"\b(?:" + "|".join(map(re.escape, ANTIHYPERTENSIVE_KEYWORDS)) + r")\b",
    re.IGNORECASE,
)
STROKE_HISTORY = {("9", "V1254"), ("10", "Z8673")}


def history_features(record: dict) -> dict:
    history = record["input_visits"][-50:]
    index = datetime.fromisoformat(record["index_time"])
    visits = []
    codes = set()
    prior_stroke = False
    for visit in history:
        admit = datetime.fromisoformat(visit["admit_time"])
        discharge = datetime.fromisoformat(visit["discharge_time"])
        if not (admit < index and discharge < index):
            raise ValueError("Historical admission violates the task's index cutoff")
        for dx in visit["diagnoses_icd"]:
            version, code = _split_code(dx["code"])
            codes.add((version, code))
            prior_stroke |= bool(
                dx.get("is_target_stroke")
                or (version == "9" and code.startswith("438"))
                or (version == "10" and code.startswith("I69"))
            )
        valid_labs = []
        for lab in visit["labs"]:
            last_charttime = lab.get("last_charttime")
            if last_charttime and datetime.fromisoformat(last_charttime) > discharge:
                raise ValueError("Lab is after the end of its historical admission")
            value = lab.get("value")
            if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                continue
            unit = (lab.get("unit") or "").lower().strip()
            if lab["name"] == "total_cholesterol":
                if unit == "mmol/l":
                    lab = {**lab, "value": float(value) * 38.67}
                elif unit != "mg/dl":
                    continue
            if lab["name"] == "hba1c":
                if unit == "mmol/mol":
                    lab = {**lab, "value": float(value) * 0.09148 + 2.152}
                elif unit != "%":
                    continue
            valid_labs.append(lab)
        omr = []
        for item in visit["omr"]:
            chartdate = item.get("chartdate")
            if chartdate and datetime.fromisoformat(chartdate).date() > admit.date():
                raise ValueError("OMR snapshot is later than its historical admission")
            if item["name"] == "blood_pressure":
                if item["source_name"] not in (
                    "Blood Pressure",
                    "Blood Pressure Sitting",
                ):
                    continue
                try:
                    sbp, dbp = map(float, str(item["value"]).split("/"))
                except ValueError:
                    continue
                if (
                    not math.isfinite(sbp)
                    or not math.isfinite(dbp)
                    or not sbp > dbp > 0
                ):
                    continue
            omr.append(item)
        meta = visit["note_meta"].get("discharge") or {}
        last_available = meta.get("last_available_time")
        if last_available and datetime.fromisoformat(last_available) >= index:
            raise ValueError("Discharge note violates the task's index cutoff")
        visits.append(
            {
                **visit,
                "omr": omr,
                "labs": valid_labs,
                "notes": {"discharge": visit["notes"].get("discharge", "")},
            }
        )
    features = extract_history_only_features(
        {"patient_id": record["patient_id"], "input_visits": visits}
    )
    if features["age"] is not None:
        features["age"] += (
            index.year - datetime.fromisoformat(visits[-1]["admit_time"]).year
        )
    if features["systolic_bp"] is not None:
        features["systolic_bp"] = math.floor(features["systolic_bp"] + 0.5)

    history_only_stroke_code = bool(codes & STROKE_HISTORY)
    features["prior_stroke"] = prior_stroke or history_only_stroke_code
    # The CHA₂DS₂-VASc two-point term also includes prior systemic embolism.
    # The ICD families for arterial embolism include arterial thrombosis.
    features["prior_stroke_tia"] = features["prior_stroke"] or any(
        (version == "9" and code.startswith(("435", "444")))
        or (version == "10" and code.startswith(("G45", "I74")))
        for version, code in codes
    )
    features["vascular_disease"] = features["myocardial_infarction"] or any(
        (version == "9" and code.startswith(("4400", "4402", "4403", "4404", "4439")))
        or (
            version == "10"
            and code.startswith(
                ("I700", "I702", "I703", "I704", "I705", "I706", "I707", "I739")
            )
        )
        for version, code in codes
    )
    features["atrial_fibrillation"] = any(
        (version == "9" and code == "42731")
        or (
            version == "10"
            and (code.startswith(("I480", "I481", "I482")) or code == "I4891")
        )
        for version, code in codes
    )
    features["hypertension"] = any(
        (version == "9" and code.startswith(("401", "402", "403", "404", "405")))
        or (version == "10" and code.startswith(("I10", "I11", "I12", "I13", "I15")))
        for version, code in codes
    )
    features["hypertension_treatment"] = False
    features["hypertension_treatment_documented"] = False
    for visit in reversed(visits):
        status = _infer_smoking_status([], visit)
        if status != "unknown":
            break
    features["smoking_status"] = status
    features["current_smoker"] = None if status == "unknown" else status == "current"
    return features


def load_test_cohort(data: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    split = json.loads((data / "split.json").read_text())
    test_ids = set(split["samples"]["test"])
    test_ids_bytes = {sid.encode(): sid for sid in test_ids}
    test_patients = set(split["patients"]["test"])
    if test_patients.intersection(
        split["patients"]["train"] + split["patients"]["val"]
    ):
        raise ValueError(
            "Patient overlap between the fixed test and development splits"
        )

    cohort_rows = []
    score_rows = []
    pending_framingham = {}
    calculators = {name: CalculatorFactory.create(name) for name in SCORES}
    with (data / "patients_multihorizon.jsonl").open("rb") as handle:
        for line_no, raw in enumerate(handle, 1):
            key = SAMPLE_ID.search(raw[:512])
            if key is None:
                raise ValueError(
                    f"Sample ID missing from the start of JSONL row {line_no}"
                )
            sample_id = test_ids_bytes.get(key.group(1))
            if sample_id is None:
                continue
            record = json.loads(raw)
            if (
                record["sample_id"] != sample_id
                or record["split"] != "test"
                or record["patient_id"] not in test_patients
            ):
                raise ValueError("Test record does not agree with the fixed split")
            cohort = {"sample_id": sample_id, "patient_id": record["patient_id"]}
            for key in HORIZON_KEYS:
                cohort[f"y_{key}"] = record["labels"][key]
                cohort[f"m_{key}"] = record["label_masks"][key]
            cohort_rows.append(cohort)

            features = history_features(record)
            results = {
                name: calculator.calculate_result(features)
                for name, calculator in calculators.items()
            }
            scores = {
                "sample_id": sample_id,
                "smoking_observed": features["current_smoker"] is not None,
            }
            for name, result in results.items():
                scores[name] = result.risk_score
                scores[f"{name}_eligible"] = result.eligible
            scores["brain_care_full_five"] = (
                results["brain_care"].components.get("observed_max_points") == 10
            )
            score_rows.append(scores)

            if results["framingham"].scorable:
                snapshot = record["input_visits"][-1]
                pending_framingham[sample_id] = {
                    "features": features,
                    "subject_id": record["patient_id"],
                    "hadm_id": snapshot["visit_id"],
                    "discharge": snapshot["discharge_time"],
                    "admit": snapshot["admit_time"],
                    "assumptions": results["framingham"].assumptions,
                }
            if len(cohort_rows) % 20000 == 0:
                print(
                    f"Scored history for {len(cohort_rows):,} test samples", flush=True
                )

    cohort = pd.DataFrame(cohort_rows).set_index("sample_id", verify_integrity=True)
    scores = pd.DataFrame(score_rows).set_index("sample_id", verify_integrity=True)
    if set(cohort.index) != test_ids:
        raise ValueError("Built cohort and fixed test sample split differ")
    return cohort, scores, pending_framingham


def update_framingham_treatment(
    scores: pd.DataFrame, pending: dict, path: Path
) -> dict:
    # Orders in the final 24h of the last completed stay proxy antihypertensive
    # treatment only where a systemic hypertension diagnosis is documented.
    candidates = {
        (row["subject_id"], row["hadm_id"]): (row["admit"], row["discharge"])
        for row in pending.values()
        if row["features"]["hypertension"]
    }
    windows = pd.DataFrame(
        [(pid, hadm, adm, dc) for (pid, hadm), (adm, dc) in candidates.items()],
        columns=["subject_id", "hadm_id", "admit", "discharge"],
    )
    windows["admit"] = pd.to_datetime(windows["admit"], format="mixed")
    windows["discharge"] = pd.to_datetime(windows["discharge"], format="mixed")
    hadms = set(windows["hadm_id"])
    treated = set()
    reader = pd.read_csv(
        path,
        usecols=["subject_id", "hadm_id", "starttime", "stoptime", "drug", "route"],
        chunksize=500_000,
    )
    for chunk in reader:
        chunk = chunk[
            chunk["hadm_id"].isin(hadms)
            & chunk["route"].str.contains(ORAL_ROUTE, na=False)
        ]
        chunk = chunk[chunk["drug"].str.contains(ANTIHYPERTENSIVE, na=False)]
        if chunk.empty:
            continue
        part = chunk.merge(
            windows, on=["subject_id", "hadm_id"], validate="many_to_one"
        )
        start = pd.to_datetime(part["starttime"], format="mixed", errors="coerce")
        stop = pd.to_datetime(part["stoptime"], format="mixed", errors="coerce")
        overlaps = (
            start.ge(part["admit"])
            & start.le(part["discharge"])
            & stop.ge(part["discharge"] - pd.Timedelta(days=1))
            & stop.ge(start)
        )
        treated.update(
            part.loc[overlaps, ["subject_id", "hadm_id"]].itertuples(
                index=False, name=None
            )
        )

    calculator = CalculatorFactory.create("framingham")
    assumptions = Counter()
    n_treated = 0
    for sample_id, row in pending.items():
        if (row["subject_id"], row["hadm_id"]) in treated:
            features = {
                **row["features"],
                "hypertension_treatment": True,
                "hypertension_treatment_documented": True,
            }
            result = calculator.calculate_result(features)
            scores.at[sample_id, "framingham"] = result.risk_score
            assumptions.update(result.assumptions)
            n_treated += 1
        else:
            assumptions.update(row["assumptions"])
    return {
        "treated_by_historical_prescription_proxy": n_treated,
        "formula_assumptions": dict(assumptions),
    }


def join_haced(cohort: pd.DataFrame, csv: Path) -> pd.DataFrame:
    saved = pd.read_csv(csv).set_index("sample_id", verify_integrity=True)
    if not (saved["subset_split"] == "test").all():
        raise ValueError("HACED CSV includes rows outside the test split")
    observed = cohort[[f"m_{h}" for h in HORIZON_KEYS]].any(axis=1)
    if set(saved.index) != set(cohort.index[observed]):
        raise ValueError(
            "Saved HACED predictions do not match the observed test cohort"
        )
    cohort = cohort.loc[saved.index].copy()
    if not np.array_equal(
        cohort["patient_id"].to_numpy(), saved["patient_id"].to_numpy()
    ):
        raise ValueError("HACED patient IDs do not match")
    for h in HORIZON_KEYS:
        for actual, expected in ((f"y_{h}", f"y_true_{h}"), (f"m_{h}", f"mask_{h}_x")):
            if not np.array_equal(
                cohort[actual].to_numpy(), saved[expected].to_numpy()
            ):
                raise ValueError(f"HACED predictions have mismatched {actual}")
        cohort[f"haced_{h}"] = saved[f"prob_{h}"]
        if not np.isfinite(cohort[f"haced_{h}"].to_numpy()).all():
            raise ValueError(f"Non-finite scores in HACED source: {h}")
    return cohort


def evaluate(cohort: pd.DataFrame, scope: str, models: tuple[str, ...]) -> list[dict]:
    rows = []
    for days, h in zip(HORIZONS, HORIZON_KEYS):
        observed = cohort[cohort[f"m_{h}"] == 1]
        labels = observed[f"y_{h}"].to_numpy()
        row = {
            "cohort": scope,
            "horizon_days": days,
            "n_observed": len(labels),
            "n_positive": int(labels.sum()),
            "prevalence": labels.mean() if len(labels) else np.nan,
        }
        for name in models:
            scores = observed[f"haced_{h}" if name == "haced" else name].to_numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"Invalid scores on {scope}/{name}/{h}")
            values = (np.nan,) * len(METRICS)
            if np.unique(labels).size == 2:
                values = (
                    roc_auc_score(labels, scores),
                    average_precision_score(labels, scores),
                    recall_at_fpr(labels, scores, 0.10),
                )
            rows.append({**row, "model": name, **dict(zip(METRICS, values))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--haced-predictions", type=Path, default=HACED)
    parser.add_argument("--prescriptions", type=Path, default=PRESCRIPTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    cohort, scores, pending = load_test_cohort(args.data)
    print("Matching historical prescriptions for Framingham", flush=True)
    treatment = update_framingham_treatment(scores, pending, args.prescriptions)
    paired = join_haced(cohort, args.haced_predictions).join(
        scores, validate="one_to_one"
    )
    groups = {
        "all": paired,
        **{name: paired[paired[name].notna()] for name in SCORES},
        "brain_care_all_5_items": paired[paired["brain_care_full_five"]],
        "framingham_smoking_observed": paired[
            paired["framingham"].notna() & paired["smoking_observed"]
        ],
    }
    rows = evaluate(paired, "all", ("haced",))
    for name in SCORES:
        rows.extend(evaluate(groups[name], name, ("haced", name)))
    rows.extend(
        evaluate(
            groups["brain_care_all_5_items"],
            "brain_care_all_5_items",
            ("haced", "brain_care"),
        )
    )
    rows.extend(
        evaluate(
            groups["framingham_smoking_observed"],
            "framingham_smoking_observed",
            ("haced", "framingham"),
        )
    )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["cohort", "model"], sort=False)[list(METRICS)]
        .mean()
        .reset_index()
    )
    summary["test_samples_with_any_observed_horizon"] = summary["cohort"].map(
        {name: len(group) for name, group in groups.items()}
    )
    summary["test_patients_with_any_observed_horizon"] = summary["cohort"].map(
        {name: int(group["patient_id"].nunique()) for name, group in groups.items()}
    )
    coverage = {}
    for name in SCORES:
        coverage[name] = {
            "eligible_full_test": int(scores[f"{name}_eligible"].sum()),
            "scorable_full_test": int(scores[name].notna().sum()),
            "scorable_test_with_any_observed_horizon": len(groups[name]),
        }
    protocol = {
        "dataset": str(args.data),
        "source_haced_predictions": str(args.haced_predictions),
        "source_prescriptions": str(args.prescriptions),
        "test_samples": len(cohort),
        "test_patients": int(cohort["patient_id"].nunique()),
        "test_samples_with_any_observed_horizon": len(paired),
        "test_patients_with_any_observed_horizon": int(paired["patient_id"].nunique()),
        "coverage": coverage,
        "framingham_treatment_and_assumptions": treatment,
        "brain_care_all_5_items_scorable_full_test": int(
            scores["brain_care_full_five"].sum()
        ),
        "target": "Any stroke; fixed patient test split; same labels and observed masks as saved HACED predictions",
        "rank_scores": "One fixed clinical score per sample, evaluated separately at five horizons",
        "recall_at_fpr10": "TPR interpolated at FPR=.10 on the test-slice ROC, as in the saved HACED results",
        "framingham": "Age 55–84, no coded prior stroke or unspecified stroke/TIA history, systolic BP required. "
        "Uses recorded risk factors and generic antihypertensive oral prescriptions overlapping the last day "
        "of the latest completed admission in patients with coded systemic HTN. No current medication reconciliation. "
        "Undocumented smoking, ECG-LVH and treatment are treated as absent by the formula adapter.",
        "cha2ds2_vasc": "Coded AF, excluding isolated or ambiguous flutter. Uses documented comorbidities and "
        "prior stroke/TIA or systemic arterial embolism/thrombosis. Vascular disease uses prior MI, "
        "coded peripheral arterial disease or aortic atherosclerosis.",
        "brain_care": "Repository five-item observed-component proxy, risk direction 1 minus points/max of "
        "observed items. No imputation for the rest of the original score.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.8f")
    detail.to_csv(args.output / "by_horizon.csv", index=False, float_format="%.8f")
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
