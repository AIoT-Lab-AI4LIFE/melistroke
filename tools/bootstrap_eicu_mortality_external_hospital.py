"""Paired patient/hospital cluster bootstrap of saved external-eICU predictions.

Dependencies: numpy and numba; --self-test additionally uses scikit-learn.
Does not retrain, select checkpoints, tune thresholds, or alter original runs.
Example (from repository root):
  python tools/bootstrap_eicu_mortality_external_hospital.py --replicates 2000 --threads 8
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import numba
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[1]
HOURS = (6, 12, 24, 48, 72)
METRICS = ("AUPRC", "AUC", "Recall_at_FPR_10", "F1", "Brier", "ECE")
RUN_ROOT = ROOT / "results/haced/eicu_mortality_external_hospital"


@njit(cache=True)
def _metric_one(y, scores, groups, ends, multiplicity, positive, negative):
    """Exact weighted AP/ROC with all tied-score groups kept together."""
    result = np.empty(6, dtype=np.float64)
    if positive <= 0 or negative <= 0:
        result[:] = np.nan
        return result
    tp = fp = ap_numerator = auc_numerator = 0.0
    brier = tp50 = fp50 = recall_count = 0.0
    bin_count = np.zeros(15, dtype=np.float64)
    bin_positive = np.zeros(15, dtype=np.float64)
    bin_score = np.zeros(15, dtype=np.float64)
    target_fp = .1 * negative
    start = 0
    for stop in ends:
        old_tp, old_fp = tp, fp
        for i in range(start, stop):
            weight = multiplicity[groups[i]]
            if weight == 0:
                continue
            score = scores[i]
            label = y[i]
            tp += weight * label
            fp += weight * (1 - label)
            brier += weight * (score - label) ** 2
            if score >= .5:
                tp50 += weight * label
                fp50 += weight * (1 - label)
            b = min(14, int(score * 15))
            bin_count[b] += weight
            bin_positive[b] += weight * label
            bin_score[b] += weight * score
        if tp + fp > 0:
            ap_numerator += (tp - old_tp) * tp / (tp + fp)
        auc_numerator += (fp - old_fp) * (old_tp + tp) * .5
        # This is np.interp(.1, ROC_FPR, ROC_TPR), including vertical ties.
        if fp <= target_fp:
            recall_count = tp
        elif old_fp <= target_fp and fp > old_fp:
            recall_count = old_tp + (target_fp - old_fp) * (tp - old_tp) / (fp - old_fp)
        start = stop
    result[0] = ap_numerator / positive
    result[1] = auc_numerator / (positive * negative)
    result[2] = recall_count / positive
    result[3] = 2 * tp50 / (positive + tp50 + fp50)
    result[4] = brier / (positive + negative)
    result[5] = np.abs(bin_positive - bin_score).sum() / (positive + negative)
    return result


@njit(cache=True, parallel=True)
def _evaluate_draws(prepared, multiplicities, positive, negative):
    draws = multiplicities.shape[0]
    result = np.empty((draws, 5, 6), dtype=np.float64)
    for r in prange(draws):
        for h in range(5):
            y, scores, groups, ends = prepared[h]
            result[r, h, :] = _metric_one(
                y, scores, groups, ends, multiplicities[r], positive[r, h], negative[r, h]
            )
    return result


def prepare(labels, scores, group_ids):
    output = []
    for h in range(5):
        order = np.argsort(-scores[:, h], kind="stable")
        sh = np.ascontiguousarray(scores[order, h], dtype=np.float64)
        ends = np.r_[np.flatnonzero(sh[1:] != sh[:-1]) + 1, len(sh)].astype(np.int64)
        output.append((np.ascontiguousarray(labels[order, h], dtype=np.int8), sh,
                       np.ascontiguousarray(group_ids[order], dtype=np.int64), ends))
    return output


def read_predictions(path):
    ids, people, hospitals, stays, landmarks, labels, masks, scores = [], [], [], [], [], [], [], []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            ids.append(row["sample_id"])
            people.append(int(row["patient_id"]))
            hospitals.append(int(row["hospital_id"]))
            stays.append(int(row["hospital_stay_id"]))
            landmarks.append(int(row["index_hours"]))
            labels.append([int(row[f"y_true_mortality_{h}h"]) for h in HOURS])
            masks.append([int(row[f"mask_mortality_{h}h"]) for h in HOURS])
            scores.append([float(row[f"prob_mortality_{h}h"]) for h in HOURS])
    return {"ids": ids, "people": np.asarray(people), "hospitals": np.asarray(hospitals),
            "stays": np.asarray(stays), "landmarks": np.asarray(landmarks),
            "labels": np.asarray(labels, dtype=np.int8), "masks": np.asarray(masks, dtype=np.int8),
            # Match compute_multihorizon_metrics: saved scores originated as float32.
            "scores": np.asarray(scores, dtype=np.float32).astype(np.float64)}


def self_test():
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, f1_score

    rng = np.random.default_rng(616)
    for iteration in range(35):
        length = 50 + iteration
        y = rng.integers(0, 2, length)
        # Include equal scores, zero-weight groups and bin/decision boundaries.
        scores = rng.choice(np.array([0., .1, .2, .5, .6, .8, .9, 1.]), length)
        groups = rng.integers(0, 15, length)
        counts = rng.integers(0, 5, 15)
        weights = counts[groups]
        ey, es = np.repeat(y, weights), np.repeat(scores, weights)
        if len(np.unique(ey)) != 2:
            continue
        matrix_y = np.repeat(y[:, None], 5, axis=1)
        matrix_s = np.repeat(scores[:, None], 5, axis=1)
        prepared = prepare(matrix_y, matrix_s, groups)[0]
        actual = _metric_one(*prepared, counts, ey.sum(), len(ey) - ey.sum())
        fp, tp, _ = roc_curve(ey, es)
        bins = np.clip(np.digitize(es, np.linspace(0, 1, 16)[1:-1]), 0, 14)
        ece = sum(abs(np.sum(ey[bins == b]) - np.sum(es[bins == b])) for b in range(15)) / len(ey)
        expected = [average_precision_score(ey, es), roc_auc_score(ey, es),
                    np.interp(.1, fp, tp), f1_score(ey, es >= .5), np.mean((ey-es)**2), ece]
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)
    print("Self-test passed: 35 tied-score/zero-multiplicity weighted cases match explicitly expanded sklearn metrics.", flush=True)


def weights_for(reference, unit, repeats, seed):
    unique, inverse = np.unique(reference[unit], return_inverse=True)
    # Independent streams per unit, with the same stream shared by every model.
    stream = 0 if unit == "people" else 1
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
    count = len(unique)
    weights = rng.multinomial(count, np.full(count, 1/count), size=repeats)
    if weights.max() > np.iinfo(np.uint16).max:
        raise ValueError("Cluster multiplicity exceeds uint16 storage")
    weights = weights.astype(np.uint16)
    pos_per_cluster = np.stack([
        np.bincount(inverse, weights=reference["labels"][:, h], minlength=count) for h in range(5)
    ], axis=1)
    obs_per_cluster = np.bincount(inverse, minlength=count)
    positive = weights.astype(np.float64) @ pos_per_cluster
    observed = weights.astype(np.float64) @ obs_per_cluster
    negative = observed[:, None] - positive
    return weights, inverse, positive, negative, count


def summaries(values, point):
    valid = np.isfinite(values).all(axis=1)
    data = values[valid]
    if len(data) < .99 * len(values):
        raise ValueError("More than 1% draws have an unobserved/single-class horizon")
    # Require all five horizons; never silently change macro to fewer horizons.
    low, high = np.quantile(data, [.025, .975], axis=0, method="linear")
    return [{"point": float(point[j]), "ci95_low": float(low[j]), "ci95_high": float(high[j]),
             "bootstrap_mean": float(data[:, j].mean()), "bootstrap_sd": float(data[:, j].std(ddof=1)),
             "valid_replicates": int(valid.sum()), "invalid_replicates": int((~valid).sum())}
            for j in range(len(METRICS))]


def write_outputs(output, runs, units, points, samples, metadata):
    output.mkdir(parents=True, exist_ok=True)
    metric_rows, delta_rows, horizon_rows = [], [], []
    ref = runs.index("HACED")
    for unit in units:
        array = samples[unit]  # [models, draws, horizons, metrics]
        macro = array.mean(axis=2)
        for i, run in enumerate(runs):
            for metric, entry in zip(METRICS, summaries(macro[i], points[i].mean(axis=0))):
                metric_rows.append(dict(unit=unit, run=run, metric=metric, **entry))
            for h, hours in enumerate(HOURS):
                for metric, entry in zip(METRICS, summaries(array[i, :, h], points[i, h])):
                    horizon_rows.append(dict(unit=unit, run=run, horizon_hours=hours, metric=metric, **entry))
            if i == ref:
                continue
            difference = macro[ref] - macro[i]
            point_delta = (points[ref] - points[i]).mean(axis=0)
            for j, (metric, entry) in enumerate(zip(METRICS, summaries(difference, point_delta))):
                valid = np.isfinite(difference).all(axis=1)
                delta_rows.append(dict(unit=unit, reference="HACED", comparator=run, metric=metric,
                                       **entry, bootstrap_fraction_delta_gt_zero=float(np.mean(difference[valid, j] > 0)),
                                       ci_excludes_zero=bool(entry["ci95_low"] > 0 or entry["ci95_high"] < 0)))
    for name, rows in [("model_intervals.csv", metric_rows), ("paired_differences.csv", delta_rows),
                       ("horizon_intervals.csv", horizon_rows)]:
        with (output / name).open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(output / "replicates.npz", runs=np.array(runs), horizons=np.array(HOURS),
                        metrics=np.array(METRICS), point=points, **samples)
    metadata["models"] = runs
    metadata["model_intervals"] = metric_rows
    metadata["paired_differences"] = delta_rows
    metadata["horizon_intervals"] = horizon_rows
    (output / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--units", nargs="+", choices=["patient", "hospital"], default=["patient", "hospital"])
    parser.add_argument("--output", type=Path, default=RUN_ROOT / "bootstrap_patient_hospital_2000")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.replicates < 2:
        parser.error("--replicates must be at least 2")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; choose a new --output")
    started = time.monotonic()
    numba.set_num_threads(args.threads)
    runs = args.models or sorted(p.name for p in RUN_ROOT.iterdir() if (p / "final_summary.json").exists())
    if "HACED" not in runs:
        parser.error("HACED must be included for paired differences")
    reference = read_predictions(RUN_ROOT / "HACED/predictions/preds_fold_1.csv")
    assert len(reference["ids"]) == len(set(reference["ids"])) == 67849
    assert len(np.unique(reference["people"])) == 24140
    assert len(np.unique(reference["hospitals"])) == 40
    assert np.all(reference["masks"] == 1)
    assert reference["labels"].sum(axis=0).tolist() == [217, 425, 783, 1413, 1909]
    unique_people, people_inverse = np.unique(reference["people"], return_inverse=True)
    patient_order = np.argsort(people_inverse, kind="stable")
    adjacent_same_person = np.diff(people_inverse[patient_order]) == 0
    assert np.all(np.diff(reference["hospitals"][patient_order])[adjacent_same_person] == 0)
    schemes = {}
    for unit in args.units:
        schemes[unit] = weights_for(reference, "people" if unit == "patient" else "hospitals", args.replicates, args.seed)
        print(f"Prepared {args.replicates} {unit}-cluster draws, clusters={schemes[unit][-1]}", flush=True)
    samples = {unit: np.empty((len(runs), args.replicates, 5, 6)) for unit in args.units}
    points = np.empty((len(runs), 5, 6))
    sources = {}
    for i, run in enumerate(runs):
        path = RUN_ROOT / run / "predictions/preds_fold_1.csv"
        data = reference if run == "HACED" else read_predictions(path)
        assert data["ids"] == reference["ids"], run
        for key in ["labels", "masks", "people", "hospitals", "stays", "landmarks"]:
            np.testing.assert_array_equal(data[key], reference[key], err_msg=run+":"+key)
        assert np.isfinite(data["scores"]).all() and ((data["scores"] >= 0) & (data["scores"] <= 1)).all()
        sources[run] = {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        simple = prepare(reference["labels"], data["scores"], np.zeros(len(data["ids"]), dtype=np.int64))
        for h in range(5):
            pos = reference["labels"][:, h].sum()
            points[i, h] = _metric_one(*simple[h], np.array([1]), pos, len(data["ids"]) - pos)
        original = json.loads((RUN_ROOT / run / "results/test_metrics_fold_1.json").read_text())
        for h in range(5):
            for j, metric in enumerate(METRICS):
                np.testing.assert_allclose(points[i, h, j], original["by_horizon"][h][metric], atol=2e-11, rtol=2e-11,
                                           err_msg=f"{run}/{HOURS[h]}/{metric}")
        for unit in args.units:
            weights, inverse, positive, negative, _ = schemes[unit]
            parts = prepare(reference["labels"], data["scores"], inverse)
            before = time.monotonic()
            samples[unit][i] = _evaluate_draws(parts, weights, positive, negative)
            print(f"{run}: {unit} bootstrap done ({time.monotonic()-before:.1f}s; total {time.monotonic()-started:.1f}s)", flush=True)
    metadata = {
        "dataset": "eicu_mortality_external_hospital", "seed": args.seed, "replicates": args.replicates,
        "threads": args.threads, "n_samples": len(reference["ids"]), "n_patient_clusters": len(unique_people),
        "n_hospital_clusters": 40, "units": args.units,
        "method": "ordinary nonparametric paired cluster bootstrap; clusters sampled uniformly with replacement; all their samples/horizons retained",
        "patient_scope": "patient-cluster resampling from the observed test cohort; conditional on its observed hospital mixture",
        "hospital_scope": "hospital-cluster resampling among 40 held-out hospitals; retains all their patients/landmarks; pooled sample-weighted metrics",
        "interval": "pointwise 95% percentile, numpy linear quantiles at 0.025/0.975; not simultaneous/multiplicity-adjusted",
        "pairing": "same cluster multiplicities in each draw for all 13 checkpoints; intervals of paired metric differences, not subtraction of independent CI endpoints",
        "rng": "numpy PCG64; SeedSequence([seed, 0]) for patients and [seed, 1] for hospitals; multinomial(C, [1/C]*C)",
        "macro": "unweighted mean of all five horizon metrics in each draw; invalid draws if any horizon loses a class",
        "score_precision": "round CSV probabilities back to float32, then evaluate in float64, matching original metric code",
        "Recall_at_FPR_10": "ROC interpolation recomputed within each draw; no validation-selected operational threshold",
        "F1_threshold": .5, "ECE_bins": 15,
        "limitations": ["fixed trained checkpoints and chosen split", "no retraining/training-seed uncertainty", "no checkpoint/model-selection or multiple-comparison correction",
                        "does not repair unequal training budgets or death-time proxy/label uncertainty", "bootstrap_fraction_delta_gt_zero is not a formal p-value"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__},
        "source_predictions": sources,
        "source_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_seconds": time.monotonic() - started,
    }
    write_outputs(args.output, runs, args.units, points, samples, metadata)
    print("Saved bootstrap outputs to", args.output, flush=True)


if __name__ == "__main__":
    main()
