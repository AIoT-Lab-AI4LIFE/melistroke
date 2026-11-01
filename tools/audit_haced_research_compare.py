"""Metrics, small fixed logistic probes and conditional uncertainty for the audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_haced_research import FEATURES, HORIZONS, ROOT, TASKS, load_predictions, log, save_json


def ece(y, score, bins=15):
    group = np.clip(np.digitize(score, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum(np.mean(group == i) * abs(np.mean(y[group == i]) - np.mean(score[group == i]))
               for i in range(bins) if np.any(group == i))


def binary_metrics(y, score, train_prevalence, weight):
    fpr, tpr, cuts = roc_curve(y, score)
    threshold = cuts[np.flatnonzero(fpr <= .10)[-1]]
    alert = score >= threshold
    s = np.clip(score, 1e-12, 1 - 1e-12)
    brier = float(np.mean((y - score) ** 2))
    constant_brier = float(np.mean((y - train_prevalence) ** 2))
    return {
        "n": len(y), "positive": int(np.sum(y)), "prevalence": float(np.mean(y)),
        "AUC": roc_auc_score(y, score), "AUPRC": average_precision_score(y, score),
        "Brier": brier, "ECE15": ece(y, score),
        "mean_score": float(np.mean(score)), "Brier_train_constant": constant_brier,
        "Brier_skill_train_constant": 1 - brier / constant_brier,
        "Recall_test_ROC_FPR10": float(np.interp(.1, fpr, tpr)),
        "test_selected_FPR10_threshold": float(threshold),
        "test_selected_FPR10_recall": float(np.mean(alert[y == 1])),
        "test_selected_FPR10_FPR": float(np.mean(alert[y == 0])),
        "test_selected_FPR10_PPV": float(np.mean(y[alert])) if np.any(alert) else 0,
        "weighted_BCE": float(np.mean(-weight * y * np.log(s) - (1 - y) * np.log1p(-s))),
        "weighted_BCE_constant_0_5": float(np.mean((weight * y + (1 - y)) * np.log(2))),
    }


def prepare_bootstrap(y, masks, scores, groups):
    parts = []
    for h in range(len(HORIZONS)):
        valid = masks[:, h]
        yh, sh, gh = y[valid, h], scores[valid, h], groups[valid]
        order = np.argsort(-sh, kind="stable")
        yh, sh, gh = yh[order], sh[order], gh[order]
        ends = np.r_[np.where(np.diff(sh))[0], len(sh) - 1]
        parts.append((yh, gh, ends))
    return parts


def weighted_macro_ap(parts, counts):
    values = []
    for y, g, ends in parts:
        w = counts[g]
        tp, total = np.cumsum(y * w)[ends], np.cumsum(w)[ends]
        precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0)
        values.append(np.sum(np.diff(np.r_[0, tp]) / tp[-1] * precision))
    return float(np.mean(values))


def bootstrap_models(task, cohort, models, out):
    unique, groups = np.unique(cohort.subject_id, return_inverse=True)
    y = cohort[[f"y_{h}" for h in HORIZONS]].to_numpy()
    masks = cohort[[f"m_{h}" for h in HORIZONS]].to_numpy().astype(bool)
    prepared = {name: prepare_bootstrap(y, masks, score, groups) for name, score in models.items()}
    rng = np.random.default_rng(20261029)
    reps = 1000
    samples = {name: [] for name in prepared}
    point = {name: weighted_macro_ap(parts, np.ones(len(unique))) for name, parts in prepared.items()}
    for _ in range(reps):
        counts = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
        for name, parts in prepared.items():
            samples[name].append(weighted_macro_ap(parts, counts))
    result = []
    for name in prepared:
        if name == "HACED":
            continue
        differences = np.asarray(samples["HACED"]) - np.asarray(samples[name])
        low, high = np.quantile(differences, [.025, .975])
        result.append({"task": task, "contrast": f"HACED minus {name}", "delta_macro_AUPRC": point["HACED"] - point[name],
                       "CI95_low": low, "CI95_high": high, "patient_clusters": len(unique), "replicates": reps,
                       "scope": "Fixed trained models; percentile patient-cluster CI; exploratory, no selection/multiplicity/seed correction"})
    log(f"{task}: completed patient-cluster bootstrap for {len(models)} saved/probe models")
    return result


def fit_probe(cohort, task, out):
    train = cohort[cohort.split.eq("train") & cohort[[f"m_{h}" for h in HORIZONS]].sum(axis=1).gt(0)]
    test = cohort[cohort.split.eq("test") & cohort[[f"m_{h}" for h in HORIZONS]].sum(axis=1).gt(0)].sort_values("sample_id")
    validation = cohort[cohort.split.eq("val") & cohort[[f"m_{h}" for h in HORIZONS]].sum(axis=1).gt(0)]
    scores, val_rows, coef_rows = [], [], []
    for h in HORIZONS:
        valid = train[f"m_{h}"].eq(1)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, solver="lbfgs", class_weight=None))
        with threadpool_limits(limits=1):
            model.fit(train.loc[valid, FEATURES], train.loc[valid, f"y_{h}"])
        scores.append(model.predict_proba(test[FEATURES])[:, 1])
        v = validation[validation[f"m_{h}"].eq(1)]
        val_rows.append({"task": task, "horizon": h, "AUPRC": average_precision_score(v[f"y_{h}"], model.predict_proba(v[FEATURES])[:, 1]), "training_observed": int(valid.sum())})
        coef_rows.extend({"task": task, "horizon": h, "feature": feature, "standardized_coefficient": value}
                         for feature, value in zip(FEATURES, model[-1].coef_[0]))
    log(f"{task}: fit predefined 15-feature history logistic probe on training data only")
    return test, np.stack(scores, axis=1), val_rows, coef_rows


def ranking_batch_audit(cohort, task):
    train = cohort[cohort.split.eq("train") & cohort[[f"m_{h}" for h in HORIZONS]].sum(axis=1).gt(0)]
    order = np.random.default_rng(42).permutation(len(train))
    y = train[[f"y_{h}" for h in HORIZONS]].to_numpy()[order]
    m = train[[f"m_{h}" for h in HORIZONS]].to_numpy().astype(bool)[order]
    c = train.hard_negative_candidate.to_numpy(dtype=bool)[order]
    pad = (-len(train)) % 4
    if pad:
        y = np.pad(y, ((0, pad), (0, 0)))
        m = np.pad(m, ((0, pad), (0, 0)), constant_values=False)
        c = np.pad(c, (0, pad), constant_values=False)
    y, m, c = y.reshape(-1, 4, 5), m.reshape(-1, 4, 5), c.reshape(-1, 4, 1)
    pos = ((y > .5) & m).sum(axis=1)
    neg = ((y < .5) & m & c).sum(axis=1)
    pairs = pos * neg
    return [{"task": task, "horizon": h, "batches": len(pairs), "fraction_batches_with_eligible_pairs": float(np.mean(pairs[:, j] > 0)),
             "mean_possible_pairs_per_batch": float(np.mean(pairs[:, j])), "fraction_batches_with_pair_at_any_horizon": float(np.mean((pairs > 0).any(axis=1))),
             "scope": "One simulated random permutation, batch size 4; candidate/label/mask co-occurrence, not measured nonzero hinge gradients"}
            for j, h in enumerate(HORIZONS)]


def compare(out):
    runs = pd.read_csv(out / "all_runs.csv")
    metric_rows, subset_rows, gate_rows, rank_rows, mono_rows = [], [], [], [], []
    bootstrap_rows, coefficients, validation_rows, compatibility = [], [], [], []
    preferred = {
        "exp21_haced_rank_no_historical": "HACED",
        "exp28_haced_rank_no_historical_single_stream": "Shared",
        "exp29_haced_rank_no_historical_acute_only": "Acute output only",
        "exp30_haced_rank_no_historical_chronic_only": "Chronic output only",
        "baseline_tft_bce": "TFT-BCE",
        "baseline_matched_discrete_hazard": "Logistic hazard",
        "baseline_deephit_single": "DeepHitSingle",
        "exp05_gt_behrt": "GT-BEHRT",
    }
    notes_cache = ROOT / "results/ami_haced_behaviour/restricted/sample_features.pkl"
    note_map = None
    if notes_cache.exists():
        cached = pd.read_pickle(notes_cache)
        if "has_note" in cached and "sample_id" in cached:
            cached["canonical_id"] = cached.sample_id.str.replace(r"^(ami|aki)_", "", regex=True)
            note_map = cached.set_index("canonical_id").has_note
    for task in TASKS:
        cohort = pd.read_pickle(out / f"restricted/cohort_{task}.pkl")
        if note_map is not None:
            cohort["has_note_cached_shared_history"] = cohort.sample_id.str.replace(r"^(ami|aki)_", "", regex=True).map(note_map)
        probe_test, probe_scores, val_rows, coefs = fit_probe(cohort, task, out)
        coefficients.extend(coefs)
        validation_rows.extend(val_rows)
        test = probe_test.set_index("sample_id")
        train = cohort[cohort.split.eq("train")]
        models = {"History logistic probe": probe_scores}
        candidates = runs[runs.task.eq(task)]
        dataset_y = test[[f"y_{h}" for h in HORIZONS]].to_numpy()
        dataset_m = test[[f"m_{h}" for h in HORIZONS]].to_numpy()
        for _, run in candidates.iterrows():
            if not bool(run.prediction_exists):
                continue
            p = load_predictions(run.path, task).set_index("sample_id")
            same_samples = set(p.index) == set(test.index)
            compatibility.append({"task": task, "run": run.run, "same_evaluation_samples": same_samples, "samples": len(p)})
            if not same_samples:
                continue
            p = p.reindex(test.index)
            assert np.array_equal(dataset_y, p[[f"y_{h}" for h in HORIZONS]])
            assert np.array_equal(dataset_m, p[[f"m_{h}" for h in HORIZONS]])
            scores = p[[f"score_{h}" for h in HORIZONS]].to_numpy()
            name = preferred.get(run.run, run.run)
            if run.run in preferred:
                models[name] = scores
            evaluate_model(task, name, run.run, scores, p, test, train, metric_rows, subset_rows, mono_rows)
            if name == "HACED":
                gate_rows.extend(gate_audit(task, p, test))
                corr = pd.DataFrame(scores, columns=HORIZONS).corr(method="spearman")
                corr.to_csv(out / f"{task}_score_rank_correlations.csv")
        evaluate_model(task, "History logistic probe", "new_train_only_history_probe", probe_scores, None, test, train, metric_rows, subset_rows, mono_rows)
        bootstrap_rows.extend(bootstrap_models(task, test.reset_index(), models, out))
        rank_rows.extend(ranking_batch_audit(cohort, task))
        # No record identifiers are included in the public aggregate tables.
        log(f"{task}: evaluated {len(candidates)} historical runs plus the fixed history probe")
    for filename, rows in [
        ("metrics_recomputed.csv", metric_rows), ("subgroups.csv", subset_rows),
        ("gate_behavior.csv", gate_rows), ("monotonicity.csv", mono_rows),
        ("patient_bootstrap.csv", bootstrap_rows), ("ranking_batch_coverage.csv", rank_rows),
        ("history_probe_coefficients.csv", coefficients), ("history_probe_validation.csv", validation_rows),
        ("sample_compatibility.csv", compatibility),
    ]:
        pd.DataFrame(rows).to_csv(out / filename, index=False)
    metrics = pd.DataFrame(metric_rows)
    numeric = ["AUPRC", "AUC", "Brier", "ECE15", "Brier_skill_train_constant", "Recall_test_ROC_FPR10", "mean_score", "weighted_BCE", "weighted_BCE_constant_0_5"]
    macro = metrics.groupby(["task", "model", "run"], as_index=False)[numeric].mean()
    macro.to_csv(out / "macro_recomputed.csv", index=False)
    check = macro.merge(runs[["task", "run", "macro_AUPRC", "macro_AUC", "macro_Recall_at_FPR_10"]], on=["task", "run"], how="left")
    check["AP_recomputed_minus_saved"] = check.AUPRC - check.macro_AUPRC
    check["AUC_recomputed_minus_saved"] = check.AUC - check.macro_AUC
    check["R10_recomputed_minus_saved"] = check.Recall_test_ROC_FPR10 - check.macro_Recall_at_FPR_10
    check.to_csv(out / "saved_metric_reconciliation.csv", index=False)
    save_json(out / "probe_protocol.json", {
        "features": FEATURES, "model": "StandardScaler + unweighted L2 LogisticRegression C=1, lbfgs, max_iter=2000, one model per task/horizon",
        "selection": "No hyperparameter search; no test fitting/calibration; validation metrics reported without selecting variants",
        "interpretation": "Exploratory diagnostic on previously inspected test sets; not a new confirmatory benchmark",
        "input_difference": "Uses explicit index-to-last-discharge gap and age at index, unlike legacy HACED. It lacks notes and raw lab trajectories. This is not a matched-backbone ablation.",
        "uncertainty": "Patient-cluster bootstrap conditional on trained models/probes; no training-seed uncertainty or model-selection correction",
    })


def evaluate_model(task, name, run, scores, prediction, test, train, metrics, subsets, monotonicity):
    for j, h in enumerate(HORIZONS):
        observed = test[f"m_{h}"].eq(1).to_numpy()
        y = test.loc[observed, f"y_{h}"].to_numpy()
        s = scores[observed, j]
        train_obs = train.loc[train[f"m_{h}"].eq(1), f"y_{h}"]
        prev = float(train_obs.mean())
        weight = min(100., (1 - prev) / prev)
        result = binary_metrics(y, s, prev, weight)
        metrics.append({"task": task, "model": name, "run": run, "horizon": h, **result})
        if name not in {"HACED", "TFT-BCE", "GT-BEHRT", "Shared", "History logistic probe", "Logistic hazard", "DeepHitSingle"}:
            continue
        threshold = result["test_selected_FPR10_threshold"]
        flags = {
            "all": np.ones(len(test), dtype=bool),
            "no_day0": ~test[f"{task}_days_to_event"].eq(0).to_numpy(),
            "prior_target_in_retained_history": test[f"prior_{task}"].gt(0).to_numpy(),
            "no_prior_target_in_retained_history": test[f"prior_{task}"].eq(0).to_numpy(),
            "one_history_visit": test.history_length_full.eq(1).to_numpy(),
            "at_least_10_history_visits": test.history_length_full.ge(10).to_numpy(),
            "history_gap_at_most_30d": test.gap_discharge_days.le(30).to_numpy(),
            "history_gap_over_180d": test.gap_discharge_days.gt(180).to_numpy(),
            "hard_negative_candidates": test.hard_negative_candidate.astype(bool).to_numpy(),
            "ordinary_negatives": (~test.hard_negative_candidate.astype(bool) & test[f"y_{h}"].eq(0)).to_numpy(),
        }
        if "has_note_cached_shared_history" in test:
            flags["has_note"] = test.has_note_cached_shared_history.eq(1).to_numpy()
            flags["no_note"] = test.has_note_cached_shared_history.eq(0).to_numpy()
        for label, flag in flags.items():
            valid = observed & flag
            yy, ss = test.loc[valid, f"y_{h}"].to_numpy(), scores[valid, j]
            if not len(yy):
                continue
            alert = ss >= threshold
            row = {"task": task, "model": name, "horizon": h, "stratum": label, "n": len(yy), "positive": int(yy.sum()), "prevalence": float(yy.mean()),
                   "mean_score": float(ss.mean()), "AUPRC": average_precision_score(yy, ss) if yy.sum() and (1-yy).sum() else np.nan,
                   "AUC": roc_auc_score(yy, ss) if yy.sum() and (1-yy).sum() else np.nan,
                   "recall_at_whole_test_descriptive_threshold": float(alert[yy == 1].mean()) if yy.sum() else np.nan,
                   "FPR_at_whole_test_descriptive_threshold": float(alert[yy == 0].mean()) if (1-yy).sum() else np.nan}
            subsets.append(row)
    masks = test[[f"m_{h}" for h in HORIZONS]].to_numpy().astype(bool)
    eligible = masks[:, :-1] & masks[:, 1:]
    difference = scores[:, :-1] - scores[:, 1:]
    monotonicity.append({"task": task, "model": name, "run": run, "eligible_pairs": int(eligible.sum()),
                         "strict_pair_violation_percent": 100 * float(np.mean(difference[eligible] > 0)),
                         "tolerance_1e_3_pair_violation_percent": 100 * float(np.mean(difference[eligible] > .001)),
                         "tolerance_1e_3_any_violation_percent": 100 * float(((difference > .001) & eligible).any(axis=1).sum() / eligible.any(axis=1).sum())})


def gate_audit(task, prediction, test):
    priors = [.20 / .90, .25 / .90, .40 / .85, .55 / .85, .65 / .85]
    result = []
    for j, h in enumerate(HORIZONS):
        column = f"gate_chronic_{task}_{h}d"
        if column not in prediction:
            continue
        gate = prediction[column].to_numpy()
        result.append({"task": task, "horizon": h, "population": "all model-eligible test indices",
                       "chronic_mean": float(gate.mean()), "chronic_std": float(gate.std()),
                       "chronic_p05": float(np.quantile(gate, .05)), "chronic_p95": float(np.quantile(gate, .95)),
                       "chronic_prior": priors[j], "mean_absolute_distance_prior": float(np.mean(abs(gate - priors[j]))),
                       "spearman_gate_history_length": float(spearmanr(gate, test.history_length_full).statistic),
                       "spearman_gate_index_gap": float(spearmanr(gate, test.gap_discharge_days).statistic)})
    return result
