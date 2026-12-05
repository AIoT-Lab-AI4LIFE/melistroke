"""Reconcile all out-of-fold predictions and render the English benchmark report."""

from __future__ import annotations

import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from src.bachmai_internal.data import save_json
from src.haced.metrics import expected_calibration_error, recall_at_fpr

from .experiment import (
    INDEX_ONLY,
    check_partitions,
    job_path,
    score_with_fit,
    threshold_and_calibration,
)
from .experiment_data import load_release, split_rows

DISPLAY = {
    "prevalence": "Training prevalence",
    "index_lr": "Index-only logistic regression",
    "summary_lr": "Index + history logistic regression",
    "extra_trees": "Extra Trees",
    "lstm": "LSTM",
    "gru": "GRU",
    "retain": "RETAIN",
    "hitanet": "HiTANet",
    "ode_gat": "ODE-GAT",
    "gt_behrt": "GT-BEHRT",
    "kedgn": "KEDGN",
    "ethos": "ETHOS",
    "carer": "CARER",
    "tft": "TFT-BCE",
    "adacare": "AdaCare",
    "haced": "HACED",
    "haced_no_rank": "HACED without ranking",
    "haced_index_only": "HACED index only",
    "haced_internal": "HACED-internal",
}
SUMMARY_FIELDS = [
    "method",
    "horizon_days",
    "positives",
    "negatives",
    "auprc",
    "auroc",
    "f1",
    "precision",
    "recall",
    "specificity",
    "balanced_accuracy",
    "mcc",
    "brier",
    "log_loss",
    "ece",
    "recall_at_fpr10",
]


def operating_points(y, decision):
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "npv": tn / max(tn + fn, 1),
        "fpr": fp / (fp + tn),
    }


def metrics(y, p, raw, decision, low_fpr):
    main = operating_points(y, decision)
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "negatives": int((1 - y).sum()),
        "prevalence": y.mean(),
        "auprc": average_precision_score(y, p),
        "auroc": roc_auc_score(y, p),
        "uncalibrated_auprc": average_precision_score(y, raw),
        "uncalibrated_auroc": roc_auc_score(y, raw),
        "f1": f1_score(y, decision, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, decision),
        "mcc": matthews_corrcoef(y, decision),
        "brier": brier_score_loss(y, p),
        "uncalibrated_brier": brier_score_loss(y, expit(raw)),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "ece": expected_calibration_error(y, p),
        "recall_at_fpr05": recall_at_fpr(y, p, 0.05),
        "recall_at_fpr10": recall_at_fpr(y, p, 0.10),
        **main,
        **{f"validation_fpr10_{k}": v for k, v in operating_points(y, low_fpr).items()},
    }


def weighted_ap(y, p, weights):
    """AP for bootstrap multiplicities, including exact score ties."""
    order = np.argsort(-p, kind="stable")
    edges = np.flatnonzero(np.r_[p[order][1:] != p[order][:-1], True])
    w = weights[:, order]
    tp = np.cumsum(w * y[order], axis=1)[:, edges]
    total = np.cumsum(w, axis=1)[:, edges]
    delta_tp = np.diff(tp, axis=1, prepend=0)
    precision = tp / np.maximum(total, 1)
    return (precision * delta_tp).sum(1) / tp[:, -1]


def bootstrap_weights(y, iterations, seed):
    rng = np.random.default_rng(seed)
    out = np.empty((iterations, len(y)), np.int16)
    for label in (0, 1):
        keep = y == label
        n = int(keep.sum())
        out[:, keep] = rng.multinomial(n, np.full(n, 1.0 / n), size=iterations)
    return out


def interval(values):
    return tuple(np.quantile(values, [0.025, 0.975]).tolist())


def audit_fold(obj, identity, name, fold, train, test, inner, data, cfg):
    if obj["run_id"] != identity or obj["job"] != (name, fold):
        raise ValueError("Fold result identity mismatch")
    if not np.array_equal(obj["train"], train) or not np.array_equal(obj["test"], test):
        raise ValueError("Fold result partitions differ from the common split")
    if len(obj["inner"]) != len(inner) or any(
        not np.array_equal(a, x) or not np.array_equal(b, v)
        for (a, b), (x, v) in zip(obj["inner"], inner, strict=True)
    ):
        raise ValueError("Fold tuning partitions differ from the common split")
    for a, b in inner:
        check_partitions(a, b, test, data["groups"])
    pre = obj["preprocessing"]
    if (
        pre["train_patients"] != sorted(set(data["groups"][train]))
        or pre["train_samples"] != train.tolist()
    ):
        raise ValueError("Fold preprocessing includes an unintended patient")
    expected_visits = sorted(
        {
            e
            for i in train
            for e in (
                data["sequences"][i][-1:]
                if name in INDEX_ONLY
                else data["sequences"][i]
            )
        }
    )
    if pre["train_visits"] != expected_visits:
        raise ValueError("Fold preprocessing includes other encounter features")
    selected = int(np.argmax([trial["mean_macro_ap"] for trial in obj["tuning"]]))
    if (
        obj["selected"] != selected
        or obj["param"] != obj["tuning"][selected]["parameter"]
    ):
        raise ValueError("Model selection differs from inner macro AP")
    y, m = data["y"][train], data["mask"][train]
    if (
        obj["inner_oof_logits"].shape != y.shape
        or not np.isfinite(obj["inner_oof_logits"]).all()
    ):
        raise ValueError("Incomplete inner calibration predictions")
    recal = threshold_and_calibration(obj["inner_oof_logits"], y, m)
    for actual, expected in zip(obj["calibration"], recal, strict=True):
        for k, v in expected.items():
            if isinstance(v, float):
                if not np.isclose(actual[k], v, rtol=1e-7, atol=1e-9):
                    raise ValueError("Fold calibration cannot be reproduced")
            elif actual[k] != v:
                raise ValueError("Fold calibration has incorrect support")
    recomputed = score_with_fit(obj["logits"], obj["calibration"])
    if (
        obj["logits"].shape != (len(test), len(cfg["horizons_days"]))
        or not np.isfinite(obj["logits"]).all()
        or any(
            not np.array_equal(obj[k], v)
            for k, v in zip(
                ["probability", "pred_f1", "pred_fpr10"], recomputed, strict=True
            )
        )
    ):
        raise ValueError("Fold result contains invalid probabilities or decisions")
    trace = obj["training_trace"]
    if trace:
        if (
            tuple(t["epoch"] for t in trace) != tuple(range(1, obj["epoch"] + 1))
            or not np.isfinite([t["mean_losses"] for t in trace]).all()
        ):
            raise ValueError("Incomplete training trace")
        pairs = sum(sum(t["rank_pairs"]) for t in trace)
        if (name == "haced") != (pairs > 0):
            raise ValueError(
                "Ranked HACED did not form valid training pairs or an ablation used ranking"
            )


def report(root, *, allow_smoke=False):
    root = Path(root)
    output = json.loads((root / "run_manifest.json").read_text())
    cfg = output["config"]
    if cfg["smoke"] and not allow_smoke:
        raise ValueError("A smoke run is not a final result")
    data = load_release(cfg)
    if output["dataset_sha256"] != data["manifest_sha256"]:
        raise ValueError("Task 3 dataset changed since training")
    y, m, groups = (data[k] for k in ("y", "mask", "groups"))
    outer = split_rows(y, m, groups, cfg["outer_folds"], cfg["seed"])
    hdays = cfg["horizons_days"]
    support, fold_metrics, select_rows, pair_rows = [], [], [], []
    assignment = np.zeros(len(y), int)
    scores = {
        name: {
            k: np.full(y.shape, np.nan)
            for k in ("logits", "probability", "pred_f1", "pred_fpr10")
        }
        for name in cfg["models"]
    }
    for fold, (train_all, test) in enumerate(outer):
        assignment[test] = fold + 1
        train = train_all[m[train_all].any(1)]
        parts = split_rows(
            y[train],
            m[train],
            groups[train],
            cfg["inner_folds"],
            cfg["seed"] + 100 + fold,
        )
        inner = [(train[a], train[b]) for a, b in parts]
        for kind, part in [("train", train), ("test", test)]:
            for h, days in enumerate(hdays):
                s = m[part, h]
                support.append(
                    {
                        "fold": fold + 1,
                        "partition": kind,
                        "horizon_days": days,
                        "n": len(part),
                        "positives": int(y[part[s], h].sum()),
                        "negatives": int((1 - y[part[s], h]).sum()),
                        "unknown": int((~s).sum()),
                    }
                )
        for name, arrays in scores.items():
            obj = joblib.load(job_path(root, name, fold))
            audit_fold(obj, output["run_id"], name, fold, train, test, inner, data, cfg)
            select_rows.append(
                {
                    "method": DISPLAY[name],
                    "fold": fold + 1,
                    "parameters": json.dumps(obj["param"]),
                    "epochs": obj["epoch"],
                    "tuning_macro_ap": obj["tuning"][obj["selected"]]["mean_macro_ap"],
                    "trainable_parameters": obj["trainable_parameters"],
                    "seconds": obj["seconds"],
                }
            )
            for k in arrays:
                arrays[k][test] = obj[k]
            for h, days in enumerate(hdays):
                rows = m[test, h]
                fold_metrics.append(
                    {
                        "method": DISPLAY[name],
                        "fold": fold + 1,
                        "horizon_days": days,
                        **metrics(
                            y[test[rows], h],
                            obj["probability"][rows, h],
                            obj["logits"][rows, h],
                            obj["pred_f1"][rows, h],
                            obj["pred_fpr10"][rows, h],
                        ),
                    }
                )
                if name == "haced":
                    pair_rows.append(
                        {
                            "fold": fold + 1,
                            "horizon_days": days,
                            "training_epochs": obj["epoch"],
                            "total_rank_pairs": sum(
                                t["rank_pairs"][h] for t in obj["training_trace"]
                            ),
                        }
                    )
    folds = pd.DataFrame(fold_metrics)
    pooled, summaries, oof, contrasts = [], [], [], []
    nboot = (
        min(30, cfg["bootstrap_iterations"])
        if cfg["smoke"]
        else cfg["bootstrap_iterations"]
    )
    weights = [
        bootstrap_weights(y[m[:, h], h], nboot, cfg["seed"] + h)
        for h in range(y.shape[1])
    ]
    boot = {}
    for name, a in scores.items():
        if not all(np.isfinite(v).all() for v in a.values()):
            raise ValueError("Model is missing out-of-fold predictions")
        boot[name] = []
        pr = a["probability"]
        model_fold = folds[folds["method"] == DISPLAY[name]]
        d = {
            "method": DISPLAY[name],
            "mean_fold_macro_auprc": model_fold["auprc"].mean(),
            "sd_fold_macro_auprc": model_fold.groupby("fold")["auprc"].mean().std(),
            "mean_fold_macro_auroc": model_fold["auroc"].mean(),
            "raw_monotonic_violations": int(
                (a["logits"][:, 0] > a["logits"][:, 1]).sum()
            ),
            "calibrated_monotonic_violations": int((pr[:, 0] > pr[:, 1]).sum()),
            "calibrated_violations_both_observed": int(
                ((pr[:, 0] > pr[:, 1]) & m.all(1)).sum()
            ),
            "all_landmarks": len(y),
            "both_horizons_observed": int(m.all(1).sum()),
        }
        mrow = []
        for h, days in enumerate(hdays):
            observed = m[:, h]
            label = y[observed, h]
            by_h = model_fold[model_fold["horizon_days"] == days]
            evaluated = metrics(
                label,
                pr[observed, h],
                a["logits"][observed, h],
                a["pred_f1"][observed, h],
                a["pred_fpr10"][observed, h],
            )
            values = weighted_ap(label, pr[observed, h], weights[h])
            boot[name].append(values)
            lower, upper = interval(values)
            pooled.append(
                {
                    "method": DISPLAY[name],
                    "horizon_days": days,
                    **evaluated,
                    "auprc_ci_low": lower,
                    "auprc_ci_high": upper,
                    **{
                        f"mean_fold_{k}": by_h[k].mean()
                        for k in ("auprc", "auroc", "f1", "brier")
                    },
                    **{
                        f"sd_fold_{k}": by_h[k].std()
                        for k in ("auprc", "auroc", "f1", "brier")
                    },
                }
            )
            mrow.append(evaluated)
            oof.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "sample_id": data["sample_ids"],
                        "patient_group": groups,
                        "fold": assignment,
                        "horizon_days": days,
                        "observed": observed,
                        "label": np.where(observed, y[:, h], np.nan),
                        "logit": a["logits"][:, h],
                        "probability": pr[:, h],
                        "pred_f1": a["pred_f1"][:, h].astype(int),
                        "pred_fpr10": a["pred_fpr10"][:, h].astype(int),
                    }
                )
            )
        for key in ("auprc", "auroc", "f1", "brier", "log_loss"):
            d[f"oof_macro_{key}"] = np.mean([v[key] for v in mrow])
        summaries.append(d)

    for competitor in sorted(boot.keys() - {"haced"}) if "haced" in boot else []:
        for h, days in enumerate(hdays):
            row = [r for r in pooled if r["horizon_days"] == days]
            point = {r["method"]: r["auprc"] for r in row}
            lower, upper = interval(boot["haced"][h] - boot[competitor][h])
            contrasts.append(
                {
                    "reference": "HACED",
                    "comparator": DISPLAY[competitor],
                    "horizon_days": days,
                    "auprc_difference": point["HACED"] - point[DISPLAY[competitor]],
                    "ci_low": lower,
                    "ci_high": upper,
                }
            )

    df = pd.DataFrame(pooled)
    summary = pd.DataFrame(summaries).sort_values(
        "mean_fold_macro_auprc", ascending=False, kind="stable"
    )
    out = root / "report"
    out.mkdir(exist_ok=True)
    concat = pd.concat(oof, ignore_index=True)
    if concat.duplicated(["model", "sample_id", "horizon_days"]).any():
        raise ValueError(
            "A patient has multiple held-out predictions in one method and horizon"
        )
    concat.to_csv(
        root / "restricted/oof_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    outputs = {
        "summary": summary,
        "oof_metrics": df,
        "fold_metrics": folds,
        "fold_support": pd.DataFrame(support),
        "selected_parameters": pd.DataFrame(select_rows),
        "pair_support": pd.DataFrame(pair_rows),
        "paired_auprc_differences": pd.DataFrame(contrasts),
    }
    for name, frame in outputs.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    save_json(
        out / "verification.json",
        {
            "passed": True,
            "smoke": cfg["smoke"],
            "run_id": output["run_id"],
            "models": len(scores),
            "fold_jobs": len(select_rows),
            "oof_rows": len(concat),
            "observed_rows": int(concat["observed"].sum()),
            "unique_patients": len(groups),
            "horizons_days": hdays,
            "bootstrap_iterations": nboot,
            "checks": [
                "shared_patient_partitions",
                "inner_patient_disjointness",
                "train_only_preprocessing",
                "tuning_selection",
                "inner_oof_calibration_and_thresholds",
                "ranking_ablation_isolation",
                "one_prediction_per_patient_horizon_method",
                "mask_filtered_metrics",
            ],
        },
    )
    render(out, cfg, summary, df, pd.DataFrame(contrasts), nboot)
    print(
        f"Audited {len(select_rows)} fold jobs and wrote {out / 'report.html'}",
        flush=True,
    )


def render(out, cfg, summary, df, contrasts, nboot):
    title = "Bach Mai Task 3 multi-horizon benchmark"
    if cfg["smoke"]:
        title += " (smoke run)"
    paragraphs = [
        "Predict a recorded admission for a distinct acute stroke within 30 or 90 days after the index discharge. Both horizons use the contact proxy in the all-routine-inpatient cohort. Only observed horizon labels contribute to metrics. Later contact provides the negative proxy. These results describe the observed subsets of this dataset.",
        "All methods use the same five patient-grouped outer folds. Three grouped folds inside each outer training partition select hyperparameters by mean macro average precision and provide predictions for Platt calibration and F1 and low-FPR threshold selection. The median selected epoch sets the final retraining budget. Scores in the main table average the two horizon metrics within each fold, then average across folds.",
        "The structured inputs are ICD categories, demographics, supported encounter measurements and recorded treatments or behaviours. All multimodal models share frozen ViHealthBERT features from clinical notes, history and available imaging, laboratory and ECG narrative. The release has no validated structured lab series. No future diagnosis, administrative identifier or ranking metadata enters the feature tensor.",
        "HACED retains the original structured encoder, note fusion, acute and chronic streams, horizon gate and shared prediction head. All joint neural models use masked class-weighted BCE and a weak monotonic penalty. HACED adds the original probability-margin ranking objective with fold-specific clinically matched negatives and a weak horizon gate prior. The ranking ablation keeps that prior and drops pair mining and ranking. The index-only HACED control also omits ranking and retains the same core and gate prior.",
        "HACED-internal adapts its state–innovation core to two outputs and retains the observed transition prediction loss. The remaining neural comparators use their repository cores with two outputs. ETHOS first learns training-only clinical token sequences. Logistic regression, Extra Trees and training prevalence fit separate targets for each horizon.",
        f"Per-horizon OOF probabilities use inner-fold calibration. F1, precision, sensitivity and specificity use the inner-fold F1 threshold. Recall at 10% FPR interpolates the held-out ROC. CSV files also include operating results at the separately frozen 10% FPR threshold and uncalibrated metrics. Paired intervals use {nboot:,} stratified patient bootstrap replicates of fixed held-out predictions.",
    ]
    columns = [
        "method",
        "mean_fold_macro_auprc",
        "sd_fold_macro_auprc",
        "mean_fold_macro_auroc",
        "oof_macro_auprc",
        "oof_macro_auroc",
        "oof_macro_f1",
        "oof_macro_brier",
    ]
    sections = [("Method summary", summary[columns])]
    for h in cfg["horizons_days"]:
        table = df[df["horizon_days"] == h].sort_values(
            "auprc", ascending=False, kind="stable"
        )
        sections.append(
            (
                f"{h}-day held-out metrics",
                table[SUMMARY_FIELDS + ["auprc_ci_low", "auprc_ci_high"]],
            )
        )
    if not contrasts.empty:
        sections.append(
            (
                "Paired OOF AUPRC differences",
                contrasts.sort_values(["horizon_days", "comparator"]),
            )
        )
    f = lambda x: f"{x:.4f}"
    links = {
        "Full OOF metrics": "oof_metrics.csv",
        "Fold-wise metrics": "fold_metrics.csv",
        "Fold support": "fold_support.csv",
        "Selected settings": "selected_parameters.csv",
        "Ranking pair support": "pair_support.csv",
        "Monotonicity diagnostics": "summary.csv",
        "Verification": "verification.json",
    }
    body = "".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)
    tables = "".join(
        f"<h2>{html.escape(header)}</h2><div class='table'>{table.to_html(index=False, float_format=f, border=0)}</div>"
        for header, table in sections
    )
    downloads = " · ".join(
        f'<a href="{path}">{name}</a>' for name, path in links.items()
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>body{{margin:3rem auto;max-width:1220px;padding:0 1.35rem;color:#202530;font:16px/1.55 system-ui}}
h1,h2{{line-height:1.2}}h2{{margin-top:2.2rem}}table{{border-collapse:collapse;font-size:.91rem;width:100%;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #d8e0ea;padding:.45rem .65rem;text-align:right;white-space:nowrap}}thead{{background:#e9eff8}}
td:first-child,th:first-child{{text-align:left}}.table{{overflow-x:auto}}a{{color:#1760a6}}</style>
<h1>{title}</h1>{body}<p>{downloads}</p>{tables}</html>"""
    (out / "report.html").write_text(page, encoding="utf-8")
