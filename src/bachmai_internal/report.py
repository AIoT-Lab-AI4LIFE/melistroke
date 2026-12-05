"""English experiment tables/figures and concise, evidence-based interpretation."""

from __future__ import annotations

import json
import os
from html import escape
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bachmai_internal.data import save_json
from src.bachmai_recurrence.io import digest, read_jsonl
from tools.run_bachmai_diagnosis import metrics, patient_bootstrap

NAMES = {
    "haced-internal": "HACED-internal",
    "haced-original-binary": "Original HACED (binary adaptation)",
    "last_lr": "Last-visit logistic regression",
    "last_mean_lr": "Last + mean logistic regression",
    "gru": "GRU",
    "lstm": "LSTM",
    "retain": "RETAIN-inspired",
    "hitanet": "HiTANet",
    "ode_gat": "ODE-GAT adaptation",
    "gt_behrt": "GT-BEHRT adaptation",
    "kedgn": "KEDGN adaptation",
    "ethos": "ETHOS-style (LM + binary head)",
    "carer": "CARER adaptation",
    "tft": "TFT binary",
    "adacare": "AdaCare-inspired",
    "shared-backbone": "Capacity-matched shared backbone",
    "haced-state-only": "Historical state only",
    "haced-dual": "Capacity-matched generic dual stream",
    "haced-recent": "Capacity-matched recent-visit stream",
    "haced-ordinary-residual": "Capacity-matched ordinary residual",
    "haced-fixed-gate": "Fixed gate",
    "haced-bypass": "Direct stream bypass",
    "haced-no-prediction": "Without prefix prediction loss",
}


def assessment(y, p, pred):
    m = metrics(np.asarray(y), np.asarray(p), np.asarray(pred))
    m["brier"] = float(brier_score_loss(y, p))
    m["log_loss"] = float(log_loss(y, np.clip(p, 1e-8, 1 - 1e-8), labels=[0, 1]))
    return m


def calibrated_probabilities(raw, calibration):
    # Calibrators are fitted in float64; retain that precision when applying
    # them to float32 neural logits, especially at an exactly flat boundary.
    raw = np.asarray(raw, dtype=np.float64)
    z = calibration["slope"] * raw + calibration["intercept"]
    probability = 1 / (1 + np.exp(-np.clip(z, -50, 50)))
    ensemble = (
        probability[0].copy() if calibration["slope"] == 0 else probability.mean(0)
    )
    return probability, ensemble


def paired_difference(frame, reference, other, iterations, seed):
    a = frame[frame.model == reference].set_index("sample_id")
    b = frame[frame.model == other].set_index("sample_id").loc[a.index]
    y = a.label.to_numpy()
    p = a.probability.to_numpy()
    q = b.probability.to_numpy()
    groups = a.patient_id.to_numpy()
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        ix = np.concatenate(
            [index[g] for g in rng.choice(unique, len(unique), replace=True)]
        )
        if np.unique(y[ix]).size < 2:
            continue
        values.append(
            average_precision_score(y[ix], p[ix])
            - average_precision_score(y[ix], q[ix])
        )
    return {
        "reference": reference,
        "comparator": other,
        "delta_ap": float(
            average_precision_score(y, p) - average_precision_score(y, q)
        ),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "note": "Patient-cluster bootstrap conditional on fitted ensemble OOF predictions; exploratory comparisons, no multiplicity correction",
    }


def audited_jobs(root, run):
    audit = json.loads((root / "audit/validation.json").read_text())
    status = json.loads((root / "status.json").read_text())
    if (
        audit["status"] != "passed"
        or audit["run_id"] != run["run_id"]
        or status["status"] != "complete"
        or status["run_id"] != run["run_id"]
        or status.get("failures")
    ):
        raise ValueError("Independent audit must pass first")
    hashes = json.loads((root / "audit/checkpoint_hashes.json").read_text())
    jobs = sorted((root / "restricted/jobs").glob("*.joblib"))
    if len(jobs) != audit["model_fold_jobs"] or len(jobs) != status["jobs_completed"]:
        raise ValueError("Available final checkpoints do not match the audit")
    for job in jobs:
        if digest(job) != hashes.get(job.relative_to(root).as_posix()):
            raise ValueError("A final checkpoint changed after independent audit")
    return audit, jobs


def check_comparison_protocol(root, run, base, baseline):
    # Compute resources and model-specific settings can differ. These settings
    # define the shared data, tuning, fitting and evaluation protocol.
    protocol = (
        "dataset",
        "cache",
        "seed",
        "seeds",
        "outer_folds",
        "inner_folds",
        "modalities",
        "pretrained_model",
        "model_revision",
        "note_dim",
        "max_length",
        "max_codes",
        "hidden_sizes",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "dropout",
        "bootstrap_iterations",
    )
    if run["dataset_manifest"] != baseline["dataset_manifest"] or any(
        run["config"][key] != baseline["config"][key] for key in protocol
    ):
        raise ValueError("Reference and new model use different benchmark protocols")
    if run["packages"] != baseline["packages"] or run["python"] != baseline["python"]:
        raise ValueError("Reference and new model use different package versions")
    if digest(root / "input_summary.json") != digest(base / "input_summary.json"):
        raise ValueError(
            "Reference and new model use different input histories or embeddings"
        )
    if digest(root / "restricted/fold_assignments.csv") != digest(
        base / "restricted/fold_assignments.csv"
    ):
        raise ValueError(
            "Reference and new model use different patient or sample folds"
        )


def render(root):
    root = Path(root)
    run = json.loads((root / "run_identity.json").read_text())
    cfg = run["config"]
    audit, jobs = audited_jobs(root, run)
    diagnostics_root = root
    comparison_html = ""
    baseline = None
    if cfg.get("comparison_base"):
        base = Path(cfg["comparison_base"])
        baseline = json.loads((base / "run_identity.json").read_text())
        check_comparison_protocol(root, run, base, baseline)
        baseline_audit, baseline_jobs = audited_jobs(base, baseline)
        baseline_cfg = baseline["config"]
        if set(cfg["models"] + cfg["ablations"]) & set(
            baseline_cfg["models"] + baseline_cfg["ablations"]
        ):
            raise ValueError("Comparison runs contain duplicate models")
        cfg = {
            **baseline_cfg,
            **cfg,
            "models": baseline_cfg["models"] + cfg["models"],
            "ablations": baseline_cfg["ablations"] + cfg["ablations"],
        }
        jobs = baseline_jobs + jobs
        diagnostics_root = base
        baseline_report = escape(os.path.relpath(base / "report.html", root))
        comparison_html = (
            "<h2>Original HACED binary adaptation</h2><p>The original HiTANet structured encoder, "
            "chronic GRU, acute residual and recency pooling feed the original patient gate. "
            "A single learned task embedding takes the horizon slot. The MLP sees the gated "
            "mixture and both individual stream summaries and emits one binary logit. "
            "The structured encoder contextualizes visits over the entire eligible history. "
            "The first visit retains the original residual against the initial state. The historical "
            "stream is disabled as in the original stroke configuration.</p>"
            f"<p>All histories use {cfg['original_history_slots']} fixed positional slots with padding "
            "masked. Recency is measured from the final historical completion. Fold-fitted structured "
            "values and observation masks come from the shared benchmark. The original attention "
            "pooling reads cached ViHealthBERT segment vectors with its original dot-product scores. "
            "Missing notes yield a zero additive update. Training uses natural-prevalence BCE alone. "
            "Architecture and auxiliary objectives "
            "differ from HACED-internal. The multimodal no-prefix-loss control also uses BCE.</p>"
            f"<p>The {baseline_audit['model_fold_jobs']} prior model/fold results were read from "
            f'<a href="{baseline_report}">the independently audited reference run</a>. Checkpoint '
            "checksums, dataset manifest, input cache, fold assignments and common protocol were "
            "verified before combining both runs. The original-HACED adaptation was newly fitted "
            f"in {audit['model_fold_jobs']} jobs. "
            '<a href="haced_original_paired_ap.csv">Paired comparisons for original HACED</a>.</p>'
        )

    data = joblib.load(root / "restricted/worker_inputs.joblib")["data"]
    records = []
    folds = []
    seed_records = []
    selected = []
    for path in jobs:
        obj = joblib.load(path)
        name = obj["model"]
        mode = obj["mode"]
        test = obj["test"]
        cal = obj["calibration"]
        raw = np.stack([r["logit"] for r in obj["final"]]).astype(np.float64)
        prob, ensemble = calibrated_probabilities(raw, cal)
        pred = ensemble >= cal["threshold"]
        fpr_prediction = raw.mean(0) >= cal["fpr10_logit_threshold"]
        y = data["y"][test]
        seed_metrics = []
        for k, r in enumerate(obj["final"]):
            seed_metrics.append(assessment(y, prob[k], prob[k] >= cal["threshold"]))
            for j, i in enumerate(test):
                seed_records.append(
                    {
                        "mode": mode,
                        "model": name,
                        "seed": r["seed"],
                        "fold": obj["fold"] + 1,
                        "sample_id": data["sample_ids"][i],
                        "patient_id": data["groups"][i],
                        "label": int(y[j]),
                        "raw_logit": float(raw[k, j]),
                        "probability": float(prob[k, j]),
                        "prediction": int(prob[k, j] >= cal["threshold"]),
                    }
                )
        for j, i in enumerate(test):
            gates = np.array([r["gate"][j] for r in obj["final"]])
            finite = gates[np.isfinite(gates)]
            records.append(
                {
                    "mode": mode,
                    "model": name,
                    "fold": obj["fold"] + 1,
                    "sample_id": data["sample_ids"][i],
                    "patient_id": data["groups"][i],
                    "label": int(y[j]),
                    "probability": float(ensemble[j]),
                    "prediction": int(pred[j]),
                    "prediction_fpr10": int(fpr_prediction[j]),
                    "raw_logit": float(raw[:, j].mean()),
                    "threshold": cal["threshold"],
                    "training_prior": cal["training_prevalence"],
                    "history_length": len(data["sequences"][i]),
                    "gate_state": float(finite.mean()) if len(finite) else np.nan,
                    "innovation_available": bool(obj["final"][0]["available"][j]),
                }
            )
        folds.append(
            {
                "mode": mode,
                "model": name,
                "fold": obj["fold"] + 1,
                **assessment(y, ensemble, pred),
                "raw_average_precision": float(average_precision_score(y, raw.mean(0))),
                "raw_auroc": float(roc_auc_score(y, raw.mean(0))),
                "selected_parameter": json.dumps(obj["selected_param"]),
                "trainable_parameters": obj["final"][0]["parameters"],
                "final_training_seconds": sum(r["seconds"] for r in obj["final"]),
                "seed_fold_ap_sd": float(
                    np.std([m["average_precision"] for m in seed_metrics])
                ),
                "seeds": len(obj["final"]),
            }
        )
        selected.append(
            {
                "mode": mode,
                "model": name,
                "fold": obj["fold"] + 1,
                "inner_ap": max(t["inner_average_precision"] for t in obj["trials"]),
                "parameters": json.dumps(obj["selected_param"]),
                **cal,
            }
        )
    oof = pd.DataFrame(records)
    fold = pd.DataFrame(folds)
    seeds = pd.DataFrame(seed_records)
    sample_set = set(data["sample_ids"])
    for _, part in oof.groupby(["mode", "model"]):
        if len(part) != len(sample_set) or set(part.sample_id) != sample_set:
            raise ValueError("Incomplete or duplicate OOF sample coverage")
    oof.to_csv(root / "restricted/oof_ensemble.csv", index=False)
    seeds.to_csv(root / "restricted/oof_seeds.csv", index=False)
    fold.to_csv(root / "fold_metrics.csv", index=False)
    fold[
        [
            "mode",
            "model",
            "fold",
            "average_precision",
            "auroc",
            "raw_average_precision",
            "raw_auroc",
        ]
    ].to_csv(root / "raw_vs_calibrated_discrimination.csv", index=False)
    pd.DataFrame(selected).to_csv(root / "selected_parameters.csv", index=False)
    rows = []
    subgroups = []
    source = {
        r["encounter_id"]: r["batches"]
        for r in read_jsonl(
            Path(cfg["dataset"]) / "audit/restricted/source_metadata.jsonl"
        )
    }
    sample_source = {
        s["sample_id"]: source[s["target_encounter_id"]] for s in data["samples"]
    }
    composition = pd.DataFrame(
        {
            "sample_id": data["sample_ids"],
            "patient_id": data["groups"],
            "label": data["y"],
            "source_delivery": [sample_source[s] for s in data["sample_ids"]],
            "history_length": [
                "one_visit" if len(s) == 1 else "multiple_visits"
                for s in data["sequences"]
            ],
        }
    )
    composition_rows = []
    for dimension in ["source_delivery", "history_length"]:
        for value, part in composition.groupby(dimension):
            composition_rows.append(
                {
                    "dimension": dimension,
                    "group": value,
                    "samples": len(part),
                    "patients": part.patient_id.nunique(),
                    "positive": int(part.label.sum()),
                    "prevalence": float(part.label.mean()),
                }
            )
    composition_table = pd.DataFrame(composition_rows)
    composition_table.to_csv(root / "cohort_composition.csv", index=False)
    for (mode, name), g in oof.groupby(["mode", "model"], sort=False):
        g = g.sort_values("sample_id")
        fg = fold[(fold.model == name) & (fold["mode"] == mode)]
        m = assessment(g.label, g.probability, g.prediction)
        m["recall_at_inner_fpr10"] = float(
            g.loc[g.label.eq(1), "prediction_fpr10"].mean()
        )
        m["achieved_outer_fpr"] = float(g.loc[g.label.eq(0), "prediction_fpr10"].mean())
        if np.ptp(g.probability.to_numpy()) > 1e-8:
            logits = np.log(
                np.clip(g.probability.to_numpy(), 1e-8, 1 - 1e-8)
                / (1 - np.clip(g.probability.to_numpy(), 1e-8, 1 - 1e-8))
            )
            diagnostic = LogisticRegression(C=1000, max_iter=1000).fit(
                logits[:, None], g.label.to_numpy()
            )
            m["calibration_intercept_joint"] = float(diagnostic.intercept_[0])
            m["calibration_slope"] = float(diagnostic.coef_[0, 0])
        else:
            m.update(calibration_intercept_joint=np.nan, calibration_slope=np.nan)
        ci = patient_bootstrap(
            g.label.to_numpy(),
            g.probability.to_numpy(),
            g.patient_id.to_numpy(),
            cfg["bootstrap_iterations"],
            cfg["seed"],
        )
        seed_ap = []
        for _, sg in seeds[(seeds.model == name) & (seeds["mode"] == mode)].groupby(
            "seed"
        ):
            seed_ap.append(average_precision_score(sg.label, sg.probability))
        prior_brier = brier_score_loss(g.label, g.training_prior)
        rows.append(
            {
                "mode": mode,
                "model": name,
                **m,
                **ci,
                "fold_ap_mean": float(fg.average_precision.mean()),
                "fold_ap_sd": float(fg.average_precision.std(ddof=1)),
                "raw_fold_ap_mean": float(fg.raw_average_precision.mean()),
                "raw_fold_ap_sd": float(fg.raw_average_precision.std(ddof=1)),
                "fold_auroc_mean": float(fg.auroc.mean()),
                "fold_auroc_sd": float(fg.auroc.std(ddof=1)),
                "seed_pooled_ap_mean": float(np.mean(seed_ap)),
                "seed_pooled_ap_sd": float(np.std(seed_ap, ddof=1))
                if len(seed_ap) > 1
                else 0.0,
                "mean_trainable_parameters": float(fg.trainable_parameters.mean()),
                "prior_brier": float(prior_brier),
            }
        )
        for key, values in [
            (
                "history_length",
                np.where(g.history_length == 1, "one_visit", "multiple_visits"),
            ),
            ("source_delivery", g.sample_id.map(sample_source).to_numpy()),
        ]:
            for value in sorted(set(values)):
                sub = g[np.asarray(values) == value]
                if sub.label.nunique() == 2:
                    subgroups.append(
                        {
                            "mode": mode,
                            "model": name,
                            "dimension": key,
                            "group": value,
                            **assessment(sub.label, sub.probability, sub.prediction),
                        }
                    )
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "model_summary.csv", index=False)
    pd.DataFrame(subgroups).to_csv(root / "subgroup_metrics.csv", index=False)
    differences = []
    for mode, g in oof.groupby("mode"):
        for other in sorted(set(g.model) - {"haced-internal"}):
            differences.append(
                {
                    "mode": mode,
                    **paired_difference(
                        g,
                        "haced-internal",
                        other,
                        cfg["bootstrap_iterations"],
                        cfg["seed"],
                    ),
                }
            )
    pd.DataFrame(differences).to_csv(root / "paired_ap_differences.csv", index=False)
    if baseline:
        original_comparisons = []
        for mode, g in oof.groupby("mode"):
            reference = "haced-original-binary"
            for other in [
                "haced-internal",
                "last_lr",
                "last_mean_lr",
                "kedgn",
                "haced-no-prediction",
            ]:
                if other in set(g.model):
                    original_comparisons.append(
                        {
                            "mode": mode,
                            **paired_difference(
                                g,
                                reference,
                                other,
                                cfg["bootstrap_iterations"],
                                cfg["seed"],
                            ),
                        }
                    )
        pd.DataFrame(original_comparisons).to_csv(
            root / "haced_original_paired_ap.csv", index=False
        )
    modality_differences = []
    for name in cfg["models"]:
        paired_modes = oof[oof.model.eq(name)].copy()
        paired_modes["model"] = paired_modes["mode"]
        modality_differences.append(
            {
                "model": NAMES[name],
                **paired_difference(
                    paired_modes,
                    "multimodal",
                    "structured",
                    cfg["bootstrap_iterations"],
                    cfg["seed"],
                ),
            }
        )
    pd.DataFrame(modality_differences).to_csv(
        root / "modality_ap_differences.csv", index=False
    )
    calibration_rows = []
    for (mode, name), g in oof.groupby(["mode", "model"]):
        for bin_id, sub in g.groupby(
            pd.qcut(g.probability, 10, duplicates="drop"), observed=True
        ):
            calibration_rows.append(
                {
                    "mode": mode,
                    "model": name,
                    "bin": str(bin_id),
                    "n": len(sub),
                    "mean_probability": sub.probability.mean(),
                    "observed_frequency": sub.label.mean(),
                }
            )
    pd.DataFrame(calibration_rows).to_csv(root / "calibration_bins.csv", index=False)
    diagnostics_html = ""
    if (diagnostics_root / "audit/gate_interventions.csv").exists():
        intervention = pd.read_csv(diagnostics_root / "audit/gate_interventions.csv")
        intervention = intervention.groupby(["mode", "intervention"], as_index=False)[
            [
                "samples",
                "available",
                "sum_absolute_logit_change",
                "sum_available_logit_change",
            ]
        ].sum()
        intervention["mean_absolute_logit_change"] = (
            intervention.sum_absolute_logit_change / intervention.samples
        )
        intervention["mean_change_when_innovation_available"] = (
            intervention.sum_available_logit_change
            / intervention.available.clip(lower=1)
        )
        intervention.to_csv(root / "gate_intervention_summary.csv", index=False)
        ref = pd.read_csv(diagnostics_root / "audit/reference_prediction.csv")
        refsummary = ref.groupby("mode", as_index=False)[
            ["model", "train_mean", "previous_visit", "carry_forward"]
        ].mean()
        refsummary.to_csv(root / "reference_prediction_summary.csv", index=False)
        diagnostics_html = (
            "<h2>Mechanism diagnostics</h2><p>Test-time gate/stream interventions preserve trained weights. Values are logit changes, not causal clinical attributions. Forecast Huber errors below use unique non-overlapping historical pairs per held-out patient and seed, with train-mean, previous-visit (missing values centered at zero), and last-observed-coordinate carry-forward references. Carry-forward uses the train mean when that coordinate has never been observed in the strict historical prefix. A model prediction error exceeding a simple reference weakens the innovation interpretation.</p>"
            + intervention.to_html(
                index=False, float_format=lambda x: f"{x:.4f}", border=0
            )
            + refsummary.to_html(
                index=False, float_format=lambda x: f"{x:.4f}", border=0
            )
        )
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    for mode in cfg["modalities"]:
        g = summary[
            (summary["mode"] == mode) & summary.model.isin(cfg["models"])
        ].sort_values("average_precision")
        fig, ax = plt.subplots(figsize=(10, 7))
        values = g.average_precision.to_numpy()
        error = np.maximum(
            np.stack(
                (values - g.ap_ci_low.to_numpy(), g.ap_ci_high.to_numpy() - values)
            ),
            0,
        )
        ax.errorbar(values, np.arange(len(g)), xerr=error, fmt="o", capsize=3)
        ax.set_yticks(np.arange(len(g)), [NAMES[n] for n in g.model])
        ax.axvline(float(data["y"].mean()), ls="--", c="#b66b35")
        ax.set_xlabel(
            "Average precision (ensemble OOF, 95% patient-cluster bootstrap CI)"
        )
        ax.set_title("Historical inputs only — " + mode)
        fig.tight_layout()
        for ext in ["png", "svg", "pdf"]:
            fig.savefig(
                figures / f"model_comparison_{mode}.{ext}", dpi=180, bbox_inches="tight"
            )
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    curves = {
        "haced-internal": "#175a79",
        "haced-original-binary": "#b34151",
        "last_lr": "#b66b35",
        "last_mean_lr": "#64923d",
        "gru": "#9b509e",
    }
    for mode, ax in zip(cfg["modalities"], axes, strict=True):
        for name, color in curves.items():
            g = oof[(oof["mode"] == mode) & (oof.model == name)]
            if g.empty:
                continue
            precision, recall, _ = precision_recall_curve(g.label, g.probability)
            ax.step(recall, precision, where="post", color=color, label=NAMES[name])
        ax.axhline(float(data["y"].mean()), ls="--", c="grey", label="Prevalence")
        ax.set(
            xlabel="Recall", ylabel="Precision", title=mode, xlim=(0, 1), ylim=(0, 1)
        )
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(figures / f"precision_recall.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    gate_rows = []
    for mode, part in oof[oof.model.eq("haced-internal")].groupby("mode"):
        for available, g in part.groupby("innovation_available"):
            gate_rows.append(
                {
                    "mode": mode,
                    "innovation_available": bool(available),
                    "samples": len(g),
                    "gate_state_mean": float(g.gate_state.mean()),
                    "gate_state_q25": float(g.gate_state.quantile(0.25)),
                    "gate_state_median": float(g.gate_state.median()),
                    "gate_state_q75": float(g.gate_state.quantile(0.75)),
                }
            )
    gate_table = pd.DataFrame(gate_rows)
    gate_table.to_csv(root / "gate_summary.csv", index=False)

    def html_table(frame):
        return frame.to_html(
            index=False, float_format=lambda x: f"{x:.3f}", border=0, escape=True
        )

    if baseline:
        focused = pd.DataFrame(original_comparisons).drop(columns=["note", "reference"])
        focused["comparator"] = focused.comparator.map(NAMES)
        comparison_html += (
            "<p>Paired pooled AP differences below are original HACED minus each comparator. "
            "Intervals use patient-cluster resampling of the fitted OOF predictions.</p>"
            + html_table(focused)
        )

    main = summary[summary.model.isin(cfg["models"])].copy()
    main["model"] = main.model.map(NAMES)
    columns = [
        "mode",
        "model",
        "fold_ap_mean",
        "fold_ap_sd",
        "auroc",
        "average_precision",
        "ap_ci_low",
        "ap_ci_high",
        "f1",
        "precision",
        "recall",
        "specificity",
        "brier",
        "recall_at_inner_fpr10",
        "achieved_outer_fpr",
        "calibration_intercept_joint",
        "calibration_slope",
        "seed_pooled_ap_sd",
        "mean_trainable_parameters",
    ]
    abl = summary[
        (summary["mode"] == "multimodal") & ~summary.model.isin(cfg["models"])
    ].copy()
    abl["model"] = abl.model.map(NAMES)
    for label, frame in [("main", main), ("controls", abl)]:
        paper = pd.DataFrame(
            {
                "Inputs": frame["mode"],
                "Method": frame["model"],
                "Fold AP, mean (SD)": [
                    f"{m:.3f} ({s:.3f})"
                    for m, s in zip(frame.fold_ap_mean, frame.fold_ap_sd, strict=True)
                ],
                "Pooled AP [95% CI]": [
                    f"{a:.3f} [{lo:.3f}, {hi:.3f}]"
                    for a, lo, hi in zip(
                        frame.average_precision,
                        frame.ap_ci_low,
                        frame.ap_ci_high,
                        strict=True,
                    )
                ],
                "Pooled AUROC": frame.auroc.round(3),
                "F1": frame.f1.round(3),
                "Sensitivity": frame.recall.round(3),
                "Specificity": frame.specificity.round(3),
                "Brier": frame.brier.map(lambda x: f"{x:.4f}"),
            }
        )
        paper.to_csv(root / f"paper_table_{label}.csv", index=False)
        paper.to_latex(
            root / f"paper_table_{label}.tex",
            index=False,
            escape=True,
            float_format="%.3f",
        )
    single = int(sum(len(s) == 1 for s in data["sequences"]))
    pairs = sum(sum(m) for m in data["innovation_masks"])
    reorder = data["reordered_by_completion"]
    migration_html = ""
    migration_path = root / "verified_padding_migration.json"
    if migration_path.exists():
        migration = json.loads(migration_path.read_text())
        if migration["status"] != "passed":
            raise ValueError("Checkpoint migration verification did not pass")
        migration_html = (
            f"<p>Training provenance: {len(migration['model_fold_jobs'])} completed "
            f"non-GT-BEHRT jobs were retained after {migration['stage_replays']} "
            "inner/final checkpoint prediction replays and an AST check that all "
            "other model paths were unchanged. GT-BEHRT was trained afresh with "
            "an adapter that omits masked graph padding and recomputes activations "
            "to bound memory, preserving every real node. Its evaluation outputs "
            "and gradients were tested against the original core. The original "
            "source run identities remain recorded in "
            '<a href="verified_padding_migration.json">migration verification</a>.</p>'
        )
    calibration_path = root / "verified_calibration_migration.json"
    if calibration_path.exists():
        correction = json.loads(calibration_path.read_text())
        if (
            correction["status"] != "passed"
            or correction["new_run_id"] != run["run_id"]
        ):
            raise ValueError("Calibration provenance does not match this run")
        migration_html += (
            f"<p>Calibration correction: {len(correction['calibration_corrections'])} "
            "fold calibrators reached the nonnegative-slope boundary. At slope zero, "
            "the intercept now returns the inner training prevalence rather than "
            "retaining an unconstrained negative-slope intercept. No test labels "
            f"were used. All {correction['stage_payloads_verified']} fitted stage "
            "payloads (weights, preprocessing and raw predictions) were verified "
            "identical. An AST comparison confirmed that fitting functions were "
            'unchanged; <a href="verified_calibration_migration.json">provenance</a> '
            "records the source and corrected run identities. The corrected run "
            "then underwent a fresh independent full replay.</p>"
            "<p>A zero-slope calibrator produces a constant within-fold probability. "
            "Its AP therefore equals that fold's prevalence. "
            '<a href="raw_vs_calibrated_discrimination.csv">Raw and calibrated '
            "within-fold discrimination</a> are provided separately so this "
            "effect can be inspected. Reported primary scores consistently use "
            "the calibrated ensembles for every method.</p>"
        )
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>HACED-internal: observed next-encounter recurrence</title><style>body{{font:15px/1.6 Arial,sans-serif;max-width:1500px;margin:2rem auto;padding:0 1rem;color:#163447}}table{{border-collapse:collapse;font-size:12px}}td,th{{border-bottom:1px solid #d2dce2;padding:6px;text-align:right}}.table{{overflow:auto}}img{{max-width:100%}}.note{{background:#fff0d9;padding:1rem}}</style></head><body>
<h1>HACED-internal: historical inputs for observed next-encounter recurrence</h1>
<p>{len(data["y"]):,} target encounters; {len(set(data["groups"])):,} patients; {int(data["y"].sum())} recurrent labels ({100 * data["y"].mean():.2f}%), representing {len(set(data["groups"][data["y"] == 1]))} recurrent-labeled patients. Dataset v2.2.3. Labels are automatically extracted and physician adjudication is pending.</p>
<p class="note">This outcome is conditional on an observed subsequent encounter. It is not a fixed-horizon or unconditional population stroke risk. Current encounter time, current clinical information, source batch, label evidence, and LLM-derived conclusions are excluded from predictors. Encounter-level completion is a proxy for availability; item timestamps and late edits remain unverified. Negatives mainly represent stable follow-up or supported nonstroke visits, with no explicit first-ever case in this task.</p>
<h2>Input and protocol</h2><p>Five outer and three inner patient-grouped folds, identical outer patient folds to the previous task-2 experiment. Hyperparameters and training epochs are selected using inner AP; final epochs are the median best inner epoch. Final neural fits use three seeds; deterministic logistic regressions use one. Their mean calibrated probabilities form the reported OOF ensemble. Per-seed variability is also reported. Learned vocabularies, normalization, quantile bins and graphs use unique historical visits from training patients only. Selected-model calibration (slope and intercept) and the F1 decision threshold use inner OOF logits at natural prevalence, never outer test labels. Fold-model scale drift can limit pooled calibration.</p>
<p>Frozen revision-pinned Vietnamese encoder: {cfg["pretrained_model"]}, {cfg["model_revision"]}. All text tokens are encoded in independent segments without truncation. Segment means are kept separately; structured queries attend to these segment vectors with segment token mass. This is segment-level attention, not a reproduction of original token-level Clinical-Longformer attention. A full-width fixed orthogonal rotation preserves the 768-dimensional note representation. Distinct source texts within a historical encounter are deduplicated; mixed investigation text is not fabricated into numerical laboratory or ECG series. Structured-only KEDGN retains semantic variable-description embeddings but receives no patient clinical notes.</p>
<p>Sequences are ordered by completion of historical encounters. {reorder} samples needed reordering relative to source order. Prefix innovation is unavailable for the first record and where the preceding completed record overlaps the next record's start; {pairs} sample-level historical pairs qualify. {single} samples contain only one historical encounter. ICD-10 three-character categories use the {cfg["max_codes"]} most frequent train categories plus OTHER; numerical/status variables entirely absent in train are excluded. Missing numeric values are centered at zero with explicit masks; their absence is not a normal clinical measurement. Non-ICD statuses are explicitly documented categories, not inferred absence.</p>
<h2>HACED-internal formulation</h2><p>A visit-local shared multimodal encoder produces h_t. A causal GRU produces c_t from historical h_1:t and inter-completion gaps. A predictor from c_(t-1) and the historical gap predicts a fixed content reference u_t (frozen text representation plus train-scaled observed structured content). Innovation is a learned projection of the observed-coordinate residual u_t - stop_gradient(predicted_u_t). A masked Huber prediction objective trains this reference predictor; classification cannot directly train it through the residual branch. Actual missing coordinates are masked. Repeated historical pairs are inverse-frequency weighted within training. The state summary is layer-normalized after pooling; innovations are layer-normalized per visit before recency pooling. Pooled innovation scale can still vary with history, so the gate is not a calibrated attribution. A single linear head reads only the patient-conditioned mixture. With no valid innovation the state gate is exactly one. This operationalizes historical representation innovation, not clinically proven acute disease or causal decomposition.</p>
<p>Loss = natural-prevalence binary cross-entropy + {cfg["prediction_weight"]} × prefix prediction loss for HACED-internal and its matched controls. The no-prediction ablation sets the second weight to zero. The detached reference prevents a direct classification gradient into the reference head through the residual; shared encoder/state parameters still receive classification gradients. No multi-horizon monotonicity, horizon prior, counterfactual aging, hard-negative ranking or event-time loss is used. The shared, generic dual, recent and ordinary-residual controls adjust hidden width to approximate the trainable-parameter budget of HACED at the requested grid size. The parameter count table makes remaining differences visible.</p>
{comparison_html}
<h2>Baseline adaptations and parity</h2><p>Standalone repository LSTM, HiTANet, ODE-GAT, GT-BEHRT, KEDGN, ETHOS and CARER encoder cores, and the TFT temporal core are reused without modifying their files. Native ODE-GAT, GT-BEHRT and KEDGN use clinically typed structures and train-fitted views. ETHOS uses the native causal LM with a label-free clinical-token adapter, two train-only prefix-LM epochs, then a binary head; this is supervised task adaptation, not the published zero-shot setup. AdaCare and RETAIN are explicitly inspired adaptations, not official paper reproductions. Additional matched architecture controls are retrained. Source-specific external validity cannot be established by architecture changes.</p>
<h2>Main comparisons</h2><img src="figures/model_comparison_multimodal.svg" alt="Multimodal model average precision"><img src="figures/model_comparison_structured.svg" alt="Structured-only model average precision"><div class="table">{html_table(main[columns])}</div>
<p>Prevalence reference for AP: {data["y"].mean():.4f}. Out-of-fold training-prevalence-only Brier reference: {summary.prior_brier.iloc[0]:.4f}. A low Brier score should be assessed against this rare-outcome reference, not interpreted alone as clinical accuracy.</p>
<img src="figures/precision_recall.svg" alt="Precision-recall curves for prespecified models">
<h2>Mechanism controls</h2><div class="table">{html_table(abl[columns])}</div><p>All controls use the same patients and outcome definition. Auxiliary objectives and trainable capacity are shown explicitly; allocated unused parameters are not evidence of equal effective modeling capacity. Prediction-loss removal leaves the reference predictor unsupervised, so that ablation tests the complete mechanism rather than supplying an alternative validated reference.</p>
<h2>Paired uncertainty</h2><div class="table">{html_table(pd.DataFrame(differences))}</div><p>Intervals resample patients and retain their samples together, conditional on the fitted OOF ensembles. Repeated seeds are not treated as independent patients. Model comparisons are exploratory and uncorrected for multiplicity; positive point differences do not establish superiority.</p>
<h2>Paired modality comparisons</h2><p>AP difference is multimodal minus structured-only for each prespecified main method, using the same patient-cluster resamples and samples. These are exploratory comparisons without multiplicity correction. A negative point estimate alone does not establish that notes are harmful.</p><div class="table">{html_table(pd.DataFrame(modality_differences))}</div>
{diagnostics_html}
<h2>Subgroups and calibration</h2><p><a href="subgroup_metrics.csv">All source and history-length subgroup metrics</a>; <a href="calibration_bins.csv">reliability bins</a>. Calibration intercept and slope in the comparison tables are joint diagnostic fits on held-out OOF predictions, for evaluation only; they do not recalibrate reported predictions. Recall at inner FPR 10% uses a threshold chosen from inner negatives, with the achieved outer FPR reported separately. Sources are used only for audit strata, not predictors. Strong delivery/label imbalance and few recurrent patients limit source-held-out evaluation. Three-seed ensembles and inner calibration do not resolve selection bias, label uncertainty, or source shift. Patients can contribute samples to more than one source stratum, so subgroup patient counts are not additive.</p><div class="table">{html_table(composition_table)}</div>
<h2>Held-out HACED-internal gate summaries</h2><p>Gate values are means across the three seed-specific predictions, then summarized over samples. State weight is forced to one when no valid historical innovation exists.</p><div class="table">{html_table(gate_table)}</div>
<h2>Verification and artifacts</h2><p>Independent verification for this run covered {audit["model_fold_jobs"]} model/fold jobs, {audit["final_models_replayed"]} final model replays, {audit["inner_fit_checks"]} inner-fit checks ({audit.get("inner_models_replayed", 0)} prediction replays) and {audit["neural_training_traces_verified"]} neural training traces. <a href="audit/validation.json">Audit</a> · <a href="model_summary.csv">Summary</a> · <a href="fold_metrics.csv">Fold scores</a> · <a href="selected_parameters.csv">Selected parameters and calibration</a> · <a href="paired_ap_differences.csv">Paired differences</a>. Patient-level scores/checkpoints remain restricted.</p>
{migration_html}
</body></html>"""
    (root / "report.html").write_text(report)
    save_json(
        root / "summary.json",
        {
            "run_id": run["run_id"],
            "status": "complete",
            "models": len(summary),
            "samples": len(data["y"]),
            "patients": len(set(data["groups"])),
            "positive": int(data["y"].sum()),
            "model_fold_jobs": len(fold),
            "new_model_fold_jobs": audit["model_fold_jobs"],
            "comparison_base_run_id": baseline["run_id"] if baseline else None,
            "clinical_validation": "pending",
        },
    )
    vi = [
        "Kết quả task 2 — HACED-internal và các baseline",
        (
            f"Dữ liệu: {len(data['y']):,} sample, {len(set(data['groups'])):,} bệnh nhân; "
            f"{int(data['y'].sum())} nhãn tái phát ({data['y'].mean():.2%})."
        ),
        (
            "Đích dự đoán là nhãn ở lần điều trị đích đã được quan sát, từ lịch sử hoàn tất trước đó; "
            "không phải nguy cơ tái phát trong một horizon cố định."
        ),
        (
            "Nested CV 5 outer/3 inner theo bệnh nhân; neural model có 3 seed cuối. "
            "Calibration và threshold chỉ dùng inner OOF. Điểm pooled dùng ensemble xác suất."
        ),
    ]
    for mode in cfg["modalities"]:
        part = summary[(summary["mode"] == mode) & summary.model.isin(cfg["models"])]
        h = part[part.model.eq("haced-internal")].iloc[0]
        best = (
            part[~part.model.eq("haced-internal")]
            .sort_values("fold_ap_mean", ascending=False)
            .iloc[0]
        )
        difference = next(
            d
            for d in differences
            if d["mode"] == mode and d["comparator"] == best.model
        )
        if baseline:
            original = part[part.model.eq("haced-original-binary")].iloc[0]
            vi.append(
                f"Original HACED ({mode}) dùng BCE: AP fold {original.fold_ap_mean:.4f} "
                f"(SD {original.fold_ap_sd:.4f}), AP pooled {original.average_precision:.4f}, "
                f"AUROC {original.auroc:.4f}, F1 {original.f1:.4f}."
            )
        vi.extend(
            [
                "",
                f"Đầu vào {mode}:",
                (
                    f"HACED-internal: AP trung bình fold {h.fold_ap_mean:.4f} "
                    f"(SD {h.fold_ap_sd:.4f}); AP pooled {h.average_precision:.4f} "
                    f"[95% CI {h.ap_ci_low:.4f}, {h.ap_ci_high:.4f}]; "
                    f"AUROC pooled {h.auroc:.4f}; F1 {h.f1:.4f}."
                ),
                (
                    f"Baseline có AP trung bình fold cao nhất trong lần chạy này: {NAMES[best.model]}, "
                    f"{best.fold_ap_mean:.4f} (SD {best.fold_ap_sd:.4f}). "
                    "Đây là mô tả kết quả outer fold, không phải lựa chọn model độc lập để triển khai."
                ),
                (
                    f"Chênh AP pooled HACED trừ baseline đó: {difference['delta_ap']:+.4f} "
                    f"[95% CI {difference['ci_low']:+.4f}, {difference['ci_high']:+.4f}]. "
                    "So sánh thăm dò, chưa hiệu chỉnh nhiều phép so sánh; CI chứa 0 không chứng minh tương đương."
                ),
            ]
        )
    vi.extend(
        [
            "",
            (
                f"Kiểm tra độc lập: {audit['model_fold_jobs']} tổ hợp, "
                f"{audit['final_models_replayed']} model cuối phát lại, "
                f"{audit['inner_fit_checks']} inner fit được kiểm tra."
            ),
            (
                "Khoảng tin cậy bootstrap theo bệnh nhân có điều kiện trên các OOF model đã fit. "
                "Nhãn tự động chưa được bác sĩ thẩm định; phân bố nguồn và nhãn mất cân bằng mạnh. "
                "Chưa thể kết luận nguy cơ tuyệt đối, ý nghĩa cấp/mạn lâm sàng hoặc khả năng khái quát ra nguồn khác."
            ),
            (
                "Xem report.html, model_summary.csv, paper_table_main.csv và paper_table_controls.csv "
                "để lấy toàn bộ số liệu; gate và prediction-reference diagnostics nằm trong các bảng riêng."
            ),
        ]
    )
    (root / "insights_vi.txt").write_text("\n".join(vi) + "\n")
    print("Report written:", root / "report.html", flush=True)
